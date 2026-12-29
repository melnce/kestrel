//! Head-to-head policies with Wilson intervals, paired deals, SPRT, and plan timings.
//!
//! cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1
//!     [--cards DIR] [--decks A.json,B.json] [--deck-pool DIR]
//!     [--deck-info open|closed] [--known-decks on|off]
//!     [--prior-a FILE|legacy] [--prior-b FILE|legacy] [--prior-leave-out on|off]
//!     [--threads N] [--search-threads N] [--a matrix-net:PATH]
//!     [--pairing on|off] [--sprt ELO0,ELO1] [--alpha A] [--beta B]
//!     [--max-games N] [--chunk PAIRS] [--results-csv PATH]
//!     [--vs-deck PATH] [--vs-pool DIR] [--card-stats on|off]

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use kestrel_engine::bot::decks::{
    load_deck_pool, load_starter_decks, matchup_pool_pair, resolve_pool_dir,
};
use kestrel_engine::bot::{
    build_policy, parallel_map, play_game, Cstats, DeckInfo, OppPrior, Policy, PolicySpec,
    ValueNet, WeightedLists,
};
use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, LocId};
use kestrel_engine::game;
use kestrel_engine::plan::{Plan, Play};
use kestrel_engine::state::{Outcome, State};
use kestrel_engine::stats::{
    deal_seed, expected_score, sprt_bounds, sprt_decide, sprt_llr, summarize_pairs, SprtVerdict,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut games = 400u64;
    let mut games_set = false;
    let mut seed = 1u64;
    let mut a_name = "matrix".to_string();
    let mut b_name = "random".to_string();
    let mut cards = PathBuf::from("cards/sets");
    let mut decks = vec![
        PathBuf::from("decks/three-pigs.json"),
        PathBuf::from("decks/king-arthur.json"),
    ];
    let mut deck_pool: Option<PathBuf> = None;
    let mut deck_info = DeckInfo::Closed;
    let mut known_decks = true;
    let mut prior_a_spec = "legacy".to_string();
    let mut prior_b_spec = "legacy".to_string();
    let mut prior_leave_out = false;
    let mut threads = default_threads();
    let mut search_threads = 1usize;
    let mut pairing = true;
    let mut sprt: Option<(f64, f64)> = None;
    let mut alpha = 0.05f64;
    let mut beta = 0.05f64;
    let mut max_games = 3000u64;
    let mut max_games_set = false;
    let mut chunk_pairs = 100u64;
    let mut results_csv: Option<PathBuf> = None;
    let mut vs_deck: Option<PathBuf> = None;
    let mut vs_pool: Option<PathBuf> = None;
    let mut card_stats = false;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--games" => {
                games = v.parse()?;
                games_set = true;
            }
            "--seed" => seed = v.parse()?,
            "--a" => a_name = v,
            "--b" => b_name = v,
            "--cards" => cards = v.into(),
            "--decks" => decks = v.split(',').map(PathBuf::from).collect(),
            "--deck-pool" => deck_pool = Some(PathBuf::from(&v)),
            "--deck-info" => {
                deck_info = match v.as_str() {
                    "open" => DeckInfo::Open,
                    "closed" => DeckInfo::Closed,
                    other => return Err(format!("--deck-info {other}: want open|closed").into()),
                }
            }
            "--known-decks" => {
                known_decks = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--known-decks {other}: want on|off").into()),
                }
            }
            "--prior-a" => prior_a_spec = v,
            "--prior-b" => prior_b_spec = v,
            "--prior-leave-out" => {
                prior_leave_out = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--prior-leave-out {other}: want on|off").into()),
                }
            }
            "--threads" => threads = v.parse::<usize>()?.max(1),
            "--search-threads" => search_threads = v.parse::<usize>()?.max(1),
            "--pairing" => {
                pairing = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--pairing {other}: want on|off").into()),
                }
            }
            "--sprt" => sprt = Some(parse_elo_pair(&v)?),
            "--alpha" => alpha = v.parse()?,
            "--beta" => beta = v.parse()?,
            "--max-games" => {
                max_games = v.parse()?;
                max_games_set = true;
            }
            "--chunk" => chunk_pairs = v.parse::<u64>()?.max(1),
            "--results-csv" => results_csv = Some(PathBuf::from(&v)),
            "--vs-deck" => vs_deck = Some(PathBuf::from(&v)),
            "--vs-pool" => vs_pool = Some(PathBuf::from(&v)),
            "--card-stats" => {
                card_stats = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--card-stats {other}: want on|off").into()),
                }
            }
            flag => return Err(format!("unknown argument {flag}").into()),
        }
        i += 2;
    }
    if !(alpha > 0.0 && alpha < 1.0 && beta > 0.0 && beta < 1.0) {
        return Err("--alpha/--beta must be in (0, 1)".into());
    }
    if prior_leave_out && deck_info == DeckInfo::Open {
        return Err("--prior-leave-out on requires --deck-info closed".into());
    }

    let a_spec = PolicySpec::parse(&a_name)?;
    let b_spec = PolicySpec::parse(&b_name)?;
    let db = Arc::new(CardDb::load_dir(&cards)?);
    let loc_pool = Arc::new(db.supported_locations());
    let pool_path = deck_pool.clone();
    let pool_decks: Option<Arc<Vec<Vec<u16>>>> = if let Some(dir) = deck_pool {
        let dir = resolve_pool_dir(&dir);
        let loaded = load_deck_pool(&db, &dir)?;
        Some(Arc::new(loaded.into_iter().map(|d| d.cards).collect()))
    } else {
        None
    };
    let load_deck = |p: &PathBuf| -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        let d: kestrel_engine::db::Deck = serde_json::from_str(&std::fs::read_to_string(p)?)?;
        Ok(db.deck(&d)?)
    };
    if vs_deck.is_some() && vs_pool.is_some() {
        return Err("--vs-deck and --vs-pool cannot be combined".into());
    }
    let vs_cards: Option<Vec<u16>> = if let Some(path) = &vs_deck {
        if pool_decks.is_none() {
            return Err("--vs-deck requires --deck-pool".into());
        }
        Some(load_deck(path)?)
    } else {
        None
    };
    let vs_pool_decks: Option<Arc<Vec<Vec<u16>>>> = if let Some(dir) = vs_pool {
        if pool_decks.is_none() {
            return Err("--vs-pool requires --deck-pool".into());
        }
        let dir = resolve_pool_dir(&dir);
        let loaded = load_deck_pool(&db, &dir)?;
        Some(Arc::new(loaded.into_iter().map(|d| d.cards).collect()))
    } else {
        None
    };
    let (deck0, deck1) = if pool_decks.is_some() {
        (Vec::new(), Vec::new())
    } else {
        if decks.len() < 2 {
            return Err("need two deck files".into());
        }
        (load_deck(&decks[0])?, load_deck(&decks[1])?)
    };
    let closed_base = if deck_info == DeckInfo::Closed {
        let mut p = OppPrior::from_db(&db);
        if known_decks {
            if let Some(pool) = pool_decks.as_ref() {
                p.known_decks = pool.as_ref().clone();
                for s in load_starter_decks(&db)? {
                    if !p.known_decks.iter().any(|d| d == &s.cards) {
                        p.known_decks.push(s.cards);
                    }
                }
                if let Some(vs) = vs_cards.as_ref() {
                    if !p.known_decks.iter().any(|d| d == vs) {
                        p.known_decks.push(vs.clone());
                    }
                }
                if let Some(vp) = vs_pool_decks.as_ref() {
                    for d in vp.iter() {
                        if !p.known_decks.iter().any(|x| x == d) {
                            p.known_decks.push(d.clone());
                        }
                    }
                }
            } else {
                p.known_decks = vec![deck0.clone(), deck1.clone()];
            }
        }
        Some(p)
    } else {
        None
    };
    let prior_a = attach_prior_spec(closed_base.as_ref(), &prior_a_spec, &db)?;
    let prior_b = attach_prior_spec(closed_base.as_ref(), &prior_b_spec, &db)?;
    let net_a = load_spec_net(&a_spec, &db)?;
    let mut net_b = load_spec_net(&b_spec, &db)?;
    if sprt.is_some() && same_net_path(&a_spec, &b_spec) {
        // Same file: share the loaded net so SPRT vs self is not two copies.
        net_b = net_a.clone();
    }

    let ctx = GameCtx {
        db: db.clone(),
        loc_pool: loc_pool.clone(),
        deck0: deck0.clone(),
        deck1: deck1.clone(),
        pool_decks: pool_decks.clone(),
        prior_a: prior_a.clone(),
        prior_b: prior_b.clone(),
        prior_leave_out,
        net_a: net_a.clone(),
        net_b: net_b.clone(),
        a_spec: a_spec.clone(),
        b_spec: b_spec.clone(),
        deck_info,
        seed,
        pairing,
        vs_cards: vs_cards.clone(),
        vs_pool_decks: vs_pool_decks.clone(),
        card_stats,
        prophecy: db.id("merlins-prophecy").ok(),
        piggy: db.id("piggy-bank").ok(),
        search_threads,
    };

    let mut sprt_verdict: Option<SprtVerdict> = None;
    let results = if let Some((elo0, elo1)) = sprt {
        if !max_games_set && games_set {
            max_games = games;
        }
        if pairing && max_games % 2 == 1 {
            println!(
                "pairing on; rounded --max-games {max_games} -> {}",
                max_games + 1
            );
            max_games += 1;
        } else if max_games % 2 == 1 {
            // SPRT always consumes complete pairs.
            max_games += 1;
        }
        run_sprt(
            &ctx,
            threads,
            max_games,
            chunk_pairs,
            elo0,
            elo1,
            alpha,
            beta,
            &mut sprt_verdict,
        )
    } else {
        if pairing && games % 2 == 1 {
            println!("pairing on; rounded --games {games} -> {}", games + 1);
            games += 1;
        }
        play_games(&ctx, 0, games as usize, threads)
    };

    let mut a_wins = 0u64;
    let mut b_wins = 0u64;
    let mut draws = 0u64;
    let mut capped = 0u64;
    let mut times_a: Vec<f64> = Vec::new();
    let mut times_b: Vec<f64> = Vec::new();
    let mut kinds: Vec<u8> = Vec::with_capacity(results.len());
    for r in &results {
        match r.kind {
            0 => a_wins += 1,
            1 => b_wins += 1,
            2 => draws += 1,
            _ => capped += 1,
        }
        kinds.push(r.kind);
        times_a.extend_from_slice(&r.times_a);
        times_b.extend_from_slice(&r.times_b);
    }

    let games = results.len() as u64;
    let nn = games.max(1) as f64;
    let p = a_wins as f64 / nn;
    let (lo, hi) = wilson(a_wins, games, 1.96);
    println!(
        "{games} games; A ({a_name}) {a_wins}  B ({b_name}) {b_wins}  draws {draws}  capped {capped}"
    );
    println!("A win rate {p:.4}  95% Wilson [{lo:.4}, {hi:.4}]");
    let pairs = summarize_pairs(&kinds);
    if let Some(s) = &pairs {
        println!(
            "{} pairs  pair score {:.4}  95% [{:.4}, {:.4}]",
            s.n, s.mean, s.ci_lo, s.ci_hi
        );
        println!("rho {}", fmt_rho(s.rho));
        println!(
            "Elo {}  95% [{}, {}]",
            fmt_elo(s.elo),
            fmt_elo(s.elo_lo),
            fmt_elo(s.elo_hi)
        );
    }
    print_times(&a_name, &times_a);
    print_times(&b_name, &times_b);
    if card_stats {
        print_card_stats("A", &a_name, &results, true, games);
        print_card_stats("B", &b_name, &results, false, games);
    }
    print_cstats("A", &a_name, &results, true);
    print_cstats("B", &b_name, &results, false);
    println!("threads {threads}");
    println!("search-threads {search_threads}");
    println!("pairing {}", if pairing { "on" } else { "off" });
    if let Some(v) = sprt_verdict {
        println!("SPRT {}", v.as_str());
    }

    if let Some(path) = results_csv {
        let deck_mode = if pool_path.is_some() {
            "pool".to_string()
        } else {
            "starter".to_string()
        };
        append_results_csv(
            &path,
            CsvRow {
                a: &a_name,
                b: &b_name,
                seed,
                pairing,
                deck_mode: &deck_mode,
                games,
                a_wins,
                b_wins,
                draws,
                capped,
                pairs: pairs.as_ref(),
                sprt: sprt_verdict,
            },
        )?;
    }
    Ok(())
}

struct GameCtx {
    db: Arc<CardDb>,
    loc_pool: Arc<Vec<LocId>>,
    deck0: Vec<u16>,
    deck1: Vec<u16>,
    pool_decks: Option<Arc<Vec<Vec<u16>>>>,
    prior_a: Option<OppPrior>,
    prior_b: Option<OppPrior>,
    prior_leave_out: bool,
    net_a: Option<Arc<ValueNet>>,
    net_b: Option<Arc<ValueNet>>,
    a_spec: PolicySpec,
    b_spec: PolicySpec,
    deck_info: DeckInfo,
    seed: u64,
    pairing: bool,
    vs_cards: Option<Vec<u16>>,
    vs_pool_decks: Option<Arc<Vec<Vec<u16>>>>,
    card_stats: bool,
    prophecy: Option<u16>,
    piggy: Option<u16>,
    search_threads: usize,
}

fn play_games(ctx: &GameCtx, start: usize, n: usize, threads: usize) -> Vec<GameOut> {
    let db = ctx.db.clone();
    let loc_pool = ctx.loc_pool.clone();
    let deck0 = ctx.deck0.clone();
    let deck1 = ctx.deck1.clone();
    let pool_decks = ctx.pool_decks.clone();
    let prior_a = ctx.prior_a.clone();
    let prior_b = ctx.prior_b.clone();
    let prior_leave_out = ctx.prior_leave_out;
    let net_a = ctx.net_a.clone();
    let net_b = ctx.net_b.clone();
    let a_spec = ctx.a_spec.clone();
    let b_spec = ctx.b_spec.clone();
    let deck_info = ctx.deck_info;
    let seed = ctx.seed;
    let pairing = ctx.pairing;
    let vs_cards = ctx.vs_cards.clone();
    let vs_pool_decks = ctx.vs_pool_decks.clone();
    let card_stats = ctx.card_stats;
    let prophecy = ctx.prophecy;
    let piggy = ctx.piggy;
    let search_threads = ctx.search_threads;
    parallel_map(n, threads, move |i| {
        let g = (start + i) as u64;
        let (d0, d1) = if let Some(pool) = pool_decks.as_ref() {
            let (i0, i1) = matchup_pool_pair(seed, g, pool.len());
            if let Some(vs) = vs_cards.as_ref() {
                (pool[i0].clone(), vs.clone())
            } else if let Some(vp) = vs_pool_decks.as_ref() {
                let (j0, _) =
                    matchup_pool_pair(seed.wrapping_add(0xA5A5_5A5A_A5A5_5A5A), g, vp.len());
                (pool[i0].clone(), vp[j0].clone())
            } else {
                (pool[i0].clone(), pool[i1].clone())
            }
        } else {
            (deck0.clone(), deck1.clone())
        };
        run_one(
            g,
            seed,
            pairing,
            &a_spec,
            &b_spec,
            deck_info,
            prior_a.as_ref(),
            prior_b.as_ref(),
            prior_leave_out,
            net_a.clone(),
            net_b.clone(),
            &db,
            &d0,
            &d1,
            &loc_pool,
            card_stats,
            prophecy,
            piggy,
            search_threads,
        )
    })
}

fn run_sprt(
    ctx: &GameCtx,
    threads: usize,
    max_games: u64,
    chunk_pairs: u64,
    elo0: f64,
    elo1: f64,
    alpha: f64,
    beta: f64,
    verdict: &mut Option<SprtVerdict>,
) -> Vec<GameOut> {
    let s0 = expected_score(elo0);
    let s1 = expected_score(elo1);
    let (bound_lo, bound_hi) = sprt_bounds(alpha, beta);
    let mut all = Vec::new();
    let mut kinds: Vec<u8> = Vec::new();
    loop {
        let played = all.len() as u64;
        let remain_pairs = max_games.saturating_sub(played) / 2;
        if remain_pairs == 0 {
            *verdict = Some(SprtVerdict::Inconclusive);
            break;
        }
        let take_pairs = remain_pairs.min(chunk_pairs);
        let take = (take_pairs * 2) as usize;
        let batch = play_games(ctx, all.len(), take, threads);
        for r in &batch {
            kinds.push(r.kind);
        }
        all.extend(batch);
        let summary = summarize_pairs(&kinds).expect("complete pairs");
        let llr = sprt_llr(summary.mean, summary.var, summary.n, s0, s1);
        println!(
            "SPRT {}/{} games  score {:.4}  LLR {}  bounds [{}, {}]",
            all.len(),
            max_games,
            summary.mean,
            fmt_llr(llr),
            fmt_llr(bound_lo),
            fmt_llr(bound_hi),
        );
        let at_cap = all.len() as u64 >= max_games;
        if let Some(v) = sprt_decide(llr, bound_lo, bound_hi, at_cap) {
            *verdict = Some(v);
            break;
        }
    }
    all
}

struct GameOut {
    /// 0 A win, 1 B win, 2 draw, 3 capped
    kind: u8,
    times_a: Vec<f64>,
    times_b: Vec<f64>,
    stats_a: SeatCardStats,
    stats_b: SeatCardStats,
    cstats_a: Option<Cstats>,
    cstats_b: Option<Cstats>,
}

#[derive(Clone, Default)]
struct SeatCardStats {
    prophecy_plays: u32,
    piggy_plays: u32,
    hold_sum: u32,
    hold_n: u32,
}

fn run_one(
    g: u64,
    seed: u64,
    pairing: bool,
    a_spec: &PolicySpec,
    b_spec: &PolicySpec,
    deck_info: DeckInfo,
    prior_a: Option<&OppPrior>,
    prior_b: Option<&OppPrior>,
    prior_leave_out: bool,
    net_a: Option<Arc<ValueNet>>,
    net_b: Option<Arc<ValueNet>>,
    db: &CardDb,
    deck0: &[u16],
    deck1: &[u16],
    pool: &[LocId],
    card_stats: bool,
    prophecy: Option<u16>,
    piggy: Option<u16>,
    search_threads: usize,
) -> GameOut {
    let prior_a_game = game_prior(prior_a, prior_leave_out, deck0, deck1);
    let prior_b_game = game_prior(prior_b, prior_leave_out, deck0, deck1);
    let mut pa = build_policy(
        a_spec,
        seed.wrapping_mul(0x9E37_79B9) ^ (g.wrapping_mul(2)),
        deck_info,
        prior_a_game.as_ref(),
        net_a,
        8,
        12,
    )
    .expect("policy A");
    pa.set_search_threads(search_threads);
    let mut pb = build_policy(
        b_spec,
        seed.wrapping_mul(0x7F4A_7C15) ^ (g.wrapping_mul(2).wrapping_add(1)),
        deck_info,
        prior_b_game.as_ref(),
        net_b,
        8,
        12,
    )
    .expect("policy B");
    pb.set_search_threads(search_threads);
    let mut times_a = Vec::new();
    let mut times_b = Vec::new();
    let mut stats_a = SeatCardStats::default();
    let mut stats_b = SeatCardStats::default();
    let mut pending_a = 0u32;
    let mut pending_b = 0u32;
    let mut ta = Timed {
        inner: &mut *pa,
        times: &mut times_a,
        stats: card_stats.then_some(&mut stats_a),
        pending: &mut pending_a,
        prophecy,
        piggy,
    };
    let mut tb = Timed {
        inner: &mut *pb,
        times: &mut times_b,
        stats: card_stats.then_some(&mut stats_b),
        pending: &mut pending_b,
        prophecy,
        piggy,
    };
    DUMP_G.with(|x| x.set(g));
    let a_is_p0 = g % 2 == 0;
    let deal = deal_seed(seed, g, pairing);
    let (_, r) = if a_is_p0 {
        play_game(
            db,
            [deck0.to_vec(), deck1.to_vec()],
            pool,
            deal,
            200,
            [&mut ta, &mut tb],
        )
    } else {
        play_game(
            db,
            [deck0.to_vec(), deck1.to_vec()],
            pool,
            deal,
            200,
            [&mut tb, &mut ta],
        )
    };
    let kind = match (r.outcome, a_is_p0) {
        (Some(Outcome::Win(0)), true) | (Some(Outcome::Win(1)), false) => 0,
        (Some(Outcome::Win(_)), _) => 1,
        (Some(Outcome::Draw), _) => 2,
        (None, _) => 3,
    };
    GameOut {
        kind,
        times_a,
        times_b,
        stats_a,
        stats_b,
        cstats_a: pa.cstats().cloned(),
        cstats_b: pb.cstats().cloned(),
    }
}

fn attach_prior_spec(
    base: Option<&OppPrior>,
    spec: &str,
    db: &CardDb,
) -> Result<Option<OppPrior>, Box<dyn std::error::Error>> {
    let Some(base) = base else {
        return Ok(None);
    };
    if spec == "legacy" {
        return Ok(Some(base.clone()));
    }
    let path = PathBuf::from(spec);
    let w = WeightedLists::load(&path, db)?;
    println!(
        "weighted prior {}: {} lists kept, {} skipped (unknown/unsupported cards)",
        path.display(),
        w.kept,
        w.skipped
    );
    Ok(Some(base.clone().with_weighted(Arc::new(w))))
}

fn game_prior(
    prior: Option<&OppPrior>,
    leave_out: bool,
    deck0: &[u16],
    deck1: &[u16],
) -> Option<OppPrior> {
    let p = prior?;
    if leave_out {
        Some(p.with_exclude(&[deck0.to_vec(), deck1.to_vec()]))
    } else {
        Some(p.clone())
    }
}

fn load_spec_net(
    spec: &PolicySpec,
    db: &CardDb,
) -> Result<Option<Arc<ValueNet>>, Box<dyn std::error::Error>> {
    match spec {
        PolicySpec::MatrixNet(p, _) => Ok(Some(Arc::new(ValueNet::load_with_db(p, Some(db))?))),
        _ => Ok(None),
    }
}

fn same_net_path(a: &PolicySpec, b: &PolicySpec) -> bool {
    match (a, b) {
        (PolicySpec::MatrixNet(x, _), PolicySpec::MatrixNet(y, _)) => x == y,
        _ => false,
    }
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

struct Timed<'a> {
    inner: &'a mut dyn Policy,
    times: &'a mut Vec<f64>,
    stats: Option<&'a mut SeatCardStats>,
    pending: &'a mut u32,
    prophecy: Option<u16>,
    piggy: Option<u16>,
}

thread_local! { static DUMP_G: std::cell::Cell<u64> = const { std::cell::Cell::new(0) }; }

fn hand_seen(st: &State, db: &CardDb, me: usize, plan: &Plan) {
    use kestrel_engine::plan::{legal_plays, Play, PlanState};
    let mut ps = PlanState::new(st, me);
    let start = ps.clone();
    for x in plan { ps.apply(st, db, me, x); }
    let pl = &st.players[me];
    if pl.hand.is_empty() { return; }
    let mut hyp = st.clone();
    hyp.players[me].hand.clear();
    let n = db.cards.len();
    for id in 0..n {
        let mut h = pl.hand[0].clone();
        h.uid = 4_000_000 + id as u32; h.card = id as u16; h.cost_delta = 0;
        hyp.players[me].hand.push(h);
    }
    let mut card = vec![(0u8, 0i32); n];
    for (bit, q) in [(1u8, &start), (2u8, &ps)] {
        for x in legal_plays(&hyp, db, me, q) {
            if let Play::Unit { hand, .. } | Play::Spell { hand, .. } = x { if hand >= 4_000_000 { card[(hand - 4_000_000) as usize].0 |= bit; } }
        }
    }
    for id in 0..n { card[id].1 = kestrel_engine::game::card_cost(&hyp, db, me, &hyp.players[me].hand[id]); }
    kestrel_engine::bot::handread::SEEN.with(|s| {
        let v = &mut s.borrow_mut()[me];
        if st.round <= 1 { v.clear(); }
        let mut hist = v.last().map(|x| x.hist.clone()).unwrap_or_default();
        hist.push((start.mana_left, ps.mana_left));
        let held = pl.hand.iter().filter(|h| !ps.used_hand.contains(&h.uid)).map(|h| h.uid).collect();
        if v.len() > 1 { v.remove(0); }
        v.push(kestrel_engine::bot::handread::Seen { round: st.round, hist, held, card });
    });
}

/// Throwaway: hand, leftover mana and castability per round, for the hand-reading study.
fn hand_dump(st: &State, db: &CardDb, me: usize, plan: &Plan) {
    use kestrel_engine::plan::{legal_plays, Play, PlanState};
    use kestrel_engine::state::HandCard;
    let mut ps = PlanState::new(st, me);
    let start = ps.clone();
    for x in plan {
        ps.apply(st, db, me, x);
    }
    let pl = &st.players[me];
    let mut ids: Vec<u16> = pl.hand.iter().map(|h| h.card).chain(pl.deck.iter().copied()).collect();
    ids.sort_unstable();
    ids.dedup();
    let mut hyp = st.clone();
    hyp.players[me].hand.clear();
    for (k, &id) in ids.iter().enumerate() {
        let mut h: HandCard = match pl.hand.first() { Some(h) => h.clone(), None => return };
        h.uid = 4_000_000 + k as u32;
        h.card = id;
        h.cost_delta = 0;
        hyp.players[me].hand.push(h);
    }
    let can = |ps: &PlanState| {
        let mut v = vec![false; ids.len()];
        for x in legal_plays(&hyp, db, me, ps) {
            if let Play::Unit { hand, .. } | Play::Spell { hand, .. } = x {
                if hand >= 4_000_000 { v[(hand - 4_000_000) as usize] = true; }
            }
        }
        v
    };
    let (c0, c1) = (can(&start), can(&ps));
    let mut l = format!("H {} {} {} {} {} |", DUMP_G.with(|g| g.get()), st.round, me, start.mana_left, ps.mana_left);
    for h in &pl.hand {
        let known = !kestrel_engine::bot::hidden::unknown_hand_card(st, me, h);
        l += &format!(" {}:{}:{}:{}", h.uid, h.card, known as u8, ps.used_hand.contains(&h.uid) as u8);
    }
    l += " |";
    for (k, id) in ids.iter().enumerate() {
        l += &format!(" {}:{}:{}:{}", id, pl.deck.iter().filter(|&&d| d == *id).count(), c0[k] as u8 + 2 * c1[k] as u8,
            kestrel_engine::game::card_cost(&hyp, db, me, &hyp.players[me].hand[k]));
    }
    println!("{l}");
}

impl Policy for Timed<'_> {
    fn name(&self) -> String {
        self.inner.name()
    }

    fn cstats(&self) -> Option<&Cstats> {
        self.inner.cstats()
    }

    fn mulligan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> u8 {
        self.inner.mulligan(st, db, me, loc_pool)
    }

    fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> Plan {
        if self.stats.is_some()
            && hand_has(st, me, self.prophecy)
            && other_spell_castable(st, db, me, self.prophecy)
        {
            *self.pending += 1;
        }
        let t = Instant::now();
        let p = self.inner.plan(st, db, me, loc_pool);
        self.times.push(t.elapsed().as_secs_f64() * 1000.0);
        if std::env::var_os("HANDREAD").is_some() {
            hand_seen(st, db, me, &p);
        }
        if std::env::var_os("HANDDUMP").is_some() {
            hand_dump(st, db, me, &p);
        }
        if let Some(stats) = self.stats.as_mut() {
            if plan_plays(&p, st, me, self.prophecy) {
                stats.prophecy_plays += 1;
                if *self.pending > 0 {
                    stats.hold_sum += *self.pending;
                    stats.hold_n += 1;
                    *self.pending = 0;
                }
            }
            if plan_plays(&p, st, me, self.piggy) {
                stats.piggy_plays += 1;
            }
        }
        p
    }
}

fn hand_has(st: &State, me: usize, id: Option<u16>) -> bool {
    let Some(id) = id else {
        return false;
    };
    st.players[me].hand.iter().any(|h| h.card == id)
}

fn other_spell_castable(st: &State, db: &CardDb, me: usize, skip: Option<u16>) -> bool {
    let mana = st.players[me].mana;
    st.players[me].hand.iter().any(|h| {
        let c = db.card(h.card);
        c.kind == Kind::Spell && Some(h.card) != skip && game::card_cost(st, db, me, h) <= mana
    })
}

fn plan_plays(plan: &Plan, st: &State, me: usize, id: Option<u16>) -> bool {
    let Some(id) = id else {
        return false;
    };
    plan.iter().any(|play| {
        let hand = match play {
            Play::Spell { hand, .. } | Play::Unit { hand, .. } => *hand,
            Play::Move { .. } => return false,
        };
        st.players[me]
            .hand
            .iter()
            .any(|h| h.uid == hand && h.card == id)
    })
}

fn print_cstats(seat: &str, name: &str, results: &[GameOut], a: bool) {
    let mut acc = Cstats::default();
    let mut any = false;
    for r in results {
        if let Some(s) = if a {
            r.cstats_a.as_ref()
        } else {
            r.cstats_b.as_ref()
        } {
            acc.merge(s);
            any = true;
        }
    }
    if !any {
        return;
    }
    println!(
        "candidate stats  {seat} ({name})  {} decisions",
        acc.decisions
    );
    println!("{}", acc.format_table());
}

fn print_card_stats(seat: &str, name: &str, results: &[GameOut], a: bool, games: u64) {
    let n = games.max(1) as f64;
    let mut prophecy = 0u32;
    let mut piggy = 0u32;
    let mut hold_sum = 0u32;
    let mut hold_n = 0u32;
    for r in results {
        let s = if a { &r.stats_a } else { &r.stats_b };
        prophecy += s.prophecy_plays;
        piggy += s.piggy_plays;
        hold_sum += s.hold_sum;
        hold_n += s.hold_n;
    }
    let hold = if hold_n == 0 {
        0.0
    } else {
        hold_sum as f64 / hold_n as f64
    };
    println!(
        "card stats  {seat} ({name})  merlins-prophecy plays/game {:.3}  hold {hold:.2} (n={hold_n})  piggy-bank plays/game {:.3}",
        prophecy as f64 / n,
        piggy as f64 / n
    );
}

fn print_times(name: &str, xs: &[f64]) {
    let (mean, med, p95) = summary(xs);
    println!("plan ms  {name}  mean {mean:.2}  median {med:.2}  p95 {p95:.2}");
}

fn summary(xs: &[f64]) -> (f64, f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let med = percentile(&v, 0.5);
    let p95 = percentile(&v, 0.95);
    (mean, med, p95)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

/// 95% Wilson score interval on `k` successes in `n` trials.
fn wilson(k: u64, n: u64, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let n = n as f64;
    let p = k as f64 / n;
    let z2 = z * z;
    let den = 1.0 + z2 / n;
    let centre = p + z2 / (2.0 * n);
    let err = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    ((centre - err) / den, (centre + err) / den)
}

fn parse_elo_pair(s: &str) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let mut parts = s.split(',');
    let a = parts.next().ok_or("--sprt want ELO0,ELO1")?;
    let b = parts.next().ok_or("--sprt want ELO0,ELO1")?;
    if parts.next().is_some() {
        return Err("--sprt want ELO0,ELO1".into());
    }
    Ok((a.trim().parse()?, b.trim().parse()?))
}

fn fmt_elo(x: f64) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x.is_sign_positive() {
            "+inf".into()
        } else {
            "-inf".into()
        }
    } else {
        format!("{x:.1}")
    }
}

fn fmt_rho(x: f64) -> String {
    if x.is_nan() {
        "nan".into()
    } else {
        format!("{x:.3}")
    }
}

fn fmt_llr(x: f64) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x.is_sign_positive() {
            "+inf".into()
        } else {
            "-inf".into()
        }
    } else {
        format!("{x:+.3}")
    }
}

const RESULTS_HEADER: &str = "timestamp,a,b,seed,pairing,deck_mode,games,a_wins,b_wins,draws,capped,pair_score,ci_lo,ci_hi,elo,elo_lo,elo_hi,sprt";

struct CsvRow<'a> {
    a: &'a str,
    b: &'a str,
    seed: u64,
    pairing: bool,
    deck_mode: &'a str,
    games: u64,
    a_wins: u64,
    b_wins: u64,
    draws: u64,
    capped: u64,
    pairs: Option<&'a kestrel_engine::stats::PairSummary>,
    sprt: Option<SprtVerdict>,
}

fn append_results_csv(path: &Path, row: CsvRow<'_>) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let new_file = !path.exists() || path.metadata()?.len() == 0;
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    if new_file {
        writeln!(f, "{RESULTS_HEADER}")?;
    }
    let (pair_score, ci_lo, ci_hi, elo, elo_lo, elo_hi) = if let Some(s) = row.pairs {
        (
            csv_f64(s.mean),
            csv_f64(s.ci_lo),
            csv_f64(s.ci_hi),
            csv_f64(s.elo),
            csv_f64(s.elo_lo),
            csv_f64(s.elo_hi),
        )
    } else {
        (
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
        )
    };
    let sprt = row.sprt.map(|v| v.as_str()).unwrap_or("");
    writeln!(
        f,
        "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        csv_escape(&utc_rfc3339()),
        csv_escape(row.a),
        csv_escape(row.b),
        row.seed,
        if row.pairing { "on" } else { "off" },
        csv_escape(row.deck_mode),
        row.games,
        row.a_wins,
        row.b_wins,
        row.draws,
        row.capped,
        pair_score,
        ci_lo,
        ci_hi,
        elo,
        elo_lo,
        elo_hi,
        csv_escape(sprt),
    )?;
    Ok(())
}

fn csv_f64(x: f64) -> String {
    if x.is_nan() {
        String::new()
    } else if x.is_infinite() {
        if x.is_sign_positive() {
            "inf".into()
        } else {
            "-inf".into()
        }
    } else {
        format!("{x:.6}")
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        let mut out = String::from("\"");
        for c in s.chars() {
            if c == '"' {
                out.push_str("\"\"");
            } else {
                out.push(c);
            }
        }
        out.push('"');
        out
    } else {
        s.to_string()
    }
}

fn utc_rfc3339() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let days = (secs / 86400) as i64;
    let tod = secs % 86400;
    let hh = tod / 3600;
    let mm = (tod % 3600) / 60;
    let ss = tod % 60;
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

/// Howard Hinnant `civil_from_days`: Unix day number → (year, month, day).
fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as i32, m as u32, d as u32)
}
