//! Rate opening swaps with a small next-round search (`mullsub`) vs net-only `mull`.
//!
//! Tune `N` for agreement with `N=128` (no games). Then play differing deals:
//! seat X's mulligan is A = `mull=256` or B = `mull=256,mullsub=N`; play is
//! `worlds=2,cands=8` on gen13d (`wasm/nets/strongest.json`). Same-choice deals
//! count as difference 0.
//!
//! cargo run --release -p kestrel-engine --example mull_sub_lab -- \
//!     --mode tune --deals 300 --seed 1 --pool decks/meta --deck-info closed
//!
//! cargo run --release -p kestrel-engine --example mull_sub_lab -- \
//!     --mode games --mullsub 16 --deals 6000 --seed 2 --pool decks/meta --deck-info closed
//!
//! cargo run --release -p kestrel-engine --example mull_sub_lab -- \
//!     --mode games --mullsub 16 --deals 3000 --seed 2 --pool decks/clash --deck-info open

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use kestrel_engine::bot::decks::{
    load_deck_pool, load_starter_decks, matchup_pool_pair, resolve_pool_dir,
};
use kestrel_engine::bot::{
    parallel_map, DeckInfo, MatrixOptions, MatrixPolicy, MullTrace, OppPrior, Policy, ValueNet,
};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::game;
use kestrel_engine::state::{Outcome, Phase, State};
use kestrel_engine::stats::deal_seed;

const PLAY_SEEDS: usize = 4;
const TUNE_NS: [usize; 3] = [8, 16, 32];
const TUNE_REF: usize = 128;
const TIME_MULLS: usize = 20;
const MAX_ROUNDS: u32 = 200;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut mode = "tune".to_string();
    let mut deals = 300usize;
    let mut seed = 1u64;
    let mut pool = PathBuf::from("decks/meta");
    let mut deck_info = DeckInfo::Closed;
    let mut mullsub = 16usize;
    let mut mull = 256usize;
    let mut threads = default_threads();
    let mut net_path = PathBuf::from("wasm/nets/strongest.json");
    let mut cards = PathBuf::from("cards/sets");
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--mode" => mode = v,
            "--deals" => deals = v.parse()?,
            "--seed" => seed = v.parse()?,
            "--pool" => pool = PathBuf::from(&v),
            "--deck-info" => {
                deck_info = match v.as_str() {
                    "open" => DeckInfo::Open,
                    "closed" => DeckInfo::Closed,
                    other => return Err(format!("--deck-info {other}: want open|closed").into()),
                }
            }
            "--mullsub" => mullsub = v.parse()?,
            "--mull" => mull = v.parse()?,
            "--threads" => threads = v.parse::<usize>()?.max(1),
            "--net" => net_path = PathBuf::from(&v),
            "--cards" => cards = PathBuf::from(&v),
            flag => return Err(format!("unknown argument {flag}").into()),
        }
        i += 2;
    }
    if deals == 0 {
        return Err("--deals must be > 0".into());
    }
    if mull == 0 {
        return Err("--mull must be > 0".into());
    }

    let db = Arc::new(CardDb::load_dir(&cards)?);
    let loc_pool = Arc::new(db.supported_locations());
    let pool_dir = resolve_pool_dir(&pool);
    let loaded = load_deck_pool(&db, &pool_dir)?;
    let pool_decks: Arc<Vec<Vec<u16>>> = Arc::new(loaded.into_iter().map(|d| d.cards).collect());
    let mut prior = OppPrior::from_db(&db);
    prior.known_decks = pool_decks.as_ref().clone();
    for s in load_starter_decks(&db)? {
        if !prior.known_decks.iter().any(|d| d == &s.cards) {
            prior.known_decks.push(s.cards);
        }
    }
    let prior = Arc::new(prior);
    let net = Arc::new(ValueNet::load_with_db(&net_path, Some(&db))?);
    let quixote = db.id("don-quixote").ok();

    println!(
        "mull_sub_lab mode={mode} deals={deals} seed={seed} pool={} deck-info={deck_info:?} mull={mull} mullsub={mullsub} threads={threads}",
        pool_dir.display()
    );

    match mode.as_str() {
        "tune" => run_tune(
            deals,
            seed,
            mull,
            threads,
            db,
            loc_pool,
            pool_decks,
            prior,
            net,
            deck_info,
        ),
        "games" => run_games(
            deals,
            seed,
            mull,
            mullsub,
            threads,
            db,
            loc_pool,
            pool_decks,
            prior,
            net,
            deck_info,
            quixote,
        ),
        "time" => run_time(
            TIME_MULLS.max(deals.min(50)),
            seed,
            mull,
            mullsub,
            db,
            loc_pool,
            pool_decks,
            prior,
            net,
            deck_info,
        ),
        other => Err(format!("--mode {other}: want tune|games|time").into()),
    }
}

fn run_tune(
    deals: usize,
    seed: u64,
    mull: usize,
    threads: usize,
    db: Arc<CardDb>,
    loc_pool: Arc<Vec<LocId>>,
    pool_decks: Arc<Vec<Vec<u16>>>,
    prior: Arc<OppPrior>,
    net: Arc<ValueNet>,
    deck_info: DeckInfo,
) -> Result<(), Box<dyn std::error::Error>> {
    let n_ref = TUNE_REF.min(mull);
    let opts = MatrixOptions::parse(&format!("mull={mull},mullsub={n_ref}"))?;
    let done = Arc::new(AtomicUsize::new(0));
    let t0 = Instant::now();
    let rows = parallel_map(deals, threads, {
        let db = db.clone();
        let loc_pool = loc_pool.clone();
        let pool_decks = pool_decks.clone();
        let prior = prior.clone();
        let net = net.clone();
        let done = done.clone();
        let opts = opts.clone();
        move |i| {
            let r = tune_deal(
                i as u64,
                seed,
                &db,
                &loc_pool,
                &pool_decks,
                &prior,
                net.clone(),
                deck_info,
                &opts,
            );
            let k = done.fetch_add(1, Ordering::Relaxed) + 1;
            if k % 10 == 0 || k == deals {
                eprintln!(
                    "tune {k}/{deals}  {:.1}s",
                    t0.elapsed().as_secs_f64()
                );
            }
            r
        }
    });
    let elapsed = t0.elapsed().as_secs_f64();

    println!(
        "tune {deals} deals in {elapsed:.1}s  ({:.2} s/deal, {threads} threads)",
        elapsed / deals as f64
    );
    for &n in &TUNE_NS {
        if n > n_ref {
            continue;
        }
        let mut equal = 0usize;
        let mut losses = Vec::new();
        for r in &rows {
            if r.mask_at(n) == r.mask_ref {
                equal += 1;
                losses.push(0.0);
            } else {
                let want = r.rating_of(r.mask_ref, n_ref);
                let got = r.rating_of(r.mask_at(n), n_ref);
                losses.push((want - got) as f64);
            }
        }
        let (mean_loss, se_loss) = mean_se(&losses);
        println!(
            "N={n}: equal {equal}/{deals} ({:.3})  mean rating loss vs N={n_ref} {mean_loss:.5} se {se_loss:.5}",
            equal as f64 / deals as f64
        );
    }
    Ok(())
}

struct TuneRow {
    mask_ref: u8,
    trace: MullTrace,
}

impl TuneRow {
    fn mask_at(&self, n: usize) -> u8 {
        self.trace.choose_at(n)
    }

    fn rating_of(&self, mask: u8, n: usize) -> f32 {
        self.trace
            .entries
            .iter()
            .find(|e| e.mask == mask)
            .map(|e| e.rating_at(n))
            .unwrap_or(0.0)
    }
}

fn tune_deal(
    g: u64,
    seed: u64,
    db: &CardDb,
    loc_pool: &[LocId],
    pool_decks: &[Vec<u16>],
    prior: &OppPrior,
    net: Arc<ValueNet>,
    deck_info: DeckInfo,
    opts: &MatrixOptions,
) -> TuneRow {
    let x = (g % 2) as usize;
    let st = deal_state(g, seed, db, loc_pool, pool_decks);
    let mull_seed = mix64(seed, g.wrapping_mul(2).wrapping_add(x as u64));
    let mut pol = make_policy(mull_seed, opts, deck_info, prior, net);
    let mask_ref = pol.mulligan(&st, db, x, loc_pool);
    let trace = pol
        .last_mull_trace()
        .expect("mullsub trace")
        .clone();
    TuneRow { mask_ref, trace }
}

fn run_games(
    deals: usize,
    seed: u64,
    mull: usize,
    mullsub: usize,
    threads: usize,
    db: Arc<CardDb>,
    loc_pool: Arc<Vec<LocId>>,
    pool_decks: Arc<Vec<Vec<u16>>>,
    prior: Arc<OppPrior>,
    net: Arc<ValueNet>,
    deck_info: DeckInfo,
    quixote: Option<CardId>,
) -> Result<(), Box<dyn std::error::Error>> {
    let opts_a = MatrixOptions::parse(&format!("mull={mull}"))?;
    let opts_b = MatrixOptions::parse(&format!("mull={mull},mullsub={mullsub}"))?;
    let opts_play = MatrixOptions::parse("worlds=2,cands=8")?;

    eprintln!("timing {TIME_MULLS} mulligans on 1 thread…");
    time_mulligans(
        TIME_MULLS,
        seed,
        &opts_a,
        &opts_b,
        db.as_ref(),
        loc_pool.as_ref(),
        pool_decks.as_ref(),
        prior.as_ref(),
        net.clone(),
        deck_info,
    );

    let done = Arc::new(AtomicUsize::new(0));
    let differ = Arc::new(AtomicUsize::new(0));
    let t0 = Instant::now();
    let rows = parallel_map(deals, threads, {
        let db = db.clone();
        let loc_pool = loc_pool.clone();
        let pool_decks = pool_decks.clone();
        let prior = prior.clone();
        let net = net.clone();
        let done = done.clone();
        let differ = differ.clone();
        let opts_a = opts_a.clone();
        let opts_b = opts_b.clone();
        let opts_play = opts_play.clone();
        move |i| {
            let r = game_deal(
                i as u64,
                seed,
                &db,
                &loc_pool,
                &pool_decks,
                &prior,
                net.clone(),
                deck_info,
                &opts_a,
                &opts_b,
                &opts_play,
            );
            let k = done.fetch_add(1, Ordering::Relaxed) + 1;
            if r.differs {
                differ.fetch_add(1, Ordering::Relaxed);
            }
            if k % 25 == 0 || k == deals {
                eprintln!(
                    "games {k}/{deals}  differ {}  {:.1}s",
                    differ.load(Ordering::Relaxed),
                    t0.elapsed().as_secs_f64()
                );
            }
            r
        }
    });
    let elapsed = t0.elapsed().as_secs_f64();

    let n_diff = rows.iter().filter(|r| r.differs).count();
    let mut deal_deltas = Vec::with_capacity(deals);
    let mut diff_deal_deltas = Vec::new();
    let mut game_deltas = Vec::new();
    let mut keep: HashMap<CardId, Keep> = HashMap::new();
    for r in &rows {
        deal_deltas.push(r.deal_delta);
        if r.differs {
            diff_deal_deltas.push(r.deal_delta);
            game_deltas.extend_from_slice(&r.game_deltas);
        }
        for (id, ka, kb) in &r.keeps {
            let e = keep.entry(*id).or_default();
            e.held += 1;
            e.kept_a += *ka as u32;
            e.kept_b += *kb as u32;
        }
    }

    let (mean_all, se_all) = mean_se(&deal_deltas);
    let (mean_diff, se_diff) = mean_se(&diff_deal_deltas);
    let (mean_game, se_game) = mean_se(&game_deltas);
    println!(
        "games {deals} deals in {elapsed:.1}s  ({:.3} s/deal, {threads} threads)",
        elapsed / deals.max(1) as f64
    );
    println!(
        "differ {n_diff}/{deals} ({:.4})",
        n_diff as f64 / deals.max(1) as f64
    );
    println!(
        "win-rate diff per deal (zeros included) {mean_all:+.5} se {se_all:.5}  z {:+.2}",
        if se_all > 0.0 { mean_all / se_all } else { 0.0 }
    );
    println!(
        "win-rate diff per differing deal {mean_diff:+.5} se {se_diff:.5}  n {}",
        diff_deal_deltas.len()
    );
    println!(
        "win-rate diff per game on differing deals {mean_game:+.5} se {se_game:.5}  n {}",
        game_deltas.len()
    );

    let mut ranked: Vec<(CardId, Keep, f64)> = keep
        .iter()
        .map(|(&id, k)| {
            let a = k.kept_a as f64 / k.held.max(1) as f64;
            let b = k.kept_b as f64 / k.held.max(1) as f64;
            (id, *k, (b - a).abs())
        })
        .collect();
    ranked.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap().then(a.0.cmp(&b.0)));
    println!("top 10 keep-rate changes (held, keepA, keepB):");
    for (id, k, _) in ranked.iter().take(10) {
        let a = k.kept_a as f64 / k.held as f64;
        let b = k.kept_b as f64 / k.held as f64;
        println!(
            "  {:<24} held {:>5}  A {a:.3}  B {b:.3}  d {:+.3}",
            db.card(*id).name,
            k.held,
            b - a
        );
    }
    if let Some(qid) = quixote {
        if let Some(k) = keep.get(&qid) {
            let a = k.kept_a as f64 / k.held.max(1) as f64;
            let b = k.kept_b as f64 / k.held.max(1) as f64;
            println!(
                "Don Quixote keep rate  held {}  A {a:.3}  B {b:.3}  d {:+.3}",
                k.held,
                b - a
            );
        } else {
            println!("Don Quixote keep rate  held 0");
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Keep {
    held: u32,
    kept_a: u32,
    kept_b: u32,
}

struct GameRow {
    differs: bool,
    deal_delta: f64,
    game_deltas: Vec<f64>,
    keeps: Vec<(CardId, bool, bool)>,
}

fn game_deal(
    g: u64,
    seed: u64,
    db: &CardDb,
    loc_pool: &[LocId],
    pool_decks: &[Vec<u16>],
    prior: &OppPrior,
    net: Arc<ValueNet>,
    deck_info: DeckInfo,
    opts_a: &MatrixOptions,
    opts_b: &MatrixOptions,
    opts_play: &MatrixOptions,
) -> GameRow {
    let x = (g % 2) as usize;
    let opp = 1 - x;
    let st = deal_state(g, seed, db, loc_pool, pool_decks);
    let mull_seed_x = mix64(seed, g.wrapping_mul(2).wrapping_add(x as u64));
    let mull_seed_opp = mix64(seed.wrapping_add(1), g.wrapping_mul(2).wrapping_add(opp as u64));
    let mut pa = make_policy(mull_seed_x, opts_a, deck_info, prior, net.clone());
    let mut pb = make_policy(mull_seed_x, opts_b, deck_info, prior, net.clone());
    let mut popp = make_policy(mull_seed_opp, opts_a, deck_info, prior, net.clone());
    let mask_a = pa.mulligan(&st, db, x, loc_pool);
    let mask_b = pb.mulligan(&st, db, x, loc_pool);
    let mask_opp = popp.mulligan(&st, db, opp, loc_pool);
    let keeps = keep_pairs(db, &st, x, mask_a, mask_b);
    if mask_a == mask_b {
        return GameRow {
            differs: false,
            deal_delta: 0.0,
            game_deltas: Vec::new(),
            keeps,
        };
    }
    let mut game_deltas = Vec::with_capacity(PLAY_SEEDS);
    for k in 0..PLAY_SEEDS {
        let play_seed_0 = mix64(seed.wrapping_add(0xA24B), g.wrapping_mul(8) + k as u64);
        let play_seed_1 = mix64(seed.wrapping_add(0xC2B2), g.wrapping_mul(8) + k as u64 + 1);
        let sa = play_opened(
            &st,
            db,
            loc_pool,
            x,
            mask_a,
            mask_opp,
            play_seed_0,
            play_seed_1,
            opts_play,
            prior,
            net.clone(),
            deck_info,
        );
        let sb = play_opened(
            &st,
            db,
            loc_pool,
            x,
            mask_b,
            mask_opp,
            play_seed_0,
            play_seed_1,
            opts_play,
            prior,
            net.clone(),
            deck_info,
        );
        game_deltas.push(sb - sa);
    }
    let deal_delta = game_deltas.iter().sum::<f64>() / game_deltas.len() as f64;
    GameRow {
        differs: true,
        deal_delta,
        game_deltas,
        keeps,
    }
}

fn play_opened(
    st: &State,
    db: &CardDb,
    loc_pool: &[LocId],
    x: usize,
    mask_x: u8,
    mask_opp: u8,
    play_seed_0: u64,
    play_seed_1: u64,
    opts_play: &MatrixOptions,
    prior: &OppPrior,
    net: Arc<ValueNet>,
    deck_info: DeckInfo,
) -> f64 {
    let mut fork = st.clone();
    let (m0, m1) = if x == 0 {
        (mask_x, mask_opp)
    } else {
        (mask_opp, mask_x)
    };
    game::mulligan(db, &mut fork, 0, m0);
    game::mulligan(db, &mut fork, 1, m1);
    let mut p0 = make_policy(play_seed_0, opts_play, deck_info, prior, net.clone());
    let mut p1 = make_policy(play_seed_1, opts_play, deck_info, prior, net);
    while fork.phase == Phase::Plan && fork.round <= MAX_ROUNDS {
        let a = p0.plan(&fork, db, 0, loc_pool);
        let b = p1.plan(&fork, db, 1, loc_pool);
        game::resolve_round(db, &mut fork, [&a, &b]);
    }
    seat_score(x, fork.outcome)
}

fn seat_score(me: usize, outcome: Option<Outcome>) -> f64 {
    match outcome {
        Some(Outcome::Win(p)) if p as usize == me => 1.0,
        Some(Outcome::Win(_)) => 0.0,
        _ => 0.5,
    }
}

fn keep_pairs(
    _db: &CardDb,
    st: &State,
    me: usize,
    mask_a: u8,
    mask_b: u8,
) -> Vec<(CardId, bool, bool)> {
    st.players[me]
        .hand
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let bit = 1u8 << i;
            (h.card, mask_a & bit == 0, mask_b & bit == 0)
        })
        .collect()
}

fn run_time(
    n: usize,
    seed: u64,
    mull: usize,
    mullsub: usize,
    db: Arc<CardDb>,
    loc_pool: Arc<Vec<LocId>>,
    pool_decks: Arc<Vec<Vec<u16>>>,
    prior: Arc<OppPrior>,
    net: Arc<ValueNet>,
    deck_info: DeckInfo,
) -> Result<(), Box<dyn std::error::Error>> {
    let opts_a = MatrixOptions::parse(&format!("mull={mull}"))?;
    let opts_b = MatrixOptions::parse(&format!("mull={mull},mullsub={mullsub}"))?;
    time_mulligans(
        n,
        seed,
        &opts_a,
        &opts_b,
        db.as_ref(),
        loc_pool.as_ref(),
        pool_decks.as_ref(),
        prior.as_ref(),
        net,
        deck_info,
    );
    Ok(())
}

fn time_mulligans(
    n: usize,
    seed: u64,
    opts_a: &MatrixOptions,
    opts_b: &MatrixOptions,
    db: &CardDb,
    loc_pool: &[LocId],
    pool_decks: &[Vec<u16>],
    prior: &OppPrior,
    net: Arc<ValueNet>,
    deck_info: DeckInfo,
) {
    let mut ta = Vec::new();
    let mut tb = Vec::new();
    for i in 0..n {
        let g = i as u64;
        let x = (g % 2) as usize;
        let st = deal_state(g, seed, db, loc_pool, pool_decks);
        let mull_seed = mix64(seed, g.wrapping_mul(2).wrapping_add(x as u64));
        let mut pa = make_policy(mull_seed, opts_a, deck_info, prior, net.clone());
        let t = Instant::now();
        let _ = pa.mulligan(&st, db, x, loc_pool);
        ta.push(t.elapsed().as_secs_f64());
        let mut pb = make_policy(mull_seed, opts_b, deck_info, prior, net.clone());
        let t = Instant::now();
        let _ = pb.mulligan(&st, db, x, loc_pool);
        tb.push(t.elapsed().as_secs_f64());
        if (i + 1) % 5 == 0 {
            eprintln!("time {}/{n}", i + 1);
        }
    }
    ta.sort_by(|a, b| a.partial_cmp(b).unwrap());
    tb.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean_a = ta.iter().sum::<f64>() / ta.len().max(1) as f64;
    let mean_b = tb.iter().sum::<f64>() / tb.len().max(1) as f64;
    let med = |xs: &[f64]| xs[xs.len() / 2];
    println!(
        "time/mulligan 1 thread  n={n}  A mean {mean_a:.3}s median {:.3}s  B mean {mean_b:.3}s median {:.3}s",
        med(&ta),
        med(&tb)
    );
}

fn deal_state(
    g: u64,
    seed: u64,
    db: &CardDb,
    loc_pool: &[LocId],
    pool_decks: &[Vec<u16>],
) -> State {
    let (i0, i1) = matchup_pool_pair(seed, g, pool_decks.len());
    game::new_game(
        db,
        &game::Setup {
            decks: [pool_decks[i0].clone(), pool_decks[i1].clone()],
            location_pool: loc_pool.to_vec(),
            seed: deal_seed(seed, g, false),
        },
    )
}

fn make_policy(
    seed: u64,
    opts: &MatrixOptions,
    deck_info: DeckInfo,
    prior: &OppPrior,
    net: Arc<ValueNet>,
) -> MatrixPolicy {
    let mut m = MatrixPolicy::new(seed);
    m.deck_info = deck_info;
    m.apply_options(opts);
    m.value = Some(net);
    m.with_prior(prior.clone())
}

fn mix64(a: u64, b: u64) -> u64 {
    a.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(b)
}

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    if n == 0.0 {
        return (0.0, 0.0);
    }
    let mean = xs.iter().sum::<f64>() / n;
    if n < 2.0 {
        return (mean, 0.0);
    }
    let var = xs
        .iter()
        .map(|x| {
            let d = *x - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    (mean, (var.max(0.0) / n).sqrt())
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}
