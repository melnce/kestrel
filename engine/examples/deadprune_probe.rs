//! Probe `deadprune=1` vs `deadprune=0` on the *chosen* plan only.
//!
//! Plays N seeded self-play games with `deadprune=0`. At every decision it
//! recomputes the plan with `deadprune=0` and `1` from the same policy RNG
//! without advancing the live streams. Differing decisions get K paired
//! continuations that share the opponent's plan and seeds; only our plan
//! differs that round.
//!
//! cargo run --release -p kestrel-engine --example deadprune_probe -- \
//!     --net wasm/nets/strongest.json --spec worlds=4,cands=24,anchors=12 \
//!     --games 20 --rollouts 20 --out deadprune_probe.jsonl

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use kestrel_engine::bot::decks::{
    load_deck_pool, load_starter_decks, matchup_pool_pair, resolve_pool_dir,
};
use kestrel_engine::bot::{
    parallel_map, DeckInfo, MatrixOptions, MatrixPolicy, OppPrior, Policy, ValueNet,
};
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
use kestrel_engine::plan::{Plan, Play};
use kestrel_engine::snapshot;
use kestrel_engine::state::{Outcome, Phase, State};
use kestrel_engine::stats::deal_seed;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut net_path = PathBuf::from("wasm/nets/strongest.json");
    let mut spec_s = String::new();
    let mut cont_s = "worlds=4,cands=12".to_string();
    let mut games = 20u64;
    let mut rollouts = 20u64;
    let mut threads = default_threads();
    let mut seed = 1u64;
    let mut out = PathBuf::from("deadprune_probe.jsonl");
    let mut cards = PathBuf::from("cards/sets");
    let mut deck_pool = PathBuf::from("decks/meta");
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--net" => net_path = PathBuf::from(&v),
            "--spec" => spec_s = v,
            "--cont-spec" => cont_s = v,
            "--games" => games = v.parse()?,
            "--rollouts" => rollouts = v.parse()?,
            "--threads" => threads = v.parse::<usize>()?.max(1),
            "--seed" => seed = v.parse()?,
            "--out" => out = PathBuf::from(&v),
            "--cards" => cards = PathBuf::from(&v),
            "--deck-pool" => deck_pool = PathBuf::from(&v),
            flag => return Err(format!("unknown argument {flag}").into()),
        }
        i += 2;
    }
    if games == 0 {
        return Err("--games must be > 0".into());
    }
    if rollouts == 0 {
        return Err("--rollouts must be > 0".into());
    }

    let spec = if spec_s.is_empty() {
        MatrixOptions::default()
    } else {
        MatrixOptions::parse(&spec_s)?
    };
    let cont_spec = MatrixOptions::parse(&cont_s)?;

    let db = Arc::new(CardDb::load_dir(&cards)?);
    let loc_pool = Arc::new(db.supported_locations());
    let pool_dir = resolve_pool_dir(&deck_pool);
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

    let t0 = Instant::now();
    let n = games as usize;
    let results = parallel_map(n, threads, {
        let db = db.clone();
        let loc_pool = loc_pool.clone();
        let pool_decks = pool_decks.clone();
        let prior = prior.clone();
        let net = net.clone();
        let spec = spec.clone();
        let cont_spec = cont_spec.clone();
        move |i| {
            run_game(
                i as u64,
                seed,
                rollouts,
                &db,
                &loc_pool,
                &pool_decks,
                &prior,
                net.clone(),
                &spec,
                &cont_spec,
            )
        }
    });
    let elapsed = t0.elapsed().as_secs_f64();

    let mut file = BufWriter::new(File::create(&out)?);
    let mut n_decisions = 0usize;
    let mut n_diff = 0usize;
    let mut game_sums: Vec<f64> = vec![0.0; n];
    let mut deltas: Vec<(usize, f64)> = Vec::new();
    for r in &results {
        n_decisions += r.decisions;
        n_diff += r.diffs.len();
        for d in &r.diffs {
            let mean = mean_f64(&d.pair_deltas);
            game_sums[d.game as usize] += mean;
            deltas.push((d.game as usize, mean));
            writeln!(file, "{}", diff_json(d))?;
        }
    }
    file.flush()?;

    let games_f = n as f64;
    let seats = games_f * 2.0;
    let per_seat = n_diff as f64 / seats.max(1.0);
    let (mean_d, se_d) = clustered_mean_se(&deltas, n);
    let implied = game_sums.iter().sum::<f64>() / seats.max(1.0);
    let (mean_x, se_x) = {
        let xs: Vec<f64> = game_sums.clone();
        mean_se(&xs)
    };
    let implied_se = se_x / 2.0;
    let _ = mean_x;
    let z = 1.96;
    let lo = implied - z * implied_se;
    let hi = implied + z * implied_se;
    let spg = elapsed / games_f.max(1.0);

    println!("games {n}");
    println!("decisions {n_decisions}");
    println!("differing_decisions {n_diff}");
    println!("differing_per_game_per_seat {per_seat:.6}");
    match (mean_d, se_d) {
        (Some(m), Some(se)) => println!("mean_paired_wr_diff {m:.6}  se_clustered {se:.6}"),
        (Some(m), None) => println!("mean_paired_wr_diff {m:.6}  se_clustered n/a"),
        _ => println!("mean_paired_wr_diff n/a  se_clustered n/a"),
    }
    println!("implied_wr_per_game {implied:.6}  95% CI [{lo:.6}, {hi:.6}]");
    println!("seconds_per_game {spg:.3}");
    println!("threads {threads}");
    println!("out {}", out.display());
    Ok(())
}

struct DiffRec {
    game: u64,
    seat: usize,
    round: u32,
    deal_seed: u64,
    plan_off: Plan,
    plan_on: Plan,
    dropped: Vec<String>,
    snapshot: String,
    pair_deltas: Vec<f64>,
}

struct GameOut {
    decisions: usize,
    diffs: Vec<DiffRec>,
}

fn run_game(
    g: u64,
    seed: u64,
    rollouts: u64,
    db: &CardDb,
    loc_pool: &[u16],
    pool_decks: &[Vec<u16>],
    prior: &OppPrior,
    net: Arc<ValueNet>,
    spec: &MatrixOptions,
    cont_spec: &MatrixOptions,
) -> GameOut {
    let (i0, i1) = matchup_pool_pair(seed, g, pool_decks.len());
    let decks = [pool_decks[i0].clone(), pool_decks[i1].clone()];
    let deal = deal_seed(seed, g, false);
    let mut live = [
        make_policy(
            seed.wrapping_mul(0x9E37_79B9) ^ (g.wrapping_mul(2)),
            spec,
            prior,
            net.clone(),
            true,
        ),
        make_policy(
            seed.wrapping_mul(0x7F4A_7C15) ^ (g.wrapping_mul(2).wrapping_add(1)),
            spec,
            prior,
            net.clone(),
            true,
        ),
    ];
    let mut st = game::new_game(
        db,
        &game::Setup {
            decks,
            location_pool: loc_pool.to_vec(),
            seed: deal,
        },
    );
    for p in 0..2 {
        let mask = live[p].mulligan(&st, db, p);
        game::mulligan(db, &mut st, p, mask);
    }
    let mut decisions = 0usize;
    let mut diffs = Vec::new();
    const MAX_ROUNDS: u32 = 200;
    while st.phase == Phase::Plan && st.round <= MAX_ROUNDS {
        for me in 0..2 {
            let mut off = live[me].clone();
            off.deadprune = false;
            let mut on = live[me].clone();
            on.deadprune = true;
            let p_off = off.plan(&st, db, me, loc_pool);
            let p_on = on.plan(&st, db, me, loc_pool);
            decisions += 1;
            if p_off == p_on {
                continue;
            }
            let dropped = dropped_names(db, &st, me, &p_off, &p_on);
            let mut pair_deltas = Vec::with_capacity(rollouts as usize);
            for k in 0..rollouts {
                let opp = 1 - me;
                let mut opp_pol = make_policy(
                    seed.wrapping_mul(0xA24B_A1BB)
                        .wrapping_add(g.wrapping_mul(0x9E37_79B9))
                        .wrapping_add((k + 1).wrapping_mul(0xD1B5_4A32))
                        .wrapping_add(opp as u64),
                    spec,
                    prior,
                    net.clone(),
                    true,
                );
                let opp_plan = opp_pol.plan(&st, db, opp, loc_pool);
                let d_off = continue_from(
                    &st,
                    db,
                    loc_pool,
                    me,
                    &p_off,
                    &opp_plan,
                    k,
                    g,
                    seed,
                    cont_spec,
                    prior,
                    net.clone(),
                    MAX_ROUNDS,
                );
                let d_on = continue_from(
                    &st,
                    db,
                    loc_pool,
                    me,
                    &p_on,
                    &opp_plan,
                    k,
                    g,
                    seed,
                    cont_spec,
                    prior,
                    net.clone(),
                    MAX_ROUNDS,
                );
                pair_deltas.push(d_on - d_off);
            }
            diffs.push(DiffRec {
                game: g,
                seat: me,
                round: st.round,
                deal_seed: deal,
                plan_off: p_off,
                plan_on: p_on,
                dropped,
                snapshot: snapshot::save(db, &st),
                pair_deltas,
            });
        }
        let a = live[0].plan(&st, db, 0, loc_pool);
        let b = live[1].plan(&st, db, 1, loc_pool);
        game::resolve_round(db, &mut st, [&a, &b]);
    }
    GameOut { decisions, diffs }
}

fn continue_from(
    st: &State,
    db: &CardDb,
    loc_pool: &[u16],
    me: usize,
    our: &Plan,
    opp: &Plan,
    k: u64,
    g: u64,
    seed: u64,
    cont_spec: &MatrixOptions,
    prior: &OppPrior,
    net: Arc<ValueNet>,
    max_rounds: u32,
) -> f64 {
    let mut fork = st.clone();
    let plans: [&Plan; 2] = if me == 0 { [our, opp] } else { [opp, our] };
    game::resolve_round(db, &mut fork, plans);
    if fork.phase != Phase::Plan || fork.round > max_rounds {
        return seat_score(me, fork.outcome);
    }
    let mut c0 = make_policy(
        seed.wrapping_mul(0xC2B2_AE35)
            .wrapping_add(g.wrapping_mul(0x1656_67B1))
            .wrapping_add(k.wrapping_mul(0x85EB_CA77)),
        cont_spec,
        prior,
        net.clone(),
        false,
    );
    let mut c1 = make_policy(
        seed.wrapping_mul(0x27D4_EB2F)
            .wrapping_add(g.wrapping_mul(0x9E37_79B9))
            .wrapping_add(k.wrapping_mul(0xC2B2_AE35))
            .wrapping_add(1),
        cont_spec,
        prior,
        net,
        false,
    );
    while fork.phase == Phase::Plan && fork.round <= max_rounds {
        let a = c0.plan(&fork, db, 0, loc_pool);
        let b = c1.plan(&fork, db, 1, loc_pool);
        game::resolve_round(db, &mut fork, [&a, &b]);
    }
    seat_score(me, fork.outcome)
}

fn make_policy(
    seed: u64,
    opts: &MatrixOptions,
    prior: &OppPrior,
    net: Arc<ValueNet>,
    force_deadprune_off: bool,
) -> MatrixPolicy {
    let mut m = MatrixPolicy::new(seed);
    m.deck_info = DeckInfo::Closed;
    m.apply_options(opts);
    if force_deadprune_off {
        m.deadprune = false;
    }
    m = m.with_prior(prior.clone());
    m.value = Some(net);
    m
}

fn seat_score(me: usize, outcome: Option<Outcome>) -> f64 {
    match outcome {
        Some(Outcome::Win(p)) if p as usize == me => 1.0,
        Some(Outcome::Win(_)) => 0.0,
        Some(Outcome::Draw) | None => 0.5,
    }
}

fn dropped_names(db: &CardDb, st: &State, me: usize, off: &Plan, on: &Plan) -> Vec<String> {
    let mut j = 0;
    let mut names = Vec::new();
    for play in off {
        if j < on.len() && on[j] == *play {
            j += 1;
        } else {
            names.push(play_name(db, st, me, play));
        }
    }
    if j != on.len() {
        names.push(format!("not-subsequence on={on:?}"));
    }
    names
}

fn play_name(db: &CardDb, st: &State, me: usize, play: &Play) -> String {
    match play {
        Play::Unit { hand, .. } | Play::Spell { hand, .. } => st.players[me]
            .hand
            .iter()
            .find(|h| h.uid == *hand)
            .map(|h| db.card(h.card).id.clone())
            .unwrap_or_else(|| format!("uid-{hand}")),
        Play::Move { unit, l, s } => format!("move-{unit}-L{l}s{s}"),
    }
}

fn diff_json(d: &DiffRec) -> serde_json::Value {
    let mean = mean_f64(&d.pair_deltas);
    serde_json::json!({
        "game": d.game,
        "seat": d.seat,
        "round": d.round,
        "deal_seed": d.deal_seed,
        "plan_off": d.plan_off,
        "plan_on": d.plan_on,
        "dropped": d.dropped,
        "snapshot": d.snapshot,
        "pair_deltas": d.pair_deltas,
        "mean_delta": mean,
    })
}

fn mean_f64(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

/// Cluster-robust mean of decision-level deltas. Clusters are games `0..n_games`.
fn clustered_mean_se(obs: &[(usize, f64)], n_games: usize) -> (Option<f64>, Option<f64>) {
    if obs.is_empty() {
        return (None, None);
    }
    let n = obs.len() as f64;
    let mean = obs.iter().map(|(_, x)| *x).sum::<f64>() / n;
    if n_games < 2 {
        return (Some(mean), None);
    }
    let mut score = vec![0.0; n_games];
    let mut used = vec![false; n_games];
    for &(g, x) in obs {
        score[g] += x - mean;
        used[g] = true;
    }
    let g_used = used.iter().filter(|u| **u).count();
    if g_used < 2 {
        return (Some(mean), None);
    }
    let ss: f64 = score.iter().map(|s| s * s).sum();
    let var = (g_used as f64 / (g_used as f64 - 1.0)) * ss / (n * n);
    (Some(mean), Some(var.max(0.0).sqrt()))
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
