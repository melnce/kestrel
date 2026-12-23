//! Probe two matrix option sets on the same self-play games.
//!
//! Plays N seeded self-play games with A. At every decision it recomputes the
//! plan with `--opts-a` and `--opts-b` appended to `--spec` from the same
//! policy RNG without advancing the live streams. Differing decisions get K
//! paired continuations that share the opponent's plan and seeds.
//!
//! When search is deterministically different, both arms keep that round's
//! chosen plan. When only the mix differs (saturated vs-pass scores), each
//! rollout draws a fresh plan from that arm's mix so one sample does not
//! decide.
//!
//! cargo run --release -p kestrel-engine --example optdiff_probe -- \
//!     --net wasm/nets/strongest.json --spec worlds=4,cands=24,anchors=12 \
//!     --opts-a sat=0 --opts-b sat=1 \
//!     --games 20 --rollouts 20 --out optdiff_probe.jsonl

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use kestrel_engine::bot::decks::{
    load_deck_pool, load_starter_decks, matchup_pool_pair, resolve_pool_dir,
};
use kestrel_engine::bot::{
    evaluate, is_saturated, parallel_map, DeckInfo, MatrixOptions, MatrixPolicy, OppPrior, Policy,
    ValueNet,
};
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
use kestrel_engine::plan::{Plan, Play};
use kestrel_engine::rng::Rng;
use kestrel_engine::snapshot;
use kestrel_engine::state::{Outcome, Phase, State};
use kestrel_engine::stats::deal_seed;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut net_path = PathBuf::from("wasm/nets/strongest.json");
    let mut spec_s = String::new();
    let mut opts_a_s = "sat=0".to_string();
    let mut opts_b_s = "sat=1".to_string();
    let mut cont_s = "worlds=4,cands=12".to_string();
    let mut games = 20u64;
    let mut rollouts = 20u64;
    let mut threads = default_threads();
    let mut seed = 1u64;
    let mut out = PathBuf::from("optdiff_probe.jsonl");
    let mut cards = PathBuf::from("cards/sets");
    let mut deck_pool = PathBuf::from("decks/meta");
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--net" => net_path = PathBuf::from(&v),
            "--spec" => spec_s = v,
            "--opts-a" => opts_a_s = v,
            "--opts-b" => opts_b_s = v,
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

    let opts_a = merge_opts(&spec_s, &opts_a_s)?;
    let opts_b = merge_opts(&spec_s, &opts_b_s)?;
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
        let opts_a = opts_a.clone();
        let opts_b = opts_b.clone();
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
                &opts_a,
                &opts_b,
                &cont_spec,
            )
        }
    });
    let elapsed = t0.elapsed().as_secs_f64();

    let mut file = BufWriter::new(File::create(&out)?);
    let mut n_decisions = 0usize;
    let mut n_diff = 0usize;
    let mut n_sat_win = 0usize;
    let mut n_sat_loss = 0usize;
    let mut game_sums: Vec<f64> = vec![0.0; n];
    let mut deltas: Vec<(usize, f64)> = Vec::new();
    for r in &results {
        n_decisions += r.decisions;
        n_sat_win += r.sat_win;
        n_sat_loss += r.sat_loss;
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
    let dec_f = n_decisions.max(1) as f64;

    println!("games {n}");
    println!("decisions {n_decisions}");
    println!("differing_decisions {n_diff}");
    println!("differing_per_game_per_seat {per_seat:.6}");
    println!(
        "saturated_pass_win {n_sat_win} share {:.6}",
        n_sat_win as f64 / dec_f
    );
    println!(
        "saturated_pass_loss {n_sat_loss} share {:.6}",
        n_sat_loss as f64 / dec_f
    );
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

fn merge_opts(spec: &str, extra: &str) -> Result<MatrixOptions, String> {
    let s = match (spec.is_empty(), extra.is_empty()) {
        (true, true) => String::new(),
        (true, false) => extra.to_string(),
        (false, true) => spec.to_string(),
        (false, false) => format!("{spec},{extra}"),
    };
    MatrixOptions::parse(&s)
}

struct DiffRec {
    game: u64,
    seat: usize,
    round: u32,
    deal_seed: u64,
    sat: &'static str,
    plan_a: Plan,
    plan_b: Plan,
    dropped: Vec<String>,
    snapshot: String,
    pair_deltas: Vec<f64>,
}

struct GameOut {
    decisions: usize,
    sat_win: usize,
    sat_loss: usize,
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
    opts_a: &MatrixOptions,
    opts_b: &MatrixOptions,
    cont_spec: &MatrixOptions,
) -> GameOut {
    let (i0, i1) = matchup_pool_pair(seed, g, pool_decks.len());
    let decks = [pool_decks[i0].clone(), pool_decks[i1].clone()];
    let deal = deal_seed(seed, g, false);
    let mut live = [
        make_policy(
            seed.wrapping_mul(0x9E37_79B9) ^ (g.wrapping_mul(2)),
            opts_a,
            prior,
            net.clone(),
        ),
        make_policy(
            seed.wrapping_mul(0x7F4A_7C15) ^ (g.wrapping_mul(2).wrapping_add(1)),
            opts_a,
            prior,
            net.clone(),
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
    let masks = [
        live[0].mulligan(&st, db, 0, loc_pool),
        live[1].mulligan(&st, db, 1, loc_pool),
    ];
    for p in 0..2 {
        game::mulligan(db, &mut st, p, masks[p]);
    }
    let mut decisions = 0usize;
    let mut sat_win = 0usize;
    let mut sat_loss = 0usize;
    let mut diffs = Vec::new();
    const MAX_ROUNDS: u32 = 200;
    while st.phase == Phase::Plan && st.round <= MAX_ROUNDS {
        for me in 0..2 {
            let sat = pass_sat_kind(&st, db, me);
            match sat {
                "win" => sat_win += 1,
                "loss" => sat_loss += 1,
                _ => {}
            }
            let mut pol_a = live[me].clone();
            pol_a.apply_options(opts_a);
            let mut pol_b = live[me].clone();
            pol_b.apply_options(opts_b);
            let p_a = pol_a.plan(&st, db, me, loc_pool);
            let p_b = pol_b.plan(&st, db, me, loc_pool);
            decisions += 1;
            if p_a == p_b {
                continue;
            }
            let mix_a = pol_a.last_mix();
            let mix_b = pol_b.last_mix();
            let search_diff = match (&mix_a, &mix_b) {
                (Some((ra, wa)), Some((rb, wb))) => ra != rb || wa != wb,
                _ => true,
            };
            let from_mix = sat != "none";
            let dropped = dropped_names(db, &st, me, &p_a, &p_b);
            let mut pair_deltas = Vec::with_capacity(rollouts as usize);
            for k in 0..rollouts {
                let opp = 1 - me;
                let mut opp_pol = make_policy(
                    seed.wrapping_mul(0xA24B_A1BB)
                        .wrapping_add(g.wrapping_mul(0x9E37_79B9))
                        .wrapping_add((k + 1).wrapping_mul(0xD1B5_4A32))
                        .wrapping_add(opp as u64),
                    opts_a,
                    prior,
                    net.clone(),
                );
                let opp_plan = opp_pol.plan(&st, db, opp, loc_pool);
                let (use_a, use_b) = if from_mix {
                    let mut rng_a = Rng::new(
                        seed.wrapping_mul(0x85EB_CA77)
                            .wrapping_add(g.wrapping_mul(0xC2B2_AE35))
                            .wrapping_add(k.wrapping_mul(0x27D4_EB2F))
                            .wrapping_add(me as u64),
                    );
                    let mut rng_b = Rng::new(
                        seed.wrapping_mul(0x1656_67B1)
                            .wrapping_add(g.wrapping_mul(0x9E37_79B9))
                            .wrapping_add(k.wrapping_mul(0xC2B2_AE35))
                            .wrapping_add(me as u64)
                            .wrapping_add(1),
                    );
                    (
                        sample_from_mix(&mut rng_a, &mix_a, &p_a),
                        sample_from_mix(&mut rng_b, &mix_b, &p_b),
                    )
                } else {
                    let _ = search_diff;
                    (p_a.clone(), p_b.clone())
                };
                let d_a = continue_from(
                    &st,
                    db,
                    loc_pool,
                    me,
                    &use_a,
                    &opp_plan,
                    k,
                    g,
                    seed,
                    cont_spec,
                    prior,
                    net.clone(),
                    MAX_ROUNDS,
                );
                let d_b = continue_from(
                    &st,
                    db,
                    loc_pool,
                    me,
                    &use_b,
                    &opp_plan,
                    k,
                    g,
                    seed,
                    cont_spec,
                    prior,
                    net.clone(),
                    MAX_ROUNDS,
                );
                pair_deltas.push(d_b - d_a);
            }
            diffs.push(DiffRec {
                game: g,
                seat: me,
                round: st.round,
                deal_seed: deal,
                sat,
                plan_a: p_a,
                plan_b: p_b,
                dropped,
                snapshot: snapshot::save(db, &st),
                pair_deltas,
            });
        }
        let a = live[0].plan(&st, db, 0, loc_pool);
        let b = live[1].plan(&st, db, 1, loc_pool);
        game::resolve_round(db, &mut st, [&a, &b]);
    }
    GameOut {
        decisions,
        sat_win,
        sat_loss,
        diffs,
    }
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
    );
    let mut c1 = make_policy(
        seed.wrapping_mul(0x27D4_EB2F)
            .wrapping_add(g.wrapping_mul(0x9E37_79B9))
            .wrapping_add(k.wrapping_mul(0xC2B2_AE35))
            .wrapping_add(1),
        cont_spec,
        prior,
        net,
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
) -> MatrixPolicy {
    let mut m = MatrixPolicy::new(seed);
    m.deck_info = DeckInfo::Closed;
    m.apply_options(opts);
    m = m.with_prior(prior.clone());
    m.value = Some(net);
    m
}

fn pass_sat_kind(st: &State, db: &CardDb, me: usize) -> &'static str {
    let empty: Plan = Vec::new();
    let mut fork = st.clone();
    if me == 0 {
        game::resolve_round(db, &mut fork, [&empty, &empty]);
    } else {
        game::resolve_round(db, &mut fork, [&empty, &empty]);
    }
    let v = evaluate(&fork, db, me);
    if !is_saturated(v) {
        "none"
    } else if v > 0.5 {
        "win"
    } else {
        "loss"
    }
}

fn sample_from_mix(rng: &mut Rng, mix: &Option<(Vec<Plan>, Vec<f32>)>, fallback: &Plan) -> Plan {
    let Some((plans, w)) = mix else {
        return fallback.clone();
    };
    if plans.is_empty() || w.is_empty() {
        return fallback.clone();
    }
    plans[sample_discrete(rng, w).min(plans.len() - 1)].clone()
}

fn unit_f32(rng: &mut Rng) -> f32 {
    (rng.next_u64() as f64 / (u64::MAX as f64 + 1.0)) as f32
}

fn sample_discrete(rng: &mut Rng, probs: &[f32]) -> usize {
    if probs.is_empty() {
        return 0;
    }
    let mut u = unit_f32(rng);
    for (i, p) in probs.iter().enumerate() {
        if u < *p {
            return i;
        }
        u -= *p;
    }
    probs.len() - 1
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
        "sat": d.sat,
        "plan_a": d.plan_a,
        "plan_b": d.plan_b,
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
