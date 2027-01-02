//! Yardstick for within-root leaf ranking.
//!
//! ```text
//! cargo run --release --bin sibeval -- gen --roots N --plans 5 --playouts K --out DIR
//! cargo run --release --bin sibeval -- score --data DIR --nets a.json,b.json
//! ```

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use kestrel_engine::bot::decks::{
    load_deck_pool, load_starter_decks, playable_random_deck, resolve_pool_dir, themed_deck,
    DeckMix, MixBucket, NamedDeck,
};
use kestrel_engine::bot::encode::{
    encode_layout, join_layout4, Obs, Vocab, DENSE_LEN, DENSE_LEN_V4, IDS_LEN, IDS_LEN_V4,
    LAYOUT_VERSION, LAYOUT_VERSION_V4,
};
use kestrel_engine::bot::eval::{evaluate_weighted, EvalVersion};
use kestrel_engine::bot::hidden::DeckInfo;
use kestrel_engine::bot::matrix::{MatrixOptions, MatrixPolicy};
use kestrel_engine::bot::net::{logit_prob, sigmoid, ValueNet};
use kestrel_engine::bot::par::parallel_map;
use kestrel_engine::bot::siblings::{
    default_sib_search, exact_leaf_value, noise_corrected_true_var, percentile_sorted,
    pick_sibling_plans, pooled_slope, pooled_within_root_corr, resample_playout, rmse_root_mean,
    sample_var, shuffle,
};
use kestrel_engine::bot::{build_policy, Policy, PolicySpec};
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::npy;
use kestrel_engine::plan::Plan;
use kestrel_engine::rng::Rng;
use kestrel_engine::state::{Outcome, Phase, State};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err("sibeval: want `gen` or `score`".into());
    }
    match args[0].as_str() {
        "gen" => gen(&args[1..]),
        "score" => score(&args[1..]),
        "teacher-noise" => teacher_noise(&args[1..]),
        other => {
            Err(format!("sibeval: unknown command {other} (want gen|score|teacher-noise)").into())
        }
    }
}

fn gen(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut roots_n = 150usize;
    let mut n_plans = 5usize;
    let mut playouts = 24usize;
    let mut out = PathBuf::from("data/sibeval");
    let mut seed = 1u64;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut cards = PathBuf::from("cards/sets");
    let mut net_path = PathBuf::from("wasm/nets/strongest.json");
    let mut deck_mix = DeckMix::parse("meta=0.5,themed=0.33,random=0.17")?;
    let mut deck_pool = PathBuf::from("decks/meta");
    let mut same_category = 0.8f32;
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--roots" => roots_n = v.parse()?,
            "--plans" => n_plans = v.parse()?,
            "--playouts" => playouts = v.parse()?,
            "--out" => out = PathBuf::from(&v),
            "--seed" => seed = v.parse()?,
            "--threads" => threads = v.parse::<usize>()?.max(1),
            "--cards" => cards = PathBuf::from(&v),
            "--net" => net_path = PathBuf::from(&v),
            "--deck-mix" => deck_mix = DeckMix::parse(&v)?,
            "--deck-pool" => deck_pool = PathBuf::from(&v),
            "--same-category" => same_category = v.parse()?,
            other => return Err(format!("sibeval gen: unknown argument {other}").into()),
        }
        i += 2;
    }
    if n_plans < 2 {
        return Err("--plans must be >= 2".into());
    }
    if playouts < 2 {
        return Err("--playouts must be >= 2 (noise correction needs K>=2)".into());
    }
    let db = Arc::new(CardDb::load_dir(&cards)?);
    let vocab = Arc::new(Vocab::from_db(&db));
    let loc_pool = Arc::new(db.default_location_pool());
    let starter = Arc::new(load_starter_decks(&db)?);
    let meta_pool = Arc::new(load_deck_pool(&db, &resolve_pool_dir(&deck_pool))?);
    let net = Arc::new(ValueNet::load_with_db(&net_path, Some(&db))?);
    eprintln!(
        "sibeval gen roots={roots_n} plans={n_plans} playouts={playouts} threads={threads} seed={seed} net={} -> {}",
        net_path.display(),
        out.display()
    );
    let t0 = Instant::now();
    // Over-generate game indices; keep the first `roots_n` successes, in index order.
    let mut collected: Vec<RootPack> = Vec::new();
    let mut g0 = 0u64;
    let batch = threads.max(1) * 8;
    while collected.len() < roots_n {
        let take = batch;
        let start = g0;
        let batch_ids: Vec<u64> = (start..start + take as u64).collect();
        let results: Vec<Option<RootPack>> = parallel_map(take, threads, {
            let db = db.clone();
            let vocab = vocab.clone();
            let loc_pool = loc_pool.clone();
            let starter = starter.clone();
            let meta_pool = meta_pool.clone();
            let net = net.clone();
            let net_path = net_path.clone();
            move |i| {
                try_one_root(
                    batch_ids[i],
                    seed,
                    n_plans,
                    playouts,
                    &db,
                    &vocab,
                    &loc_pool,
                    &starter,
                    &meta_pool,
                    deck_mix,
                    same_category,
                    &net,
                    &net_path,
                )
            }
        });
        for r in results {
            if let Some(p) = r {
                collected.push(p);
                if collected.len() >= roots_n {
                    break;
                }
            }
        }
        g0 += take as u64;
        if g0 > seed.saturating_add(1_000_000) && collected.is_empty() {
            return Err("sibeval gen: no roots after 1e6 games (search produced no mix?)".into());
        }
        eprintln!(
            "sibeval gen {g0} games scanned  {}/{} roots  {:.1}s",
            collected.len(),
            roots_n,
            t0.elapsed().as_secs_f64()
        );
    }
    collected.truncate(roots_n);
    write_yardstick(&out, &collected, n_plans, playouts, seed, &net_path)?;
    let leaves: usize = collected.iter().map(|p| p.n_plans).sum();
    eprintln!(
        "sibeval gen wrote {} roots, {} leaves, {} playouts in {:.1}s -> {}",
        collected.len(),
        leaves,
        playouts,
        t0.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

struct LeafRow {
    dense_me: Vec<f32>,
    ids_me: Vec<u16>,
    dense_opp: Vec<f32>,
    ids_opp: Vec<u16>,
    hand_me: f32,
    hand_opp: f32,
    results: Vec<f32>,
}

struct RootPack {
    game: u64,
    round: u16,
    seat: u8,
    n_plans: usize,
    leaves: Vec<LeafRow>,
}

fn pick_deck(
    bucket: MixBucket,
    db: &CardDb,
    starter: &[NamedDeck],
    meta: &[NamedDeck],
    rng: &mut Rng,
) -> Vec<kestrel_engine::db::CardId> {
    match bucket {
        MixBucket::Meta => meta[rng.below(meta.len())].cards.clone(),
        MixBucket::Themed => themed_deck(db, rng, None).deck,
        MixBucket::Random => playable_random_deck(db, rng, None),
        MixBucket::Starter => starter[rng.below(starter.len())].cards.clone(),
    }
}

fn try_one_root(
    g: u64,
    seed: u64,
    n_plans: usize,
    playouts: usize,
    db: &CardDb,
    vocab: &Vocab,
    loc_pool: &[u16],
    starter: &[NamedDeck],
    meta: &[NamedDeck],
    mix: DeckMix,
    same_category: f32,
    net: &Arc<ValueNet>,
    net_path: &Path,
) -> Option<RootPack> {
    let mut rng = Rng::new(seed.wrapping_add(g).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let (c0, c1) = mix.sample_pair(same_category, &mut rng);
    let decks = [
        pick_deck(c0, db, starter, meta, &mut rng),
        pick_deck(c1, db, starter, meta, &mut rng),
    ];
    let target_round = 2 + rng.below(6) as u32; // 2..=7
    let me = rng.below(2);
    // MatrixNet so build_policy attaches `net` (plain `matrix@…` would ignore it).
    let spec = PolicySpec::parse(&format!(
        "matrix-net:{}@worlds=4,cands=12",
        net_path.display()
    ))
    .ok()?;
    let mut pa = build_policy(
        &spec,
        seed.wrapping_mul(0x9E37_79B9) ^ (g.wrapping_mul(2)),
        DeckInfo::Open,
        None,
        Some(net.clone()),
        4,
        12,
    )
    .ok()?;
    let mut pb = build_policy(
        &spec,
        seed.wrapping_mul(0x7F4A_7C15) ^ (g.wrapping_mul(2).wrapping_add(1)),
        DeckInfo::Open,
        None,
        Some(net.clone()),
        4,
        12,
    )
    .ok()?;
    let mut st = game::new_game(
        db,
        &Setup {
            decks,
            location_pool: loc_pool.to_vec(),
            seed: seed.wrapping_add(g),
        },
    );
    let m0 = pa.mulligan(&st, db, 0, loc_pool);
    let m1 = pb.mulligan(&st, db, 1, loc_pool);
    game::mulligan(db, &mut st, 0, m0);
    game::mulligan(db, &mut st, 1, m1);
    while st.phase == Phase::Plan && st.round < target_round {
        let a = pa.plan(&st, db, 0, loc_pool);
        let b = pb.plan(&st, db, 1, loc_pool);
        game::resolve_round(db, &mut st, [&a, &b]);
    }
    if st.phase != Phase::Plan || st.outcome.is_some() {
        return None;
    }
    let a = pa.plan(&st, db, 0, loc_pool);
    let mix_a = pa.last_mix()?;
    let b = pb.plan(&st, db, 1, loc_pool);
    let mix_b = pb.last_mix()?;
    let (own_mix, opp_plan) = if me == 0 {
        (mix_a, b.clone())
    } else {
        (mix_b, a.clone())
    };
    let own_plans = select_own_plans(
        &st,
        db,
        loc_pool,
        me,
        &own_mix.0,
        &own_mix.1,
        n_plans,
        net,
        seed ^ g.wrapping_mul(0xD1B5_4A32) ^ 0xC0FF_EE,
    )?;
    let mut leaves = Vec::with_capacity(own_plans.len());
    for plan in &own_plans {
        let mut pair = [a.clone(), b.clone()];
        pair[me] = plan.clone();
        pair[1 - me] = opp_plan.clone();
        let mut leaf = st.clone();
        // True unrevealed locations; chance is the state's current rng so the
        // grid shares one seed. Fresh copy per pair.
        leaf.rng = Rng::new(seed ^ g.wrapping_mul(0xA24B_A94C_7693_7BE5) ^ (st.round as u64));
        game::resolve_round(db, &mut leaf, [&pair[0], &pair[1]]);
        let row = encode_both(&leaf, db, vocab, me);
        let results = playout_leaf(
            &leaf,
            db,
            loc_pool,
            me,
            playouts,
            net,
            seed ^ g.wrapping_mul(0x51B1_E5B1) ^ 0xBEEF,
        );
        leaves.push(LeafRow {
            dense_me: row.0,
            ids_me: row.1,
            dense_opp: row.2,
            ids_opp: row.3,
            hand_me: row.4,
            hand_opp: row.5,
            results,
        });
    }
    Some(RootPack {
        game: g,
        round: st.round as u16,
        seat: me as u8,
        n_plans: own_plans.len(),
        leaves,
    })
}

fn select_own_plans(
    st: &State,
    db: &CardDb,
    loc_pool: &[u16],
    me: usize,
    mix_plans: &[Plan],
    mix_w: &[f32],
    n_plans: usize,
    net: &Arc<ValueNet>,
    seed: u64,
) -> Option<Vec<Plan>> {
    if mix_plans.len() < 2 {
        return None;
    }
    let mut idx: Vec<usize> = (0..mix_plans.len()).collect();
    idx.sort_by(|&a, &b| {
        mix_w[b]
            .partial_cmp(&mix_w[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut picked: Vec<Plan> = Vec::new();
    for i in idx {
        if picked.iter().any(|p| p == &mix_plans[i]) {
            continue;
        }
        picked.push(mix_plans[i].clone());
        if picked.len() == 2 {
            break;
        }
    }
    if picked.len() < 2 {
        return None;
    }
    let extra_n = n_plans.saturating_sub(picked.len());
    if extra_n == 0 {
        return Some(picked);
    }
    let mut big = MatrixPolicy::new(seed);
    big.deck_info = DeckInfo::Open;
    big.worlds = 4;
    big.cands = 24;
    let mut opts = MatrixOptions::default();
    opts.worlds = Some(4);
    opts.cands = Some(24);
    opts.anchors = 12;
    big.apply_options(&opts);
    big.value = Some(net.clone());
    let _ = big.plan(st, db, me, loc_pool);
    let (cands, _) = big.last_mix()?;
    let mut rest: Vec<Plan> = Vec::new();
    for p in &cands {
        if picked.iter().any(|q| q == p) {
            continue;
        }
        if rest.iter().any(|q| q == p) {
            continue;
        }
        rest.push(p.clone());
    }
    let mut rng = Rng::new(seed ^ 0x51ED);
    shuffle(&mut rest, &mut rng);
    let take = extra_n.min(rest.len());
    picked.extend(rest.into_iter().take(take));
    Some(picked)
}

fn encode_both(
    st: &State,
    db: &CardDb,
    vocab: &Vocab,
    me: usize,
) -> (Vec<f32>, Vec<u16>, Vec<f32>, Vec<u16>, f32, f32) {
    let mut obs_me = Obs::default();
    let mut obs_opp = Obs::default();
    encode_layout(st, db, me, vocab, &mut obs_me, LAYOUT_VERSION);
    encode_layout(st, db, 1 - me, vocab, &mut obs_opp, LAYOUT_VERSION);
    let w = EvalVersion::V1.weights();
    (
        obs_me.dense[..DENSE_LEN].to_vec(),
        obs_me.ids[..IDS_LEN].to_vec(),
        obs_opp.dense[..DENSE_LEN].to_vec(),
        obs_opp.ids[..IDS_LEN].to_vec(),
        evaluate_weighted(st, db, me, &w),
        evaluate_weighted(st, db, 1 - me, &w),
    )
}

fn playout_leaf(
    leaf: &State,
    db: &CardDb,
    loc_pool: &[u16],
    me: usize,
    k: usize,
    net: &Arc<ValueNet>,
    seed: u64,
) -> Vec<f32> {
    if let Some(v) = exact_leaf_value(leaf, me) {
        return vec![v; k];
    }
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let k_seed = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = Rng::new(k_seed);
        let mut st = resample_playout(leaf, db, loc_pool, &mut rng);
        let mut pa = MatrixPolicy::new(k_seed ^ 0xA11A);
        pa.deck_info = DeckInfo::Open;
        pa.worlds = 2;
        pa.cands = 8;
        pa.value = Some(net.clone());
        let mut pb = MatrixPolicy::new(k_seed ^ 0xB22B);
        pb.deck_info = DeckInfo::Open;
        pb.worlds = 2;
        pb.cands = 8;
        pb.value = Some(net.clone());
        let mut hops = 0u32;
        while st.phase == Phase::Plan && st.outcome.is_none() && hops < 200 {
            let a = pa.plan(&st, db, 0, loc_pool);
            let b = pb.plan(&st, db, 1, loc_pool);
            game::resolve_round(db, &mut st, [&a, &b]);
            hops += 1;
        }
        let v = match exact_leaf_value(&st, me) {
            Some(x) => x,
            None => match st.outcome {
                Some(Outcome::Win(p)) if p as usize == me => 1.0,
                Some(Outcome::Win(_)) => 0.0,
                Some(Outcome::Draw) => 0.5,
                None => 0.5,
            },
        };
        out.push(v);
    }
    out
}

fn write_yardstick(
    dir: &Path,
    packs: &[RootPack],
    n_plans: usize,
    playouts: usize,
    seed: u64,
    net: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(dir)?;
    let n: usize = packs.iter().map(|p| p.n_plans).sum();
    let mut dense_me = Vec::with_capacity(n * DENSE_LEN);
    let mut ids_me = Vec::with_capacity(n * IDS_LEN);
    let mut dense_opp = Vec::with_capacity(n * DENSE_LEN);
    let mut ids_opp = Vec::with_capacity(n * IDS_LEN);
    let mut hand_me = Vec::with_capacity(n);
    let mut hand_opp = Vec::with_capacity(n);
    let mut results = Vec::with_capacity(n * playouts);
    let mut root = Vec::with_capacity(n);
    let mut plan = Vec::with_capacity(n);
    let mut seat = Vec::with_capacity(n);
    let mut round = Vec::with_capacity(n);
    let mut game = Vec::with_capacity(n);
    let mut nplans = Vec::with_capacity(n);
    for (ri, pack) in packs.iter().enumerate() {
        for (pi, leaf) in pack.leaves.iter().enumerate() {
            dense_me.extend_from_slice(&leaf.dense_me);
            ids_me.extend_from_slice(&leaf.ids_me);
            dense_opp.extend_from_slice(&leaf.dense_opp);
            ids_opp.extend_from_slice(&leaf.ids_opp);
            hand_me.push(leaf.hand_me);
            hand_opp.push(leaf.hand_opp);
            assert_eq!(leaf.results.len(), playouts);
            results.extend_from_slice(&leaf.results);
            root.push(ri as u64);
            plan.push(pi as u8);
            seat.push(pack.seat);
            round.push(pack.round);
            game.push(pack.game);
            nplans.push(pack.n_plans as u8);
        }
    }
    npy::write_f32_2d(dir.join("dense_me.npy"), n, DENSE_LEN, &dense_me)?;
    npy::write_u16_2d(dir.join("ids_me.npy"), n, IDS_LEN, &ids_me)?;
    npy::write_f32_2d(dir.join("dense_opp.npy"), n, DENSE_LEN, &dense_opp)?;
    npy::write_u16_2d(dir.join("ids_opp.npy"), n, IDS_LEN, &ids_opp)?;
    npy::write_f32_1d(dir.join("hand_me.npy"), &hand_me)?;
    npy::write_f32_1d(dir.join("hand_opp.npy"), &hand_opp)?;
    npy::write_f32_2d(dir.join("results.npy"), n, playouts, &results)?;
    npy::write_u64_1d(dir.join("root.npy"), &root)?;
    npy::write_u8_1d(dir.join("plan.npy"), &plan)?;
    npy::write_u8_1d(dir.join("seat.npy"), &seat)?;
    npy::write_u16_1d(dir.join("round.npy"), &round)?;
    npy::write_u64_1d(dir.join("game.npy"), &game)?;
    npy::write_u8_1d(dir.join("n_plans.npy"), &nplans)?;
    let meta = serde_json::json!({
        "roots": packs.len(),
        "leaves": n,
        "plans": n_plans,
        "playouts": playouts,
        "seed": seed,
        "net": net.display().to_string(),
        "layout": LAYOUT_VERSION,
    });
    std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

struct Yardstick {
    dense_me: Vec<f32>,
    ids_me: Vec<u16>,
    dense_opp: Vec<f32>,
    ids_opp: Vec<u16>,
    hand_me: Vec<f32>,
    n: usize,
    k: usize,
    results: Vec<f32>,
    roots: Vec<Vec<usize>>,
}

fn load_yardstick(dir: &Path) -> Result<Yardstick, Box<dyn std::error::Error>> {
    let (n, dc, dense_me) = npy::read_f32_2d(dir.join("dense_me.npy"))?;
    let (n2, ic, ids_me) = npy::read_u16_2d(dir.join("ids_me.npy"))?;
    if n != n2 || dc != DENSE_LEN || ic != IDS_LEN {
        return Err(format!("sibeval data shape dense {n}x{dc} ids {n2}x{ic}").into());
    }
    let (_, _, dense_opp) = npy::read_f32_2d(dir.join("dense_opp.npy"))?;
    let (_, _, ids_opp) = npy::read_u16_2d(dir.join("ids_opp.npy"))?;
    let hand_me = npy::read_f32_1d(dir.join("hand_me.npy"))?;
    let (nr, k, results) = npy::read_f32_2d(dir.join("results.npy"))?;
    if nr != n {
        return Err("results rows != leaves".into());
    }
    let root = npy::read_u64_1d(dir.join("root.npy"))?;
    let mut groups: std::collections::BTreeMap<u64, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, r) in root.iter().enumerate() {
        groups.entry(*r).or_default().push(i);
    }
    Ok(Yardstick {
        dense_me,
        ids_me,
        dense_opp,
        ids_opp,
        hand_me,
        n,
        k,
        results,
        roots: groups.into_values().collect(),
    })
}

fn predict_net(net: &ValueNet, data: &Yardstick) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let layout4 = net.layout_version >= LAYOUT_VERSION_V4;
    let mut out = Vec::with_capacity(data.n);
    for r in 0..data.n {
        let mut me = Obs::default();
        me.dense[..DENSE_LEN].copy_from_slice(&data.dense_me[r * DENSE_LEN..(r + 1) * DENSE_LEN]);
        me.ids[..IDS_LEN].copy_from_slice(&data.ids_me[r * IDS_LEN..(r + 1) * IDS_LEN]);
        let p = if layout4 {
            let mut opp = Obs::default();
            opp.dense[..DENSE_LEN]
                .copy_from_slice(&data.dense_opp[r * DENSE_LEN..(r + 1) * DENSE_LEN]);
            opp.ids[..IDS_LEN].copy_from_slice(&data.ids_opp[r * IDS_LEN..(r + 1) * IDS_LEN]);
            let mut joined = Obs::default();
            join_layout4(&me, &opp, &mut joined);
            if net.residual {
                sigmoid(net.logit(&joined) + logit_prob(data.hand_me[r]))
            } else {
                net.forward(&joined)
            }
        } else {
            if net.dense_len() != DENSE_LEN || net.ids_len() != IDS_LEN {
                return Err(format!(
                    "net layout {} dense/ids {}/{} cannot score stored layout-3 rows",
                    net.layout_version,
                    net.dense_len(),
                    net.ids_len()
                )
                .into());
            }
            if net.residual {
                sigmoid(net.logit(&me) + logit_prob(data.hand_me[r]))
            } else {
                net.forward(&me)
            }
        };
        let _ = (DENSE_LEN_V4, IDS_LEN_V4);
        out.push(p);
    }
    Ok(out)
}

#[derive(Clone)]
struct RootStats {
    pred: Vec<f64>,
    ymean: Vec<f64>,
    true_var: f64,
}

fn per_root_stats(data: &Yardstick, pred: &[f32]) -> Vec<RootStats> {
    data.roots
        .iter()
        .map(|idx| {
            let s = idx.len();
            let mut p = Vec::with_capacity(s);
            let mut ym = Vec::with_capacity(s);
            let mut y = Vec::with_capacity(s * data.k);
            for &i in idx {
                p.push(pred[i] as f64);
                let row = &data.results[i * data.k..(i + 1) * data.k];
                let m: f64 = row.iter().map(|x| *x as f64).sum::<f64>() / data.k as f64;
                ym.push(m);
                y.extend(row.iter().map(|x| *x as f64));
            }
            let tv = noise_corrected_true_var(&y, s, data.k);
            RootStats {
                pred: p,
                ymean: ym,
                true_var: tv,
            }
        })
        .collect()
}

struct NetReport {
    corr: f64,
    slope: f64,
    sd_pred: f64,
    rmse: f64,
}

fn report_from_roots(roots: &[RootStats]) -> NetReport {
    let preds: Vec<Vec<f64>> = roots.iter().map(|r| r.pred.clone()).collect();
    let ymeans: Vec<Vec<f64>> = roots.iter().map(|r| r.ymean.clone()).collect();
    let tvars: Vec<f64> = roots.iter().map(|r| r.true_var).collect();
    let mut sd_acc = 0.0;
    let mut n = 0.0;
    for r in roots {
        if r.pred.len() >= 2 {
            sd_acc += sample_var(&r.pred).sqrt();
            n += 1.0;
        }
    }
    NetReport {
        corr: pooled_within_root_corr(&preds, &ymeans, &tvars),
        slope: pooled_slope(&preds, &ymeans),
        sd_pred: if n > 0.0 { sd_acc / n } else { f64::NAN },
        rmse: rmse_root_mean(&preds, &ymeans),
    }
}

struct Interval {
    lo: f64,
    hi: f64,
}

fn ci_of(xs: &mut Vec<f64>) -> Interval {
    xs.retain(|x| x.is_finite());
    if xs.is_empty() {
        return Interval {
            lo: f64::NAN,
            hi: f64::NAN,
        };
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Interval {
        lo: percentile_sorted(xs, 0.025),
        hi: percentile_sorted(xs, 0.975),
    }
}

struct BootCi {
    corr: Interval,
    slope: Interval,
    sd_pred: Interval,
    rmse: Interval,
}

fn bootstrap(roots: &[RootStats], n_boot: usize, seed: u64) -> BootCi {
    let mut rng = Rng::new(seed);
    let n = roots.len();
    let mut corr = Vec::with_capacity(n_boot);
    let mut slope = Vec::with_capacity(n_boot);
    let mut sd = Vec::with_capacity(n_boot);
    let mut rmse = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut sample = Vec::with_capacity(n);
        for _ in 0..n {
            sample.push(roots[rng.below(n)].clone());
        }
        let r = report_from_roots(&sample);
        corr.push(r.corr);
        slope.push(r.slope);
        sd.push(r.sd_pred);
        rmse.push(r.rmse);
    }
    BootCi {
        corr: ci_of(&mut corr),
        slope: ci_of(&mut slope),
        sd_pred: ci_of(&mut sd),
        rmse: ci_of(&mut rmse),
    }
}

fn score(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut data_dir = PathBuf::from("data/sibeval");
    let mut nets: Vec<PathBuf> = Vec::new();
    let mut cards = PathBuf::from("cards/sets");
    let mut boot = 1000usize;
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--data" => data_dir = PathBuf::from(&v),
            "--nets" => {
                nets = v
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
                    .collect();
            }
            "--cards" => cards = PathBuf::from(&v),
            "--boot" => boot = v.parse()?,
            other => return Err(format!("sibeval score: unknown argument {other}").into()),
        }
        i += 2;
    }
    if nets.is_empty() {
        return Err("sibeval score: --nets a.json,b.json".into());
    }
    let db = CardDb::load_dir(&cards)?;
    let data = load_yardstick(&data_dir)?;
    eprintln!(
        "sibeval score {} leaves, {} roots, K={}  nets={}",
        data.n,
        data.roots.len(),
        data.k,
        nets.len()
    );
    let mut all_roots: Vec<Vec<RootStats>> = Vec::new();
    let mut reports: Vec<NetReport> = Vec::new();
    for (i, path) in nets.iter().enumerate() {
        let net = ValueNet::load_with_db(path, Some(&db))?;
        let pred = predict_net(&net, &data)?;
        let roots = per_root_stats(&data, &pred);
        let rep = report_from_roots(&roots);
        let ci = bootstrap(&roots, boot, 1 + i as u64);
        println!(
            "net {}  corr {:.3}  95% [{:.3}, {:.3}]  slope {:.3}  95% [{:.3}, {:.3}]  sd_pred {:.4}  95% [{:.4}, {:.4}]  rmse_root {:.4}  95% [{:.4}, {:.4}]",
            path.display(),
            rep.corr,
            ci.corr.lo,
            ci.corr.hi,
            rep.slope,
            ci.slope.lo,
            ci.slope.hi,
            rep.sd_pred,
            ci.sd_pred.lo,
            ci.sd_pred.hi,
            rep.rmse,
            ci.rmse.lo,
            ci.rmse.hi,
        );
        all_roots.push(roots);
        reports.push(rep);
    }
    if all_roots.len() > 1 {
        let base = &all_roots[0];
        for (i, other) in all_roots.iter().enumerate().skip(1) {
            let mut rng = Rng::new(100 + i as u64);
            let n = base.len();
            let mut diffs = Vec::with_capacity(boot);
            for _ in 0..boot {
                let mut b0 = Vec::with_capacity(n);
                let mut b1 = Vec::with_capacity(n);
                for _ in 0..n {
                    let j = rng.below(n);
                    b0.push(base[j].clone());
                    b1.push(other[j].clone());
                }
                diffs.push(report_from_roots(&b1).corr - report_from_roots(&b0).corr);
            }
            diffs.retain(|x| x.is_finite());
            diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let point = reports[i].corr - reports[0].corr;
            let lo = percentile_sorted(&diffs, 0.025);
            let hi = percentile_sorted(&diffs, 0.975);
            println!(
                "delta {} - {}  corr {point:+.3}  95% [{lo:.3}, {hi:.3}]",
                nets[i].display(),
                nets[0].display()
            );
        }
    }
    Ok(())
}

/// Mean over roots of the between-sibling variance of (one teacher search − mean of
/// `repeats` independent searches). Shared seeds should drop this if search noise
/// was a large common term.
fn teacher_noise(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut roots_n = 200usize;
    let mut repeats = 8usize;
    let mut seed = 3u64;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut cards = PathBuf::from("cards/sets");
    let mut net_path = PathBuf::from("wasm/nets/strongest.json");
    let mut deck_mix = DeckMix::parse("meta=0.5,themed=0.33,random=0.17")?;
    let mut deck_pool = PathBuf::from("decks/meta");
    let mut same_category = 0.8f32;
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--roots" => roots_n = v.parse()?,
            "--repeats" => repeats = v.parse()?,
            "--seed" => seed = v.parse()?,
            "--threads" => threads = v.parse::<usize>()?.max(1),
            "--cards" => cards = PathBuf::from(&v),
            "--net" => net_path = PathBuf::from(&v),
            "--deck-mix" => deck_mix = DeckMix::parse(&v)?,
            "--deck-pool" => deck_pool = PathBuf::from(&v),
            "--same-category" => same_category = v.parse()?,
            other => return Err(format!("sibeval teacher-noise: unknown argument {other}").into()),
        }
        i += 2;
    }
    if repeats < 2 {
        return Err("--repeats must be >= 2".into());
    }
    let db = Arc::new(CardDb::load_dir(&cards)?);
    let loc_pool = Arc::new(db.default_location_pool());
    let starter = Arc::new(load_starter_decks(&db)?);
    let meta_pool = Arc::new(load_deck_pool(&db, &resolve_pool_dir(&deck_pool))?);
    let net = Arc::new(ValueNet::load_with_db(&net_path, Some(&db))?);
    eprintln!(
        "sibeval teacher-noise roots={roots_n} repeats={repeats} threads={threads} seed={seed} net={}",
        net_path.display()
    );
    let t0 = Instant::now();
    let mut collected: Vec<(f64, f64)> = Vec::new();
    let mut g0 = 0u64;
    let batch = threads.max(1) * 4;
    while collected.len() < roots_n {
        let take = batch;
        let start = g0;
        let batch_ids: Vec<u64> = (start..start + take as u64).collect();
        let results: Vec<Option<(f64, f64)>> = parallel_map(take, threads, {
            let db = db.clone();
            let loc_pool = loc_pool.clone();
            let starter = starter.clone();
            let meta_pool = meta_pool.clone();
            let net = net.clone();
            let net_path = net_path.clone();
            move |i| {
                teacher_noise_one(
                    batch_ids[i],
                    seed,
                    repeats,
                    &db,
                    &loc_pool,
                    &starter,
                    &meta_pool,
                    deck_mix,
                    same_category,
                    &net,
                    &net_path,
                )
            }
        });
        for r in results {
            if let Some(p) = r {
                collected.push(p);
                if collected.len() >= roots_n {
                    break;
                }
            }
        }
        g0 += take as u64;
        if g0 > 1_000_000 && collected.is_empty() {
            return Err("sibeval teacher-noise: no roots after 1e6 games".into());
        }
        eprintln!(
            "sibeval teacher-noise {g0} games scanned  {}/{} roots  {:.1}s",
            collected.len(),
            roots_n,
            t0.elapsed().as_secs_f64()
        );
    }
    collected.truncate(roots_n);
    let before: f64 = collected.iter().map(|p| p.0).sum::<f64>() / collected.len() as f64;
    let after: f64 = collected.iter().map(|p| p.1).sum::<f64>() / collected.len() as f64;
    println!(
        "teacher-noise  roots {}  repeats {}  var_between_siblings(one-search − mean of {repeats}):",
        collected.len(),
        repeats
    );
    println!("  advancing rng (before)  {before:.6}");
    println!("  shared seeds (after)    {after:.6}");
    println!(
        "  ratio after/before       {:.3}  ({:.1}s)",
        if before > 0.0 {
            after / before
        } else {
            f64::NAN
        },
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn teacher_search_policy(seed: u64, net: &Arc<ValueNet>) -> MatrixPolicy {
    let mut m = MatrixPolicy::new(seed);
    m.deck_info = DeckInfo::Open;
    m.apply_options(&default_sib_search());
    m.value = Some(net.clone());
    m
}

fn leaf_target(pa: &MatrixPolicy, pb: &MatrixPolicy, me: usize) -> f32 {
    let v0 = pa.last_value().unwrap_or(0.5);
    let v1 = pb.last_value().unwrap_or(0.5);
    let raw = [v0, v1];
    (raw[me] + 1.0 - raw[1 - me]) * 0.5
}

fn teacher_noise_one(
    g: u64,
    seed: u64,
    repeats: usize,
    db: &CardDb,
    loc_pool: &[u16],
    starter: &[NamedDeck],
    meta: &[NamedDeck],
    mix: DeckMix,
    same_category: f32,
    net: &Arc<ValueNet>,
    net_path: &Path,
) -> Option<(f64, f64)> {
    let mut rng = Rng::new(seed.wrapping_add(g).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let (c0, c1) = mix.sample_pair(same_category, &mut rng);
    let decks = [
        pick_deck(c0, db, starter, meta, &mut rng),
        pick_deck(c1, db, starter, meta, &mut rng),
    ];
    let target_round = 2 + rng.below(6) as u32;
    let spec = PolicySpec::parse(&format!(
        "matrix-net:{}@worlds=2,cands=8",
        net_path.display()
    ))
    .ok()?;
    let mut pa = build_policy(
        &spec,
        seed.wrapping_mul(0x9E37_79B9) ^ (g.wrapping_mul(2)),
        DeckInfo::Open,
        None,
        Some(net.clone()),
        2,
        8,
    )
    .ok()?;
    let mut pb = build_policy(
        &spec,
        seed.wrapping_mul(0x7F4A_7C15) ^ (g.wrapping_mul(2).wrapping_add(1)),
        DeckInfo::Open,
        None,
        Some(net.clone()),
        2,
        8,
    )
    .ok()?;
    let mut st = game::new_game(
        db,
        &Setup {
            decks,
            location_pool: loc_pool.to_vec(),
            seed: seed.wrapping_add(g),
        },
    );
    let m0 = pa.mulligan(&st, db, 0, loc_pool);
    let m1 = pb.mulligan(&st, db, 1, loc_pool);
    game::mulligan(db, &mut st, 0, m0);
    game::mulligan(db, &mut st, 1, m1);
    while st.phase == Phase::Plan && st.round < target_round {
        let a = pa.plan(&st, db, 0, loc_pool);
        let b = pb.plan(&st, db, 1, loc_pool);
        game::resolve_round(db, &mut st, [&a, &b]);
    }
    if st.phase != Phase::Plan || st.outcome.is_some() {
        return None;
    }
    let a = pa.plan(&st, db, 0, loc_pool);
    let mix_a = pa.last_mix()?;
    let b = pb.plan(&st, db, 1, loc_pool);
    let mix_b = pb.last_mix()?;
    let p0 = pick_sibling_plans(&a, &mix_a.0, 3, &mut rng)?;
    let p1 = pick_sibling_plans(&b, &mix_b.0, 3, &mut rng)?;
    let chance = rng.next_u64();
    let share_seeds = [rng.next_u64(), rng.next_u64()];
    let mut cols: Vec<usize> = Vec::new();
    let mut leaves: Vec<State> = Vec::new();
    for i in 0..p0.len() {
        for j in 0..p1.len() {
            let mut leaf = st.clone();
            leaf.rng = Rng::new(chance);
            game::resolve_round(db, &mut leaf, [&p0[i], &p1[j]]);
            if exact_leaf_value(&leaf, 0).is_some() {
                continue;
            }
            leaves.push(leaf);
            cols.push(j);
        }
    }
    if leaves.len() < 2 {
        return None;
    }
    let me = 0usize;
    // Judge diagnosis (not for merge): siblings of one opponent play.
    let _ = repeats;
    let lv: Vec<State> = (0..leaves.len()).filter(|&k| cols[k] == cols[0]).map(|k| leaves[k].clone()).collect();
    if lv.len() < 2 { return None; }
    let reps: usize = std::env::var("JD_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let plays: usize = std::env::var("JD_PLAYS").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let w0 = kestrel_engine::bot::eval::EvalWeights::default();
    let nv = |l: &State| -> f64 {
        let a = kestrel_engine::bot::leaf_value(l, db, 0, &w0, Some(net.as_ref()));
        let b = kestrel_engine::bot::leaf_value(l, db, 1, &w0, Some(net.as_ref()));
        0.5 * (a as f64 + 1.0 - b as f64) };
    let j = |v: &[f64]| v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",");
    let o = MatrixOptions::parse("worlds=1,cands=8").unwrap();
    let mk = |s: u64| { let mut m = teacher_search_policy(s, net); m.apply_options(&o); m };
    // One round: both seats search; returns (seat-value judge, value of the
    // two mixes against each other in the true state, next state after the played plans).
    let step = |l: &State, sa: u64, sb: u64| -> (f64, f64, State) {
        let (mut qa, mut qb) = (mk(sa), mk(sb));
        let pa = qa.plan(l, db, 0, loc_pool);
        let pb = qb.plan(l, db, 1, loc_pool);
        let v1 = leaf_target(&qa, &qb, 0) as f64;
        let f = |m: Option<(Vec<Plan>, Vec<f32>)>, pl: &Plan| -> Vec<(Plan, f64)> {
            let (ps, qs) = m.unwrap_or((vec![pl.clone()], vec![1.0]));
            let v: Vec<(Plan, f64)> = ps.into_iter().zip(qs).filter(|x| x.1 >= 0.08).map(|x| (x.0, x.1 as f64)).collect();
            if v.is_empty() { return vec![(pl.clone(), 1.0)]; }
            let t: f64 = v.iter().map(|x| x.1).sum();
            v.into_iter().map(|x| (x.0, x.1 / t)).collect() };
        let (ma, mb) = (f(qa.last_mix(), &pa), f(qb.last_mix(), &pb));
        let mut e = 0.0;
        for (x, px) in &ma { for (y, py) in &mb {
            let mut n = l.clone(); game::resolve_round(db, &mut n, [x, y]); e += px * py * nv(&n); } }
        let mut n = l.clone(); game::resolve_round(db, &mut n, [&pa, &pb]);
        (v1, e, n) };
    let mut out: Vec<String> = Vec::new();
    for l in &lv {
        let mut vs: Vec<Vec<f64>> = vec![Vec::new(); 7]; // seat value depth 1,2; mixes depth 1..5
        for r in 0..reps as u64 {
            let mut rr = Rng::new(chance ^ r.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234);
            let mut n = resample_playout(l, db, loc_pool, &mut rr);
            for d in 0..5usize {
                let k = r.wrapping_mul(7919).wrapping_add(13 * d as u64);
                let (x1, x2);
                if n.phase == Phase::Plan && n.outcome.is_none() {
                    let (a, b, m) = step(&n, share_seeds[0].wrapping_add(k), share_seeds[1].wrapping_add(k));
                    x1 = a; x2 = b; n = m;
                } else { x1 = nv(&n); x2 = x1; }
                if d < 2 { vs[d].push(x1); }
                vs[2 + d].push(x2);
            }
        }
        let ps: Vec<f64> = playout_leaf(l, db, loc_pool, me, plays, net, chance ^ 0x77).iter().map(|&q| q as f64).collect();
        out.push(format!("{:.4}|{}|{}", nv(l), vs.iter().map(|v| j(v)).collect::<Vec<_>>().join("|"), ps.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(",")));
    }
    println!("J {g} {} {}", st.round, out.join(" "));
    Some((0.0, 0.0))
}
