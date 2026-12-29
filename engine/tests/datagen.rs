//! Datagen thread-count determinism and npy identity.

use std::path::PathBuf;
use std::sync::Arc;

use kestrel_engine::bot::datagen::{
    self, record_game_indices, DatagenConfig, DeckMode, GAME_BATCH, POLICY_DENSE_LEN,
    POLICY_IDS_LEN, SHARD_ROWS,
};
use kestrel_engine::bot::{
    evaluate_weighted, parallel_map, play_game, DeckInfo, EvalVersion, EvalWeights, PolicySpec,
    RandomPolicy,
};
use kestrel_engine::db::CardDb;
use kestrel_engine::npy;
use kestrel_engine::plan;
use kestrel_engine::record;
use kestrel_engine::state::{Outcome, Phase};

fn cards_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../cards/sets")
}

#[test]
fn parallel_map_preserves_order_and_values() {
    let f = |i: usize| i * i + 3;
    let a = parallel_map(20, 1, f);
    let b = parallel_map(20, 3, f);
    let c = parallel_map(20, 7, f);
    assert_eq!(a, b);
    assert_eq!(a, c);
}

#[test]
fn random_games_identical_for_any_thread_count() {
    let db = CardDb::load_dir(&cards_dir()).unwrap();
    let load_deck = |db: &CardDb, f: &str| {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../decks")
            .join(f);
        db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
            .unwrap()
    };
    let d0 = Arc::new(load_deck(&db, "three-pigs.json"));
    let d1 = Arc::new(load_deck(&db, "king-arthur.json"));
    let db = Arc::new(db);
    let pool = Arc::new(db.supported_locations());
    let play = |threads: usize| {
        let db = db.clone();
        let d0 = d0.clone();
        let d1 = d1.clone();
        let pool = pool.clone();
        parallel_map(6, threads, move |g| {
            let g = g as u64;
            let mut a = RandomPolicy::new(11 ^ (g * 2));
            let mut b = RandomPolicy::new(17 ^ (g * 2 + 1));
            let (_, r) = play_game(
                &db,
                [(*d0).clone(), (*d1).clone()],
                &pool,
                100 + g,
                200,
                [&mut a, &mut b],
            );
            match r.outcome {
                Some(Outcome::Win(p)) => p as i32,
                Some(Outcome::Draw) => 2,
                None => 3,
            }
        })
    };
    assert_eq!(play(1), play(2));
    assert_eq!(play(1), play(4));
}

#[test]
fn datagen_npy_byte_identical_across_thread_counts() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-{}", std::process::id()));
    let d1 = tmp.join("t1");
    let d4 = tmp.join("t4");
    let _ = std::fs::remove_dir_all(&tmp);
    let mk = |out: PathBuf, threads: usize| DatagenConfig {
        games: 2,
        threads,
        seed: 1,
        out,
        a: PolicySpec::Random,
        b: PolicySpec::Random,
        worlds: 2,
        cands: 2,
        decks: DeckMode::Starter,
        deck_mix: None,
        deck_pool: PathBuf::from("decks/meta"),
        same_category: 0.8,
        coverage: None,
        min_card_count: 500,
        deck_info: DeckInfo::Closed,
        max_rounds: 200,
        cards: cards_dir(),
        shard_rows: SHARD_ROWS,
        batch_games: GAME_BATCH,
        only_game: None,
        records: 0,
        layout: 2,
        hand_eval: EvalVersion::V1,
        policy_data: false,
        explore: 0.0,
        prior_file: None,
        siblings: None,
        sib_prob: 1.0,
        sib_search: kestrel_engine::bot::siblings::default_sib_search(),
    };
    datagen::run(&mk(d1.clone(), 1)).unwrap();
    datagen::run(&mk(d4.clone(), 2)).unwrap();
    for name in [
        "dense.npy",
        "ids.npy",
        "game_id.npy",
        "round.npy",
        "seat.npy",
        "label.npy",
        "hand_eval.npy",
        "search_value.npy",
        "truncated.npy",
        "deck_origin.npy",
        "opp_origin.npy",
        "package_assembled.npy",
        "explored.npy",
        "card_features.npy",
        "loc_features.npy",
    ] {
        let a = std::fs::read(d1.join("000000").join(name)).unwrap();
        let b = std::fs::read(d4.join("000000").join(name)).unwrap();
        assert_eq!(a, b, "{name} differs across thread counts");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn datagen_npy_byte_identical_across_batch_sizes() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-b-{}", std::process::id()));
    let d_big = tmp.join("b2000");
    let d_one = tmp.join("b1");
    let _ = std::fs::remove_dir_all(&tmp);
    let mk = |out: PathBuf, batch_games: usize| DatagenConfig {
        games: 3,
        threads: 2,
        seed: 1,
        out,
        a: PolicySpec::Random,
        b: PolicySpec::Random,
        worlds: 2,
        cands: 2,
        decks: DeckMode::Starter,
        deck_mix: None,
        deck_pool: PathBuf::from("decks/meta"),
        same_category: 0.8,
        coverage: None,
        min_card_count: 500,
        deck_info: DeckInfo::Closed,
        max_rounds: 200,
        cards: cards_dir(),
        shard_rows: SHARD_ROWS,
        batch_games,
        only_game: None,
        records: 0,
        layout: 2,
        hand_eval: EvalVersion::V1,
        policy_data: false,
        explore: 0.0,
        prior_file: None,
        siblings: None,
        sib_prob: 1.0,
        sib_search: kestrel_engine::bot::siblings::default_sib_search(),
    };
    datagen::run(&mk(d_big.clone(), GAME_BATCH)).unwrap();
    datagen::run(&mk(d_one.clone(), 1)).unwrap();
    for name in [
        "dense.npy",
        "ids.npy",
        "game_id.npy",
        "round.npy",
        "seat.npy",
        "label.npy",
        "hand_eval.npy",
        "search_value.npy",
        "truncated.npy",
        "deck_origin.npy",
        "opp_origin.npy",
        "package_assembled.npy",
        "explored.npy",
        "card_features.npy",
        "loc_features.npy",
    ] {
        let a = std::fs::read(d_big.join("000000").join(name)).unwrap();
        let b = std::fs::read(d_one.join("000000").join(name)).unwrap();
        assert_eq!(a, b, "{name} differs across batch sizes");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

const NPY: [&str; 15] = [
    "dense.npy",
    "ids.npy",
    "game_id.npy",
    "round.npy",
    "seat.npy",
    "label.npy",
    "hand_eval.npy",
    "search_value.npy",
    "truncated.npy",
    "deck_origin.npy",
    "opp_origin.npy",
    "package_assembled.npy",
    "explored.npy",
    "card_features.npy",
    "loc_features.npy",
];

fn cfg(out: PathBuf, threads: usize, games: u64, records: u64) -> DatagenConfig {
    DatagenConfig {
        games,
        threads,
        seed: 1,
        out,
        a: PolicySpec::Random,
        b: PolicySpec::Random,
        worlds: 2,
        cands: 2,
        decks: DeckMode::Starter,
        deck_mix: None,
        deck_pool: PathBuf::from("decks/meta"),
        same_category: 0.8,
        coverage: None,
        min_card_count: 500,
        deck_info: DeckInfo::Closed,
        max_rounds: 200,
        cards: cards_dir(),
        shard_rows: SHARD_ROWS,
        batch_games: GAME_BATCH,
        only_game: None,
        records,
        layout: 2,
        hand_eval: EvalVersion::V1,
        policy_data: false,
        explore: 0.0,
        prior_file: None,
        siblings: None,
        sib_prob: 1.0,
        sib_search: kestrel_engine::bot::siblings::default_sib_search(),
    }
}

fn npy_bytes(dir: &std::path::Path) -> Vec<Vec<u8>> {
    NPY.iter()
        .map(|name| std::fs::read(dir.join("000000").join(name)).unwrap())
        .collect()
}

#[test]
fn datagen_npy_byte_identical_with_and_without_records() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-rec-{}", std::process::id()));
    let with = tmp.join("with");
    let without = tmp.join("without");
    let _ = std::fs::remove_dir_all(&tmp);
    datagen::run(&cfg(with.clone(), 2, 3, 3)).unwrap();
    datagen::run(&cfg(without.clone(), 2, 3, 0)).unwrap();
    assert_eq!(npy_bytes(&with), npy_bytes(&without));
    assert!(with.join("records").is_dir());
    assert!(!without.join("records").exists());
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn datagen_report_identical_across_thread_counts() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-rep-{}", std::process::id()));
    let d1 = tmp.join("t1");
    let d4 = tmp.join("t4");
    let _ = std::fs::remove_dir_all(&tmp);
    datagen::run(&cfg(d1.clone(), 1, 6, 0)).unwrap();
    datagen::run(&cfg(d4.clone(), 4, 6, 0)).unwrap();
    let md1 = std::fs::read_to_string(d1.join("report.md")).unwrap();
    let md4 = std::fs::read_to_string(d4.join("report.md")).unwrap();
    assert_eq!(md1, md4, "report.md differs across thread counts");
    let j1 = std::fs::read_to_string(d1.join("report.json")).unwrap();
    let j4 = std::fs::read_to_string(d4.join("report.json")).unwrap();
    assert_eq!(j1, j4, "report.json differs across thread counts");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn datagen_saved_records_replay_to_recorded_outcome() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-replay-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let games = 4u64;
    let records = 4u64;
    datagen::run(&cfg(tmp.clone(), 2, games, records)).unwrap();
    let db = CardDb::load_dir(&cards_dir()).unwrap();
    let want = record_game_indices(games, records);
    assert_eq!(want.len(), 4);
    for idx in want {
        let path = tmp.join("records").join(format!("game_{idx}.json"));
        let rec: record::Record =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let st = record::replay(&db, &rec, rec.rounds.len()).unwrap();
        let again = record::replay(&db, &rec, rec.rounds.len()).unwrap();
        assert_eq!(st, again, "game {idx} replay not deterministic");
        let outcome = rec.meta["outcome"].as_str().unwrap();
        match outcome {
            "truncated" => {
                assert!(st.outcome.is_none(), "game {idx} expected truncated");
                assert_eq!(st.phase, Phase::Plan);
            }
            "win0" => assert_eq!(st.outcome, Some(Outcome::Win(0)), "game {idx}"),
            "win1" => assert_eq!(st.outcome, Some(Outcome::Win(1)), "game {idx}"),
            "draw" => assert_eq!(st.outcome, Some(Outcome::Draw), "game {idx}"),
            other => panic!("game {idx} unknown outcome {other}"),
        }
        let rounds = rec.meta["rounds"].as_u64().unwrap() as usize;
        assert_eq!(rec.rounds.len(), rounds, "game {idx} rounds meta");
        let _ = st.round;
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn datagen_layout_v1_skips_feature_matrices() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-v1-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mut c = cfg(tmp.clone(), 1, 2, 0);
    c.layout = 1;
    c.decks = DeckMode::Mix;
    datagen::run(&c).unwrap();
    let shard = tmp.join("000000");
    assert!(
        !shard.join("card_features.npy").exists(),
        "v1 shards must not write card_features.npy"
    );
    assert!(
        !shard.join("loc_features.npy").exists(),
        "v1 shards must not write loc_features.npy"
    );
    assert!(shard.join("deck_origin.npy").is_file());
    assert!(shard.join("opp_origin.npy").is_file());
    assert!(shard.join("package_assembled.npy").is_file());
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(shard.join("shard.json")).unwrap()).unwrap();
    assert_eq!(meta["encoding"]["layout_version"], 1);
    assert_eq!(meta["encoding"]["dense_len"], 406);
    assert_eq!(meta["eval"], "eval_v1");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn datagen_layout_v3_writes_hand_deltas() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-v3-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mut c = cfg(tmp.clone(), 1, 2, 0);
    c.layout = 3;
    c.decks = DeckMode::Starter;
    datagen::run(&c).unwrap();
    let shard = tmp.join("000000");
    assert!(shard.join("card_features.npy").is_file());
    assert!(shard.join("loc_features.npy").is_file());
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(shard.join("shard.json")).unwrap()).unwrap();
    assert_eq!(meta["encoding"]["layout_version"], 3);
    assert_eq!(meta["encoding"]["dense_len"], 510);
    assert_eq!(meta["eval"], "eval_v1");
    assert_eq!(meta["encoding"]["ids_len"], 153);
    assert_eq!(meta["encoding"]["hand_dense"], 6);
    assert_eq!(meta["encoding"]["n_opp_hand"], 10);
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Default datagen pins `hand_eval.npy` to eval_v1 so residual fine-tunes on a
/// sliding window of older shards stay aligned. Matrix search may still use
/// eval_v2; only the stored baseline is pinned.
#[test]
fn datagen_default_hand_eval_is_eval_v1() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-he-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    datagen::run(&cfg(tmp.clone(), 1, 1, 1)).unwrap();
    let shard = tmp.join("000000");
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(shard.join("shard.json")).unwrap()).unwrap();
    assert_eq!(meta["eval"], "eval_v1");
    assert_eq!(meta["args"]["hand_eval"], "eval_v1");

    let db = CardDb::load_dir(&cards_dir()).unwrap();
    let rec: record::Record = serde_json::from_str(
        &std::fs::read_to_string(tmp.join("records").join("game_0.json")).unwrap(),
    )
    .unwrap();
    let he = npy::read_f32_1d(shard.join("hand_eval.npy")).unwrap();
    assert_eq!(
        he.len(),
        rec.rounds.len() * 2,
        "two seats per plan snapshot"
    );
    let w1 = EvalWeights::v1();
    let w2 = EvalWeights::v2();
    for r in 0..rec.rounds.len() {
        let st = record::replay(&db, &rec, r).unwrap();
        assert_eq!(st.phase, Phase::Plan, "round {r}");
        for seat in 0..2 {
            let want = evaluate_weighted(&st, &db, seat, &w1);
            let got = he[r * 2 + seat];
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "hand_eval round {r} seat {seat}: got {got} want {want}"
            );
            let v2 = evaluate_weighted(&st, &db, seat, &w2);
            if want.to_bits() != v2.to_bits() {
                assert_ne!(
                    got.to_bits(),
                    v2.to_bits(),
                    "stored hand_eval must not be eval_v2 when the versions differ"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn datagen_hand_eval_v2_is_recorded() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-he2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mut c = cfg(tmp.clone(), 1, 1, 0);
    c.hand_eval = EvalVersion::V2;
    datagen::run(&c).unwrap();
    let shard = tmp.join("000000");
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(shard.join("shard.json")).unwrap()).unwrap();
    assert_eq!(meta["eval"], "eval_v2");
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Set `KESTREL_REPLAY_RECORDS` to a `records/` directory to replay every
/// `game_*.json` in it (used by the 300-game gate). No-op when unset.
#[test]
fn replay_records_from_env_dir() {
    let Ok(dir) = std::env::var("KESTREL_REPLAY_RECORDS") else {
        return;
    };
    let db = CardDb::load_dir(&cards_dir()).unwrap();
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("game_") && n.ends_with(".json"))
        })
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no game_*.json in {dir}");
    for path in paths {
        let rec: record::Record =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let st = record::replay(&db, &rec, rec.rounds.len()).unwrap();
        let outcome = rec.meta["outcome"].as_str().unwrap();
        match outcome {
            "truncated" => assert!(st.outcome.is_none(), "{} truncated", path.display()),
            "win0" => assert_eq!(st.outcome, Some(Outcome::Win(0)), "{}", path.display()),
            "win1" => assert_eq!(st.outcome, Some(Outcome::Win(1)), "{}", path.display()),
            "draw" => assert_eq!(st.outcome, Some(Outcome::Draw), "{}", path.display()),
            other => panic!("{} unknown outcome {other}", path.display()),
        }
    }
}

#[test]
fn datagen_without_policy_data_writes_no_policy_files() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-nopolicy-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    datagen::run(&cfg(tmp.clone(), 1, 2, 0)).unwrap();
    let shard = tmp.join("000000");
    for name in [
        "policy_row.npy",
        "policy_ids.npy",
        "policy_dense.npy",
        "policy_target.npy",
        "policy_decision.npy",
        "policy_svp.npy",
    ] {
        assert!(
            !shard.join(name).exists(),
            "{name} must be absent without --policy-data"
        );
    }
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(shard.join("shard.json")).unwrap()).unwrap();
    assert!(
        meta.get("policy").is_none(),
        "shard.json must not have a policy key"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn datagen_policy_data_writes_consistent_rows() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-policy-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mut c = cfg(tmp.clone(), 1, 3, 0);
    c.a = PolicySpec::parse("matrix").unwrap();
    c.b = PolicySpec::parse("matrix").unwrap();
    c.worlds = 2;
    c.cands = 4;
    c.policy_data = true;
    datagen::run(&c).unwrap();
    let shard = tmp.join("000000");
    let policy_row = npy::read_i64_1d(shard.join("policy_row.npy")).unwrap();
    let (id_rows, id_cols, policy_ids) = npy::read_u16_2d(shard.join("policy_ids.npy")).unwrap();
    let (d_rows, d_cols, policy_dense) = npy::read_f32_2d(shard.join("policy_dense.npy")).unwrap();
    let policy_target = npy::read_f32_1d(shard.join("policy_target.npy")).unwrap();
    let policy_decision = npy::read_i64_1d(shard.join("policy_decision.npy")).unwrap();
    let policy_svp = npy::read_f32_1d(shard.join("policy_svp.npy")).unwrap();
    let m = policy_row.len();
    assert_eq!(id_rows, m);
    assert_eq!(id_cols, POLICY_IDS_LEN);
    assert_eq!(d_rows, m);
    assert_eq!(d_cols, POLICY_DENSE_LEN);
    assert_eq!(policy_ids.len(), m * POLICY_IDS_LEN);
    assert_eq!(policy_target.len(), m);
    assert_eq!(policy_decision.len(), m);
    assert_eq!(policy_svp.len(), m);
    for i in 0..m {
        let legal = policy_dense[i * POLICY_DENSE_LEN + 21];
        if legal < 0.5 {
            assert!(
                policy_svp[i].is_nan(),
                "row {i} in_legal=0 svp={}",
                policy_svp[i]
            );
        } else {
            assert!(
                policy_svp[i].is_finite(),
                "row {i} in_legal=1 svp={}",
                policy_svp[i]
            );
        }
    }
    assert!(m > 0, "expected policy rows from 3 matrix games");

    let n_samples = npy::read_f32_1d(shard.join("label.npy")).unwrap().len();
    for &idx in &policy_row {
        assert!(
            idx >= 0 && (idx as usize) < n_samples,
            "policy_row {idx} out of {n_samples} samples"
        );
    }

    let mut by_dec: std::collections::BTreeMap<i64, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, &d) in policy_decision.iter().enumerate() {
        by_dec.entry(d).or_default().push(i);
    }
    assert!(!by_dec.is_empty());
    for (&dec, idxs) in &by_dec {
        let mut max_t = f32::NEG_INFINITY;
        for &i in idxs {
            let t = policy_target[i];
            assert!(
                (0.0..=1.0 + 1e-5).contains(&t),
                "decision {dec} target {t} out of [0,1]"
            );
            max_t = max_t.max(t);
        }
        assert!(max_t >= 0.0, "decision {dec} has no targets");
    }

    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(shard.join("shard.json")).unwrap()).unwrap();
    let policy = meta.get("policy").expect("policy key");
    assert_eq!(policy["dense_len"], POLICY_DENSE_LEN);
    assert_eq!(policy["ids_len"], POLICY_IDS_LEN);
    assert!(policy["dense_fields"].as_array().unwrap().len() == POLICY_DENSE_LEN);
    assert!(policy["ids_fields"].as_array().unwrap().len() == POLICY_IDS_LEN);
    assert_eq!(policy["svp"], "policy_svp.npy");
    let _ = std::fs::remove_dir_all(&tmp);
}

fn sha256_file(path: &std::path::Path) -> String {
    let out = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .expect("sha256sum");
    assert!(
        out.status.success(),
        "sha256sum {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let s = String::from_utf8(out.stdout).unwrap();
    s.split_whitespace().next().unwrap_or("").to_string()
}

/// `--explore 0` npy columns (and report.json). Regenerated after A76 weighted
/// location draws and 0.9.1 card data. Uniform-draw proof: `loc_features.npy`
/// hash `d9d3f26aa9e1169388329dc69ea5e3219b3b19eb855e974c81a29c0f589e9876`
/// is **identical** to origin/main (location encoder vocab/order, including
/// the five switched-off locations). `card_features.npy` moved because
/// Phantom/Blue Knight alignment and Gargoyle's trigger/text changed those
/// two card vectors. shard.json is not compared: it gains `args.explore`.
#[test]
fn datagen_explore_zero_npy_matches_main_hashes() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-ex0-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    datagen::run(&cfg(tmp.clone(), 1, 3, 0)).unwrap();
    let shard = tmp.join("000000");
    let expected = [
        (
            "dense.npy",
            "69a654670d6fb21c8cedfedb9eaa3cfa492e3fd5146c10d2b6a9372ba1e754c8",
        ),
        (
            "ids.npy",
            "bb223c94af772e790553524cf64a020083e47a5d5f6a57bb2cd14dcb7bdc73e6",
        ),
        (
            "game_id.npy",
            "5adb2627352d05dc2cbd5b2e2aba93bd59b3fe84e88004207bd79a90d96c40a4",
        ),
        (
            "round.npy",
            "2a83df94b5e82a3374ce5fd6fe2523291da2428c19a19d0d3a9232744a903094",
        ),
        (
            "seat.npy",
            "144f16ebf5927ad5e06c1ef14e3c5f952993b9c094ffef95a39a513512694882",
        ),
        (
            "label.npy",
            "5fdb2dc4e428437f1bb0411bccbd2b59f388e3820c3f8c1d03d2b4b5b21ecf05",
        ),
        (
            "hand_eval.npy",
            "2210d9b7934e23267b094c3a690e6adfbbe78c638e0a51da5b615b19e94538e6",
        ),
        (
            "search_value.npy",
            "d71b58844586357d108db4b35d7e1d1b0dbf7962bfeca1caec6886217d59e0de",
        ),
        (
            "truncated.npy",
            "e2f297b8327c5562fcfcd7cdca8119469c57e06c50b406291227a4ca4c811c0c",
        ),
        (
            "deck_origin.npy",
            "e2f297b8327c5562fcfcd7cdca8119469c57e06c50b406291227a4ca4c811c0c",
        ),
        (
            "opp_origin.npy",
            "e2f297b8327c5562fcfcd7cdca8119469c57e06c50b406291227a4ca4c811c0c",
        ),
        (
            "package_assembled.npy",
            "e2f297b8327c5562fcfcd7cdca8119469c57e06c50b406291227a4ca4c811c0c",
        ),
        (
            "card_features.npy",
            "f9c44e24a5a9b6bdb893710160fd82448c6668052861bbc3a2ed5034a1eb322f",
        ),
        (
            "loc_features.npy",
            "d9d3f26aa9e1169388329dc69ea5e3219b3b19eb855e974c81a29c0f589e9876",
        ),
    ];
    for (name, want) in expected {
        let got = sha256_file(&shard.join(name));
        assert_eq!(got, want, "{name}");
    }
    assert_eq!(
        sha256_file(&tmp.join("report.json")),
        "c15be447fa8d7189659c475dbed8957c8ca56e337cb8ec3fb3ffc52c32255e31"
    );
    let explored = npy::read_u8_1d(shard.join("explored.npy")).unwrap();
    assert!(!explored.is_empty());
    assert!(
        explored.iter().all(|&x| x == 0),
        "explore=0 must write all-zero explored.npy"
    );
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(shard.join("shard.json")).unwrap()).unwrap();
    assert_eq!(meta["args"]["explore"].as_f64().unwrap(), 0.0);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn datagen_explore_one_flags_validate_and_replay() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-ex1-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let games = 6u64;
    let mut c = cfg(tmp.clone(), 2, games, games);
    c.a = PolicySpec::parse("matrix").unwrap();
    c.b = PolicySpec::parse("matrix").unwrap();
    c.worlds = 2;
    c.cands = 4;
    c.explore = 1.0;
    datagen::run(&c).unwrap();
    let shard = tmp.join("000000");
    let explored = npy::read_u8_1d(shard.join("explored.npy")).unwrap();
    let seat = npy::read_u8_1d(shard.join("seat.npy")).unwrap();
    let round = npy::read_u16_1d(shard.join("round.npy")).unwrap();
    let gid = npy::read_u64_1d(shard.join("game_id.npy")).unwrap();
    assert_eq!(explored.len(), seat.len());
    assert_eq!(explored.len(), round.len());
    assert_eq!(explored.len(), gid.len());
    assert!(
        explored.iter().any(|&x| x != 0),
        "explore=1 should mark some rows (mix has >1 plan)"
    );

    let mut by_round: std::collections::BTreeMap<(u64, u16), [Option<u8>; 2]> =
        std::collections::BTreeMap::new();
    for i in 0..explored.len() {
        let slot = &mut by_round.entry((gid[i], round[i])).or_insert([None, None]);
        let s = seat[i] as usize;
        assert!(s < 2, "seat {}", seat[i]);
        assert!(slot[s].is_none(), "duplicate seat {} round {}", s, round[i]);
        slot[s] = Some(explored[i]);
    }
    for ((g, r), seats) in &by_round {
        let a = seats[0].expect("missing seat 0");
        let b = seats[1].expect("missing seat 1");
        assert_eq!(
            a & 1,
            (b >> 1) & 1,
            "game {g} round {r}: seat0 bit0 != seat1 bit1 ({a} vs {b})"
        );
        assert_eq!(
            b & 1,
            (a >> 1) & 1,
            "game {g} round {r}: seat1 bit0 != seat0 bit1 ({b} vs {a})"
        );
    }

    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(shard.join("shard.json")).unwrap()).unwrap();
    assert_eq!(meta["args"]["explore"].as_f64().unwrap(), 1.0);

    let db = CardDb::load_dir(&cards_dir()).unwrap();
    for idx in 0..games {
        let path = tmp.join("records").join(format!("game_{idx}.json"));
        let rec: record::Record =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        for r in 0..rec.rounds.len() {
            let st = record::replay(&db, &rec, r).unwrap();
            assert_eq!(st.phase, Phase::Plan, "game {idx} round {r}");
            for seat in 0..2 {
                assert_eq!(
                    plan::validate(&st, &db, seat, &rec.rounds[r][seat]),
                    Ok(()),
                    "game {idx} round {r} seat {seat} plan is illegal"
                );
            }
        }
        let st = record::replay(&db, &rec, rec.rounds.len()).unwrap();
        let outcome = rec.meta["outcome"].as_str().unwrap();
        match outcome {
            "truncated" => assert!(st.outcome.is_none(), "game {idx} expected truncated"),
            "win0" => assert_eq!(st.outcome, Some(Outcome::Win(0)), "game {idx}"),
            "win1" => assert_eq!(st.outcome, Some(Outcome::Win(1)), "game {idx}"),
            "draw" => assert_eq!(st.outcome, Some(Outcome::Draw), "game {idx}"),
            other => panic!("game {idx} unknown outcome {other}"),
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn datagen_explore_npy_identical_across_thread_counts() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-ex-thr-{}", std::process::id()));
    let d1 = tmp.join("t1");
    let d2 = tmp.join("t2");
    let _ = std::fs::remove_dir_all(&tmp);
    let mk = |out: std::path::PathBuf, threads: usize| {
        let mut c = cfg(out, threads, 4, 0);
        c.a = PolicySpec::parse("matrix").unwrap();
        c.b = PolicySpec::parse("matrix").unwrap();
        c.worlds = 2;
        c.cands = 4;
        c.explore = 1.0;
        c
    };
    datagen::run(&mk(d1.clone(), 1)).unwrap();
    datagen::run(&mk(d2.clone(), 2)).unwrap();
    for name in [
        "explored.npy",
        "dense.npy",
        "label.npy",
        "search_value.npy",
        "round.npy",
        "seat.npy",
    ] {
        let a = std::fs::read(d1.join("000000").join(name)).unwrap();
        let b = std::fs::read(d2.join("000000").join(name)).unwrap();
        assert_eq!(a, b, "{name} differs across thread counts with --explore 1");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

fn sib_names(dir: &std::path::Path) -> Vec<String> {
    let shard = dir.join("000000");
    let mut names: Vec<String> = std::fs::read_dir(&shard)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("sib_"))
        .collect();
    names.sort();
    names
}

#[test]
fn datagen_siblings_off_writes_no_sib_files_and_matches_on_normal_npy() {
    let tmp = std::env::temp_dir().join(format!("kestrel-sib-ident-{}", std::process::id()));
    let off = tmp.join("off");
    let on = tmp.join("on");
    let _ = std::fs::remove_dir_all(&tmp);
    datagen::run(&cfg(off.clone(), 2, 3, 0)).unwrap();
    let mut c = cfg(on.clone(), 2, 3, 0);
    c.siblings = Some((2, 2));
    c.sib_prob = 1.0;
    datagen::run(&c).unwrap();
    assert!(
        sib_names(&off).is_empty(),
        "without --siblings: {:?}",
        sib_names(&off)
    );
    for name in NPY {
        let a = std::fs::read(off.join("000000").join(name)).unwrap();
        let b = std::fs::read(on.join("000000").join(name)).unwrap();
        assert_eq!(a, b, "{name} differs with --siblings on random policies");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn datagen_sibling_targets_sum_to_one_and_leaf_matches_reresolve() {
    let tmp = std::env::temp_dir().join(format!("kestrel-sib-leaf-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mut c = cfg(tmp.clone(), 1, 2, 2);
    c.a = PolicySpec::parse("matrix").unwrap();
    c.b = PolicySpec::parse("matrix").unwrap();
    c.worlds = 2;
    c.cands = 6;
    c.layout = 3;
    c.siblings = Some((2, 2));
    c.sib_prob = 1.0;
    datagen::run(&c).unwrap();
    let shard = tmp.join("000000");
    assert!(shard.join("sib_dense.npy").is_file());
    assert!(shard.join("sib_roots.json").is_file());
    let (n, cols, dense) = npy::read_f32_2d(shard.join("sib_dense.npy")).unwrap();
    assert_eq!(cols, 510);
    let (n2, icols, ids) = npy::read_u16_2d(shard.join("sib_ids.npy")).unwrap();
    assert_eq!(n2, n);
    assert_eq!(icols, 153);
    let target = npy::read_f32_1d(shard.join("sib_target.npy")).unwrap();
    let seat = npy::read_u8_1d(shard.join("sib_seat.npy")).unwrap();
    let root = npy::read_u64_1d(shard.join("sib_root.npy")).unwrap();
    let own = npy::read_u8_1d(shard.join("sib_own_plan.npy")).unwrap();
    let opp = npy::read_u8_1d(shard.join("sib_opp_plan.npy")).unwrap();
    let chance = npy::read_u64_1d(shard.join("sib_chance.npy")).unwrap();
    let gid = npy::read_u64_1d(shard.join("sib_game_id.npy")).unwrap();
    let round = npy::read_u16_1d(shard.join("sib_round.npy")).unwrap();
    assert!(n > 0, "expected sibling rows from matrix self-play");
    let mut paired = 0usize;
    for i in 0..n {
        if seat[i] != 0 {
            continue;
        }
        let j = (0..n).find(|&j| {
            seat[j] == 1
                && root[j] == root[i]
                && own[j] == opp[i]
                && opp[j] == own[i]
                && gid[j] == gid[i]
                && round[j] == round[i]
        });
        let j = j.expect("missing other seat of a leaf");
        let s = target[i] + target[j];
        assert!(
            (s - 1.0).abs() < 1e-5,
            "targets {}+{}={s} want 1",
            target[i],
            target[j]
        );
        paired += 1;
    }
    assert!(paired > 0);

    let db = CardDb::load_dir(&cards_dir()).unwrap();
    let vocab = kestrel_engine::bot::encode::Vocab::from_db(&db);
    let roots: Vec<kestrel_engine::bot::SibRootRecord> =
        serde_json::from_str(&std::fs::read_to_string(shard.join("sib_roots.json")).unwrap())
            .unwrap();
    let by_root: std::collections::HashMap<u64, &kestrel_engine::bot::SibRootRecord> =
        roots.iter().map(|r| (r.root_id, r)).collect();

    let take = n.min(200);
    let mut ok = 0usize;
    for i in 0..take {
        let rec_meta = by_root
            .get(&root[i])
            .expect("root missing from sib_roots.json");
        let rec_path = tmp
            .join("records")
            .join(format!("game_{}.json", rec_meta.game_index));
        let rec: record::Record =
            serde_json::from_str(&std::fs::read_to_string(&rec_path).unwrap()).unwrap();
        let upto = (round[i] as usize).saturating_sub(1);
        let mut st = record::replay(&db, &rec, upto).unwrap();
        assert_eq!(st.phase, Phase::Plan, "root round {}", round[i]);
        st.rng = kestrel_engine::rng::Rng::new(chance[i]);
        let (p0, p1) = if seat[i] == 0 {
            (&rec_meta.p0[own[i] as usize], &rec_meta.p1[opp[i] as usize])
        } else {
            (&rec_meta.p0[opp[i] as usize], &rec_meta.p1[own[i] as usize])
        };
        kestrel_engine::game::resolve_round(&db, &mut st, [p0, p1]);
        let mut obs = kestrel_engine::bot::encode::Obs::default();
        kestrel_engine::bot::encode::encode_layout(&st, &db, seat[i] as usize, &vocab, &mut obs, 3);
        let got_d = &dense[i * 510..(i + 1) * 510];
        let got_i = &ids[i * 153..(i + 1) * 153];
        assert_eq!(&obs.ids[..153], got_i, "leaf {i} ids mismatch");
        for (a, b) in obs.dense[..510].iter().zip(got_d.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "leaf {i} dense mismatch");
        }
        ok += 1;
    }
    assert_eq!(ok, take);

    let mut failed = 0usize;
    for i in 0..take.saturating_sub(1) {
        let rec_meta = by_root[&root[i]];
        let rec_path = tmp
            .join("records")
            .join(format!("game_{}.json", rec_meta.game_index));
        let rec: record::Record =
            serde_json::from_str(&std::fs::read_to_string(&rec_path).unwrap()).unwrap();
        let upto = (round[i] as usize).saturating_sub(1);
        let mut st = record::replay(&db, &rec, upto).unwrap();
        st.rng = kestrel_engine::rng::Rng::new(chance[i]);
        let (p0, p1) = if seat[i] == 0 {
            (&rec_meta.p0[own[i] as usize], &rec_meta.p1[opp[i] as usize])
        } else {
            (&rec_meta.p0[opp[i] as usize], &rec_meta.p1[own[i] as usize])
        };
        kestrel_engine::game::resolve_round(&db, &mut st, [p0, p1]);
        let mut obs = kestrel_engine::bot::encode::Obs::default();
        kestrel_engine::bot::encode::encode_layout(&st, &db, seat[i] as usize, &vocab, &mut obs, 3);
        let j = i + 1;
        let got_i = &ids[j * 153..(j + 1) * 153];
        if obs.ids[..153] != got_i[..] {
            failed += 1;
        }
    }
    assert!(
        failed > 0,
        "shifting labels by one leaf did not fail: the identity check is vacuous"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
