//! Compact net JSON is lossless: every f32 weight and leaf score matches the
//! verbose 17-digit dump. The live bundled ensemble is compared when
//! `target/ensemble-verbose.json` exists (generated next to make_ensemble).

mod common;

use std::path::PathBuf;

use kestrel_engine::bot::encode::{
    encode_layout, in_dim_for, layout_json_for, Obs, LAYOUT_VERSION,
};
use kestrel_engine::bot::{leaf_value, EvalWeights, ValueNet};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::rng::Rng;
use kestrel_engine::sim::random_plan;
use kestrel_engine::state::{Phase, State};
use serde_json::Value as Json;

fn zeros_matrix(rows: usize, cols: usize) -> Vec<Vec<f32>> {
    vec![vec![0.0; cols]; rows]
}

fn tiny_member(w00: f32) -> Json {
    let e = 2usize;
    let inn = in_dim_for(e, LAYOUT_VERSION);
    let mut w1 = zeros_matrix(2, inn);
    w1[0][0] = w00;
    let z = zeros_matrix(4, e);
    serde_json::json!({
        "format_version": 1,
        "encoding": layout_json_for(LAYOUT_VERSION),
        "vocab": ["", "<unknown>", "<unrevealed>", "dummy"],
        "arch": { "emb": e, "hidden": [2] },
        "weights": {
            "emb_board": z.clone(),
            "emb_loc": z.clone(),
            "emb_hand": z.clone(),
            "emb_deck": z.clone(),
            "emb_own_gy": z.clone(),
            "emb_opp_gy": z.clone(),
            "emb_leg": z,
            "layers": [
                { "w": w1, "b": [0.0, 0.0] },
                { "w": [[1.0, 0.0]], "b": [0.0] },
            ]
        },
        "meta": { "test": true }
    })
}

fn count_f32_eq(a: &Json, b: &Json, path: &str) -> Result<usize, String> {
    match (a, b) {
        (Json::Number(x), Json::Number(y)) => {
            let xf = x.as_f64().ok_or_else(|| format!("{path}: not f64"))? as f32;
            let yf = y.as_f64().ok_or_else(|| format!("{path}: not f64"))? as f32;
            if xf.to_bits() != yf.to_bits() {
                return Err(format!(
                    "{path}: {xf} ({:#010x}) vs {yf} ({:#010x})",
                    xf.to_bits(),
                    yf.to_bits()
                ));
            }
            Ok(1)
        }
        (Json::Array(xs), Json::Array(ys)) => {
            if xs.len() != ys.len() {
                return Err(format!("{path}: array len {} vs {}", xs.len(), ys.len()));
            }
            let mut n = 0;
            for (i, (x, y)) in xs.iter().zip(ys).enumerate() {
                n += count_f32_eq(x, y, &format!("{path}[{i}]"))?;
            }
            Ok(n)
        }
        (Json::Object(xs), Json::Object(ys)) => {
            if xs.len() != ys.len() {
                return Err(format!("{path}: object len {} vs {}", xs.len(), ys.len()));
            }
            let mut n = 0;
            for (k, x) in xs {
                let y = ys
                    .get(k)
                    .ok_or_else(|| format!("{path}: missing key {k}"))?;
                n += count_f32_eq(x, y, &format!("{path}.{k}"))?;
            }
            Ok(n)
        }
        (Json::String(x), Json::String(y)) if x == y => Ok(0),
        (Json::Bool(x), Json::Bool(y)) if x == y => Ok(0),
        (Json::Null, Json::Null) => Ok(0),
        _ => Err(format!("{path}: structure mismatch {a} vs {b}")),
    }
}

fn datagen_style_states(n: usize, seed: u64) -> (kestrel_engine::db::CardDb, Vec<State>) {
    let db = common::load_sets();
    let load_deck = |db: &kestrel_engine::db::CardDb, f: &str| {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../decks")
            .join(f);
        db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
            .unwrap()
    };
    let pigs = load_deck(&db, "three-pigs.json");
    let arthur = load_deck(&db, "king-arthur.json");
    let pool = db.supported_locations();
    let mut states = Vec::with_capacity(n);
    let mut g = 0u64;
    while states.len() < n {
        let mut st = game::new_game(
            &db,
            &Setup {
                decks: [pigs.clone(), arthur.clone()],
                location_pool: pool.clone(),
                seed: seed.wrapping_add(g),
            },
        );
        game::mulligan(&db, &mut st, 0, 0);
        game::mulligan(&db, &mut st, 1, 0);
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (g + 1));
        while st.phase == Phase::Plan && states.len() < n {
            states.push(st.clone());
            let a = random_plan(&st, &db, 0, &mut rng);
            let b = random_plan(&st, &db, 1, &mut rng);
            game::resolve_round(&db, &mut st, [&a, &b]);
        }
        g += 1;
        assert!(g < 10_000, "could not collect {n} plan states");
    }
    (db, states)
}

fn assert_nets_bit_identical(verbose: &str, compact: &str, n_states: usize, seed: u64) {
    let vj: Json = serde_json::from_str(verbose).unwrap();
    let cj: Json = serde_json::from_str(compact).unwrap();
    let n = count_f32_eq(&vj, &cj, "$").expect("json f32 weights");
    assert!(n > 0, "expected some numeric weights");
    let db = common::load_sets();
    let a = ValueNet::from_json_with_db(verbose, Some(&db)).unwrap();
    let b = ValueNet::from_json_with_db(compact, Some(&db)).unwrap();
    assert_eq!(a.members.len(), b.members.len());
    let (db, states) = datagen_style_states(n_states, seed);
    let w = EvalWeights::default();
    assert!(states.len() >= n_states);
    for (i, st) in states.iter().enumerate() {
        for me in 0..2 {
            let va = leaf_value(st, &db, me, &w, Some(&a));
            let vb = leaf_value(st, &db, me, &w, Some(&b));
            assert_eq!(
                va.to_bits(),
                vb.to_bits(),
                "score state {i} me {me}: {va} vs {vb}"
            );
            let mut obs = Obs::default();
            encode_layout(st, &db, me, &a.vocab, &mut obs, a.layout_version);
            let _ = obs;
        }
    }
    eprintln!("compact_net: {n} json numbers, {n_states} positions × 2 seats, all f32 bits match");
}

#[test]
fn compact_fixture_weights_and_scores_bit_identical() {
    let w = 0.1f32;
    let verbose_w = format!("{:.17}", w);
    assert!(verbose_w.len() > 8, "{verbose_w}");
    let mut verbose = tiny_member(w);
    verbose["weights"]["layers"][0]["w"][0][0] =
        serde_json::from_str(&verbose_w).expect("17-digit json number");
    let compact = tiny_member(w);
    let ens_v = serde_json::json!({ "ensemble": [verbose.clone(), verbose] }).to_string();
    let ens_c = serde_json::json!({ "ensemble": [compact.clone(), compact] }).to_string();
    assert_nets_bit_identical(&ens_v, &ens_c, 64, 21);
}

#[test]
fn bundled_compact_matches_verbose_ensemble() {
    let verbose = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/sibD_dist-src.json");
    let verbose_legacy =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/ensemble-verbose.json");
    let compact = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../wasm/nets/strongest.json");
    let verbose = if verbose.is_file() {
        verbose
    } else {
        verbose_legacy
    };
    if !verbose.is_file() {
        eprintln!(
            "skip bundled compact proof: {} missing (git show 2ca5d7b:nets/sibD_dist.json)",
            verbose.display()
        );
        return;
    }
    let v = std::fs::read_to_string(&verbose).unwrap();
    let c = std::fs::read_to_string(&compact).unwrap();
    assert!(
        c.len() < v.len(),
        "compact {} should be smaller than verbose {}",
        c.len(),
        v.len()
    );
    assert!(!c.contains("\n  "), "bundled net should have no indent");
    assert_nets_bit_identical(&v, &c, 1000, 99);
}
