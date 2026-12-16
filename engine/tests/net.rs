//! Value-net load + a hand-computed forward.

mod common;

use kestrel_engine::bot::encode::{
    encode, in_dim, in_dim_globals, layout_json, x_col_for_dense, Obs, DENSE_GLOBAL, DENSE_LEN,
    DENSE_LEN_V1, GLOBAL_DENSE_V1, IDS_LEN, LAYOUT_VERSION_V1,
};
use kestrel_engine::bot::features::FeatureLayout;
use kestrel_engine::bot::net::{sigmoid, ValueNet};

fn zeros_matrix(rows: usize, cols: usize) -> Vec<Vec<f32>> {
    vec![vec![0.0; cols]; rows]
}

fn tiny_json(w1: Vec<Vec<f32>>, b1: Vec<f32>, emb_board: Vec<Vec<f32>>) -> String {
    let e = 2usize;
    let inn = in_dim(e);
    assert_eq!(w1.len(), 2);
    assert_eq!(w1[0].len(), inn);
    let mut emb0 = zeros_matrix(4, e);
    if !emb_board.is_empty() {
        emb0 = emb_board;
    }
    let z = zeros_matrix(4, e);
    serde_json::json!({
        "format_version": 1,
        "encoding": layout_json(),
        "vocab": ["", "<unknown>", "<unrevealed>", "dummy"],
        "arch": { "emb": e, "hidden": [2] },
        "weights": {
            "emb_board": emb0,
            "emb_loc": z.clone(),
            "emb_hand": z.clone(),
            "emb_deck": z.clone(),
            "emb_own_gy": z.clone(),
            "emb_opp_gy": z.clone(),
            "emb_leg": z,
            "layers": [
                { "w": w1, "b": b1 },
                { "w": [[1.0, 0.0]], "b": [0.0] },
            ]
        },
        "meta": { "test": true }
    })
    .to_string()
}

#[test]
fn forward_matches_hand_computed_dense_path() {
    let e = 2usize;
    let inn = in_dim(e);
    let mut w1 = zeros_matrix(2, inn);
    let col = x_col_for_dense(DENSE_GLOBAL, e);
    w1[0][col] = 2.0;
    let json = tiny_json(w1, vec![0.0, 0.0], Vec::new());
    let net = ValueNet::from_json(&json).unwrap();
    let net_b = ValueNet::from_bytes(json.as_bytes()).unwrap();
    let mut obs = Obs::default();
    obs.dense[DENSE_GLOBAL] = 0.5; // round 10 / 20
    let got = net.forward(&obs);
    let got_b = net_b.forward(&obs);
    // h0 = relu(2 * 0.5) = 1; logit = 1; sigmoid(1)
    let want = sigmoid(1.0);
    assert!(
        (got - want).abs() < 1e-6,
        "got {got} want {want} sigmoid(1)={}",
        1.0 / (1.0 + (-1.0f32).exp())
    );
    assert!(
        (got_b - got).abs() < 1e-6,
        "from_bytes {got_b} vs from_json {got}"
    );
}

#[test]
fn forward_matches_hand_computed_embedding_path() {
    let e = 2usize;
    let inn = in_dim(e);
    let mut w1 = zeros_matrix(2, inn);
    w1[0][0] = 1.0; // board slot 0, emb dim 0
    let mut emb_board = zeros_matrix(4, e);
    emb_board[3] = vec![1.0, 0.0];
    let net = ValueNet::from_json(&tiny_json(w1, vec![0.0, 0.0], emb_board)).unwrap();
    let mut obs = Obs::default();
    obs.ids[0] = 3;
    let got = net.forward(&obs);
    let want = sigmoid(1.0);
    assert!((got - want).abs() < 1e-6, "got {got} want {want}");
}

#[test]
fn bag_padding_is_skipped() {
    let e = 2usize;
    let inn = in_dim(e);
    let w1 = zeros_matrix(2, inn);
    let mut emb_board = zeros_matrix(4, e);
    // If empty-id embedding were added for bags, a non-zero emb[0] would show up.
    emb_board[0] = vec![5.0, 5.0];
    let net = ValueNet::from_json(&tiny_json(w1, vec![0.0, 0.0], emb_board)).unwrap();
    let obs = Obs::default(); // all ids 0
    let got = net.forward(&obs);
    assert!(
        (got - 0.5).abs() < 1e-6,
        "empty obs should be sigmoid(0)=0.5, got {got}"
    );
}

#[test]
fn load_refuses_layout_mismatch() {
    let mut v = serde_json::json!({
        "format_version": 1,
        "encoding": layout_json(),
        "vocab": ["", "<unknown>", "<unrevealed>"],
        "arch": { "emb": 2, "hidden": [2] },
        "weights": {},
        "meta": {}
    });
    v["encoding"]["dense_len"] = serde_json::json!(DENSE_LEN + 1);
    let err = ValueNet::from_json(&v.to_string()).unwrap_err();
    assert!(
        err.0.contains("dense"),
        "expected dense-len error, got {}",
        err.0
    );
    let mut v = serde_json::json!({
        "format_version": 1,
        "encoding": layout_json(),
        "vocab": ["", "<unknown>", "<unrevealed>"],
        "arch": { "emb": 2, "hidden": [2] },
        "weights": {},
        "meta": {}
    });
    v["encoding"]["layout_version"] = serde_json::json!(99);
    let err = ValueNet::from_json(&v.to_string()).unwrap_err();
    assert!(err.0.contains("layout_version"), "{}", err.0);
    let _ = IDS_LEN;
}

#[test]
fn two_hidden_layers_run() {
    let e = 2usize;
    let inn = in_dim(e);
    let json = serde_json::json!({
        "format_version": 1,
        "encoding": layout_json(),
        "vocab": ["", "<unknown>", "<unrevealed>"],
        "arch": { "emb": e, "hidden": [3, 2] },
        "weights": {
            "emb_board": zeros_matrix(3, e),
            "emb_loc": zeros_matrix(3, e),
            "emb_hand": zeros_matrix(3, e),
            "emb_deck": zeros_matrix(3, e),
            "emb_own_gy": zeros_matrix(3, e),
            "emb_opp_gy": zeros_matrix(3, e),
            "emb_leg": zeros_matrix(3, e),
            "layers": [
                { "w": zeros_matrix(3, inn), "b": [0.0, 0.0, 0.0] },
                { "w": zeros_matrix(2, 3), "b": [0.1, -0.2] },
                { "w": [[0.5, -1.0]], "b": [0.0] },
            ]
        },
        "meta": {}
    });
    let net = ValueNet::from_json(&json.to_string()).unwrap();
    // h1 = relu(0)=0; h2 = relu([0.1, -0.2]) = [0.1, 0]; logit = 0.5*0.1 = 0.05
    let got = net.forward(&Obs::default());
    let want = sigmoid(0.05);
    assert!((got - want).abs() < 1e-5, "got {got} want {want}");
}

#[test]
fn v1_net_still_loads() {
    let e = 2usize;
    let inn = in_dim_globals(e, GLOBAL_DENSE_V1);
    let mut encoding = layout_json();
    encoding["layout_version"] = serde_json::json!(LAYOUT_VERSION_V1);
    encoding["dense_len"] = serde_json::json!(DENSE_LEN_V1);
    encoding["global_dense"] = serde_json::json!(GLOBAL_DENSE_V1);
    let json = serde_json::json!({
        "format_version": 1,
        "encoding": encoding,
        "vocab": ["", "<unknown>", "<unrevealed>"],
        "arch": { "emb": e, "hidden": [2] },
        "weights": {
            "emb_board": zeros_matrix(3, e),
            "emb_loc": zeros_matrix(3, e),
            "emb_hand": zeros_matrix(3, e),
            "emb_deck": zeros_matrix(3, e),
            "emb_own_gy": zeros_matrix(3, e),
            "emb_opp_gy": zeros_matrix(3, e),
            "emb_leg": zeros_matrix(3, e),
            "layers": [
                { "w": zeros_matrix(2, inn), "b": [0.0, 0.0] },
                { "w": [[1.0, 0.0]], "b": [0.0] },
            ]
        },
        "meta": {}
    });
    let net = ValueNet::from_json(&json.to_string()).unwrap();
    assert_eq!(net.layout_version, LAYOUT_VERSION_V1);
    assert_eq!(net.dense_len(), DENSE_LEN_V1);
    let got = net.forward(&Obs::default());
    assert!((got - 0.5).abs() < 1e-6);
}

#[test]
fn v2_unseen_card_uses_features() {
    let db = common::load_sets();
    let layout = FeatureLayout::from_db(&db);
    let death_i = layout
        .card_names
        .iter()
        .position(|n| n == "trig_death")
        .unwrap();
    let e = 2usize;
    let inn = in_dim(e);
    let mut w1 = zeros_matrix(2, inn);
    w1[0][0] = 1.0; // board slot 0, emb dim 0
    let mut wf = zeros_matrix(e, layout.f_card());
    wf[0][death_i] = 3.0;
    let z4 = zeros_matrix(4, e);
    let json = serde_json::json!({
        "format_version": 1,
        "encoding": layout_json(),
        "vocab": ["", "<unknown>", "<unrevealed>", "dummy"],
        "arch": { "emb": e, "hidden": [2], "f_card": layout.f_card(), "f_loc": layout.f_loc() },
        "features": { "card": layout.card_names, "loc": layout.loc_names },
        "weights": {
            "emb_board": z4.clone(),
            "emb_loc": z4.clone(),
            "emb_hand": z4.clone(),
            "emb_deck": z4.clone(),
            "emb_own_gy": z4.clone(),
            "emb_opp_gy": z4.clone(),
            "emb_leg": z4,
            "W_f_card": wf,
            "W_f_loc": zeros_matrix(e, layout.f_loc()),
            "layers": [
                { "w": w1, "b": [0.0, 0.0] },
                { "w": [[1.0, 0.0]], "b": [0.0] },
            ]
        },
        "meta": {}
    });
    let err = ValueNet::from_json(&json.to_string()).unwrap_err();
    assert!(
        err.0.contains("card db") || err.0.contains("W_f"),
        "v2 W_f without db should refuse, got {}",
        err.0
    );
    let net = ValueNet::from_json_with_db(&json.to_string(), Some(&db)).unwrap();
    let mut st = common::board(&db);
    common::put_named(&db, &mut st, 0, 0, 0, "baby-bear");
    let mut obs_death = Obs::default();
    encode(&st, &db, 0, &net.vocab, &mut obs_death);
    let v_death = net.forward(&obs_death);
    common::put_named(&db, &mut st, 0, 0, 0, "musketeer");
    let mut obs_plain = Obs::default();
    encode(&st, &db, 0, &net.vocab, &mut obs_plain);
    let v_plain = net.forward(&obs_plain);
    assert!(
        (v_death - v_plain).abs() > 1e-4,
        "unseen Baby Bear (death) should differ from unseen Musketeer via W_f; death={v_death} plain={v_plain}"
    );
    assert_ne!(obs_death.ids[0], 0);
    let _ = DENSE_LEN;
    let _ = DENSE_GLOBAL;
}
