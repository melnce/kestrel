//! Value-net load + a hand-computed forward.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use kestrel_engine::bot::encode::{
    encode, encode_layout, in_dim, in_dim_for, layout_json, layout_json_for, set_trunk_in_dim,
    v3_inserted_x_cols, x_col_for_dense, Obs, DENSE_GLOBAL, DENSE_LEN, DENSE_LEN_V1, DENSE_LEN_V2,
    IDS_LEN, LAYOUT_VERSION, LAYOUT_VERSION_V1, LAYOUT_VERSION_V2, SLOT_DENSE,
};
use kestrel_engine::bot::features::FeatureLayout;
use kestrel_engine::bot::net::{logit_prob, sigmoid, ArchKind, ValueNet};
use kestrel_engine::bot::{
    evaluate, evaluate_weighted, leaf_value, EvalVersion, EvalWeights, PolicySpec,
};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::rng::Rng;
use kestrel_engine::sim::random_plan;
use kestrel_engine::state::{Phase, State};

fn zeros_matrix(rows: usize, cols: usize) -> Vec<Vec<f32>> {
    vec![vec![0.0; cols]; rows]
}

fn tiny_json(w1: Vec<Vec<f32>>, b1: Vec<f32>, emb_board: Vec<Vec<f32>>) -> String {
    tiny_json_layout(LAYOUT_VERSION, w1, b1, emb_board)
}

fn tiny_json_layout(
    layout: u32,
    w1: Vec<Vec<f32>>,
    b1: Vec<f32>,
    emb_board: Vec<Vec<f32>>,
) -> String {
    let e = 2usize;
    let inn = in_dim_for(e, layout);
    assert_eq!(w1.len(), 2);
    assert_eq!(w1[0].len(), inn);
    let mut emb0 = zeros_matrix(4, e);
    if !emb_board.is_empty() {
        emb0 = emb_board;
    }
    let z = zeros_matrix(4, e);
    serde_json::json!({
        "format_version": 1,
        "encoding": layout_json_for(layout),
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

fn tiny_residual_json(residual_base: Option<&str>) -> String {
    let e = 2usize;
    let inn = in_dim(e);
    let w1 = zeros_matrix(2, inn);
    let mut v: serde_json::Value =
        serde_json::from_str(&tiny_json(w1, vec![0.0, 0.0], Vec::new())).unwrap();
    v["residual"] = serde_json::json!(true);
    if let Some(base) = residual_base {
        v["residual_base"] = serde_json::json!(base);
    }
    v.to_string()
}

fn expand_w1_v2_to_v3(w2: &[Vec<f32>], e: usize) -> Vec<Vec<f32>> {
    let inn_v3 = in_dim_for(e, LAYOUT_VERSION);
    let inserted: std::collections::HashSet<usize> = v3_inserted_x_cols(e).into_iter().collect();
    w2.iter()
        .map(|row| {
            let mut out = vec![0.0f32; inn_v3];
            let mut src = 0usize;
            for dst in 0..inn_v3 {
                if inserted.contains(&dst) {
                    continue;
                }
                out[dst] = row[src];
                src += 1;
            }
            assert_eq!(src, row.len(), "v2 W1 width");
            out
        })
        .collect()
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
    let inn = in_dim_for(e, LAYOUT_VERSION_V1);
    let encoding = layout_json_for(LAYOUT_VERSION_V1);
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

#[test]
fn v2_net_still_loads() {
    let e = 2usize;
    let inn = in_dim_for(e, LAYOUT_VERSION_V2);
    let json = tiny_json_layout(
        LAYOUT_VERSION_V2,
        zeros_matrix(2, inn),
        vec![0.0, 0.0],
        Vec::new(),
    );
    let net = ValueNet::from_json(&json).unwrap();
    assert_eq!(net.layout_version, LAYOUT_VERSION_V2);
    assert_eq!(net.dense_len(), DENSE_LEN_V2);
    let got = net.forward(&Obs::default());
    assert!((got - 0.5).abs() < 1e-6);
}

#[test]
fn migrated_v2_v3_net_matches_on_encoded_state() {
    let e = 2usize;
    let inn_v2 = in_dim_for(e, LAYOUT_VERSION_V2);
    let mut w2 = zeros_matrix(2, inn_v2);
    for (c, col) in w2[0].iter_mut().enumerate() {
        *col = ((c % 13) as f32) * 0.05 - 0.3;
    }
    for (c, col) in w2[1].iter_mut().enumerate() {
        *col = ((c % 7) as f32) * 0.02;
    }
    let mut emb_board = zeros_matrix(4, e);
    emb_board[3] = vec![0.4, -0.2];
    let v2_json = tiny_json_layout(
        LAYOUT_VERSION_V2,
        w2.clone(),
        vec![0.1, -0.05],
        emb_board.clone(),
    );
    let w3 = expand_w1_v2_to_v3(&w2, e);
    let v3_json = tiny_json_layout(LAYOUT_VERSION, w3, vec![0.1, -0.05], emb_board);
    let net_v2 = ValueNet::from_json(&v2_json).unwrap();
    let net_v3 = ValueNet::from_json(&v3_json).unwrap();
    assert_eq!(net_v2.layout_version, LAYOUT_VERSION_V2);
    assert_eq!(net_v3.layout_version, LAYOUT_VERSION);

    let db = common::load_sets();
    let mut st = common::board(&db);
    let uid = common::into_hand(&mut st, 0, db.id("koschei").unwrap());
    st.hand_deltas.push((uid, 2, 2));
    common::put_named(&db, &mut st, 0, 0, 0, "musketeer");
    let opp_uid = common::into_hand(&mut st, 1, db.id("koschei").unwrap());
    st.hand_deltas.push((opp_uid, 3, 1));

    let mut obs2 = Obs::default();
    encode_layout(&st, &db, 0, &net_v2.vocab, &mut obs2, LAYOUT_VERSION_V2);
    let mut obs3 = Obs::default();
    encode(&st, &db, 0, &net_v3.vocab, &mut obs3);
    let p2 = net_v2.forward(&obs2);
    let p3 = net_v3.forward(&obs3);
    let diff = (p2 - p3).abs();
    assert!(
        diff <= 1e-5,
        "migrated v3 vs v2 max abs diff {diff} (p2={p2} p3={p3})"
    );
    // Empty obs must also match (all new dense cols are 0).
    let z2 = net_v2.forward(&Obs::default());
    let z3 = net_v3.forward(&Obs::default());
    assert!((z2 - z3).abs() <= 1e-5, "empty obs {z2} vs {z3}");
}

/// A residual net json without `residual_base` must use eval_v1 — the hand eval
/// that existed before the mana terms — so existing nets stay bit-identical.
#[test]
fn residual_net_missing_residual_base_is_eval_v1() {
    let missing = ValueNet::from_json(&tiny_residual_json(None)).unwrap();
    let explicit_v1 = ValueNet::from_json(&tiny_residual_json(Some("eval_v1"))).unwrap();
    let explicit_v2 = ValueNet::from_json(&tiny_residual_json(Some("eval_v2"))).unwrap();
    assert!(missing.residual);
    assert_eq!(missing.residual_base, EvalVersion::V1);
    assert_eq!(explicit_v1.residual_base, EvalVersion::V1);
    assert_eq!(explicit_v2.residual_base, EvalVersion::V2);

    let db = common::load_sets();
    let st = common::board(&db);
    let mut more_mana = st.clone();
    more_mana.players[0].max_mana += 1;
    let mut more_bonus = st.clone();
    more_bonus.players[0].bonus_next_round += 1;
    let states = [&st, &more_mana, &more_bonus];

    // Pass eval_v2 policy weights (current Default / matrix@mana=1). The residual
    // base must still be eval_v1 when the json omitted residual_base — that is
    // the pre-mana leaf, bit-identical to this PR's inference on old nets.
    let policy_v2 = EvalWeights::v2();
    for (i, s) in states.iter().enumerate() {
        let h_v1 = evaluate_weighted(s, &db, 0, &EvalWeights::v1());
        let want = missing.value_residual(s, &db, 0, h_v1);
        let got_missing = leaf_value(s, &db, 0, &policy_v2, Some(&missing));
        let got_explicit = leaf_value(s, &db, 0, &policy_v2, Some(&explicit_v1));
        assert_eq!(
            got_missing.to_bits(),
            want.to_bits(),
            "missing residual_base vs eval_v1 hand_eval state {i}"
        );
        assert_eq!(
            got_explicit.to_bits(),
            want.to_bits(),
            "explicit eval_v1 vs missing residual_base state {i}"
        );
        let h_v2 = evaluate_weighted(s, &db, 0, &EvalWeights::v2());
        assert_eq!(h_v2.to_bits(), evaluate(s, &db, 0).to_bits());
        let got_v2 = leaf_value(s, &db, 0, &policy_v2, Some(&explicit_v2));
        if h_v1.to_bits() != h_v2.to_bits() {
            assert_ne!(
                got_missing.to_bits(),
                got_v2.to_bits(),
                "eval_v2 residual must differ from missing-field (eval_v1) when mana terms fire state {i}"
            );
        }
    }
    assert_ne!(
        evaluate_weighted(&st, &db, 0, &EvalWeights::v1()).to_bits(),
        evaluate_weighted(&more_mana, &db, 0, &EvalWeights::v2()).to_bits(),
        "v1 vs v2 on +1 max_mana must differ so the residual_base pin is observable"
    );
}

#[test]
fn residual_base_unknown_is_refused() {
    let err = ValueNet::from_json(&tiny_residual_json(Some("eval_v99"))).unwrap_err();
    assert!(
        err.0.contains("residual_base"),
        "expected residual_base error, got {}",
        err.0
    );
}

fn tiny_set_json(phi_b2: Vec<f32>, psi_w0_00: f32, trunk_w1_00: f32) -> String {
    let e = 2usize;
    let u = 2usize;
    let l = 2usize;
    let h = 2usize;
    let hidden = 2usize;
    let inn = set_trunk_in_dim(e, l, h, LAYOUT_VERSION);
    let z4 = zeros_matrix(4, e);
    let phi0 = zeros_matrix(u, e + SLOT_DENSE);
    let mut phi1 = zeros_matrix(u, u);
    // unused: second-layer weights stay 0 so φ = relu(b2) when first layer is 0
    let _ = &mut phi1;
    let mut psi0 = zeros_matrix(l, 2 * u + e + 8);
    psi0[0][0] = psi_w0_00;
    let chi0 = zeros_matrix(h, e + 6);
    let omega0 = zeros_matrix(h, e + 3);
    let mut w1 = zeros_matrix(hidden, inn);
    w1[0][0] = trunk_w1_00;
    serde_json::json!({
        "format_version": 1,
        "encoding": layout_json(),
        "vocab": ["", "<unknown>", "<unrevealed>", "dummy"],
        "arch": {
            "kind": "set",
            "emb": e,
            "hidden": [hidden],
            "set_unit": u,
            "set_loc": l,
            "set_hand": h
        },
        "weights": {
            "emb_board": z4.clone(),
            "emb_loc": z4.clone(),
            "emb_hand": z4.clone(),
            "emb_deck": z4.clone(),
            "emb_own_gy": z4.clone(),
            "emb_opp_gy": z4.clone(),
            "emb_leg": z4,
            "phi": [
                { "w": phi0, "b": [0.0, 0.0] },
                { "w": phi1, "b": phi_b2 },
            ],
            "psi": [{ "w": psi0, "b": [0.0, 0.0] }],
            "chi": [{ "w": chi0, "b": [0.0, 0.0] }],
            "omega": [{ "w": omega0, "b": [0.0, 0.0] }],
            "layers": [
                { "w": w1, "b": [0.0, 0.0] },
                { "w": [[1.0, 0.0]], "b": [0.0] },
            ]
        },
        "meta": { "test": true }
    })
    .to_string()
}

fn tiny_set2_json(rho_b: Vec<f32>, psi_w_rho_sum0: f32, trunk_w1_00: f32) -> String {
    let e = 2usize;
    let u = 2usize;
    let l = 2usize;
    let h = 2usize;
    let p = 2usize;
    let hidden = 2usize;
    let inn = set_trunk_in_dim(e, l, h, LAYOUT_VERSION);
    let z4 = zeros_matrix(4, e);
    let phi0 = zeros_matrix(u, e + SLOT_DENSE);
    let phi1 = zeros_matrix(u, u);
    // ψ in: 4u + 2p + e + 8 = 8 + 4 + 2 + 8 = 22
    let mut psi0 = zeros_matrix(l, 4 * u + 2 * p + e + 8);
    psi0[0][4 * u] = psi_w_rho_sum0; // sum_ρ dim 0
    let rho0 = zeros_matrix(p, 2 * u);
    let chi0 = zeros_matrix(h, e + 6);
    let omega0 = zeros_matrix(h, e + 3);
    let mut w1 = zeros_matrix(hidden, inn);
    w1[0][0] = trunk_w1_00;
    serde_json::json!({
        "format_version": 1,
        "encoding": layout_json(),
        "vocab": ["", "<unknown>", "<unrevealed>", "dummy"],
        "arch": {
            "kind": "set2",
            "emb": e,
            "hidden": [hidden],
            "set_unit": u,
            "set_loc": l,
            "set_hand": h,
            "set_pair": p
        },
        "weights": {
            "emb_board": z4.clone(),
            "emb_loc": z4.clone(),
            "emb_hand": z4.clone(),
            "emb_deck": z4.clone(),
            "emb_own_gy": z4.clone(),
            "emb_opp_gy": z4.clone(),
            "emb_leg": z4,
            "phi": [
                { "w": phi0, "b": [0.0, 0.0] },
                { "w": phi1, "b": [0.0, 0.0] },
            ],
            "rho": [{ "w": rho0, "b": rho_b }],
            "psi": [{ "w": psi0, "b": [0.0, 0.0] }],
            "chi": [{ "w": chi0, "b": [0.0, 0.0] }],
            "omega": [{ "w": omega0, "b": [0.0, 0.0] }],
            "layers": [
                { "w": w1, "b": [0.0, 0.0] },
                { "w": [[1.0, 0.0]], "b": [0.0] },
            ]
        },
        "meta": { "test": true }
    })
    .to_string()
}

#[test]
fn set_empty_zero_net_is_half() {
    let json = tiny_set_json(vec![0.0, 0.0], 0.0, 0.0);
    let net = ValueNet::from_json(&json).unwrap();
    assert_eq!(net.kind, ArchKind::Set);
    let got = net.forward(&Obs::default());
    assert!((got - 0.5).abs() < 1e-6, "got {got}");
}

#[test]
fn set_forward_matches_hand_computed_shared_phi() {
    // φ = relu(b2) = [1, 0] on every board slot (empty included).
    // own+opp sums at loc 0 are 3 * [1,0] each. ψ_0[0] = relu(1 * 3) = 3
    // when psi_w[0][0] = 1. Trunk h1[0] = relu(1 * 3) = 3; logit = 3.
    let json = tiny_set_json(vec![1.0, 0.0], 1.0, 1.0);
    let net = ValueNet::from_json(&json).unwrap();
    let got = net.forward(&Obs::default());
    let want = sigmoid(3.0);
    assert!((got - want).abs() < 1e-5, "got {got} want {want}");
}

#[test]
fn set_kind_flat_still_loads_as_flat() {
    let e = 2usize;
    let inn = in_dim(e);
    let mut v: serde_json::Value =
        serde_json::from_str(&tiny_json(zeros_matrix(2, inn), vec![0.0, 0.0], Vec::new())).unwrap();
    v["arch"]["kind"] = serde_json::json!("flat");
    let net = ValueNet::from_json(&v.to_string()).unwrap();
    assert_eq!(net.kind, ArchKind::Flat);
    let got = net.forward(&Obs::default());
    assert!((got - 0.5).abs() < 1e-6);
}

#[test]
fn set2_empty_zero_net_is_half() {
    let json = tiny_set2_json(vec![0.0, 0.0], 0.0, 0.0);
    let net = ValueNet::from_json(&json).unwrap();
    assert_eq!(net.kind, ArchKind::Set2);
    let got = net.forward(&Obs::default());
    assert!((got - 0.5).abs() < 1e-6, "got {got}");
}

#[test]
fn set2_empty_rho_pairs_contribute() {
    // φ = 0; ρ = relu([1, 0]) on every pair (including empty-empty cache).
    // 9 pairs → sum_ρ[0] = 9. ψ attends to that; trunk logit = 9.
    let json = tiny_set2_json(vec![1.0, 0.0], 1.0, 1.0);
    let net = ValueNet::from_json(&json).unwrap();
    assert_eq!(net.kind, ArchKind::Set2);
    let got = net.forward(&Obs::default());
    let want = sigmoid(9.0);
    assert!((got - want).abs() < 1e-5, "got {got} want {want}");
}

#[test]
fn set2_python_export_logits_match() {
    let json = include_str!("fixtures/set2_export.json");
    let net = ValueNet::from_json(json).unwrap();
    assert_eq!(net.kind, ArchKind::Set2);
    let v: serde_json::Value = serde_json::from_str(json).unwrap();
    let empty_want = v["meta"]["empty_logit"].as_f64().unwrap() as f32;
    let empty_got = net.logit(&Obs::default());
    assert!(
        (empty_got - empty_want).abs() < 1e-4,
        "empty logit {empty_got} vs python {empty_want}"
    );
    for (i, row) in v["meta"]["rows"].as_array().unwrap().iter().enumerate() {
        let mut obs = Obs::default();
        for (j, x) in row["dense"].as_array().unwrap().iter().enumerate() {
            obs.dense[j] = x.as_f64().unwrap() as f32;
        }
        for (j, x) in row["ids"].as_array().unwrap().iter().enumerate() {
            obs.ids[j] = x.as_u64().unwrap() as u16;
        }
        let want = row["logit"].as_f64().unwrap() as f32;
        let got = net.logit(&obs);
        assert!(
            (got - want).abs() < 1e-4,
            "row {i} logit {got} vs python {want}"
        );
    }
}

#[test]
fn set_unknown_kind_is_refused() {
    let e = 2usize;
    let inn = in_dim(e);
    let mut v: serde_json::Value =
        serde_json::from_str(&tiny_json(zeros_matrix(2, inn), vec![0.0, 0.0], Vec::new())).unwrap();
    v["arch"]["kind"] = serde_json::json!("transformer");
    let err = ValueNet::from_json(&v.to_string()).unwrap_err();
    assert!(err.0.contains("arch.kind"), "{}", err.0);
}

#[test]
fn flat_net_without_kind_is_unchanged() {
    let e = 2usize;
    let inn = in_dim(e);
    let mut w1 = zeros_matrix(2, inn);
    let col = x_col_for_dense(DENSE_GLOBAL, e);
    w1[0][col] = 2.0;
    let json = tiny_json(w1, vec![0.0, 0.0], Vec::new());
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(parsed["arch"].get("kind").is_none());
    let net = ValueNet::from_json(&json).unwrap();
    assert_eq!(net.kind, ArchKind::Flat);
    let mut obs = Obs::default();
    obs.dense[DENSE_GLOBAL] = 0.5;
    let got = net.forward(&obs);
    let want = sigmoid(1.0);
    assert!((got - want).abs() < 1e-6, "got {got} want {want}");
}

fn ensemble_json(members: &[String]) -> String {
    let arr: Vec<serde_json::Value> = members
        .iter()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    serde_json::json!({ "ensemble": arr }).to_string()
}

fn perturb_output_bias(json: &str, delta: f32) -> String {
    let mut v: serde_json::Value = serde_json::from_str(json).unwrap();
    let last = v["weights"]["layers"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap();
    let b = last["b"].as_array_mut().unwrap();
    let x = b[0].as_f64().unwrap() as f32 + delta;
    b[0] = serde_json::json!(x);
    v.to_string()
}

fn member_logit(net: &ValueNet, st: &State, db: &kestrel_engine::db::CardDb, me: usize) -> f32 {
    let mut obs = Obs::default();
    encode_layout(st, db, me, &net.vocab, &mut obs, net.layout_version);
    let z = net.logit(&obs);
    if net.residual {
        z + logit_prob(evaluate_weighted(st, db, me, &net.residual_base.weights()))
    } else {
        z
    }
}

/// Planning-phase states from seeded random games, same shape as datagen's
/// per-round snapshots (mulligan, then `random_plan` / `resolve_round`).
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

#[test]
fn ensemble_of_one_matches_member_bit_identical() {
    let json = tiny_json(zeros_matrix(2, in_dim(2)), vec![0.0, 0.0], Vec::new());
    let single = ValueNet::from_json(&json).unwrap();
    let ens = ValueNet::from_json(&ensemble_json(&[json.clone()])).unwrap();
    assert_eq!(ens.members.len(), 1);
    let (db, states) = datagen_style_states(200, 11);
    let w = EvalWeights::default();
    assert!(states.len() >= 200);
    for (i, st) in states.iter().enumerate() {
        for me in 0..2 {
            let a = leaf_value(st, &db, me, &w, Some(&single));
            let b = leaf_value(st, &db, me, &w, Some(&ens));
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "ensemble of one vs member state {i} me {me}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn ensemble_of_same_net_twice_matches_within_1e6() {
    let json = tiny_json(zeros_matrix(2, in_dim(2)), vec![0.0, 0.0], Vec::new());
    let single = ValueNet::from_json(&json).unwrap();
    let ens = ValueNet::from_json(&ensemble_json(&[json.clone(), json])).unwrap();
    assert_eq!(ens.members.len(), 2);
    let (db, states) = datagen_style_states(200, 13);
    let w = EvalWeights::default();
    for (i, st) in states.iter().enumerate() {
        for me in 0..2 {
            let a = leaf_value(st, &db, me, &w, Some(&single));
            let b = leaf_value(st, &db, me, &w, Some(&ens));
            assert!(
                (a - b).abs() <= 1e-6,
                "two copies vs member state {i} me {me}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn ensemble_two_nets_is_sigmoid_mean_logits_including_mixed_residual() {
    let base = tiny_json(zeros_matrix(2, in_dim(2)), vec![0.0, 0.0], Vec::new());
    let biased = perturb_output_bias(&base, 0.75);
    let residual = tiny_residual_json(Some("eval_v2"));
    let a = ValueNet::from_json(&base).unwrap();
    let b = ValueNet::from_json(&biased).unwrap();
    let r = ValueNet::from_json(&residual).unwrap();
    assert!(!a.residual && !b.residual && r.residual);

    let ens_ab = ValueNet::from_json(&ensemble_json(&[base.clone(), biased])).unwrap();
    let ens_ar = ValueNet::from_json(&ensemble_json(&[base, residual])).unwrap();
    let (db, states) = datagen_style_states(80, 17);
    let w = EvalWeights::default();
    let mut saw_diff = false;
    for (i, st) in states.iter().enumerate() {
        for me in 0..2 {
            let z_a = member_logit(&a, st, &db, me);
            let z_b = member_logit(&b, st, &db, me);
            let z_r = member_logit(&r, st, &db, me);
            let want_ab = sigmoid(0.5 * (z_a + z_b));
            let want_ar = sigmoid(0.5 * (z_a + z_r));
            let got_ab = leaf_value(st, &db, me, &w, Some(&ens_ab));
            let got_ar = leaf_value(st, &db, me, &w, Some(&ens_ar));
            assert!(
                (got_ab - want_ab).abs() <= 1e-6,
                "ab state {i} me {me}: got {got_ab} want {want_ab}"
            );
            assert!(
                (got_ar - want_ar).abs() <= 1e-6,
                "residual+flat state {i} me {me}: got {got_ar} want {want_ar}"
            );
            if (z_a - z_b).abs() > 1e-4 || (z_a - z_r).abs() > 1e-4 {
                saw_diff = true;
            }
        }
    }
    assert!(
        saw_diff,
        "members must disagree on some state so the mean is observable"
    );
}

fn retarget_vocab(json: &str, vocab: &[&str]) -> String {
    let mut v: serde_json::Value = serde_json::from_str(json).unwrap();
    v["vocab"] = serde_json::json!(vocab);
    let n = vocab.len();
    let e = v["arch"]["emb"].as_u64().unwrap() as usize;
    let z = vec![vec![0.0f32; e]; n];
    for key in [
        "emb_board",
        "emb_loc",
        "emb_hand",
        "emb_deck",
        "emb_own_gy",
        "emb_opp_gy",
        "emb_leg",
        "emb_opp_deck",
    ] {
        if v["weights"].get(key).is_some() {
            v["weights"][key] = serde_json::json!(z.clone());
        }
    }
    v.to_string()
}

fn assert_ensemble_mean_bits(
    ens: &ValueNet,
    a: &ValueNet,
    b: &ValueNet,
    db: &kestrel_engine::db::CardDb,
    states: &[State],
    label: &str,
) {
    assert_eq!(ens.members.len(), 2, "{label}");
    let w = EvalWeights::default();
    assert!(
        states.len() >= 500,
        "{label}: need 500 positions, got {}",
        states.len()
    );
    let mut saw_diff = false;
    for (i, st) in states.iter().enumerate() {
        for me in 0..2 {
            let z_a = member_logit(a, st, db, me);
            let z_b = member_logit(b, st, db, me);
            let want = sigmoid(0.5 * (z_a + z_b));
            let got = leaf_value(st, db, me, &w, Some(ens));
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{label} state {i} me {me}: got {got} ({:#x}) want {want} ({:#x}) za={z_a} zb={z_b}",
                got.to_bits(),
                want.to_bits()
            );
            if (z_a - z_b).abs() > 1e-4 {
                saw_diff = true;
            }
        }
    }
    assert!(
        saw_diff,
        "{label}: members must disagree on some state so the mean is observable"
    );
}

#[test]
fn ensemble_leaf_score_matches_member_mean_bits_same_and_different_vocab() {
    let base = tiny_json(zeros_matrix(2, in_dim(2)), vec![0.0, 0.0], Vec::new());
    let biased = perturb_output_bias(&base, 0.75);
    let same = ValueNet::from_json(&ensemble_json(&[base.clone(), biased.clone()])).unwrap();
    let a = ValueNet::from_json(&base).unwrap();
    let b = ValueNet::from_json(&biased).unwrap();

    let va = retarget_vocab(&base, &["", "<unknown>", "<unrevealed>", "king-arthur"]);
    let vb = retarget_vocab(
        &perturb_output_bias(&base, -0.4),
        &["", "<unknown>", "<unrevealed>", "musketeer", "zz-extra"],
    );
    let diff = ValueNet::from_json(&ensemble_json(&[va.clone(), vb.clone()])).unwrap();
    let da = ValueNet::from_json(&va).unwrap();
    let db_net = ValueNet::from_json(&vb).unwrap();
    assert_ne!(da.vocab.strings, db_net.vocab.strings);

    let r1 = tiny_residual_json(Some("eval_v1"));
    let r2 = perturb_output_bias(&tiny_residual_json(Some("eval_v2")), 0.35);
    let mixed = ValueNet::from_json(&ensemble_json(&[r1.clone(), r2.clone()])).unwrap();
    let ra = ValueNet::from_json(&r1).unwrap();
    let rb = ValueNet::from_json(&r2).unwrap();
    assert_ne!(ra.residual_base, rb.residual_base);

    let r1b = perturb_output_bias(&tiny_residual_json(Some("eval_v1")), -0.5);
    let same_res = ValueNet::from_json(&ensemble_json(&[r1.clone(), r1b.clone()])).unwrap();
    let rb_same = ValueNet::from_json(&r1b).unwrap();
    assert_eq!(ra.residual_base, rb_same.residual_base);

    let (db, states) = datagen_style_states(500, 29);
    assert_ensemble_mean_bits(&same, &a, &b, &db, &states, "same-vocab flat");
    assert_ensemble_mean_bits(&diff, &da, &db_net, &db, &states, "different-vocab flat");
    assert_ensemble_mean_bits(&mixed, &ra, &rb, &db, &states, "mixed residual_base");
    assert_ensemble_mean_bits(
        &same_res,
        &ra,
        &rb_same,
        &db,
        &states,
        "same residual_base twice",
    );
}

#[test]
fn policy_spec_matrix_net_plus_paths_round_trip() {
    let s = "matrix-net:a.json+b.json@worlds=4";
    let p = PolicySpec::parse(s).expect(s);
    assert_eq!(p.to_string(), s);
    let p2 = PolicySpec::parse(&p.to_string()).expect("reparse");
    assert_eq!(p, p2);
}

#[test]
fn from_bytes_accepts_inline_ensemble_and_rejects_empty_and_nested() {
    let json = tiny_json(zeros_matrix(2, in_dim(2)), vec![0.0, 0.0], Vec::new());
    let ens = ensemble_json(&[json.clone(), json.clone()]);
    let net = ValueNet::from_bytes_with_db(ens.as_bytes(), None).unwrap();
    assert_eq!(net.members.len(), 2);

    let empty = serde_json::json!({ "ensemble": [] }).to_string();
    let err = ValueNet::from_bytes_with_db(empty.as_bytes(), None).unwrap_err();
    assert!(
        err.0.contains("empty") || err.0.contains("ensemble"),
        "empty ensemble error: {}",
        err.0
    );

    let member: serde_json::Value = serde_json::from_str(&json).unwrap();
    let nested = serde_json::json!({
        "ensemble": [{ "ensemble": [member] }]
    })
    .to_string();
    let err = ValueNet::from_bytes_with_db(nested.as_bytes(), None).unwrap_err();
    assert!(
        err.0.contains("nested") && (err.0.contains('0') || err.0.contains("member")),
        "nested ensemble error: {}",
        err.0
    );
}

#[test]
fn load_plus_paths_matches_inline_ensemble_and_names_bad_member() {
    let a_json = tiny_json(zeros_matrix(2, in_dim(2)), vec![0.0, 0.0], Vec::new());
    let b_json = perturb_output_bias(&a_json, 0.5);
    let dir = std::env::temp_dir().join(format!("kestrel-ens-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let pa = dir.join("a.json");
    let pb = dir.join("b.json");
    std::fs::write(&pa, &a_json).unwrap();
    std::fs::write(&pb, &b_json).unwrap();
    let joined = format!("{}+{}", pa.display(), pb.display());
    let from_plus = ValueNet::load_with_db(&joined, None).unwrap();
    let from_inline = ValueNet::from_json(&ensemble_json(&[a_json, b_json])).unwrap();
    assert_eq!(from_plus.members.len(), 2);
    assert_eq!(from_inline.members.len(), 2);
    let (db, states) = datagen_style_states(40, 19);
    let w = EvalWeights::default();
    for st in &states {
        let x = leaf_value(st, &db, 0, &w, Some(&from_plus));
        let y = leaf_value(st, &db, 0, &w, Some(&from_inline));
        assert!((x - y).abs() <= 1e-6, "{x} vs {y}");
    }
    let missing = dir.join("nope.json");
    let bad = format!("{}+{}", pa.display(), missing.display());
    let err = ValueNet::load_with_db(&bad, None).unwrap_err();
    assert!(
        err.0.contains('1') && err.0.contains("nope.json"),
        "member path/index in error: {}",
        err.0
    );
    let nested_path = dir.join("nested.json");
    std::fs::write(
        &nested_path,
        ensemble_json(&[tiny_json(
            zeros_matrix(2, in_dim(2)),
            vec![0.0, 0.0],
            Vec::new(),
        )]),
    )
    .unwrap();
    let nested_join = format!("{}+{}", pa.display(), nested_path.display());
    let err = ValueNet::load_with_db(&nested_join, None).unwrap_err();
    assert!(
        err.0.contains("nested") && err.0.contains('1'),
        "nested via + path: {}",
        err.0
    );
}

#[test]
fn ensemble_leaf_ns_per_eval() {
    let json = tiny_json(zeros_matrix(2, in_dim(2)), vec![0.0, 0.0], Vec::new());
    let n1 = ValueNet::from_json(&json).unwrap();
    let n2 = ValueNet::from_json(&ensemble_json(&[json.clone(), json.clone()])).unwrap();
    let n3 = ValueNet::from_json(&ensemble_json(&[json.clone(), json.clone(), json])).unwrap();
    let (db, states) = datagen_style_states(32, 23);
    let w = EvalWeights::default();
    let bench = |net: &ValueNet, label: &str| {
        let mut acc = 0.0f32;
        for st in &states {
            acc += leaf_value(st, &db, 0, &w, Some(net));
        }
        let iters = 2_000u32;
        let t = Instant::now();
        for _ in 0..iters {
            for st in &states {
                acc += leaf_value(st, &db, 0, &w, Some(net));
            }
        }
        let n = (iters as u64) * (states.len() as u64);
        let ns = t.elapsed().as_nanos() as f64 / n as f64;
        // Per-call median on one mid-game state (clock-granularity noisy; mean loop is the number).
        let st = &states[states.len() / 2];
        let mut times = Vec::with_capacity(2_000);
        for _ in 0..2_000 {
            let t = Instant::now();
            acc += leaf_value(st, &db, 0, &w, Some(net));
            times.push(t.elapsed().as_nanos() as u64);
        }
        times.sort_unstable();
        let med = times[times.len() / 2];
        println!(
            "ensemble leaf_value {label}: mean {ns:.1} ns/leaf over {n}  median {med} ns/leaf (checksum {acc})"
        );
        (ns, med)
    };
    let (m1, d1) = bench(&n1, "1 member");
    let (m2, d2) = bench(&n2, "2 members");
    let (m3, d3) = bench(&n3, "3 members");
    println!("ensemble leaf_value summary  mean_ns 1={m1:.1} 2={m2:.1} 3={m3:.1}  median_ns 1={d1} 2={d2} 3={d3}");
}

fn netcheck_cmd() -> std::process::Command {
    let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_netcheck"));
    c.current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".."));
    c
}

#[test]
fn netcheck_skips_ensemble_and_still_checks_a_single_net() {
    let json = tiny_json(zeros_matrix(2, in_dim(2)), vec![0.0, 0.0], Vec::new());
    let dir = std::env::temp_dir().join(format!("kestrel-netcheck-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let single_path = dir.join("single.json");
    let ens_path = dir.join("ens.json");
    std::fs::write(&single_path, &json).unwrap();
    std::fs::write(&ens_path, ensemble_json(&[json.clone(), json])).unwrap();

    let ens_out = netcheck_cmd()
        .args([
            "--net",
            ens_path.to_str().unwrap(),
            "--data",
            dir.to_str().unwrap(),
            "--rows",
            "1",
        ])
        .output()
        .unwrap();
    let ens_err = String::from_utf8_lossy(&ens_out.stderr);
    let ens_stdout = String::from_utf8_lossy(&ens_out.stdout);
    assert!(
        ens_out.status.success(),
        "netcheck ensemble should skip, not fail\nstdout:{ens_stdout}\nstderr:{ens_err}"
    );
    assert!(
        ens_err.to_ascii_lowercase().contains("ensemble"),
        "netcheck should say ensemble: {ens_err}"
    );

    let single_out = netcheck_cmd()
        .args([
            "--net",
            single_path.to_str().unwrap(),
            "--data",
            dir.to_str().unwrap(),
            "--rows",
            "1",
        ])
        .output()
        .unwrap();
    assert!(
        !single_out.status.success(),
        "single-net netcheck with empty data dir should still fail as before"
    );
}
