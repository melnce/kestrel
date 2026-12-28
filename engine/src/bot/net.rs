//! Hand-rolled value-net inference. No extra crates.
//! `from_json` / `from_bytes` are wasm-safe; `load` reads the filesystem.
//!
//! At load, embeddings are folded into the first layer so `value` is a sum of
//! row lookups plus `dense × W1_dense`, then the remaining MLP.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value as Json;

use crate::bot::encode::{
    dense_global_for, dense_len_for, encode_layout, global_dense_for, hand_dense_for, id_deck_for,
    id_leg_for, id_opp_deck_for, id_opp_gy_for, id_own_gy_for, ids_len_for, in_dim_for,
    layout_json_for, n_bags_for, n_opp_hand_for, n_slots_for, opp_hand_dense_for, set_trunk_in_dim,
    x_col_bag_for, x_col_for_dense_for, x_col_slot_emb_for, Obs, Vocab, DENSE_HAND, DENSE_LOC,
    DENSE_OPP_HAND, ID_HAND, ID_LOC, ID_OPP_HAND, LAYOUT_VERSION, LAYOUT_VERSION_V1,
    LAYOUT_VERSION_V2, LAYOUT_VERSION_V4, LOC_DENSE, N_BAGS, N_BOARD, N_DECK, N_GY, N_HAND, N_LEG,
    N_LOC, SLOT_DENSE, VOCAB_EMPTY, VOCAB_EMPTY_STR, VOCAB_UNKNOWN_STR, VOCAB_UNREVEALED_STR,
};
use crate::bot::eval::EvalVersion;
use crate::bot::features::{map_features_by_name, FeatureLayout};
use crate::db::CardDb;
use crate::state::State;

const FORMAT_VERSION: u32 = 1;

/// Spaces per location on one side. Board is me then opponent, location-major.
const SPACES_PER_LOC: usize = N_BOARD / (2 * N_LOC);

/// Compile-time scratch caps for the set forward. Larger nets are refused at load.
const MAX_SET_UNIT: usize = 64;
const MAX_SET_LOC: usize = 128;
const MAX_SET_HAND: usize = 64;
const MAX_SET_PAIR: usize = 64;
const MAX_SET_HIDDEN: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchKind {
    Flat,
    Set,
    Set2,
}

/// Folded set-architecture tables.
/// Empty slots (empty-id embedding, all-zero dense) reuse load-time φ / χ / ω
/// outputs so the MLPs are not re-run; occupied slots still run the encoders.
#[derive(Clone)]
struct SetArch {
    unit: usize,
    loc: usize,
    hand: usize,
    has_opp: bool,
    /// Layout 4: opponent hand runs through χ (same 6 dense fields). No ω.
    opp_uses_chi: bool,
    hand_dense: usize,
    opp_hand_dense: usize,
    dense_global: usize,
    /// φ of an empty board slot (vid 0, zero dense). Length `unit`.
    empty_phi: Vec<f32>,
    /// χ of an empty hand slot (vid 0, zero dense). Length `hand`.
    empty_chi: Vec<f32>,
    /// ω of an empty opp-hand slot. Length `hand` when `has_opp`, else empty.
    empty_omega: Vec<f32>,
    /// set2: ρ width. 0 for `ArchKind::Set`.
    pair: usize,
    /// set2: ρ of two empty φ vectors. Length `pair`.
    empty_rho: Vec<f32>,
    /// Feature-major `U * P` for the own half of ρ. Empty for set.
    rho_own_t: Vec<f32>,
    rho_opp_t: Vec<f32>,
    rho_b: Vec<f32>,
    /// Feature-major `U * L` for max-own / max-opp slices of ψ. Empty for set.
    psi_own_max_t: Vec<f32>,
    psi_opp_max_t: Vec<f32>,
    /// Feature-major `P * L` for sum-ρ / max-ρ slices of ψ. Empty for set.
    psi_rho_sum_t: Vec<f32>,
    psi_rho_max_t: Vec<f32>,
    /// `V * U`. Includes φ first-layer bias + folded board embedding.
    phi_id: Vec<f32>,
    /// Feature-major `SLOT_DENSE * U`.
    phi_dense: Vec<f32>,
    /// `[U, U]` row-major. Kept for the test-only reference forward.
    #[allow(dead_code)]
    phi_w2: Vec<f32>,
    /// Feature-major `phi_w2`: `t[j * U + o] = phi_w2[o * U + j]`.
    phi_w2_t: Vec<f32>,
    phi_b2: Vec<f32>,
    /// `V * L`. Includes ψ bias + folded location embedding.
    psi_id: Vec<f32>,
    /// `[L, U]` row-major, own-φ slice of ψ. Kept for the test-only reference.
    #[allow(dead_code)]
    psi_own: Vec<f32>,
    #[allow(dead_code)]
    psi_opp: Vec<f32>,
    /// Feature-major `psi_own` / `psi_opp`.
    psi_own_t: Vec<f32>,
    psi_opp_t: Vec<f32>,
    /// Feature-major `LOC_DENSE * L`.
    psi_dense: Vec<f32>,
    /// `V * H`. Includes χ bias + folded hand embedding.
    chi_id: Vec<f32>,
    /// Feature-major `hand_dense * H`.
    chi_dense: Vec<f32>,
    omega_id: Vec<f32>,
    omega_dense: Vec<f32>,
    /// Trunk first layer: location block, feature-major `(3 * L) * h1`.
    loc_w: Vec<f32>,
    hand_sum_w: Vec<f32>,
    hand_max_w: Vec<f32>,
    opp_sum_w: Vec<f32>,
    opp_max_w: Vec<f32>,
    /// `(N_BAGS * V) * h1`. Id 0 skipped at eval.
    bag_table: Vec<f32>,
    /// Feature-major `G * h1`.
    global_w: Vec<f32>,
    b1: Vec<f32>,
    /// Row-major rest weights. Kept for the test-only reference forward.
    #[allow(dead_code)]
    rest_w: Vec<Vec<f32>>,
    /// Feature-major rest weights: `rest_w_t[i][j * out + o] = rest_w[i][o * in + j]`.
    rest_w_t: Vec<Vec<f32>>,
    rest_b: Vec<Vec<f32>>,
    rest_out: Vec<usize>,
    h1: usize,
}

#[derive(Debug)]
pub struct NetError(pub String);

impl std::fmt::Display for NetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for NetError {}

impl From<String> for NetError {
    fn from(s: String) -> Self {
        NetError(s)
    }
}

impl From<&str> for NetError {
    fn from(s: &str) -> Self {
        NetError(s.to_string())
    }
}

/// P(me wins) in `(0, 1)`. Draw is trained as 0.5.
///
/// When [`Self::members`] is non-empty this is an ensemble: [`Self::leaf_score`]
/// is `sigmoid(mean of member logits)`. A single net has `members` empty and
/// takes the same residual / `value` path as before (bit-identical).
#[derive(Clone)]
pub struct ValueNet {
    pub vocab: Vocab,
    pub emb: usize,
    pub hidden: Vec<usize>,
    pub layout_version: u32,
    /// When true, inference logit is `net(x) + logit(hand_eval)`.
    pub residual: bool,
    /// Eval version used as `hand_eval` for a residual net. Missing json field
    /// is [`EvalVersion::V1`] so existing nets stay pinned to the pre-mana eval.
    pub residual_base: EvalVersion,
    pub kind: ArchKind,
    set: Option<Box<SetArch>>,
    /// Folded first-layer contribution of each vocab id at each board/loc/hand slot.
    /// Index: `(slot * V + vid) * H1 + h`.
    slot_table: Vec<f32>,
    /// Folded first-layer contribution of each vocab id in each bag zone.
    /// Index: `(zone * V + vid) * H1 + h`. Id 0 is skipped at eval (padding).
    bag_table: Vec<f32>,
    /// Feature-major: `dense_w[j * h1 + h]` for `j` in `0..dense_len`.
    dense_w: Vec<f32>,
    b1: Vec<f32>,
    /// Remaining layers after the folded first: each `(w, b)` with `w` as `[out, in]` row-major.
    rest_w: Vec<Vec<f32>>,
    rest_b: Vec<Vec<f32>>,
    rest_out: Vec<usize>,
    pub meta: Json,
    vocab_n: usize,
    h1: usize,
    dense_len: usize,
    ids_len: usize,
    n_slots: usize,
    id_deck: usize,
    id_opp_deck: Option<usize>,
    id_own_gy: usize,
    id_opp_gy: usize,
    id_leg: usize,
    /// Ensemble members. Empty for a single net.
    pub members: Vec<ValueNet>,
    /// For ensemble member `i`: true when that member can reuse member `i-1`'s
    /// encoded `Obs` (same `layout_version` and `vocab.strings`). Decided at
    /// load so `leaf_score` does not compare vocab string lists on every leaf.
    /// Empty for a single net. `reuse_obs[0]` is always false.
    reuse_obs: Vec<bool>,
}

impl std::fmt::Debug for ValueNet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValueNet")
            .field("emb", &self.emb)
            .field("hidden", &self.hidden)
            .field("vocab_n", &self.vocab_n)
            .field("kind", &self.kind)
            .field("residual", &self.residual)
            .field("residual_base", &self.residual_base)
            .field("members", &self.members.len())
            .finish()
    }
}

impl ValueNet {
    pub fn from_json(text: &str) -> Result<Self, NetError> {
        Self::from_json_with_db(text, None)
    }

    pub fn from_json_with_db(text: &str, db: Option<&CardDb>) -> Result<Self, NetError> {
        let v: Json = serde_json::from_str(text).map_err(|e| format!("net.json: {e}"))?;
        Self::from_value(&v, db)
    }

    /// Load from UTF-8 JSON bytes (wasm-safe; no filesystem).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        Self::from_bytes_with_db(bytes, None)
    }

    pub fn from_bytes_with_db(bytes: &[u8], db: Option<&CardDb>) -> Result<Self, NetError> {
        let text = std::str::from_utf8(bytes).map_err(|e| format!("net.json utf-8: {e}"))?;
        Self::from_json_with_db(text, db)
    }

    fn from_ensemble_value(ens: &Json, db: Option<&CardDb>) -> Result<Self, NetError> {
        let arr = ens
            .as_array()
            .ok_or_else(|| NetError("ensemble must be an array".into()))?;
        if arr.is_empty() {
            return Err("empty ensemble".into());
        }
        let mut members = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            if item.get("ensemble").is_some() {
                return Err(format!("nested ensemble at member {i}").into());
            }
            let m = Self::from_value(item, db)
                .map_err(|e| NetError(format!("ensemble member {i}: {e}")))?;
            if !m.members.is_empty() {
                return Err(format!("nested ensemble at member {i}").into());
            }
            members.push(m);
        }
        Self::from_members(members)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, NetError> {
        Self::load_with_db(path, None)
    }

    pub fn load_with_db(path: impl AsRef<Path>, db: Option<&CardDb>) -> Result<Self, NetError> {
        let path = path.as_ref();
        let s = path.to_string_lossy();
        if s.contains('+') {
            let parts: Vec<&str> = s.split('+').collect();
            let mut members = Vec::with_capacity(parts.len());
            for (i, p) in parts.iter().enumerate() {
                if p.is_empty() {
                    return Err(format!("ensemble member {i}: empty path").into());
                }
                let m = Self::load_one_file(Path::new(p), db)
                    .map_err(|e| NetError(format!("ensemble member {i} ({p}): {e}")))?;
                if !m.members.is_empty() {
                    return Err(format!("nested ensemble at member {i} ({p})").into());
                }
                members.push(m);
            }
            return Self::from_members(members);
        }
        Self::load_one_file(path, db)
    }

    fn load_one_file(path: &Path, db: Option<&CardDb>) -> Result<Self, NetError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        Self::from_json_with_db(&text, db)
    }

    /// Wrap loaded member nets. Rejects an empty list or a nested ensemble.
    pub fn from_members(members: Vec<ValueNet>) -> Result<Self, NetError> {
        if members.is_empty() {
            return Err("empty ensemble".into());
        }
        for (i, m) in members.iter().enumerate() {
            if !m.members.is_empty() {
                return Err(format!("nested ensemble at member {i}").into());
            }
        }
        let reuse_obs: Vec<bool> = members
            .iter()
            .enumerate()
            .map(|(i, m)| {
                i > 0
                    && m.layout_version == members[i - 1].layout_version
                    && m.vocab.strings == members[i - 1].vocab.strings
            })
            .collect();
        let mut ens = members[0].clone();
        ens.reuse_obs = reuse_obs;
        ens.members = members;
        Ok(ens)
    }

    pub fn is_ensemble(&self) -> bool {
        !self.members.is_empty()
    }

    pub fn from_arc_load(path: impl AsRef<Path>) -> Result<Arc<Self>, NetError> {
        Ok(Arc::new(Self::load(path)?))
    }

    pub fn from_arc_load_db(
        path: impl AsRef<Path>,
        db: Option<&CardDb>,
    ) -> Result<Arc<Self>, NetError> {
        Ok(Arc::new(Self::load_with_db(path, db)?))
    }

    fn from_value(v: &Json, db: Option<&CardDb>) -> Result<Self, NetError> {
        if let Some(ens) = v.get("ensemble") {
            return Self::from_ensemble_value(ens, db);
        }
        let format = as_u32(v.get("format_version"), "format_version")?;
        if format != FORMAT_VERSION {
            return Err(format!("net format_version {format}, compiled {FORMAT_VERSION}").into());
        }
        let enc = v
            .get("encoding")
            .ok_or_else(|| NetError("net.json missing encoding".into()))?;
        let layout = as_u32(enc.get("layout_version"), "encoding.layout_version")?;
        if layout != LAYOUT_VERSION_V1
            && layout != LAYOUT_VERSION_V2
            && layout != LAYOUT_VERSION
            && layout != LAYOUT_VERSION_V4
        {
            return Err(format!(
                "net encoding layout_version {layout}, compiled {LAYOUT_VERSION} (v1, v2, and v4 nets still load)"
            )
            .into());
        }
        let expect_dense = dense_len_for(layout);
        let expect_ids = ids_len_for(layout);
        let dense_len = as_usize(enc.get("dense_len"), "encoding.dense_len")?;
        let ids_len = as_usize(enc.get("ids_len"), "encoding.ids_len")?;
        if dense_len != expect_dense || ids_len != expect_ids {
            return Err(format!(
                "net encoding lengths dense={dense_len} ids={ids_len}, compiled dense={expect_dense} ids={expect_ids} for layout {layout}"
            )
            .into());
        }
        let compiled = layout_json_for(layout);
        for key in [
            "n_board",
            "n_loc",
            "n_hand",
            "n_deck",
            "n_gy",
            "slot_dense",
            "loc_dense",
            "hand_dense",
        ] {
            if let (Some(a), Some(b)) = (enc.get(key), compiled.get(key)) {
                if a != b {
                    return Err(
                        format!("net encoding.{key}={a} does not match compiled {b}").into(),
                    );
                }
            }
        }

        let vocab_arr = v
            .get("vocab")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("net.json missing vocab".into()))?;
        let strings: Vec<String> = vocab_arr
            .iter()
            .map(|x| {
                x.as_str()
                    .map(|s| s.to_string())
                    .ok_or_else(|| NetError("vocab entry is not a string".into()))
            })
            .collect::<Result<_, _>>()?;
        if strings.len() < 3 {
            return Err("vocab must have at least empty/unknown/unrevealed".into());
        }
        let trained_vocab = Vocab::from_strings(strings);
        let trained_n = trained_vocab.len();

        let arch = v
            .get("arch")
            .ok_or_else(|| NetError("net.json missing arch".into()))?;
        let emb = as_usize(arch.get("emb"), "arch.emb")?;
        if emb == 0 {
            return Err("arch.emb must be > 0".into());
        }
        let hidden: Vec<usize> = arch
            .get("hidden")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("arch.hidden must be an array".into()))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| NetError("arch.hidden entry".into()))
            })
            .collect::<Result<_, _>>()?;
        if hidden.is_empty() {
            return Err("arch.hidden must have at least one layer".into());
        }
        let kind = parse_arch_kind(arch)?;
        if layout == LAYOUT_VERSION_V4 && kind != ArchKind::Set {
            return Err(
                "layout 4 (full view) requires arch.kind set (flat and set2 are refused)".into(),
            );
        }
        let residual = v
            .get("residual")
            .and_then(|x| x.as_bool())
            .or_else(|| arch.get("residual").and_then(|x| x.as_bool()))
            .unwrap_or(false);
        let residual_base = match v.get("residual_base").or_else(|| arch.get("residual_base")) {
            None => EvalVersion::V1,
            Some(x) => {
                let s = x
                    .as_str()
                    .ok_or_else(|| NetError("residual_base must be a string".into()))?;
                EvalVersion::parse(s)?
            }
        };

        let weights = v
            .get("weights")
            .ok_or_else(|| NetError("net.json missing weights".into()))?;
        let mut emb_names: Vec<&str> = vec!["emb_board", "emb_loc", "emb_hand", "emb_deck"];
        if layout >= LAYOUT_VERSION_V4 {
            emb_names.push("emb_opp_deck");
        }
        emb_names.extend(["emb_own_gy", "emb_opp_gy", "emb_leg"]);
        let mut emb_tables: Vec<Vec<f32>> = Vec::with_capacity(emb_names.len());
        for name in &emb_names {
            let t = matrix(
                weights.get(name),
                &format!("weights.{name}"),
                trained_n,
                emb,
            )?;
            emb_tables.push(t);
        }

        let (wf_card, card_feat_names, wf_loc, loc_feat_names) =
            parse_feature_proj(weights, v, emb)?;
        if (wf_card.is_some() || wf_loc.is_some()) && db.is_none() && layout >= LAYOUT_VERSION_V2 {
            return Err(
                "v2/v3 net with W_f requires a card db to fold features (pass cards/sets)".into(),
            );
        }
        let play_vocab = if layout >= LAYOUT_VERSION_V2 {
            if let Some(db) = db {
                Vocab::from_db(db)
            } else {
                trained_vocab.clone()
            }
        } else {
            trained_vocab.clone()
        };
        let emb_tables = fold_features(
            &trained_vocab,
            &play_vocab,
            emb_tables,
            emb,
            db,
            wf_card.as_deref(),
            card_feat_names.as_deref().unwrap_or(&[]),
            wf_loc.as_deref(),
            loc_feat_names.as_deref().unwrap_or(&[]),
        );
        let vn = play_vocab.len();
        let vocab = play_vocab;

        if kind == ArchKind::Set || kind == ArchKind::Set2 {
            return Self::from_value_set(
                v,
                weights,
                hidden,
                emb,
                layout,
                residual,
                residual_base,
                emb_tables,
                vocab,
                vn,
                dense_len,
                ids_len,
                kind,
            );
        }

        let layers = weights
            .get("layers")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("weights.layers must be an array".into()))?;
        // hidden.len() hidden layers + 1 output
        if layers.len() != hidden.len() + 1 {
            return Err(format!(
                "weights.layers has {}, expected {} (hidden + output)",
                layers.len(),
                hidden.len() + 1
            )
            .into());
        }

        let inn = in_dim_for(emb, layout);
        let mut dims = vec![inn];
        dims.extend_from_slice(&hidden);
        dims.push(1);

        let mut parsed_w = Vec::new();
        let mut parsed_b = Vec::new();
        for (i, layer) in layers.iter().enumerate() {
            let w = matrix(
                layer.get("w"),
                &format!("layers[{i}].w"),
                dims[i + 1],
                dims[i],
            )?;
            let b = vector(layer.get("b"), &format!("layers[{i}].b"), dims[i + 1])?;
            parsed_w.push(w);
            parsed_b.push(b);
        }

        let h1 = hidden[0];
        let w1 = &parsed_w[0];
        let n_slots = n_slots_for(layout);
        let id_deck = id_deck_for(layout);
        let id_own_gy = id_own_gy_for(layout);
        let id_opp_gy = id_opp_gy_for(layout);
        let id_leg = id_leg_for(layout);
        // Fold embeddings into W1.
        let mut slot_table = vec![0.0f32; n_slots * vn * h1];
        for slot in 0..n_slots {
            let table = slot_emb_table(slot, &emb_tables);
            let col0 = x_col_slot_emb_for(slot, emb, layout);
            for vid in 0..vn {
                for h in 0..h1 {
                    let mut s = 0.0f32;
                    for ee in 0..emb {
                        s += w1[h * inn + col0 + ee] * table[vid * emb + ee];
                    }
                    slot_table[(slot * vn + vid) * h1 + h] = s;
                }
            }
        }
        let mut bag_table = vec![0.0f32; N_BAGS * vn * h1];
        // bags: 0 deck, 1 own gy, 2 opp gy, 3 legendaries — match emb_tables 3..7
        for z in 0..N_BAGS {
            let table = &emb_tables[3 + z];
            let col0 = x_col_bag_for(z, emb, layout);
            for vid in 0..vn {
                for h in 0..h1 {
                    let mut s = 0.0f32;
                    for ee in 0..emb {
                        s += w1[h * inn + col0 + ee] * table[vid * emb + ee];
                    }
                    bag_table[(z * vn + vid) * h1 + h] = s;
                }
            }
        }
        // Feature-major: dense_w[j * h1 + h] so a skip-zero dense feature is one SAXPY.
        let mut dense_w = vec![0.0f32; h1 * dense_len];
        for j in 0..dense_len {
            let col = x_col_for_dense_for(j, emb, layout);
            for h in 0..h1 {
                dense_w[j * h1 + h] = w1[h * inn + col];
            }
        }

        Ok(ValueNet {
            vocab,
            emb,
            hidden,
            layout_version: layout,
            residual,
            residual_base,
            kind: ArchKind::Flat,
            set: None,
            slot_table,
            bag_table,
            dense_w,
            b1: parsed_b[0].clone(),
            rest_w: parsed_w[1..].to_vec(),
            rest_b: parsed_b[1..].to_vec(),
            rest_out: dims[2..].to_vec(),
            meta: v
                .get("meta")
                .cloned()
                .unwrap_or(Json::Object(Default::default())),
            vocab_n: vn,
            h1,
            dense_len,
            ids_len,
            n_slots,
            id_deck,
            id_opp_deck: id_opp_deck_for(layout),
            id_own_gy,
            id_opp_gy,
            id_leg,
            members: Vec::new(),
            reuse_obs: Vec::new(),
        })
    }

    /// P(me wins) after a sigmoid. Does not apply the terminal-position shortcut;
    /// callers must score terminals exactly.
    pub fn value(&self, st: &State, db: &CardDb, me: usize) -> f32 {
        let mut obs = Obs::default();
        encode_layout(st, db, me, &self.vocab, &mut obs, self.layout_version);
        self.forward(&obs)
    }

    /// Forward on an already-encoded observation. Public for parity tests.
    /// Does **not** add the residual hand-eval term; see `value_residual`.
    pub fn forward(&self, obs: &Obs) -> f32 {
        sigmoid(self.logit(obs))
    }

    /// Residual net: `sigmoid(net_logit + logit(clamp(hand_eval)))`.
    pub fn value_residual(&self, st: &State, db: &CardDb, me: usize, hand_eval: f32) -> f32 {
        let mut obs = Obs::default();
        encode_layout(st, db, me, &self.vocab, &mut obs, self.layout_version);
        sigmoid(self.logit(&obs) + logit_prob(hand_eval))
    }

    /// Score a non-terminal leaf. Ensemble: `sigmoid(mean of member logits)`,
    /// each member using its own vocab/layout and residual term. A single net
    /// (empty `members`) uses the same residual / `value` path as before.
    pub fn leaf_score(&self, st: &State, db: &CardDb, me: usize) -> f32 {
        if self.members.is_empty() {
            if self.residual {
                let h =
                    crate::bot::eval::evaluate_weighted(st, db, me, &self.residual_base.weights());
                return self.value_residual(st, db, me, h);
            }
            return self.value(st, db, me);
        }
        let n = self.members.len() as f32;
        let mut sum = 0.0f32;
        let mut obs = Obs::default();
        let mut encoded = false;
        // One hand-eval per distinct residual_base; logits are still added
        // in member order so the mean stays bit-identical.
        let mut residual_logit: [Option<f32>; 2] = [None, None];
        for i in 0..self.members.len() {
            let m = &self.members[i];
            let reuse = encoded && self.reuse_obs.get(i).copied().unwrap_or(false);
            if !reuse {
                encode_layout(st, db, me, &m.vocab, &mut obs, m.layout_version);
                encoded = true;
            }
            let mut z = m.logit(&obs);
            if m.residual {
                let slot = match m.residual_base {
                    EvalVersion::V1 => 0,
                    EvalVersion::V2 => 1,
                };
                let lp = *residual_logit[slot].get_or_insert_with(|| {
                    let h =
                        crate::bot::eval::evaluate_weighted(st, db, me, &m.residual_base.weights());
                    logit_prob(h)
                });
                z += lp;
            }
            sum += z;
        }
        sigmoid(sum / n)
    }

    pub fn dense_len(&self) -> usize {
        self.dense_len
    }

    pub fn ids_len(&self) -> usize {
        self.ids_len
    }

    pub fn logit(&self, obs: &Obs) -> f32 {
        match self.kind {
            ArchKind::Flat => self.logit_flat(obs),
            ArchKind::Set => self.logit_set(obs),
            ArchKind::Set2 => self.logit_set2(obs),
        }
    }

    fn logit_flat(&self, obs: &Obs) -> f32 {
        let vn = self.vocab_n;
        let h1 = self.h1;
        let mut acc = self.b1.clone();
        for j in 0..self.dense_len {
            let x = obs.dense[j];
            if x == 0.0 {
                continue;
            }
            let base = j * h1;
            for h in 0..h1 {
                acc[h] += self.dense_w[base + h] * x;
            }
        }
        for slot in 0..self.n_slots {
            let vid = obs.ids[slot] as usize;
            let vid = if vid < vn { vid } else { 1 }; // unknown
            let base = (slot * vn + vid) * h1;
            for h in 0..h1 {
                acc[h] += self.slot_table[base + h];
            }
        }
        add_bag(
            &mut acc,
            &self.bag_table,
            vn,
            h1,
            0,
            &obs.ids[self.id_deck..self.id_deck + N_DECK],
        );
        add_bag(
            &mut acc,
            &self.bag_table,
            vn,
            h1,
            1,
            &obs.ids[self.id_own_gy..self.id_own_gy + N_GY],
        );
        add_bag(
            &mut acc,
            &self.bag_table,
            vn,
            h1,
            2,
            &obs.ids[self.id_opp_gy..self.id_opp_gy + N_GY],
        );
        add_bag(
            &mut acc,
            &self.bag_table,
            vn,
            h1,
            3,
            &obs.ids[self.id_leg..self.id_leg + N_LEG],
        );

        relu_inplace(&mut acc);
        let mut cur = acc;
        for i in 0..self.rest_w.len() {
            let out_n = self.rest_out[i];
            let in_n = cur.len();
            let w = &self.rest_w[i];
            let b = &self.rest_b[i];
            let mut nxt = vec![0.0f32; out_n];
            for o in 0..out_n {
                let mut s = b[o];
                let row = o * in_n;
                for j in 0..in_n {
                    s += w[row + j] * cur[j];
                }
                nxt[o] = s;
            }
            if i + 1 < self.rest_w.len() {
                relu_inplace(&mut nxt);
            }
            cur = nxt;
        }
        cur[0]
    }

    fn from_value_set(
        v: &Json,
        weights: &Json,
        hidden: Vec<usize>,
        emb: usize,
        layout: u32,
        residual: bool,
        residual_base: EvalVersion,
        emb_tables: Vec<Vec<f32>>,
        vocab: Vocab,
        vn: usize,
        dense_len: usize,
        ids_len: usize,
        kind: ArchKind,
    ) -> Result<Self, NetError> {
        let arch = v
            .get("arch")
            .ok_or_else(|| NetError("net.json missing arch".into()))?;
        let set_unit = as_usize(arch.get("set_unit"), "arch.set_unit")?;
        let set_loc = as_usize(arch.get("set_loc"), "arch.set_loc")?;
        let set_hand = as_usize(arch.get("set_hand"), "arch.set_hand")?;
        let set_pair = if kind == ArchKind::Set2 {
            as_usize(arch.get("set_pair"), "arch.set_pair")?
        } else {
            0
        };
        if set_unit == 0 || set_loc == 0 || set_hand == 0 {
            return Err("arch.set_unit / set_loc / set_hand must be > 0".into());
        }
        if kind == ArchKind::Set2 && set_pair == 0 {
            return Err("arch.set_pair must be > 0".into());
        }
        if set_unit > MAX_SET_UNIT || set_loc > MAX_SET_LOC || set_hand > MAX_SET_HAND {
            return Err(format!(
                "set arch set_unit={set_unit} set_loc={set_loc} set_hand={set_hand} exceed compile-time caps {MAX_SET_UNIT}/{MAX_SET_LOC}/{MAX_SET_HAND}"
            )
            .into());
        }
        if set_pair > MAX_SET_PAIR {
            return Err(format!(
                "set2 arch set_pair={set_pair} exceeds compile-time cap {MAX_SET_PAIR}"
            )
            .into());
        }
        if hidden.iter().any(|&h| h > MAX_SET_HIDDEN) {
            return Err(format!(
                "set arch hidden {hidden:?} exceeds compile-time cap {MAX_SET_HIDDEN}"
            )
            .into());
        }
        let hd = hand_dense_for(layout);
        let ohd = opp_hand_dense_for(layout);
        let n_opp = n_opp_hand_for(layout);
        let has_opp = n_opp > 0;
        let opp_uses_chi = layout >= LAYOUT_VERSION_V4;
        let n_bags = n_bags_for(layout);
        let global_n = global_dense_for(layout);
        let dense_global = dense_global_for(layout);

        let (phi_w, phi_b) = parse_named_mlp(
            weights,
            "phi",
            &[(set_unit, emb + SLOT_DENSE), (set_unit, set_unit)],
        )?;
        let psi_inn = if kind == ArchKind::Set2 {
            4 * set_unit + 2 * set_pair + emb + LOC_DENSE
        } else {
            2 * set_unit + emb + LOC_DENSE
        };
        let (psi_w, psi_b) = parse_named_mlp(weights, "psi", &[(set_loc, psi_inn)])?;
        let (rho_w, rho_b_layers) = if kind == ArchKind::Set2 {
            parse_named_mlp(weights, "rho", &[(set_pair, 2 * set_unit)])?
        } else {
            (Vec::new(), Vec::new())
        };
        let (chi_w, chi_b) = parse_named_mlp(weights, "chi", &[(set_hand, emb + hd)])?;
        let (omega_w, omega_b) = if has_opp && !opp_uses_chi {
            parse_named_mlp(weights, "omega", &[(set_hand, emb + ohd)])?
        } else {
            (Vec::new(), Vec::new())
        };

        let inn = set_trunk_in_dim(emb, set_loc, set_hand, layout);
        let mut dims = vec![inn];
        dims.extend_from_slice(&hidden);
        dims.push(1);
        let layers = weights
            .get("layers")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("weights.layers must be an array".into()))?;
        if layers.len() != hidden.len() + 1 {
            return Err(format!(
                "weights.layers has {}, expected {} (hidden + output)",
                layers.len(),
                hidden.len() + 1
            )
            .into());
        }
        let mut parsed_w = Vec::new();
        let mut parsed_b = Vec::new();
        for (i, layer) in layers.iter().enumerate() {
            parsed_w.push(matrix(
                layer.get("w"),
                &format!("layers[{i}].w"),
                dims[i + 1],
                dims[i],
            )?);
            parsed_b.push(vector(
                layer.get("b"),
                &format!("layers[{i}].b"),
                dims[i + 1],
            )?);
        }

        let (phi_id, phi_dense) = fold_encoder_first(
            &phi_w[0],
            &phi_b[0],
            &emb_tables[0],
            set_unit,
            emb,
            vn,
            SLOT_DENSE,
        );
        let mut psi_id = vec![0.0f32; vn * set_loc];
        let col_emb = if kind == ArchKind::Set2 {
            4 * set_unit + 2 * set_pair
        } else {
            2 * set_unit
        };
        for vid in 0..vn {
            for o in 0..set_loc {
                let mut s = psi_b[0][o];
                let row = o * psi_inn;
                for ee in 0..emb {
                    s += psi_w[0][row + col_emb + ee] * emb_tables[1][vid * emb + ee];
                }
                psi_id[vid * set_loc + o] = s;
            }
        }
        let mut psi_own = vec![0.0f32; set_loc * set_unit];
        let mut psi_opp = vec![0.0f32; set_loc * set_unit];
        let (psi_own_max, psi_opp_max, psi_rho_sum, psi_rho_max) = if kind == ArchKind::Set2 {
            let mut own_max = vec![0.0f32; set_loc * set_unit];
            let mut opp_max = vec![0.0f32; set_loc * set_unit];
            let mut rho_sum = vec![0.0f32; set_loc * set_pair];
            let mut rho_max = vec![0.0f32; set_loc * set_pair];
            for o in 0..set_loc {
                let row = o * psi_inn;
                for j in 0..set_unit {
                    psi_own[o * set_unit + j] = psi_w[0][row + j];
                    own_max[o * set_unit + j] = psi_w[0][row + set_unit + j];
                    psi_opp[o * set_unit + j] = psi_w[0][row + 2 * set_unit + j];
                    opp_max[o * set_unit + j] = psi_w[0][row + 3 * set_unit + j];
                }
                let rho0 = 4 * set_unit;
                for j in 0..set_pair {
                    rho_sum[o * set_pair + j] = psi_w[0][row + rho0 + j];
                    rho_max[o * set_pair + j] = psi_w[0][row + rho0 + set_pair + j];
                }
            }
            (own_max, opp_max, rho_sum, rho_max)
        } else {
            for o in 0..set_loc {
                let row = o * psi_inn;
                for j in 0..set_unit {
                    psi_own[o * set_unit + j] = psi_w[0][row + j];
                    psi_opp[o * set_unit + j] = psi_w[0][row + set_unit + j];
                }
            }
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        let mut psi_dense = vec![0.0f32; LOC_DENSE * set_loc];
        let col_d = col_emb + emb;
        for j in 0..LOC_DENSE {
            for o in 0..set_loc {
                psi_dense[j * set_loc + o] = psi_w[0][o * psi_inn + col_d + j];
            }
        }
        let (rho_own_t, rho_opp_t, rho_b) = if kind == ArchKind::Set2 {
            let mut own_t = vec![0.0f32; set_unit * set_pair];
            let mut opp_t = vec![0.0f32; set_unit * set_pair];
            for o in 0..set_pair {
                let row = o * (2 * set_unit);
                for j in 0..set_unit {
                    own_t[j * set_pair + o] = rho_w[0][row + j];
                    opp_t[j * set_pair + o] = rho_w[0][row + set_unit + j];
                }
            }
            (own_t, opp_t, rho_b_layers[0].clone())
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let (chi_id, chi_dense) =
            fold_encoder_first(&chi_w[0], &chi_b[0], &emb_tables[2], set_hand, emb, vn, hd);
        let (omega_id, omega_dense) = if has_opp && !opp_uses_chi {
            fold_encoder_first(
                &omega_w[0],
                &omega_b[0],
                &emb_tables[2],
                set_hand,
                emb,
                vn,
                ohd,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let h1 = hidden[0];
        let w1 = &parsed_w[0];
        let mut col = 0usize;
        let mut loc_w = vec![0.0f32; N_LOC * set_loc * h1];
        for l in 0..N_LOC {
            for j in 0..set_loc {
                for h in 0..h1 {
                    loc_w[(l * set_loc + j) * h1 + h] = w1[h * inn + col + j];
                }
            }
            col += set_loc;
        }
        let mut hand_sum_w = vec![0.0f32; set_hand * h1];
        let mut hand_max_w = vec![0.0f32; set_hand * h1];
        for j in 0..set_hand {
            for h in 0..h1 {
                hand_sum_w[j * h1 + h] = w1[h * inn + col + j];
                hand_max_w[j * h1 + h] = w1[h * inn + col + set_hand + j];
            }
        }
        col += 2 * set_hand;
        let (opp_sum_w, opp_max_w) = if has_opp {
            let mut sum_w = vec![0.0f32; set_hand * h1];
            let mut max_w = vec![0.0f32; set_hand * h1];
            for j in 0..set_hand {
                for h in 0..h1 {
                    sum_w[j * h1 + h] = w1[h * inn + col + j];
                    max_w[j * h1 + h] = w1[h * inn + col + set_hand + j];
                }
            }
            col += 2 * set_hand;
            (sum_w, max_w)
        } else {
            (Vec::new(), Vec::new())
        };
        let mut bag_table = vec![0.0f32; n_bags * vn * h1];
        for z in 0..n_bags {
            let table = &emb_tables[3 + z];
            let col0 = col + z * emb;
            for vid in 0..vn {
                for h in 0..h1 {
                    let mut s = 0.0f32;
                    for ee in 0..emb {
                        s += w1[h * inn + col0 + ee] * table[vid * emb + ee];
                    }
                    bag_table[(z * vn + vid) * h1 + h] = s;
                }
            }
        }
        col += n_bags * emb;
        let mut global_w = vec![0.0f32; global_n * h1];
        for j in 0..global_n {
            for h in 0..h1 {
                global_w[j * h1 + h] = w1[h * inn + col + j];
            }
        }
        col += global_n;
        if col != inn {
            return Err(format!("set trunk folded {col} cols, expected {inn}").into());
        }

        // Same op order as the per-call φ / χ / ω MLPs on empty-id + zero dense.
        let empty_phi = empty_phi_from_tables(&phi_id, &phi_w[1], &phi_b[1], set_unit);
        let empty_chi = empty_relu_id(&chi_id, set_hand);
        let empty_omega = if has_opp && !opp_uses_chi {
            empty_relu_id(&omega_id, set_hand)
        } else {
            Vec::new()
        };
        let empty_rho = if kind == ArchKind::Set2 {
            let p = set_pair;
            let mut h = rho_b.clone();
            for j in 0..set_unit {
                let x = empty_phi[j];
                if x != 0.0 {
                    saxpy_col(&mut h, &rho_own_t[j * p..(j + 1) * p], x);
                    saxpy_col(&mut h, &rho_opp_t[j * p..(j + 1) * p], x);
                }
            }
            relu_inplace(&mut h);
            h
        } else {
            Vec::new()
        };
        let rest_w_t = transpose_rest(&parsed_w[1..], &dims[1..]);

        let set = SetArch {
            unit: set_unit,
            loc: set_loc,
            hand: set_hand,
            has_opp,
            opp_uses_chi,
            hand_dense: hd,
            opp_hand_dense: ohd,
            dense_global,
            empty_phi,
            empty_chi,
            empty_omega,
            pair: set_pair,
            empty_rho,
            rho_own_t,
            rho_opp_t,
            rho_b,
            psi_own_max_t: if kind == ArchKind::Set2 {
                transpose_mat(&psi_own_max, set_loc, set_unit)
            } else {
                Vec::new()
            },
            psi_opp_max_t: if kind == ArchKind::Set2 {
                transpose_mat(&psi_opp_max, set_loc, set_unit)
            } else {
                Vec::new()
            },
            psi_rho_sum_t: if kind == ArchKind::Set2 {
                transpose_mat(&psi_rho_sum, set_loc, set_pair)
            } else {
                Vec::new()
            },
            psi_rho_max_t: if kind == ArchKind::Set2 {
                transpose_mat(&psi_rho_max, set_loc, set_pair)
            } else {
                Vec::new()
            },
            phi_id,
            phi_dense,
            phi_w2: phi_w[1].clone(),
            phi_w2_t: transpose_mat(&phi_w[1], set_unit, set_unit),
            phi_b2: phi_b[1].clone(),
            psi_id,
            psi_own_t: transpose_mat(&psi_own, set_loc, set_unit),
            psi_opp_t: transpose_mat(&psi_opp, set_loc, set_unit),
            psi_own,
            psi_opp,
            psi_dense,
            chi_id,
            chi_dense,
            omega_id,
            omega_dense,
            loc_w,
            hand_sum_w,
            hand_max_w,
            opp_sum_w,
            opp_max_w,
            bag_table,
            global_w,
            b1: parsed_b[0].clone(),
            rest_w: parsed_w[1..].to_vec(),
            rest_w_t,
            rest_b: parsed_b[1..].to_vec(),
            rest_out: dims[2..].to_vec(),
            h1,
        };

        Ok(ValueNet {
            vocab,
            emb,
            hidden,
            layout_version: layout,
            residual,
            residual_base,
            kind,
            set: Some(Box::new(set)),
            slot_table: Vec::new(),
            bag_table: Vec::new(),
            dense_w: Vec::new(),
            b1: Vec::new(),
            rest_w: Vec::new(),
            rest_b: Vec::new(),
            rest_out: Vec::new(),
            meta: v
                .get("meta")
                .cloned()
                .unwrap_or(Json::Object(Default::default())),
            vocab_n: vn,
            h1,
            dense_len,
            ids_len,
            n_slots: n_slots_for(layout),
            id_deck: id_deck_for(layout),
            id_opp_deck: id_opp_deck_for(layout),
            id_own_gy: id_own_gy_for(layout),
            id_opp_gy: id_opp_gy_for(layout),
            id_leg: id_leg_for(layout),
            members: Vec::new(),
            reuse_obs: Vec::new(),
        })
    }

    fn add_obs_bags(&self, acc: &mut [f32], table: &[f32], vn: usize, h1: usize, obs: &Obs) {
        add_bag(
            acc,
            table,
            vn,
            h1,
            0,
            &obs.ids[self.id_deck..self.id_deck + N_DECK],
        );
        if let Some(id_opp) = self.id_opp_deck {
            add_bag(acc, table, vn, h1, 1, &obs.ids[id_opp..id_opp + N_DECK]);
            add_bag(
                acc,
                table,
                vn,
                h1,
                2,
                &obs.ids[self.id_own_gy..self.id_own_gy + N_GY],
            );
            add_bag(
                acc,
                table,
                vn,
                h1,
                3,
                &obs.ids[self.id_opp_gy..self.id_opp_gy + N_GY],
            );
            add_bag(
                acc,
                table,
                vn,
                h1,
                4,
                &obs.ids[self.id_leg..self.id_leg + N_LEG],
            );
        } else {
            add_bag(
                acc,
                table,
                vn,
                h1,
                1,
                &obs.ids[self.id_own_gy..self.id_own_gy + N_GY],
            );
            add_bag(
                acc,
                table,
                vn,
                h1,
                2,
                &obs.ids[self.id_opp_gy..self.id_opp_gy + N_GY],
            );
            add_bag(
                acc,
                table,
                vn,
                h1,
                3,
                &obs.ids[self.id_leg..self.id_leg + N_LEG],
            );
        }
    }

    fn logit_set(&self, obs: &Obs) -> f32 {
        let s = self.set.as_ref().expect("set arch");
        let vn = self.vocab_n;
        let u = s.unit;
        let ldim = s.loc;
        let hdim = s.hand;
        let h1 = s.h1;

        let mut phi = [0.0f32; N_BOARD * MAX_SET_UNIT];
        let mut h2 = [0.0f32; MAX_SET_UNIT];
        for slot in 0..N_BOARD {
            let d0 = slot * SLOT_DENSE;
            let dst = &mut phi[slot * u..(slot + 1) * u];
            if obs.ids[slot] == VOCAB_EMPTY && dense_all_zero(&obs.dense[d0..d0 + SLOT_DENSE]) {
                dst.copy_from_slice(&s.empty_phi);
                continue;
            }
            let vid = map_vid(obs.ids[slot], vn);
            dst.copy_from_slice(&s.phi_id[vid * u..(vid + 1) * u]);
            for j in 0..SLOT_DENSE {
                let x = obs.dense[d0 + j];
                if x == 0.0 {
                    continue;
                }
                saxpy_col(dst, &s.phi_dense[j * u..(j + 1) * u], x);
            }
            relu_inplace(dst);
            h2[..u].copy_from_slice(&s.phi_b2);
            for j in 0..u {
                let x = dst[j];
                if x == 0.0 {
                    continue;
                }
                saxpy_col(&mut h2[..u], &s.phi_w2_t[j * u..(j + 1) * u], x);
            }
            relu_inplace(&mut h2[..u]);
            dst.copy_from_slice(&h2[..u]);
        }

        let mut loc_out = [0.0f32; N_LOC * MAX_SET_LOC];
        let mut own = [0.0f32; MAX_SET_UNIT];
        let mut opp = [0.0f32; MAX_SET_UNIT];
        for loc in 0..N_LOC {
            own[..u].fill(0.0);
            opp[..u].fill(0.0);
            let own0 = loc * SPACES_PER_LOC;
            let opp0 = N_LOC * SPACES_PER_LOC + loc * SPACES_PER_LOC;
            for k in 0..SPACES_PER_LOC {
                for j in 0..u {
                    own[j] += phi[(own0 + k) * u + j];
                    opp[j] += phi[(opp0 + k) * u + j];
                }
            }
            let vid = map_vid(obs.ids[ID_LOC + loc], vn);
            let dst = &mut loc_out[loc * ldim..(loc + 1) * ldim];
            dst.copy_from_slice(&s.psi_id[vid * ldim..(vid + 1) * ldim]);
            for j in 0..u {
                let xo = own[j];
                if xo != 0.0 {
                    saxpy_col(dst, &s.psi_own_t[j * ldim..(j + 1) * ldim], xo);
                }
                let xp = opp[j];
                if xp != 0.0 {
                    saxpy_col(dst, &s.psi_opp_t[j * ldim..(j + 1) * ldim], xp);
                }
            }
            let d0 = DENSE_LOC + loc * LOC_DENSE;
            for j in 0..LOC_DENSE {
                let x = obs.dense[d0 + j];
                if x == 0.0 {
                    continue;
                }
                saxpy_col(dst, &s.psi_dense[j * ldim..(j + 1) * ldim], x);
            }
            relu_inplace(dst);
        }

        let mut hand_sum = [0.0f32; MAX_SET_HAND];
        let mut hand_max = [f32::NEG_INFINITY; MAX_SET_HAND];
        let mut hslot = [0.0f32; MAX_SET_HAND];
        let id_hand = ID_HAND;
        for slot in 0..N_HAND {
            let d0 = DENSE_HAND + slot * s.hand_dense;
            let h = &mut hslot[..hdim];
            if obs.ids[id_hand + slot] == VOCAB_EMPTY
                && dense_all_zero(&obs.dense[d0..d0 + s.hand_dense])
            {
                h.copy_from_slice(&s.empty_chi);
            } else {
                let vid = map_vid(obs.ids[id_hand + slot], vn);
                h.copy_from_slice(&s.chi_id[vid * hdim..(vid + 1) * hdim]);
                for j in 0..s.hand_dense {
                    let x = obs.dense[d0 + j];
                    if x == 0.0 {
                        continue;
                    }
                    saxpy_col(h, &s.chi_dense[j * hdim..(j + 1) * hdim], x);
                }
                relu_inplace(h);
            }
            for o in 0..hdim {
                hand_sum[o] += h[o];
                if h[o] > hand_max[o] {
                    hand_max[o] = h[o];
                }
            }
        }

        let mut acc = [0.0f32; MAX_SET_HIDDEN];
        acc[..h1].copy_from_slice(&s.b1);
        saxpy_block(&mut acc[..h1], &s.loc_w, &loc_out[..N_LOC * ldim], h1);
        saxpy_block(&mut acc[..h1], &s.hand_sum_w, &hand_sum[..hdim], h1);
        saxpy_block(&mut acc[..h1], &s.hand_max_w, &hand_max[..hdim], h1);

        if s.has_opp {
            let mut opp_sum = [0.0f32; MAX_SET_HAND];
            let mut opp_max = [f32::NEG_INFINITY; MAX_SET_HAND];
            for slot in 0..N_HAND {
                let d0 = DENSE_OPP_HAND + slot * s.opp_hand_dense;
                let h = &mut hslot[..hdim];
                if obs.ids[ID_OPP_HAND + slot] == VOCAB_EMPTY
                    && dense_all_zero(&obs.dense[d0..d0 + s.opp_hand_dense])
                {
                    h.copy_from_slice(if s.opp_uses_chi {
                        &s.empty_chi
                    } else {
                        &s.empty_omega
                    });
                } else {
                    let vid = map_vid(obs.ids[ID_OPP_HAND + slot], vn);
                    let id_tab = if s.opp_uses_chi {
                        &s.chi_id
                    } else {
                        &s.omega_id
                    };
                    let dense_tab = if s.opp_uses_chi {
                        &s.chi_dense
                    } else {
                        &s.omega_dense
                    };
                    h.copy_from_slice(&id_tab[vid * hdim..(vid + 1) * hdim]);
                    for j in 0..s.opp_hand_dense {
                        let x = obs.dense[d0 + j];
                        if x == 0.0 {
                            continue;
                        }
                        saxpy_col(h, &dense_tab[j * hdim..(j + 1) * hdim], x);
                    }
                    relu_inplace(h);
                }
                for o in 0..hdim {
                    opp_sum[o] += h[o];
                    if h[o] > opp_max[o] {
                        opp_max[o] = h[o];
                    }
                }
            }
            saxpy_block(&mut acc[..h1], &s.opp_sum_w, &opp_sum[..hdim], h1);
            saxpy_block(&mut acc[..h1], &s.opp_max_w, &opp_max[..hdim], h1);
        }

        self.add_obs_bags(&mut acc[..h1], &s.bag_table, vn, h1, obs);

        let g0 = s.dense_global;
        let gn = s.global_w.len() / h1;
        for j in 0..gn {
            let x = obs.dense[g0 + j];
            if x == 0.0 {
                continue;
            }
            saxpy_col(&mut acc[..h1], &s.global_w[j * h1..(j + 1) * h1], x);
        }

        relu_inplace(&mut acc[..h1]);
        let mut buf = [[0.0f32; MAX_SET_HIDDEN]; 2];
        buf[0][..h1].copy_from_slice(&acc[..h1]);
        let mut src = 0usize;
        let mut in_n = h1;
        for i in 0..s.rest_w_t.len() {
            let out_n = s.rest_out[i];
            let dst = 1 - src;
            let inp = buf[src];
            buf[dst][..out_n].copy_from_slice(&s.rest_b[i]);
            let wt = &s.rest_w_t[i];
            for j in 0..in_n {
                let x = inp[j];
                if x == 0.0 {
                    continue;
                }
                saxpy_col(&mut buf[dst][..out_n], &wt[j * out_n..j * out_n + out_n], x);
            }
            if i + 1 < s.rest_w_t.len() {
                relu_inplace(&mut buf[dst][..out_n]);
            }
            src = dst;
            in_n = out_n;
        }
        buf[src][0]
    }

    fn logit_set2(&self, obs: &Obs) -> f32 {
        let s = self.set.as_ref().expect("set2 arch");
        let vn = self.vocab_n;
        let u = s.unit;
        let p = s.pair;
        let ldim = s.loc;
        let hdim = s.hand;
        let h1 = s.h1;

        let mut phi = [0.0f32; N_BOARD * MAX_SET_UNIT];
        let mut h2 = [0.0f32; MAX_SET_UNIT];
        for slot in 0..N_BOARD {
            let d0 = slot * SLOT_DENSE;
            let dst = &mut phi[slot * u..(slot + 1) * u];
            if obs.ids[slot] == VOCAB_EMPTY && dense_all_zero(&obs.dense[d0..d0 + SLOT_DENSE]) {
                dst.copy_from_slice(&s.empty_phi);
                continue;
            }
            let vid = map_vid(obs.ids[slot], vn);
            dst.copy_from_slice(&s.phi_id[vid * u..(vid + 1) * u]);
            for j in 0..SLOT_DENSE {
                let x = obs.dense[d0 + j];
                if x == 0.0 {
                    continue;
                }
                saxpy_col(dst, &s.phi_dense[j * u..(j + 1) * u], x);
            }
            relu_inplace(dst);
            h2[..u].copy_from_slice(&s.phi_b2);
            for j in 0..u {
                let x = dst[j];
                if x == 0.0 {
                    continue;
                }
                saxpy_col(&mut h2[..u], &s.phi_w2_t[j * u..(j + 1) * u], x);
            }
            relu_inplace(&mut h2[..u]);
            dst.copy_from_slice(&h2[..u]);
        }

        let mut loc_out = [0.0f32; N_LOC * MAX_SET_LOC];
        let mut own_sum = [0.0f32; MAX_SET_UNIT];
        let mut own_max = [0.0f32; MAX_SET_UNIT];
        let mut opp_sum = [0.0f32; MAX_SET_UNIT];
        let mut opp_max = [0.0f32; MAX_SET_UNIT];
        let mut rho_sum = [0.0f32; MAX_SET_PAIR];
        let mut rho_max = [0.0f32; MAX_SET_PAIR];
        let mut pair = [0.0f32; MAX_SET_PAIR];
        for loc in 0..N_LOC {
            own_sum[..u].fill(0.0);
            opp_sum[..u].fill(0.0);
            own_max[..u].fill(f32::NEG_INFINITY);
            opp_max[..u].fill(f32::NEG_INFINITY);
            rho_sum[..p].fill(0.0);
            rho_max[..p].fill(f32::NEG_INFINITY);
            let own0 = loc * SPACES_PER_LOC;
            let opp0 = N_LOC * SPACES_PER_LOC + loc * SPACES_PER_LOC;
            for k in 0..SPACES_PER_LOC {
                for j in 0..u {
                    let xo = phi[(own0 + k) * u + j];
                    own_sum[j] += xo;
                    if xo > own_max[j] {
                        own_max[j] = xo;
                    }
                    let xp = phi[(opp0 + k) * u + j];
                    opp_sum[j] += xp;
                    if xp > opp_max[j] {
                        opp_max[j] = xp;
                    }
                }
            }
            for i in 0..SPACES_PER_LOC {
                let own_slot = own0 + i;
                let own_empty = obs.ids[own_slot] == VOCAB_EMPTY
                    && dense_all_zero(
                        &obs.dense[own_slot * SLOT_DENSE..own_slot * SLOT_DENSE + SLOT_DENSE],
                    );
                for j in 0..SPACES_PER_LOC {
                    let opp_slot = opp0 + j;
                    let opp_empty = obs.ids[opp_slot] == VOCAB_EMPTY
                        && dense_all_zero(
                            &obs.dense[opp_slot * SLOT_DENSE..opp_slot * SLOT_DENSE + SLOT_DENSE],
                        );
                    let rho = &mut pair[..p];
                    if own_empty && opp_empty {
                        rho.copy_from_slice(&s.empty_rho);
                    } else {
                        rho.copy_from_slice(&s.rho_b);
                        let a = &phi[own_slot * u..(own_slot + 1) * u];
                        let b = &phi[opp_slot * u..(opp_slot + 1) * u];
                        for t in 0..u {
                            let xa = a[t];
                            if xa != 0.0 {
                                saxpy_col(rho, &s.rho_own_t[t * p..(t + 1) * p], xa);
                            }
                            let xb = b[t];
                            if xb != 0.0 {
                                saxpy_col(rho, &s.rho_opp_t[t * p..(t + 1) * p], xb);
                            }
                        }
                        relu_inplace(rho);
                    }
                    for t in 0..p {
                        rho_sum[t] += rho[t];
                        if rho[t] > rho_max[t] {
                            rho_max[t] = rho[t];
                        }
                    }
                }
            }
            let vid = map_vid(obs.ids[ID_LOC + loc], vn);
            let dst = &mut loc_out[loc * ldim..(loc + 1) * ldim];
            dst.copy_from_slice(&s.psi_id[vid * ldim..(vid + 1) * ldim]);
            for j in 0..u {
                let xo = own_sum[j];
                if xo != 0.0 {
                    saxpy_col(dst, &s.psi_own_t[j * ldim..(j + 1) * ldim], xo);
                }
                let xm = own_max[j];
                if xm != 0.0 {
                    saxpy_col(dst, &s.psi_own_max_t[j * ldim..(j + 1) * ldim], xm);
                }
                let xp = opp_sum[j];
                if xp != 0.0 {
                    saxpy_col(dst, &s.psi_opp_t[j * ldim..(j + 1) * ldim], xp);
                }
                let xn = opp_max[j];
                if xn != 0.0 {
                    saxpy_col(dst, &s.psi_opp_max_t[j * ldim..(j + 1) * ldim], xn);
                }
            }
            for j in 0..p {
                let xs = rho_sum[j];
                if xs != 0.0 {
                    saxpy_col(dst, &s.psi_rho_sum_t[j * ldim..(j + 1) * ldim], xs);
                }
                let xm = rho_max[j];
                if xm != 0.0 {
                    saxpy_col(dst, &s.psi_rho_max_t[j * ldim..(j + 1) * ldim], xm);
                }
            }
            let d0 = DENSE_LOC + loc * LOC_DENSE;
            for j in 0..LOC_DENSE {
                let x = obs.dense[d0 + j];
                if x == 0.0 {
                    continue;
                }
                saxpy_col(dst, &s.psi_dense[j * ldim..(j + 1) * ldim], x);
            }
            relu_inplace(dst);
        }

        let mut hand_sum = [0.0f32; MAX_SET_HAND];
        let mut hand_max = [f32::NEG_INFINITY; MAX_SET_HAND];
        let mut hslot = [0.0f32; MAX_SET_HAND];
        let id_hand = ID_HAND;
        for slot in 0..N_HAND {
            let d0 = DENSE_HAND + slot * s.hand_dense;
            let h = &mut hslot[..hdim];
            if obs.ids[id_hand + slot] == VOCAB_EMPTY
                && dense_all_zero(&obs.dense[d0..d0 + s.hand_dense])
            {
                h.copy_from_slice(&s.empty_chi);
            } else {
                let vid = map_vid(obs.ids[id_hand + slot], vn);
                h.copy_from_slice(&s.chi_id[vid * hdim..(vid + 1) * hdim]);
                for j in 0..s.hand_dense {
                    let x = obs.dense[d0 + j];
                    if x == 0.0 {
                        continue;
                    }
                    saxpy_col(h, &s.chi_dense[j * hdim..(j + 1) * hdim], x);
                }
                relu_inplace(h);
            }
            for o in 0..hdim {
                hand_sum[o] += h[o];
                if h[o] > hand_max[o] {
                    hand_max[o] = h[o];
                }
            }
        }

        let mut acc = [0.0f32; MAX_SET_HIDDEN];
        acc[..h1].copy_from_slice(&s.b1);
        saxpy_block(&mut acc[..h1], &s.loc_w, &loc_out[..N_LOC * ldim], h1);
        saxpy_block(&mut acc[..h1], &s.hand_sum_w, &hand_sum[..hdim], h1);
        saxpy_block(&mut acc[..h1], &s.hand_max_w, &hand_max[..hdim], h1);

        if s.has_opp {
            let mut opp_sum = [0.0f32; MAX_SET_HAND];
            let mut opp_max = [f32::NEG_INFINITY; MAX_SET_HAND];
            for slot in 0..N_HAND {
                let d0 = DENSE_OPP_HAND + slot * s.opp_hand_dense;
                let h = &mut hslot[..hdim];
                if obs.ids[ID_OPP_HAND + slot] == VOCAB_EMPTY
                    && dense_all_zero(&obs.dense[d0..d0 + s.opp_hand_dense])
                {
                    h.copy_from_slice(if s.opp_uses_chi {
                        &s.empty_chi
                    } else {
                        &s.empty_omega
                    });
                } else {
                    let vid = map_vid(obs.ids[ID_OPP_HAND + slot], vn);
                    let id_tab = if s.opp_uses_chi {
                        &s.chi_id
                    } else {
                        &s.omega_id
                    };
                    let dense_tab = if s.opp_uses_chi {
                        &s.chi_dense
                    } else {
                        &s.omega_dense
                    };
                    h.copy_from_slice(&id_tab[vid * hdim..(vid + 1) * hdim]);
                    for j in 0..s.opp_hand_dense {
                        let x = obs.dense[d0 + j];
                        if x == 0.0 {
                            continue;
                        }
                        saxpy_col(h, &dense_tab[j * hdim..(j + 1) * hdim], x);
                    }
                    relu_inplace(h);
                }
                for o in 0..hdim {
                    opp_sum[o] += h[o];
                    if h[o] > opp_max[o] {
                        opp_max[o] = h[o];
                    }
                }
            }
            saxpy_block(&mut acc[..h1], &s.opp_sum_w, &opp_sum[..hdim], h1);
            saxpy_block(&mut acc[..h1], &s.opp_max_w, &opp_max[..hdim], h1);
        }

        self.add_obs_bags(&mut acc[..h1], &s.bag_table, vn, h1, obs);

        let g0 = s.dense_global;
        let gn = s.global_w.len() / h1;
        for j in 0..gn {
            let x = obs.dense[g0 + j];
            if x == 0.0 {
                continue;
            }
            saxpy_col(&mut acc[..h1], &s.global_w[j * h1..(j + 1) * h1], x);
        }

        relu_inplace(&mut acc[..h1]);
        let mut buf = [[0.0f32; MAX_SET_HIDDEN]; 2];
        buf[0][..h1].copy_from_slice(&acc[..h1]);
        let mut src = 0usize;
        let mut in_n = h1;
        for i in 0..s.rest_w_t.len() {
            let out_n = s.rest_out[i];
            let dst = 1 - src;
            let inp = buf[src];
            buf[dst][..out_n].copy_from_slice(&s.rest_b[i]);
            let wt = &s.rest_w_t[i];
            for j in 0..in_n {
                let x = inp[j];
                if x == 0.0 {
                    continue;
                }
                saxpy_col(&mut buf[dst][..out_n], &wt[j * out_n..j * out_n + out_n], x);
            }
            if i + 1 < s.rest_w_t.len() {
                relu_inplace(&mut buf[dst][..out_n]);
            }
            src = dst;
            in_n = out_n;
        }
        buf[src][0]
    }

    /// Allocating reference forward. Same op order as the original `logit_set`.
    #[cfg(test)]
    pub(crate) fn logit_set_reference(&self, obs: &Obs) -> f32 {
        let s = self.set.as_ref().expect("set arch");
        let vn = self.vocab_n;
        let u = s.unit;
        let ldim = s.loc;
        let hdim = s.hand;
        let h1 = s.h1;
        let mut phi = vec![0.0f32; N_BOARD * u];
        for slot in 0..N_BOARD {
            let vid = map_vid(obs.ids[slot], vn);
            let dst = &mut phi[slot * u..(slot + 1) * u];
            dst.copy_from_slice(&s.phi_id[vid * u..(vid + 1) * u]);
            let d0 = slot * SLOT_DENSE;
            for j in 0..SLOT_DENSE {
                let x = obs.dense[d0 + j];
                if x == 0.0 {
                    continue;
                }
                let base = j * u;
                for o in 0..u {
                    dst[o] += s.phi_dense[base + o] * x;
                }
            }
            relu_inplace(dst);
            let mut h2 = s.phi_b2.clone();
            for o in 0..u {
                let row = o * u;
                for j in 0..u {
                    h2[o] += s.phi_w2[row + j] * dst[j];
                }
            }
            relu_inplace(&mut h2);
            dst.copy_from_slice(&h2);
        }

        let mut loc_out = vec![0.0f32; N_LOC * ldim];
        for loc in 0..N_LOC {
            let mut own = vec![0.0f32; u];
            let mut opp = vec![0.0f32; u];
            let own0 = loc * SPACES_PER_LOC;
            let opp0 = N_LOC * SPACES_PER_LOC + loc * SPACES_PER_LOC;
            for k in 0..SPACES_PER_LOC {
                for j in 0..u {
                    own[j] += phi[(own0 + k) * u + j];
                    opp[j] += phi[(opp0 + k) * u + j];
                }
            }
            let vid = map_vid(obs.ids[ID_LOC + loc], vn);
            let dst = &mut loc_out[loc * ldim..(loc + 1) * ldim];
            dst.copy_from_slice(&s.psi_id[vid * ldim..(vid + 1) * ldim]);
            for o in 0..ldim {
                let mut acc = dst[o];
                let row = o * u;
                for j in 0..u {
                    acc += s.psi_own[row + j] * own[j];
                    acc += s.psi_opp[row + j] * opp[j];
                }
                dst[o] = acc;
            }
            let d0 = DENSE_LOC + loc * LOC_DENSE;
            for j in 0..LOC_DENSE {
                let x = obs.dense[d0 + j];
                if x == 0.0 {
                    continue;
                }
                let base = j * ldim;
                for o in 0..ldim {
                    dst[o] += s.psi_dense[base + o] * x;
                }
            }
            relu_inplace(dst);
        }

        let mut hand_sum = vec![0.0f32; hdim];
        let mut hand_max = vec![f32::NEG_INFINITY; hdim];
        let id_hand = ID_HAND;
        for slot in 0..N_HAND {
            let vid = map_vid(obs.ids[id_hand + slot], vn);
            let mut h = s.chi_id[vid * hdim..(vid + 1) * hdim].to_vec();
            let d0 = DENSE_HAND + slot * s.hand_dense;
            for j in 0..s.hand_dense {
                let x = obs.dense[d0 + j];
                if x == 0.0 {
                    continue;
                }
                let base = j * hdim;
                for o in 0..hdim {
                    h[o] += s.chi_dense[base + o] * x;
                }
            }
            relu_inplace(&mut h);
            for o in 0..hdim {
                hand_sum[o] += h[o];
                if h[o] > hand_max[o] {
                    hand_max[o] = h[o];
                }
            }
        }

        let mut acc = s.b1.clone();
        saxpy_block(&mut acc, &s.loc_w, &loc_out, h1);
        saxpy_block(&mut acc, &s.hand_sum_w, &hand_sum, h1);
        saxpy_block(&mut acc, &s.hand_max_w, &hand_max, h1);

        if s.has_opp {
            let mut opp_sum = vec![0.0f32; hdim];
            let mut opp_max = vec![f32::NEG_INFINITY; hdim];
            let (id_tab, dense_tab) = if s.opp_uses_chi {
                (&s.chi_id, &s.chi_dense)
            } else {
                (&s.omega_id, &s.omega_dense)
            };
            for slot in 0..N_HAND {
                let vid = map_vid(obs.ids[ID_OPP_HAND + slot], vn);
                let mut h = id_tab[vid * hdim..(vid + 1) * hdim].to_vec();
                let d0 = DENSE_OPP_HAND + slot * s.opp_hand_dense;
                for j in 0..s.opp_hand_dense {
                    let x = obs.dense[d0 + j];
                    if x == 0.0 {
                        continue;
                    }
                    let base = j * hdim;
                    for o in 0..hdim {
                        h[o] += dense_tab[base + o] * x;
                    }
                }
                relu_inplace(&mut h);
                for o in 0..hdim {
                    opp_sum[o] += h[o];
                    if h[o] > opp_max[o] {
                        opp_max[o] = h[o];
                    }
                }
            }
            saxpy_block(&mut acc, &s.opp_sum_w, &opp_sum, h1);
            saxpy_block(&mut acc, &s.opp_max_w, &opp_max, h1);
        }

        self.add_obs_bags(&mut acc, &s.bag_table, vn, h1, obs);

        let g0 = s.dense_global;
        let gn = s.global_w.len() / h1;
        for j in 0..gn {
            let x = obs.dense[g0 + j];
            if x == 0.0 {
                continue;
            }
            let base = j * h1;
            for h in 0..h1 {
                acc[h] += s.global_w[base + h] * x;
            }
        }

        relu_inplace(&mut acc);
        let mut cur = acc;
        for i in 0..s.rest_w.len() {
            let out_n = s.rest_out[i];
            let in_n = cur.len();
            let w = &s.rest_w[i];
            let b = &s.rest_b[i];
            let mut nxt = vec![0.0f32; out_n];
            for o in 0..out_n {
                let mut sum = b[o];
                let row = o * in_n;
                for j in 0..in_n {
                    sum += w[row + j] * cur[j];
                }
                nxt[o] = sum;
            }
            if i + 1 < s.rest_w.len() {
                relu_inplace(&mut nxt);
            }
            cur = nxt;
        }
        cur[0]
    }
}

fn parse_arch_kind(arch: &Json) -> Result<ArchKind, NetError> {
    match arch.get("kind").and_then(|x| x.as_str()) {
        None | Some("flat") => Ok(ArchKind::Flat),
        Some("set") => Ok(ArchKind::Set),
        Some("set2") => Ok(ArchKind::Set2),
        Some(other) => Err(format!("arch.kind {other} unknown (want flat, set, or set2)").into()),
    }
}

fn parse_named_mlp(
    weights: &Json,
    key: &str,
    layer_dims: &[(usize, usize)],
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), NetError> {
    let arr = weights
        .get(key)
        .and_then(|x| x.as_array())
        .ok_or_else(|| NetError(format!("weights.{key} must be an array")))?;
    if arr.len() != layer_dims.len() {
        return Err(format!(
            "weights.{key} has {} layers, expected {}",
            arr.len(),
            layer_dims.len()
        )
        .into());
    }
    let mut ws = Vec::new();
    let mut bs = Vec::new();
    for (i, ((out_n, in_n), layer)) in layer_dims.iter().zip(arr.iter()).enumerate() {
        ws.push(matrix(
            layer.get("w"),
            &format!("weights.{key}[{i}].w"),
            *out_n,
            *in_n,
        )?);
        bs.push(vector(
            layer.get("b"),
            &format!("weights.{key}[{i}].b"),
            *out_n,
        )?);
    }
    Ok((ws, bs))
}

fn fold_encoder_first(
    w: &[f32],
    b: &[f32],
    emb: &[f32],
    out_n: usize,
    e: usize,
    vn: usize,
    dense_in: usize,
) -> (Vec<f32>, Vec<f32>) {
    let inn = e + dense_in;
    let mut id_t = vec![0.0f32; vn * out_n];
    let mut dense_t = vec![0.0f32; dense_in * out_n];
    for vid in 0..vn {
        for o in 0..out_n {
            let mut s = b[o];
            let row = o * inn;
            for ee in 0..e {
                s += w[row + ee] * emb[vid * e + ee];
            }
            id_t[vid * out_n + o] = s;
        }
    }
    for j in 0..dense_in {
        for o in 0..out_n {
            dense_t[j * out_n + o] = w[o * inn + e + j];
        }
    }
    (id_t, dense_t)
}

fn map_vid(id: u16, vn: usize) -> usize {
    let vid = id as usize;
    if vid < vn {
        vid
    } else {
        1
    }
}

fn saxpy_block(acc: &mut [f32], w: &[f32], x: &[f32], h1: usize) {
    let acc = &mut acc[..h1];
    for (j, &xj) in x.iter().enumerate() {
        if xj == 0.0 {
            continue;
        }
        saxpy_col(acc, &w[j * h1..j * h1 + h1], xj);
    }
}

#[inline(always)]
fn saxpy_col(acc: &mut [f32], col: &[f32], x: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if saxpy_avx2_ok() {
            unsafe { saxpy_col_avx2(acc, col, x) };
            return;
        }
    }
    saxpy_col_scalar(acc, col, x);
}

#[inline(always)]
fn saxpy_col_scalar(acc: &mut [f32], col: &[f32], x: f32) {
    let n = acc.len();
    debug_assert_eq!(col.len(), n);
    for h in 0..n {
        acc[h] += col[h] * x;
    }
}

#[cfg(target_arch = "x86_64")]
fn saxpy_avx2_ok() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| std::is_x86_feature_detected!("avx2"))
}

/// `acc[h] += col[h] * x` with AVX2 mul+add (two roundings, same as scalar).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn saxpy_col_avx2(acc: &mut [f32], col: &[f32], x: f32) {
    use std::arch::x86_64::*;
    let n = acc.len();
    debug_assert_eq!(col.len(), n);
    let xv = _mm256_set1_ps(x);
    let mut h = 0usize;
    while h + 8 <= n {
        let a = _mm256_loadu_ps(acc.as_ptr().add(h));
        let c = _mm256_loadu_ps(col.as_ptr().add(h));
        let y = _mm256_add_ps(a, _mm256_mul_ps(c, xv));
        _mm256_storeu_ps(acc.as_mut_ptr().add(h), y);
        h += 8;
    }
    while h < n {
        *acc.get_unchecked_mut(h) += *col.get_unchecked(h) * x;
        h += 1;
    }
}

/// `dims` is `[in, out0, out1, ...]` for the rest stack (first value = h1).
fn transpose_rest(ws: &[Vec<f32>], dims: &[usize]) -> Vec<Vec<f32>> {
    ws.iter()
        .enumerate()
        .map(|(i, w)| {
            let in_n = dims[i];
            let out_n = dims[i + 1];
            let mut t = vec![0.0f32; in_n * out_n];
            for o in 0..out_n {
                for j in 0..in_n {
                    t[j * out_n + o] = w[o * in_n + j];
                }
            }
            t
        })
        .collect()
}

fn transpose_mat(w: &[f32], out_n: usize, in_n: usize) -> Vec<f32> {
    let mut t = vec![0.0f32; in_n * out_n];
    for o in 0..out_n {
        for j in 0..in_n {
            t[j * out_n + o] = w[o * in_n + j];
        }
    }
    t
}

#[inline]
fn dense_all_zero(x: &[f32]) -> bool {
    for &v in x {
        if v != 0.0 {
            return false;
        }
    }
    true
}

/// φ of empty-id + zero dense, same op order as the per-call MLP.
fn empty_phi_from_tables(phi_id: &[f32], phi_w2: &[f32], phi_b2: &[f32], u: usize) -> Vec<f32> {
    let mut dst = phi_id[..u].to_vec();
    relu_inplace(&mut dst);
    let mut h2 = phi_b2.to_vec();
    for o in 0..u {
        let row = o * u;
        for j in 0..u {
            h2[o] += phi_w2[row + j] * dst[j];
        }
    }
    relu_inplace(&mut h2);
    h2
}

fn empty_relu_id(id_table: &[f32], dim: usize) -> Vec<f32> {
    let mut h = id_table[..dim].to_vec();
    relu_inplace(&mut h);
    h
}

pub(crate) fn parse_feature_proj(
    weights: &Json,
    root: &Json,
    emb: usize,
) -> Result<
    (
        Option<Vec<f32>>,
        Option<Vec<String>>,
        Option<Vec<f32>>,
        Option<Vec<String>>,
    ),
    NetError,
> {
    let feat = root.get("features");
    let card_names = feat
        .and_then(|f| f.get("card"))
        .and_then(|x| x.as_array())
        .map(string_list)
        .transpose()?;
    let loc_names = feat
        .and_then(|f| f.get("loc"))
        .and_then(|x| x.as_array())
        .map(string_list)
        .transpose()?;
    let wf_card = match weights.get("W_f_card") {
        Some(v) => {
            let names = card_names.as_ref().ok_or_else(|| {
                NetError("weights.W_f_card present but features.card missing".into())
            })?;
            Some(matrix(Some(v), "weights.W_f_card", emb, names.len())?)
        }
        None => None,
    };
    let wf_loc = match weights.get("W_f_loc") {
        Some(v) => {
            let names = loc_names.as_ref().ok_or_else(|| {
                NetError("weights.W_f_loc present but features.loc missing".into())
            })?;
            Some(matrix(Some(v), "weights.W_f_loc", emb, names.len())?)
        }
        None => None,
    };
    Ok((wf_card, card_names, wf_loc, loc_names))
}

pub(crate) fn string_list(arr: &Vec<Json>) -> Result<Vec<String>, NetError> {
    arr.iter()
        .map(|x| {
            x.as_str()
                .map(|s| s.to_string())
                .ok_or_else(|| NetError("feature name is not a string".into()))
        })
        .collect()
}

pub(crate) fn fold_features(
    trained: &Vocab,
    play: &Vocab,
    tables: Vec<Vec<f32>>,
    e: usize,
    db: Option<&CardDb>,
    wf_card: Option<&[f32]>,
    card_names: &[String],
    wf_loc: Option<&[f32]>,
    loc_names: &[String],
) -> Vec<Vec<f32>> {
    let layout = db.map(FeatureLayout::from_db);
    let trained_n = trained.len();
    let play_n = play.len();
    tables
        .into_iter()
        .enumerate()
        .map(|(ti, table)| {
            let loc_table = ti == 1;
            let mut out = vec![0.0f32; play_n * e];
            for (vid, s) in play.strings.iter().enumerate() {
                let trained_vid = trained.get(s) as usize;
                let trained_vid = if trained_vid < trained_n {
                    trained_vid
                } else {
                    1
                };
                let src = &table[trained_vid * e..(trained_vid + 1) * e];
                out[vid * e..(vid + 1) * e].copy_from_slice(src);
                if s == VOCAB_EMPTY_STR || s == VOCAB_UNKNOWN_STR || s == VOCAB_UNREVEALED_STR {
                    continue;
                }
                let Some(db) = db else { continue };
                let Some(layout) = layout.as_ref() else {
                    continue;
                };
                if loc_table {
                    let Some(w) = wf_loc else { continue };
                    if loc_names.is_empty() {
                        continue;
                    }
                    let feat = if let Ok(id) = db.loc_id(s) {
                        map_features_by_name(
                            &layout.loc_names,
                            &layout.encode_loc(db.location(id)),
                            loc_names,
                        )
                    } else {
                        vec![0.0; loc_names.len()]
                    };
                    add_proj(
                        &mut out[vid * e..(vid + 1) * e],
                        w,
                        e,
                        loc_names.len(),
                        &feat,
                    );
                } else {
                    let Some(w) = wf_card else { continue };
                    if card_names.is_empty() {
                        continue;
                    }
                    let feat = if let Ok(id) = db.id(s) {
                        map_features_by_name(
                            &layout.card_names,
                            &layout.encode_card(db.card(id)),
                            card_names,
                        )
                    } else {
                        vec![0.0; card_names.len()]
                    };
                    add_proj(
                        &mut out[vid * e..(vid + 1) * e],
                        w,
                        e,
                        card_names.len(),
                        &feat,
                    );
                }
            }
            out
        })
        .collect()
}

pub(crate) fn add_proj(dest: &mut [f32], w: &[f32], e: usize, f: usize, feat: &[f32]) {
    for ei in 0..e {
        let mut s = 0.0f32;
        let row = ei * f;
        for fi in 0..f {
            if fi < feat.len() {
                s += w[row + fi] * feat[fi];
            }
        }
        dest[ei] += s;
    }
}

fn slot_emb_table(slot: usize, tables: &[Vec<f32>]) -> &Vec<f32> {
    if slot < crate::bot::encode::N_BOARD {
        &tables[0]
    } else if slot < crate::bot::encode::N_BOARD + crate::bot::encode::N_LOC {
        &tables[1]
    } else {
        &tables[2]
    }
}

fn add_bag(acc: &mut [f32], table: &[f32], vn: usize, h1: usize, z: usize, ids: &[u16]) {
    for &id in ids {
        if id == VOCAB_EMPTY {
            continue;
        }
        let vid = id as usize;
        let vid = if vid < vn { vid } else { 1 };
        let base = (z * vn + vid) * h1;
        saxpy_col(acc, &table[base..base + h1], 1.0);
    }
}

pub(crate) fn relu_inplace(x: &mut [f32]) {
    for v in x {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

pub fn sigmoid(x: f32) -> f32 {
    if x > 16.0 {
        1.0
    } else if x < -16.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// `logit(clamp(p, 1e-4, 1-1e-4))`. Matches `py/value_arch.py`.
pub fn logit_prob(p: f32) -> f32 {
    let p = p.clamp(1e-4, 1.0 - 1e-4);
    (p / (1.0 - p)).ln()
}

pub(crate) fn as_u32(v: Option<&Json>, name: &str) -> Result<u32, NetError> {
    v.and_then(|x| x.as_u64())
        .map(|n| n as u32)
        .ok_or_else(|| NetError(format!("missing/invalid {name}")))
}

pub(crate) fn as_usize(v: Option<&Json>, name: &str) -> Result<usize, NetError> {
    v.and_then(|x| x.as_u64())
        .map(|n| n as usize)
        .ok_or_else(|| NetError(format!("missing/invalid {name}")))
}

pub(crate) fn matrix(
    v: Option<&Json>,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, NetError> {
    let arr = v
        .and_then(|x| x.as_array())
        .ok_or_else(|| NetError(format!("{name}: expected matrix")))?;
    if arr.len() != rows {
        return Err(format!("{name}: {rows} rows, got {}", arr.len()).into());
    }
    let mut out = Vec::with_capacity(rows * cols);
    for (r, row) in arr.iter().enumerate() {
        let row = row
            .as_array()
            .ok_or_else(|| NetError(format!("{name}[{r}]: expected row")))?;
        if row.len() != cols {
            return Err(format!("{name}[{r}]: {cols} cols, got {}", row.len()).into());
        }
        for x in row {
            out.push(
                x.as_f64()
                    .ok_or_else(|| NetError(format!("{name}: not a number")))?
                    as f32,
            );
        }
    }
    Ok(out)
}

pub(crate) fn vector(v: Option<&Json>, name: &str, n: usize) -> Result<Vec<f32>, NetError> {
    let arr = v
        .and_then(|x| x.as_array())
        .ok_or_else(|| NetError(format!("{name}: expected vector")))?;
    if arr.len() != n {
        return Err(format!("{name}: len {n}, got {}", arr.len()).into());
    }
    arr.iter()
        .map(|x| {
            x.as_f64()
                .map(|f| f as f32)
                .ok_or_else(|| NetError(format!("{name}: not a number")))
        })
        .collect()
}

/// Shared net handle for `MatrixPolicy`.
pub type SharedNet = Arc<ValueNet>;

#[cfg(test)]
mod set_fast_tests {
    use super::*;
    use crate::bot::encode::{
        encode_layout, layout_json_for, HAND_DENSE, OPP_HAND_DENSE, SLOT_DENSE as SD,
    };
    use crate::db::CardDb;
    use crate::game::{self, Setup};
    use crate::rng::Rng;
    use crate::sim::random_plan;
    use crate::state::{HandCard, Phase, Unit, LOCATIONS, SPACES};
    use std::path::Path;

    fn fill_pat(rows: usize, cols: usize, salt: u32) -> Vec<Vec<f32>> {
        (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| {
                        let v = r
                            .wrapping_mul(17)
                            .wrapping_add(c.wrapping_mul(13))
                            .wrapping_add(salt as usize);
                        (v % 21) as f32 * 0.03 - 0.3
                    })
                    .collect()
            })
            .collect()
    }

    fn fill_vec(n: usize, salt: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = i.wrapping_mul(19).wrapping_add(salt as usize);
                (v % 21) as f32 * 0.03 - 0.3
            })
            .collect()
    }

    /// Default set encoder dims (32 / 64 / 32) with a modest trunk.
    fn default_dim_set_json() -> String {
        let e = 8usize;
        let u = 32usize;
        let l = 64usize;
        let h = 32usize;
        let h1 = 64usize;
        let h2 = 32usize;
        let inn = set_trunk_in_dim(e, l, h, LAYOUT_VERSION);
        let vn = 4usize;
        let z = fill_pat(vn, e, 1);
        serde_json::json!({
            "format_version": 1,
            "encoding": layout_json_for(LAYOUT_VERSION),
            "vocab": ["", "<unknown>", "<unrevealed>", "dummy"],
            "arch": {
                "kind": "set",
                "emb": e,
                "hidden": [h1, h2],
                "set_unit": u,
                "set_loc": l,
                "set_hand": h
            },
            "weights": {
                "emb_board": z.clone(),
                "emb_loc": fill_pat(vn, e, 2),
                "emb_hand": fill_pat(vn, e, 3),
                "emb_deck": fill_pat(vn, e, 4),
                "emb_own_gy": fill_pat(vn, e, 5),
                "emb_opp_gy": fill_pat(vn, e, 6),
                "emb_leg": fill_pat(vn, e, 7),
                "phi": [
                    { "w": fill_pat(u, e + SD, 8), "b": fill_vec(u, 9) },
                    { "w": fill_pat(u, u, 10), "b": fill_vec(u, 11) },
                ],
                "psi": [{ "w": fill_pat(l, 2 * u + e + LOC_DENSE, 12), "b": fill_vec(l, 13) }],
                "chi": [{ "w": fill_pat(h, e + HAND_DENSE, 14), "b": fill_vec(h, 15) }],
                "omega": [{ "w": fill_pat(h, e + OPP_HAND_DENSE, 16), "b": fill_vec(h, 17) }],
                "layers": [
                    { "w": fill_pat(h1, inn, 18), "b": fill_vec(h1, 19) },
                    { "w": fill_pat(h2, h1, 20), "b": fill_vec(h2, 21) },
                    { "w": fill_pat(1, h2, 22), "b": [0.05] },
                ]
            },
            "meta": { "test": true }
        })
        .to_string()
    }

    fn default_dim_set_v4_json() -> String {
        let e = 8usize;
        let u = 32usize;
        let l = 64usize;
        let h = 32usize;
        let h1 = 64usize;
        let h2 = 32usize;
        let inn = set_trunk_in_dim(e, l, h, LAYOUT_VERSION_V4);
        let vn = 4usize;
        let z = fill_pat(vn, e, 1);
        serde_json::json!({
            "format_version": 1,
            "encoding": layout_json_for(LAYOUT_VERSION_V4),
            "vocab": ["", "<unknown>", "<unrevealed>", "dummy"],
            "arch": {
                "kind": "set",
                "emb": e,
                "hidden": [h1, h2],
                "set_unit": u,
                "set_loc": l,
                "set_hand": h
            },
            "weights": {
                "emb_board": z.clone(),
                "emb_loc": fill_pat(vn, e, 2),
                "emb_hand": fill_pat(vn, e, 3),
                "emb_deck": fill_pat(vn, e, 4),
                "emb_opp_deck": fill_pat(vn, e, 25),
                "emb_own_gy": fill_pat(vn, e, 5),
                "emb_opp_gy": fill_pat(vn, e, 6),
                "emb_leg": fill_pat(vn, e, 7),
                "phi": [
                    { "w": fill_pat(u, e + SD, 8), "b": fill_vec(u, 9) },
                    { "w": fill_pat(u, u, 10), "b": fill_vec(u, 11) },
                ],
                "psi": [{ "w": fill_pat(l, 2 * u + e + LOC_DENSE, 12), "b": fill_vec(l, 13) }],
                "chi": [{ "w": fill_pat(h, e + HAND_DENSE, 14), "b": fill_vec(h, 15) }],
                "layers": [
                    { "w": fill_pat(h1, inn, 18), "b": fill_vec(h1, 19) },
                    { "w": fill_pat(h2, h1, 20), "b": fill_vec(h2, 21) },
                    { "w": fill_pat(1, h2, 22), "b": [0.05] },
                ]
            },
            "meta": { "test": true }
        })
        .to_string()
    }

    fn default_dim_set2_json() -> String {
        let e = 8usize;
        let u = 32usize;
        let l = 64usize;
        let h = 32usize;
        let p = 32usize;
        let h1 = 64usize;
        let h2 = 32usize;
        let inn = set_trunk_in_dim(e, l, h, LAYOUT_VERSION);
        let vn = 4usize;
        let z = fill_pat(vn, e, 1);
        serde_json::json!({
            "format_version": 1,
            "encoding": layout_json_for(LAYOUT_VERSION),
            "vocab": ["", "<unknown>", "<unrevealed>", "dummy"],
            "arch": {
                "kind": "set2",
                "emb": e,
                "hidden": [h1, h2],
                "set_unit": u,
                "set_loc": l,
                "set_hand": h,
                "set_pair": p
            },
            "weights": {
                "emb_board": z.clone(),
                "emb_loc": fill_pat(vn, e, 2),
                "emb_hand": fill_pat(vn, e, 3),
                "emb_deck": fill_pat(vn, e, 4),
                "emb_own_gy": fill_pat(vn, e, 5),
                "emb_opp_gy": fill_pat(vn, e, 6),
                "emb_leg": fill_pat(vn, e, 7),
                "phi": [
                    { "w": fill_pat(u, e + SD, 8), "b": fill_vec(u, 9) },
                    { "w": fill_pat(u, u, 10), "b": fill_vec(u, 11) },
                ],
                "rho": [{ "w": fill_pat(p, 2 * u, 23), "b": fill_vec(p, 24) }],
                "psi": [{ "w": fill_pat(l, 4 * u + 2 * p + e + LOC_DENSE, 12), "b": fill_vec(l, 13) }],
                "chi": [{ "w": fill_pat(h, e + HAND_DENSE, 14), "b": fill_vec(h, 15) }],
                "omega": [{ "w": fill_pat(h, e + OPP_HAND_DENSE, 16), "b": fill_vec(h, 17) }],
                "layers": [
                    { "w": fill_pat(h1, inn, 18), "b": fill_vec(h1, 19) },
                    { "w": fill_pat(h2, h1, 20), "b": fill_vec(h2, 21) },
                    { "w": fill_pat(1, h2, 22), "b": [0.05] },
                ]
            },
            "meta": { "test": true }
        })
        .to_string()
    }

    fn load_trained_set(db: &CardDb) -> Option<ValueNet> {
        let p = Path::new("/tmp/kestrel-set-net/set.json");
        if p.is_file() {
            Some(ValueNet::load_with_db(p, Some(db)).expect("trained set net"))
        } else {
            None
        }
    }

    fn load_sets() -> CardDb {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
        CardDb::load_dir(&dir).expect("cards/sets")
    }

    fn load_deck(db: &CardDb, name: &str) -> Vec<crate::db::CardId> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../decks")
            .join(name);
        db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
            .unwrap()
    }

    fn put_named(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, name: &str) {
        let id = db.id(name).expect(name);
        let c = db.card(id);
        let uid = st.alloc_uid();
        st.board[p][l][s] = Some(Unit {
            uid,
            card: id,
            owner: p as u8,
            power: c.power,
            health: c.health,
            damage: 0,
            traits: c.traits.clone(),
            moved_this_round: false,
            move_used: false,
            played_this_round: false,
            doomed: false,
            muted: false,
            eor_power: 0,
            eor_health: 0,
            eor_grant: Default::default(),
        });
    }

    fn into_hand(st: &mut State, p: usize, card: crate::db::CardId) {
        let uid = st.alloc_uid();
        st.players[p].hand.push(HandCard {
            uid,
            card,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        });
    }

    fn empty_board(db: &CardDb) -> State {
        let v = db.id("musketeer").unwrap();
        let leg = db.id("king-arthur").unwrap();
        let deck: Vec<u16> = std::iter::once(leg)
            .chain(std::iter::repeat(v).take(24))
            .collect();
        let blank = db.loc_id("loc-the-well").unwrap();
        let mut st = game::new_game(
            db,
            &Setup {
                decks: [deck.clone(), deck],
                location_pool: vec![blank; 3],
                seed: 7,
            },
        );
        game::mulligan(db, &mut st, 0, 0);
        game::mulligan(db, &mut st, 1, 0);
        for p in 0..2 {
            st.players[p].hand.clear();
            st.players[p].graveyard.clear();
        }
        st.priority = 0;
        for loc in st.locations.iter_mut() {
            loc.id = blank;
            loc.revealed = true;
        }
        st
    }

    fn collect_plan_obs(db: &CardDb, net: &ValueNet, n: usize, seed: u64) -> Vec<Obs> {
        let d0 = load_deck(db, "three-pigs.json");
        let d1 = load_deck(db, "king-arthur.json");
        let pool = db.supported_locations();
        let mut out = Vec::with_capacity(n);
        let mut game_seed = seed;
        while out.len() < n {
            let mut st = game::new_game(
                db,
                &Setup {
                    decks: [d0.clone(), d1.clone()],
                    location_pool: pool.clone(),
                    seed: game_seed,
                },
            );
            let mut rng = Rng::new(game_seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 1);
            game::mulligan(db, &mut st, 0, rng.below(16) as u8);
            game::mulligan(db, &mut st, 1, rng.below(16) as u8);
            while st.phase == Phase::Plan && st.round <= 200 && out.len() < n {
                for me in 0..2 {
                    if out.len() >= n {
                        break;
                    }
                    let mut obs = Obs::default();
                    encode_layout(&st, db, me, &net.vocab, &mut obs, net.layout_version);
                    out.push(obs);
                }
                if out.len() >= n {
                    break;
                }
                let a = random_plan(&st, db, 0, &mut rng);
                let b = random_plan(&st, db, 1, &mut rng);
                game::resolve_round(db, &mut st, [&a, &b]);
            }
            game_seed += 1;
        }
        out
    }

    fn assert_encoder_empty_slots_are_zero_dense(obs: &Obs) {
        for slot in 0..N_BOARD {
            if obs.ids[slot] == VOCAB_EMPTY {
                let d0 = slot * SLOT_DENSE;
                assert!(
                    dense_all_zero(&obs.dense[d0..d0 + SLOT_DENSE]),
                    "empty board slot {slot} has nonzero dense"
                );
            }
        }
        for slot in 0..N_HAND {
            if obs.ids[ID_HAND + slot] == VOCAB_EMPTY {
                let d0 = DENSE_HAND + slot * HAND_DENSE;
                assert!(
                    dense_all_zero(&obs.dense[d0..d0 + HAND_DENSE]),
                    "empty hand slot {slot} has nonzero dense"
                );
            }
            if obs.ids[ID_OPP_HAND + slot] == VOCAB_EMPTY {
                let d0 = DENSE_OPP_HAND + slot * OPP_HAND_DENSE;
                assert!(
                    dense_all_zero(&obs.dense[d0..d0 + OPP_HAND_DENSE]),
                    "empty opp-hand slot {slot} has nonzero dense"
                );
            }
        }
    }

    fn parity(net: &ValueNet, obs: &[Obs]) -> (f32, usize) {
        let mut max_abs = 0.0f32;
        let mut n_exact = 0usize;
        for o in obs {
            let a = net.logit(o);
            let b = net.logit_set_reference(o);
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
            if a.to_bits() == b.to_bits() {
                n_exact += 1;
            }
        }
        (max_abs, n_exact)
    }

    #[test]
    fn logit_set_matches_reference_on_midgame_and_full_boards() {
        let net = ValueNet::from_json(&default_dim_set_json()).unwrap();
        assert_eq!(net.kind, ArchKind::Set);
        let db = load_sets();
        let mut obs = collect_plan_obs(&db, &net, 2000, 42);
        assert_eq!(obs.len(), 2000);

        let mut full = empty_board(&db);
        for p in 0..2 {
            for l in 0..LOCATIONS {
                for s in 0..SPACES {
                    put_named(&db, &mut full, p, l, s, "musketeer");
                }
            }
            let card = db.id("musketeer").unwrap();
            while full.players[p].hand.len() < N_HAND {
                into_hand(&mut full, p, card);
            }
        }
        let mut full_obs = Obs::default();
        encode_layout(&full, &db, 0, &net.vocab, &mut full_obs, net.layout_version);
        let mut full_opp = Obs::default();
        encode_layout(&full, &db, 1, &net.vocab, &mut full_opp, net.layout_version);
        obs.push(full_obs);
        obs.push(full_opp);

        let mut empty = Obs::default();
        obs.push(empty.clone());
        empty.dense[0] = 1.0;
        obs.push(empty);

        for o in &obs[..obs.len() - 1] {
            assert_encoder_empty_slots_are_zero_dense(o);
        }
        let dirty = obs.last().unwrap();
        assert_eq!(dirty.ids[0], VOCAB_EMPTY);
        assert_ne!(dirty.dense[0], 0.0);

        let n = obs.len();
        let (max_abs, n_exact) = parity(&net, &obs);
        assert!(
            n_exact == n || max_abs <= 1e-5,
            "set logit vs reference: {n_exact}/{n} exact, max abs {max_abs}"
        );

        if let Some(trained) = load_trained_set(&db) {
            let mut tobs = collect_plan_obs(&db, &trained, 2000, 42);
            let mut tfull = Obs::default();
            encode_layout(
                &full,
                &db,
                0,
                &trained.vocab,
                &mut tfull,
                trained.layout_version,
            );
            tobs.push(tfull);
            let (tmax, texact) = parity(&trained, &tobs);
            assert!(
                texact == tobs.len() || tmax <= 1e-5,
                "trained set logit vs reference: {texact}/{} exact, max abs {tmax}",
                tobs.len()
            );
            eprintln!(
                "patterned {n} obs {n_exact} exact max_abs {max_abs:.3e}; trained {} obs {texact} exact max_abs {tmax:.3e}",
                tobs.len()
            );
        } else {
            eprintln!("patterned {n} obs {n_exact} exact max_abs {max_abs:.3e}");
        }
    }

    #[test]
    fn empty_id_nonzero_dense_is_not_the_empty_cache() {
        let net = ValueNet::from_json(&default_dim_set_json()).unwrap();
        let empty = Obs::default();
        let mut dirty = Obs::default();
        dirty.dense[0] = 1.0;
        let a = net.logit(&empty);
        let b = net.logit(&dirty);
        assert_ne!(
            a.to_bits(),
            b.to_bits(),
            "empty-id + nonzero dense must not reuse the empty φ cache"
        );
        assert_eq!(b.to_bits(), net.logit_set_reference(&dirty).to_bits());
        assert_eq!(a.to_bits(), net.logit_set_reference(&empty).to_bits());
    }

    #[test]
    fn layout4_set_loads_and_matches_reference() {
        let net = ValueNet::from_json(&default_dim_set_v4_json()).unwrap();
        assert_eq!(net.kind, ArchKind::Set);
        assert_eq!(net.layout_version, LAYOUT_VERSION_V4);
        assert!(net.set.as_ref().unwrap().opp_uses_chi);
        assert!(net.id_opp_deck.is_some());
        let empty = Obs::default();
        let a = net.logit(&empty);
        assert_eq!(a.to_bits(), net.logit_set_reference(&empty).to_bits());
        let mut dirty = Obs::default();
        dirty.ids[ID_OPP_HAND] = 3;
        dirty.dense[DENSE_OPP_HAND] = 1.0;
        dirty.ids[net.id_opp_deck.unwrap()] = 3;
        let b = net.logit(&dirty);
        assert_eq!(b.to_bits(), net.logit_set_reference(&dirty).to_bits());
        assert_ne!(a.to_bits(), b.to_bits());
    }

    #[test]
    fn layout4_refuses_flat_and_set2() {
        let mut v: serde_json::Value = serde_json::from_str(&default_dim_set_v4_json()).unwrap();
        v["arch"].as_object_mut().unwrap().remove("kind");
        let err = ValueNet::from_json(&v.to_string()).unwrap_err();
        assert!(err.0.contains("arch.kind set"), "flat refusal: {}", err.0);
        v["arch"]["kind"] = serde_json::json!("set2");
        v["arch"]["set_pair"] = serde_json::json!(32);
        let err = ValueNet::from_json(&v.to_string()).unwrap_err();
        assert!(err.0.contains("arch.kind set"), "set2 refusal: {}", err.0);
    }

    #[test]
    fn set2_empty_id_nonzero_dense_is_not_the_empty_cache() {
        let net = ValueNet::from_json(&default_dim_set2_json()).unwrap();
        assert_eq!(net.kind, ArchKind::Set2);
        let empty = Obs::default();
        let mut dirty = Obs::default();
        dirty.dense[0] = 1.0;
        let a = net.logit(&empty);
        let b = net.logit(&dirty);
        assert_ne!(
            a.to_bits(),
            b.to_bits(),
            "empty-id + nonzero dense must not reuse the empty φ/ρ caches"
        );
    }

    /// `cargo test --release -p kestrel-engine --lib set_forward_timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn set_forward_timing() {
        use std::time::Instant;
        let db = load_sets();
        let set_path = Path::new("/tmp/kestrel-set-net/set.json");
        let net = if set_path.is_file() {
            ValueNet::load_with_db(set_path, Some(&db)).expect("trained set net")
        } else {
            ValueNet::from_json(&default_dim_set_json()).unwrap()
        };
        assert_eq!(net.kind, ArchKind::Set);
        let obs = collect_plan_obs(&db, &net, 256, 9);
        let mut st = empty_board(&db);
        put_named(&db, &mut st, 0, 0, 0, "musketeer");

        fn median_ns(mut times: Vec<u64>) -> u64 {
            times.sort_unstable();
            times[times.len() / 2]
        }
        fn bench(label: &str, mut f: impl FnMut() -> f32) -> u64 {
            for _ in 0..200 {
                let _ = f();
            }
            let mut times = Vec::with_capacity(10_000);
            let mut acc = 0.0f32;
            for _ in 0..10_000 {
                let t = Instant::now();
                acc += f();
                times.push(t.elapsed().as_nanos() as u64);
            }
            let med = median_ns(times);
            eprintln!("{label} median {med} ns/eval  checksum {acc}");
            med
        }

        let empty = Obs::default();
        let _ = bench("set logit empty-obs (fast)", || net.logit(&empty));
        let _ = bench("set logit empty-obs (reference)", || {
            net.logit_set_reference(&empty)
        });
        let nobs = obs.len();
        let mut i = 0usize;
        let set_logit = bench("set logit mixed (fast)", || {
            let z = net.logit(&obs[i % nobs]);
            i += 1;
            z
        });
        i = 0;
        let set_ref = bench("set logit (reference)", || {
            let z = net.logit_set_reference(&obs[i % nobs]);
            i += 1;
            z
        });
        let set_value = bench("set value (encode+fast)", || net.value(&st, &db, 0));

        let flat_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../wasm/nets/strongest.json");
        if flat_path.is_file() {
            let bundled = ValueNet::load_with_db(&flat_path, Some(&db)).expect("bundled strongest");
            if bundled.kind == ArchKind::Flat {
                let mut fobs = Obs::default();
                encode_layout(
                    &st,
                    &db,
                    0,
                    &bundled.vocab,
                    &mut fobs,
                    bundled.layout_version,
                );
                let flat_logit = bench("flat logit (strongest)", || bundled.logit(&fobs));
                let flat_value = bench("flat value (encode+folded)", || bundled.value(&st, &db, 0));
                eprintln!(
                    "ratio set/flat logit {:.2}  set-fast/reference {:.2}  set-value/flat-value {:.2}",
                    set_logit as f64 / flat_logit as f64,
                    set_logit as f64 / set_ref as f64,
                    set_value as f64 / flat_value as f64
                );
            } else {
                eprintln!("bundled strongest is {:?}; skip flat timing", bundled.kind);
                eprintln!(
                    "set-fast/reference {:.2}",
                    set_logit as f64 / set_ref as f64
                );
            }
        }

        let set2 = ValueNet::from_json(&default_dim_set2_json()).unwrap();
        assert_eq!(set2.kind, ArchKind::Set2);
        let mut i2 = 0usize;
        let nobs2 = obs.len();
        let set2_logit = bench("set2 logit mixed (fast)", || {
            let z = set2.logit(&obs[i2 % nobs2]);
            i2 += 1;
            z
        });
        let _ = bench("set2 logit empty-obs (fast)", || set2.logit(&empty));
        eprintln!(
            "ratio set2/set logit {:.2}",
            set2_logit as f64 / set_logit as f64
        );
    }
}
