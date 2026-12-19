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
    id_leg_for, id_opp_gy_for, id_own_gy_for, ids_len_for, in_dim_for, layout_json_for,
    n_opp_hand_for, n_slots_for, opp_hand_dense_for, set_trunk_in_dim, x_col_bag_for,
    x_col_for_dense_for, x_col_slot_emb_for, Obs, Vocab, DENSE_HAND, DENSE_LOC, DENSE_OPP_HAND,
    ID_HAND, ID_LOC, ID_OPP_HAND, LAYOUT_VERSION, LAYOUT_VERSION_V1, LAYOUT_VERSION_V2, LOC_DENSE,
    N_BAGS, N_BOARD, N_DECK, N_GY, N_HAND, N_LEG, N_LOC, SLOT_DENSE, VOCAB_EMPTY, VOCAB_EMPTY_STR,
    VOCAB_UNKNOWN_STR, VOCAB_UNREVEALED_STR,
};
use crate::bot::eval::EvalVersion;
use crate::bot::features::{map_features_by_name, FeatureLayout};
use crate::db::CardDb;
use crate::state::State;

const FORMAT_VERSION: u32 = 1;

/// Spaces per location on one side. Board is me then opponent, location-major.
const SPACES_PER_LOC: usize = N_BOARD / (2 * N_LOC);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchKind {
    Flat,
    Set,
}

/// Folded set-architecture tables. Empty slots still run through φ / χ / ω.
#[derive(Clone)]
struct SetArch {
    unit: usize,
    loc: usize,
    hand: usize,
    has_opp: bool,
    hand_dense: usize,
    opp_hand_dense: usize,
    dense_global: usize,
    /// `V * U`. Includes φ first-layer bias + folded board embedding.
    phi_id: Vec<f32>,
    /// Feature-major `SLOT_DENSE * U`.
    phi_dense: Vec<f32>,
    /// `[U, U]` row-major.
    phi_w2: Vec<f32>,
    phi_b2: Vec<f32>,
    /// `V * L`. Includes ψ bias + folded location embedding.
    psi_id: Vec<f32>,
    /// `[L, U]` row-major, own-φ slice of ψ.
    psi_own: Vec<f32>,
    psi_opp: Vec<f32>,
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
    rest_w: Vec<Vec<f32>>,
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
    id_own_gy: usize,
    id_opp_gy: usize,
    id_leg: usize,
    /// Ensemble members. Empty for a single net.
    pub members: Vec<ValueNet>,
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
        let mut ens = members[0].clone();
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
        if layout != LAYOUT_VERSION_V1 && layout != LAYOUT_VERSION_V2 && layout != LAYOUT_VERSION {
            return Err(format!(
                "net encoding layout_version {layout}, compiled {LAYOUT_VERSION} (v1 and v2 nets still load)"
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
        let embs = [
            "emb_board",
            "emb_loc",
            "emb_hand",
            "emb_deck",
            "emb_own_gy",
            "emb_opp_gy",
            "emb_leg",
        ];
        let mut emb_tables: Vec<Vec<f32>> = Vec::with_capacity(embs.len());
        for name in embs {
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

        if kind == ArchKind::Set {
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
            id_own_gy,
            id_opp_gy,
            id_leg,
            members: Vec::new(),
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
        for i in 0..self.members.len() {
            let m = &self.members[i];
            let reuse = encoded
                && self.members[i - 1].layout_version == m.layout_version
                && self.members[i - 1].vocab.strings == m.vocab.strings;
            if !reuse {
                encode_layout(st, db, me, &m.vocab, &mut obs, m.layout_version);
                encoded = true;
            }
            let mut z = m.logit(&obs);
            if m.residual {
                let h = crate::bot::eval::evaluate_weighted(st, db, me, &m.residual_base.weights());
                z += logit_prob(h);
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
    ) -> Result<Self, NetError> {
        let arch = v
            .get("arch")
            .ok_or_else(|| NetError("net.json missing arch".into()))?;
        let set_unit = as_usize(arch.get("set_unit"), "arch.set_unit")?;
        let set_loc = as_usize(arch.get("set_loc"), "arch.set_loc")?;
        let set_hand = as_usize(arch.get("set_hand"), "arch.set_hand")?;
        if set_unit == 0 || set_loc == 0 || set_hand == 0 {
            return Err("arch.set_unit / set_loc / set_hand must be > 0".into());
        }
        let hd = hand_dense_for(layout);
        let ohd = opp_hand_dense_for(layout);
        let n_opp = n_opp_hand_for(layout);
        let has_opp = n_opp > 0;
        let global_n = global_dense_for(layout);
        let dense_global = dense_global_for(layout);

        let (phi_w, phi_b) = parse_named_mlp(
            weights,
            "phi",
            &[(set_unit, emb + SLOT_DENSE), (set_unit, set_unit)],
        )?;
        let (psi_w, psi_b) =
            parse_named_mlp(weights, "psi", &[(set_loc, 2 * set_unit + emb + LOC_DENSE)])?;
        let (chi_w, chi_b) = parse_named_mlp(weights, "chi", &[(set_hand, emb + hd)])?;
        let (omega_w, omega_b) = if has_opp {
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
        let psi_inn = 2 * set_unit + emb + LOC_DENSE;
        let mut psi_id = vec![0.0f32; vn * set_loc];
        let col_emb = 2 * set_unit;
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
        for o in 0..set_loc {
            let row = o * psi_inn;
            for j in 0..set_unit {
                psi_own[o * set_unit + j] = psi_w[0][row + j];
                psi_opp[o * set_unit + j] = psi_w[0][row + set_unit + j];
            }
        }
        let mut psi_dense = vec![0.0f32; LOC_DENSE * set_loc];
        let col_d = 2 * set_unit + emb;
        for j in 0..LOC_DENSE {
            for o in 0..set_loc {
                psi_dense[j * set_loc + o] = psi_w[0][o * psi_inn + col_d + j];
            }
        }
        let (chi_id, chi_dense) =
            fold_encoder_first(&chi_w[0], &chi_b[0], &emb_tables[2], set_hand, emb, vn, hd);
        let (omega_id, omega_dense) = if has_opp {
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
        let mut bag_table = vec![0.0f32; N_BAGS * vn * h1];
        for z in 0..N_BAGS {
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
        col += N_BAGS * emb;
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

        let set = SetArch {
            unit: set_unit,
            loc: set_loc,
            hand: set_hand,
            has_opp,
            hand_dense: hd,
            opp_hand_dense: ohd,
            dense_global,
            phi_id,
            phi_dense,
            phi_w2: phi_w[1].clone(),
            phi_b2: phi_b[1].clone(),
            psi_id,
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
            kind: ArchKind::Set,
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
            id_own_gy: id_own_gy_for(layout),
            id_opp_gy: id_opp_gy_for(layout),
            id_leg: id_leg_for(layout),
            members: Vec::new(),
        })
    }

    fn logit_set(&self, obs: &Obs) -> f32 {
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
            for slot in 0..N_HAND {
                let vid = map_vid(obs.ids[ID_OPP_HAND + slot], vn);
                let mut h = s.omega_id[vid * hdim..(vid + 1) * hdim].to_vec();
                let d0 = DENSE_OPP_HAND + slot * s.opp_hand_dense;
                for j in 0..s.opp_hand_dense {
                    let x = obs.dense[d0 + j];
                    if x == 0.0 {
                        continue;
                    }
                    let base = j * hdim;
                    for o in 0..hdim {
                        h[o] += s.omega_dense[base + o] * x;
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

        add_bag(
            &mut acc,
            &s.bag_table,
            vn,
            h1,
            0,
            &obs.ids[self.id_deck..self.id_deck + N_DECK],
        );
        add_bag(
            &mut acc,
            &s.bag_table,
            vn,
            h1,
            1,
            &obs.ids[self.id_own_gy..self.id_own_gy + N_GY],
        );
        add_bag(
            &mut acc,
            &s.bag_table,
            vn,
            h1,
            2,
            &obs.ids[self.id_opp_gy..self.id_opp_gy + N_GY],
        );
        add_bag(
            &mut acc,
            &s.bag_table,
            vn,
            h1,
            3,
            &obs.ids[self.id_leg..self.id_leg + N_LEG],
        );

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
        Some(other) => Err(format!("arch.kind {other} unknown (want flat or set)").into()),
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
    for (j, &xj) in x.iter().enumerate() {
        if xj == 0.0 {
            continue;
        }
        let base = j * h1;
        for h in 0..h1 {
            acc[h] += w[base + h] * xj;
        }
    }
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
        for h in 0..h1 {
            acc[h] += table[base + h];
        }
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
