//! Policy-net inference for ranking root plays (`rank_anchors`).
//!
//! `from_json` / `from_bytes` are wasm-safe; `load` reads the filesystem.
//! Play features share [`encode_policy_play`] with datagen.

use std::path::Path;

use serde_json::Value as Json;

use crate::bot::encode::{
    dense_len_for, encode_layout, hand_dense_for, id_deck_for, id_leg_for, id_opp_gy_for,
    id_own_gy_for, ids_len_for, in_dim_for, n_opp_hand_for, opp_hand_dense_for, Obs, Vocab,
    ID_BOARD, ID_HAND, ID_LOC, ID_OPP_HAND, LAYOUT_VERSION, LAYOUT_VERSION_V1, LAYOUT_VERSION_V2,
    LOC_DENSE, N_BOARD, N_DECK, N_GY, N_HAND, N_LEG, N_LOC, SLOT_DENSE, VOCAB_EMPTY,
};
use crate::bot::net::{
    as_u32, as_usize, fold_features, matrix, parse_feature_proj, relu_inplace, vector, NetError,
};
use crate::db::{CardDb, CardId};
use crate::game;
use crate::plan::{Play, Target};
use crate::state::{State, Uid, LOCATIONS, SPACES};

const FORMAT_VERSION: u32 = 1;
const KIND: &str = "policy";

/// Policy-play id columns (shard vocab, same as the value encoder).
pub const POLICY_IDS_LEN: usize = 2;
/// Dense length of a policy-play row. See [`POLICY_DENSE_FIELDS`].
pub const POLICY_DENSE_LEN: usize = 3 + LOCATIONS + SPACES + 6 + LOCATIONS + 4;

pub const POLICY_IDS_FIELDS: &[&str] = &["acting_card", "target_card"];
pub const POLICY_DENSE_FIELDS: &[&str] = &[
    "kind_unit",
    "kind_spell",
    "kind_move",
    "loc_0",
    "loc_1",
    "loc_2",
    "space_0",
    "space_1",
    "space_2",
    "tgt_none",
    "tgt_own_char",
    "tgt_opp_char",
    "tgt_own_barrier",
    "tgt_opp_barrier",
    "tgt_space",
    "tgt_loc_0",
    "tgt_loc_1",
    "tgt_loc_2",
    "n_targets",
    "n_choices",
    "cost",
    "in_legal",
];

const _: () = assert!(POLICY_DENSE_FIELDS.len() == POLICY_DENSE_LEN);
const _: () = assert!(POLICY_IDS_FIELDS.len() == POLICY_IDS_LEN);

/// Index of `in_legal` in [`POLICY_DENSE_FIELDS`].
pub const POLICY_IN_LEGAL: usize = 21;

fn hand_card_id(st: &State, me: usize, uid: Uid) -> Option<CardId> {
    st.players[me]
        .hand
        .iter()
        .find(|h| h.uid == uid)
        .map(|h| h.card)
}

fn hand_card_cost(st: &State, db: &CardDb, me: usize, uid: Uid) -> f32 {
    st.players[me]
        .hand
        .iter()
        .find(|h| h.uid == uid)
        .map(|h| game::card_cost(st, db, me, h) as f32)
        .unwrap_or(0.0)
}

fn move_unit_card(st: &State, uid: Uid) -> Option<CardId> {
    st.find_uid(uid)
        .and_then(|(p, l, s)| st.board[p][l][s].as_ref().map(|u| u.card))
}

/// Encode one root play. Shared by datagen shards and [`PolicyNet::logits`].
pub fn encode_policy_play(
    st: &State,
    db: &CardDb,
    vocab: &Vocab,
    me: usize,
    play: &Play,
    in_legal: bool,
) -> ([u16; POLICY_IDS_LEN], [f32; POLICY_DENSE_LEN]) {
    let mut dense = [0.0f32; POLICY_DENSE_LEN];
    let (acting, loc_space, targets, n_choices, cost) = match play {
        Play::Unit {
            hand,
            l,
            s,
            targets,
            choices,
        } => {
            dense[0] = 1.0;
            (
                hand_card_id(st, me, *hand),
                Some((*l, *s)),
                targets.as_slice(),
                choices.len(),
                hand_card_cost(st, db, me, *hand),
            )
        }
        Play::Spell {
            hand,
            targets,
            choices,
        } => {
            dense[1] = 1.0;
            (
                hand_card_id(st, me, *hand),
                None,
                targets.as_slice(),
                choices.len(),
                hand_card_cost(st, db, me, *hand),
            )
        }
        Play::Move { unit, l, s } => {
            dense[2] = 1.0;
            (move_unit_card(st, *unit), Some((*l, *s)), &[][..], 0, 0.0)
        }
    };
    if let Some((l, s)) = loc_space {
        if (l as usize) < LOCATIONS {
            dense[3 + l as usize] = 1.0;
        }
        if (s as usize) < SPACES {
            dense[6 + s as usize] = 1.0;
        }
    }
    match targets.first() {
        None => dense[9] = 1.0,
        Some(Target::Char { p, l, .. }) => {
            dense[if *p as usize == me { 10 } else { 11 }] = 1.0;
            if (*l as usize) < LOCATIONS {
                dense[15 + *l as usize] = 1.0;
            }
        }
        Some(Target::Barrier { p, l }) => {
            dense[if *p as usize == me { 12 } else { 13 }] = 1.0;
            if (*l as usize) < LOCATIONS {
                dense[15 + *l as usize] = 1.0;
            }
        }
        Some(Target::Space { l, .. }) => {
            dense[14] = 1.0;
            if (*l as usize) < LOCATIONS {
                dense[15 + *l as usize] = 1.0;
            }
        }
    }
    dense[18] = targets.len() as f32;
    dense[19] = n_choices as f32;
    dense[20] = cost;
    dense[21] = if in_legal { 1.0 } else { 0.0 };

    let acting_id = acting.map(|id| vocab.card(db, id)).unwrap_or(0);
    let target_id = match targets.iter().find(|t| matches!(t, Target::Char { .. })) {
        Some(Target::Char { p, l, s }) => st.board[*p as usize][*l as usize][*s as usize]
            .as_ref()
            .map(|u| vocab.card(db, u.card))
            .unwrap_or(0),
        _ => 0,
    };
    ([acting_id, target_id], dense)
}

/// Small policy net: state trunk + play tower + bilinear-ish head.
///
/// State encoding matches [`ValueNet`] (`concat_x` with folded static features).
/// Play encoding is [`encode_policy_play`] (2 ids + 22 dense).
pub struct PolicyNet {
    pub vocab: Vocab,
    pub emb: usize,
    pub trunk: Vec<usize>,
    pub play_h: usize,
    pub head_h: usize,
    pub layout_version: u32,
    /// Folded state embedding tables: board, loc, hand, deck, own_gy, opp_gy, leg.
    emb_state: Vec<Vec<f32>>,
    /// Folded play embedding table (acting + target; card `W_f`).
    emb_play: Vec<f32>,
    trunk_w: Vec<Vec<f32>>,
    trunk_b: Vec<Vec<f32>>,
    play_w: Vec<f32>,
    play_b: Vec<f32>,
    head_w: Vec<Vec<f32>>,
    head_b: Vec<Vec<f32>>,
    vocab_n: usize,
    dense_len: usize,
    ids_len: usize,
    pub meta: Json,
}

impl std::fmt::Debug for PolicyNet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PolicyNet")
            .field("emb", &self.emb)
            .field("trunk", &self.trunk)
            .field("play_h", &self.play_h)
            .field("head_h", &self.head_h)
            .field("vocab_n", &self.vocab_n)
            .finish()
    }
}

impl PolicyNet {
    pub fn from_json(text: &str) -> Result<Self, NetError> {
        Self::from_json_with_db(text, None)
    }

    pub fn from_json_with_db(text: &str, db: Option<&CardDb>) -> Result<Self, NetError> {
        let v: Json = serde_json::from_str(text).map_err(|e| format!("policy json: {e}"))?;
        Self::from_value(&v, db)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        Self::from_bytes_with_db(bytes, None)
    }

    pub fn from_bytes_with_db(bytes: &[u8], db: Option<&CardDb>) -> Result<Self, NetError> {
        let text = std::str::from_utf8(bytes).map_err(|e| format!("policy json utf-8: {e}"))?;
        Self::from_json_with_db(text, db)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, NetError> {
        Self::load_with_db(path, None)
    }

    pub fn load_with_db(path: impl AsRef<Path>, db: Option<&CardDb>) -> Result<Self, NetError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        Self::from_json_with_db(&text, db)
    }

    fn from_value(v: &Json, db: Option<&CardDb>) -> Result<Self, NetError> {
        let kind = v.get("kind").and_then(|x| x.as_str()).unwrap_or("");
        if kind != KIND {
            return Err(format!("policy json kind {kind:?}, want {KIND:?}").into());
        }
        let format = as_u32(v.get("format_version"), "format_version")?;
        if format != FORMAT_VERSION {
            return Err(
                format!("policy format_version {format}, compiled {FORMAT_VERSION}").into(),
            );
        }
        let enc = v
            .get("encoding")
            .ok_or_else(|| NetError("policy json missing encoding".into()))?;
        let layout = as_u32(enc.get("layout_version"), "encoding.layout_version")?;
        if layout != LAYOUT_VERSION_V1 && layout != LAYOUT_VERSION_V2 && layout != LAYOUT_VERSION {
            return Err(format!("policy encoding layout_version {layout}").into());
        }
        let expect_dense = dense_len_for(layout);
        let expect_ids = ids_len_for(layout);
        let dense_len = as_usize(enc.get("dense_len"), "encoding.dense_len")?;
        let ids_len = as_usize(enc.get("ids_len"), "encoding.ids_len")?;
        if dense_len != expect_dense || ids_len != expect_ids {
            return Err(format!(
                "policy encoding lengths dense={dense_len} ids={ids_len}, compiled dense={expect_dense} ids={expect_ids} for layout {layout}"
            )
            .into());
        }

        let vocab_arr = v
            .get("vocab")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("policy json missing vocab".into()))?;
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
            .ok_or_else(|| NetError("policy json missing arch".into()))?;
        let emb = as_usize(arch.get("emb"), "arch.emb")?;
        if emb == 0 {
            return Err("arch.emb must be > 0".into());
        }
        let trunk: Vec<usize> = arch
            .get("trunk")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("arch.trunk must be an array".into()))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| NetError("arch.trunk entry".into()))
            })
            .collect::<Result<_, _>>()?;
        if trunk.is_empty() {
            return Err("arch.trunk must have at least one layer".into());
        }
        let play_h = as_usize(arch.get("play"), "arch.play")?;
        let head_h = as_usize(arch.get("head"), "arch.head")?;
        if play_h == 0 || head_h == 0 {
            return Err("arch.play and arch.head must be > 0".into());
        }

        let weights = v
            .get("weights")
            .ok_or_else(|| NetError("policy json missing weights".into()))?;
        let embs = [
            "emb_board",
            "emb_loc",
            "emb_hand",
            "emb_deck",
            "emb_own_gy",
            "emb_opp_gy",
            "emb_leg",
        ];
        let mut emb_tables: Vec<Vec<f32>> = Vec::with_capacity(embs.len() + 1);
        for name in embs {
            let t = matrix(
                weights.get(name),
                &format!("weights.{name}"),
                trained_n,
                emb,
            )?;
            emb_tables.push(t);
        }
        let emb_play = matrix(weights.get("emb_play"), "weights.emb_play", trained_n, emb)?;
        emb_tables.push(emb_play);

        let (wf_card, card_feat_names, wf_loc, loc_feat_names) =
            parse_feature_proj(weights, v, emb)?;
        if (wf_card.is_some() || wf_loc.is_some()) && db.is_none() && layout >= LAYOUT_VERSION_V2 {
            return Err(
                "v2/v3 policy net with W_f requires a card db to fold features (pass cards/sets)"
                    .into(),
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
        let mut folded = fold_features(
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
        let emb_play = folded
            .pop()
            .ok_or_else(|| NetError("missing emb_play".into()))?;
        let emb_state = folded;
        let vn = play_vocab.len();
        let vocab = play_vocab;

        let inn = in_dim_for(emb, layout);
        let mut trunk_dims = vec![inn];
        trunk_dims.extend_from_slice(&trunk);
        let trunk_layers = weights
            .get("trunk")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("weights.trunk must be an array".into()))?;
        if trunk_layers.len() != trunk.len() {
            return Err(format!(
                "weights.trunk has {}, expected {}",
                trunk_layers.len(),
                trunk.len()
            )
            .into());
        }
        let mut trunk_w = Vec::new();
        let mut trunk_b = Vec::new();
        for (i, layer) in trunk_layers.iter().enumerate() {
            let w = matrix(
                layer.get("w"),
                &format!("trunk[{i}].w"),
                trunk_dims[i + 1],
                trunk_dims[i],
            )?;
            let b = vector(layer.get("b"), &format!("trunk[{i}].b"), trunk_dims[i + 1])?;
            trunk_w.push(w);
            trunk_b.push(b);
        }

        let play_in = 2 * emb + POLICY_DENSE_LEN;
        let play_layers = weights
            .get("play")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("weights.play must be an array".into()))?;
        if play_layers.len() != 1 {
            return Err(format!("weights.play has {}, expected 1", play_layers.len()).into());
        }
        let play_w = matrix(play_layers[0].get("w"), "play[0].w", play_h, play_in)?;
        let play_b = vector(play_layers[0].get("b"), "play[0].b", play_h)?;

        let hs = *trunk.last().unwrap();
        let hp = play_h;
        let head_in = hs + hp + hs; // [h_s, h_p, h_s * h_p]; requires hs == hp
        if hs != hp {
            return Err(format!("policy head needs trunk[-1] == play ({hs} != {hp})").into());
        }
        let head_layers = weights
            .get("head")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("weights.head must be an array".into()))?;
        if head_layers.len() != 2 {
            return Err(format!("weights.head has {}, expected 2", head_layers.len()).into());
        }
        let head_dims = [head_in, head_h, 1];
        let mut head_w = Vec::new();
        let mut head_b = Vec::new();
        for (i, layer) in head_layers.iter().enumerate() {
            let w = matrix(
                layer.get("w"),
                &format!("head[{i}].w"),
                head_dims[i + 1],
                head_dims[i],
            )?;
            let b = vector(layer.get("b"), &format!("head[{i}].b"), head_dims[i + 1])?;
            head_w.push(w);
            head_b.push(b);
        }

        Ok(PolicyNet {
            vocab,
            emb,
            trunk,
            play_h,
            head_h,
            layout_version: layout,
            emb_state,
            emb_play,
            trunk_w,
            trunk_b,
            play_w,
            play_b,
            head_w,
            head_b,
            vocab_n: vn,
            dense_len,
            ids_len,
            meta: v
                .get("meta")
                .cloned()
                .unwrap_or(Json::Object(Default::default())),
        })
    }

    pub fn dense_len(&self) -> usize {
        self.dense_len
    }

    pub fn ids_len(&self) -> usize {
        self.ids_len
    }

    fn map_id(&self, id: u16) -> usize {
        let vid = id as usize;
        if vid < self.vocab_n {
            vid
        } else {
            1
        }
    }

    fn emb_row<'a>(table: &'a [f32], vid: usize, e: usize) -> &'a [f32] {
        &table[vid * e..(vid + 1) * e]
    }

    fn concat_state(&self, dense: &[f32], ids: &[u16]) -> Vec<f32> {
        let e = self.emb;
        let layout = self.layout_version;
        let hd = hand_dense_for(layout);
        let n_opp = n_opp_hand_for(layout);
        let ohd = opp_hand_dense_for(layout);
        let mut x = Vec::with_capacity(in_dim_for(e, layout));
        let mut d = 0usize;
        let board = &self.emb_state[0];
        let loc = &self.emb_state[1];
        let hand = &self.emb_state[2];
        for s in 0..N_BOARD {
            let vid = self.map_id(ids[ID_BOARD + s]);
            x.extend_from_slice(Self::emb_row(board, vid, e));
            x.extend_from_slice(&dense[d..d + SLOT_DENSE]);
            d += SLOT_DENSE;
        }
        for s in 0..N_LOC {
            let vid = self.map_id(ids[ID_LOC + s]);
            x.extend_from_slice(Self::emb_row(loc, vid, e));
            x.extend_from_slice(&dense[d..d + LOC_DENSE]);
            d += LOC_DENSE;
        }
        for s in 0..N_HAND {
            let vid = self.map_id(ids[ID_HAND + s]);
            x.extend_from_slice(Self::emb_row(hand, vid, e));
            x.extend_from_slice(&dense[d..d + hd]);
            d += hd;
        }
        if n_opp > 0 {
            for s in 0..n_opp {
                let vid = self.map_id(ids[ID_OPP_HAND + s]);
                x.extend_from_slice(Self::emb_row(hand, vid, e));
                x.extend_from_slice(&dense[d..d + ohd]);
                d += ohd;
            }
        }
        let id_deck = id_deck_for(layout);
        let id_own_gy = id_own_gy_for(layout);
        let id_opp_gy = id_opp_gy_for(layout);
        let id_leg = id_leg_for(layout);
        x.extend(self.bag(&self.emb_state[3], &ids[id_deck..id_deck + N_DECK]));
        x.extend(self.bag(&self.emb_state[4], &ids[id_own_gy..id_own_gy + N_GY]));
        x.extend(self.bag(&self.emb_state[5], &ids[id_opp_gy..id_opp_gy + N_GY]));
        x.extend(self.bag(&self.emb_state[6], &ids[id_leg..id_leg + N_LEG]));
        x.extend_from_slice(&dense[d..self.dense_len.min(dense.len())]);
        x
    }

    fn bag(&self, table: &[f32], ids: &[u16]) -> Vec<f32> {
        let e = self.emb;
        let mut acc = vec![0.0f32; e];
        for &id in ids {
            if id == VOCAB_EMPTY {
                continue;
            }
            let vid = self.map_id(id);
            let row = Self::emb_row(table, vid, e);
            for (a, b) in acc.iter_mut().zip(row.iter()) {
                *a += *b;
            }
        }
        acc
    }

    fn linear(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
        let out_n = b.len();
        let in_n = x.len();
        let mut nxt = vec![0.0f32; out_n];
        for o in 0..out_n {
            let mut s = b[o];
            let row = o * in_n;
            for j in 0..in_n {
                s += w[row + j] * x[j];
            }
            nxt[o] = s;
        }
        nxt
    }

    fn state_h(&self, dense: &[f32], ids: &[u16]) -> Vec<f32> {
        let mut cur = self.concat_state(dense, ids);
        for i in 0..self.trunk_w.len() {
            cur = Self::linear(&self.trunk_w[i], &self.trunk_b[i], &cur);
            relu_inplace(&mut cur);
        }
        cur
    }

    fn play_h(&self, play_ids: &[u16], play_dense: &[f32]) -> Vec<f32> {
        let e = self.emb;
        let a = self.map_id(play_ids[0]);
        let t = self.map_id(play_ids[1]);
        let mut x = Vec::with_capacity(2 * e + POLICY_DENSE_LEN);
        x.extend_from_slice(Self::emb_row(&self.emb_play, a, e));
        x.extend_from_slice(Self::emb_row(&self.emb_play, t, e));
        x.extend_from_slice(&play_dense[..POLICY_DENSE_LEN]);
        let mut h = Self::linear(&self.play_w, &self.play_b, &x);
        relu_inplace(&mut h);
        h
    }

    fn head_logit(&self, hs: &[f32], hp: &[f32]) -> f32 {
        let mut cat = Vec::with_capacity(hs.len() + hp.len() + hs.len());
        cat.extend_from_slice(hs);
        cat.extend_from_slice(hp);
        for (a, b) in hs.iter().zip(hp.iter()) {
            cat.push(*a * *b);
        }
        let mut h = Self::linear(&self.head_w[0], &self.head_b[0], &cat);
        relu_inplace(&mut h);
        let out = Self::linear(&self.head_w[1], &self.head_b[1], &h);
        out[0]
    }

    /// Logit for one already-encoded (state, play) row. Used by `pnetcheck`.
    pub fn logit_row(
        &self,
        state_dense: &[f32],
        state_ids: &[u16],
        play_ids: &[u16],
        play_dense: &[f32],
    ) -> f32 {
        let hs = self.state_h(state_dense, state_ids);
        let hp = self.play_h(play_ids, play_dense);
        self.head_logit(&hs, &hp)
    }

    /// Encode `st` once, then score each play with [`encode_policy_play`].
    pub fn logits(&self, st: &State, db: &CardDb, me: usize, plays: &[Play]) -> Vec<f32> {
        let mut obs = Obs::default();
        encode_layout(st, db, me, &self.vocab, &mut obs, self.layout_version);
        let hs = self.state_h(&obs.dense[..self.dense_len], &obs.ids[..self.ids_len]);
        plays
            .iter()
            .map(|play| {
                let (ids, dense) = encode_policy_play(st, db, &self.vocab, me, play, true);
                let hp = self.play_h(&ids, &dense);
                self.head_logit(&hs, &hp)
            })
            .collect()
    }
}

/// Minimal layout-v1 policy-net JSON with zero weights. Engine / wasm tests.
#[cfg(test)]
pub(crate) fn tiny_policy_json() -> String {
    use crate::bot::encode::layout_json_for;
    const EMB: usize = 1;
    const H: usize = 1;
    let vocab_n = 3usize;
    let inn = in_dim_for(EMB, LAYOUT_VERSION_V1);
    let zeros_mat = |rows: usize, cols: usize| serde_json::json!(vec![vec![0.0f64; cols]; rows]);
    let zeros_vec = |n: usize| serde_json::json!(vec![0.0f64; n]);
    let emb_table = || zeros_mat(vocab_n, EMB);
    serde_json::json!({
        "kind": KIND,
        "format_version": FORMAT_VERSION,
        "encoding": layout_json_for(LAYOUT_VERSION_V1),
        "vocab": ["", "<unknown>", "<unrevealed>"],
        "arch": { "emb": EMB, "trunk": [H], "play": H, "head": H },
        "weights": {
            "emb_board": emb_table(),
            "emb_loc": emb_table(),
            "emb_hand": emb_table(),
            "emb_deck": emb_table(),
            "emb_own_gy": emb_table(),
            "emb_opp_gy": emb_table(),
            "emb_leg": emb_table(),
            "emb_play": emb_table(),
            "trunk": [{ "w": zeros_mat(H, inn), "b": zeros_vec(H) }],
            "play": [{ "w": zeros_mat(H, 2 * EMB + POLICY_DENSE_LEN), "b": zeros_vec(H) }],
            "head": [
                { "w": zeros_mat(H, 3 * H), "b": zeros_vec(H) },
                { "w": zeros_mat(1, H), "b": zeros_vec(1) },
            ],
        },
        "meta": { "name": "tiny-pnet" },
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_json_rejects_value_kind() {
        let err = PolicyNet::from_json(r#"{"kind":"value","format_version":1}"#).unwrap_err();
        assert!(err.to_string().contains("kind"), "unexpected error: {err}");
    }

    #[test]
    fn from_json_accepts_tiny_layout_v1() {
        let net = PolicyNet::from_json(&tiny_policy_json()).expect("tiny policy json");
        assert_eq!(net.emb, 1);
        assert_eq!(net.layout_version, LAYOUT_VERSION_V1);
        assert_eq!(net.trunk, vec![1]);
    }

    #[test]
    fn encode_policy_play_lengths() {
        assert_eq!(POLICY_DENSE_LEN, 22);
        assert_eq!(POLICY_IDS_LEN, 2);
        assert_eq!(POLICY_IN_LEGAL, 21);
        assert_eq!(POLICY_DENSE_FIELDS.len(), POLICY_DENSE_LEN);
        assert_eq!(POLICY_IDS_FIELDS.len(), POLICY_IDS_LEN);
    }
}
