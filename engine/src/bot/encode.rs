//! Perspective-masked observation of a `Phase::Plan` position.
//!
//! Layout version [`LAYOUT_VERSION`] (3) is the public view. Layout 4 is the
//! full-view encoding of a state where both seats' private cards are known
//! (sampled worlds, never the real hidden state at search time). See
//! `docs/value-net.md`. Layouts 1–3 stay bit-identical.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::bot::features::{
    CardSynergy, N_ALIGN, N_BOARD_TRIG, N_ENABLER, N_KIND, N_TRIG, SYNERGY_DENSE,
};
use crate::bot::hidden::known_hand;
use crate::card::Kind;
use crate::db::{CardDb, CardId, LocId};
use crate::game;
use crate::state::{State, BARRIER_RESPAWN, HAND_LIMIT, LOCATIONS, MANA_CAP, SPACES};

/// Default public encoder (perspective-masked). Layout 4 is opt-in full view.
pub const LAYOUT_VERSION: u32 = 3;
pub const LAYOUT_VERSION_V1: u32 = 1;
pub const LAYOUT_VERSION_V2: u32 = 2;
pub const LAYOUT_VERSION_V3: u32 = 3;
pub const LAYOUT_VERSION_V4: u32 = 4;

pub const N_BOARD: usize = 2 * LOCATIONS * SPACES; // 18
pub const N_LOC: usize = LOCATIONS; // 3
pub const N_HAND: usize = HAND_LIMIT; // 10
pub const N_DECK: usize = 30;
pub const N_GY: usize = 40;
pub const N_LEG: usize = 2;
pub const N_BAGS: usize = 4; // own deck, own gy, opp gy, legendaries (v1–v3)
pub const N_BAGS_V4: usize = 5; // + opponent remaining deck

pub const SLOT_DENSE: usize = 18;
pub const LOC_DENSE: usize = 8;
/// v1 and v2: present, cost/10, cost_delta/5, temporary.
pub const HAND_DENSE_V2: usize = 4;
/// v3: the v2 four plus power_delta/10, health_delta/10 from `st.hand_deltas`.
pub const HAND_DENSE: usize = 6;
pub const HAND_POWER_DELTA: usize = 4;
pub const HAND_HEALTH_DELTA: usize = 5;
/// v3 opponent-hand slots: present, power_delta/10, health_delta/10. Zero when unknown.
pub const OPP_HAND_DENSE: usize = 3;
pub const OPP_HAND_PRESENT: usize = 0;
pub const OPP_HAND_POWER_DELTA: usize = 1;
pub const OPP_HAND_HEALTH_DELTA: usize = 2;
pub const GLOBAL_DENSE_V1: usize = 18;
pub const GLOBAL_DENSE: usize = GLOBAL_DENSE_V1 + SYNERGY_DENSE;
/// Own-board + opp-board synergy (public). The rest of [`SYNERGY_DENSE`] is private.
pub const SYNERGY_PUBLIC: usize = N_ALIGN + N_BOARD_TRIG + N_ALIGN + N_BOARD_TRIG;
/// Opponent private synergy appended in layout 4: hand enablers/triggers + remaining deck.
pub const PRIVATE_SYNERGY_DENSE: usize = N_ENABLER + N_TRIG + N_ALIGN + N_KIND;
pub const GLOBAL_DENSE_V4: usize = GLOBAL_DENSE + PRIVATE_SYNERGY_DENSE;

pub const DENSE_LEN_V1: usize =
    N_BOARD * SLOT_DENSE + N_LOC * LOC_DENSE + N_HAND * HAND_DENSE_V2 + GLOBAL_DENSE_V1;
pub const DENSE_LEN_V2: usize =
    N_BOARD * SLOT_DENSE + N_LOC * LOC_DENSE + N_HAND * HAND_DENSE_V2 + GLOBAL_DENSE;
pub const DENSE_LEN: usize = N_BOARD * SLOT_DENSE
    + N_LOC * LOC_DENSE
    + N_HAND * HAND_DENSE
    + N_HAND * OPP_HAND_DENSE
    + GLOBAL_DENSE;
/// Layout 4: 6-wide opponent hand + opponent private synergy.
pub const DENSE_LEN_V4: usize = N_BOARD * SLOT_DENSE
    + N_LOC * LOC_DENSE
    + N_HAND * HAND_DENSE
    + N_HAND * HAND_DENSE
    + GLOBAL_DENSE_V4;
pub const IDS_LEN_V2: usize = N_BOARD + N_LOC + N_HAND + N_DECK + N_GY + N_GY + N_LEG;
pub const IDS_LEN: usize = N_BOARD + N_LOC + N_HAND + N_HAND + N_DECK + N_GY + N_GY + N_LEG;
pub const IDS_LEN_V4: usize =
    N_BOARD + N_LOC + N_HAND + N_HAND + N_DECK + N_DECK + N_GY + N_GY + N_LEG;

pub const ID_BOARD: usize = 0;
pub const ID_LOC: usize = ID_BOARD + N_BOARD;
pub const ID_HAND: usize = ID_LOC + N_LOC;
pub const ID_OPP_HAND: usize = ID_HAND + N_HAND;
pub const ID_DECK_V2: usize = ID_HAND + N_HAND;
pub const ID_DECK: usize = ID_OPP_HAND + N_HAND;
pub const ID_OPP_DECK: usize = ID_DECK + N_DECK;
pub const ID_OWN_GY_V2: usize = ID_DECK_V2 + N_DECK;
pub const ID_OWN_GY: usize = ID_DECK + N_DECK;
pub const ID_OWN_GY_V4: usize = ID_OPP_DECK + N_DECK;
pub const ID_OPP_GY_V2: usize = ID_OWN_GY_V2 + N_GY;
pub const ID_OPP_GY: usize = ID_OWN_GY + N_GY;
pub const ID_OPP_GY_V4: usize = ID_OWN_GY_V4 + N_GY;
pub const ID_LEG_V2: usize = ID_OPP_GY_V2 + N_GY;
pub const ID_LEG: usize = ID_OPP_GY + N_GY;
pub const ID_LEG_V4: usize = ID_OPP_GY_V4 + N_GY;

pub const DENSE_BOARD: usize = 0;
pub const DENSE_LOC: usize = DENSE_BOARD + N_BOARD * SLOT_DENSE;
pub const DENSE_HAND: usize = DENSE_LOC + N_LOC * LOC_DENSE;
pub const DENSE_GLOBAL_V2: usize = DENSE_HAND + N_HAND * HAND_DENSE_V2;
pub const DENSE_OPP_HAND: usize = DENSE_HAND + N_HAND * HAND_DENSE;
pub const DENSE_GLOBAL: usize = DENSE_OPP_HAND + N_HAND * OPP_HAND_DENSE;
pub const DENSE_GLOBAL_V4: usize = DENSE_OPP_HAND + N_HAND * HAND_DENSE;

pub const VOCAB_EMPTY: u16 = 0;
pub const VOCAB_UNKNOWN: u16 = 1;
pub const VOCAB_UNREVEALED: u16 = 2;

pub const VOCAB_EMPTY_STR: &str = "";
pub const VOCAB_UNKNOWN_STR: &str = "<unknown>";
pub const VOCAB_UNREVEALED_STR: &str = "<unrevealed>";

/// Hand-slot dense width for a compiled layout (v1/v2 = 4, v3/v4 = 6).
pub fn hand_dense_for(layout: u32) -> usize {
    if layout >= LAYOUT_VERSION_V3 {
        HAND_DENSE
    } else {
        HAND_DENSE_V2
    }
}

/// Opponent-hand dense width (v4 = 6; v3 = 3; v1/v2 have no opp-hand slots).
pub fn opp_hand_dense_for(layout: u32) -> usize {
    if layout >= LAYOUT_VERSION_V4 {
        HAND_DENSE
    } else if layout >= LAYOUT_VERSION_V3 {
        OPP_HAND_DENSE
    } else {
        0
    }
}

/// Opponent-hand id slots (v3/v4 = 10; v1/v2 = 0).
pub fn n_opp_hand_for(layout: u32) -> usize {
    if layout >= LAYOUT_VERSION_V3 {
        N_HAND
    } else {
        0
    }
}

/// Global-dense width (v1 = 18, v2/v3 = 72, v4 = 110).
pub fn global_dense_for(layout: u32) -> usize {
    match layout {
        LAYOUT_VERSION_V1 => GLOBAL_DENSE_V1,
        LAYOUT_VERSION_V4 => GLOBAL_DENSE_V4,
        _ => GLOBAL_DENSE,
    }
}

/// Dense vector length for a compiled layout.
pub fn dense_len_for(layout: u32) -> usize {
    match layout {
        LAYOUT_VERSION_V1 => DENSE_LEN_V1,
        LAYOUT_VERSION_V2 => DENSE_LEN_V2,
        LAYOUT_VERSION_V4 => DENSE_LEN_V4,
        _ => DENSE_LEN,
    }
}

pub fn ids_len_for(layout: u32) -> usize {
    if layout >= LAYOUT_VERSION_V4 {
        IDS_LEN_V4
    } else if layout >= LAYOUT_VERSION_V3 {
        IDS_LEN
    } else {
        IDS_LEN_V2
    }
}

pub fn n_slots_for(layout: u32) -> usize {
    N_BOARD + N_LOC + N_HAND + n_opp_hand_for(layout)
}

pub fn n_bags_for(layout: u32) -> usize {
    if layout >= LAYOUT_VERSION_V4 {
        N_BAGS_V4
    } else {
        N_BAGS
    }
}

pub fn id_deck_for(layout: u32) -> usize {
    if layout >= LAYOUT_VERSION_V3 {
        ID_DECK
    } else {
        ID_DECK_V2
    }
}

pub fn id_opp_deck_for(layout: u32) -> Option<usize> {
    if layout >= LAYOUT_VERSION_V4 {
        Some(ID_OPP_DECK)
    } else {
        None
    }
}

pub fn id_own_gy_for(layout: u32) -> usize {
    if layout >= LAYOUT_VERSION_V4 {
        ID_OWN_GY_V4
    } else if layout >= LAYOUT_VERSION_V3 {
        ID_OWN_GY
    } else {
        ID_OWN_GY_V2
    }
}

pub fn id_opp_gy_for(layout: u32) -> usize {
    if layout >= LAYOUT_VERSION_V4 {
        ID_OPP_GY_V4
    } else if layout >= LAYOUT_VERSION_V3 {
        ID_OPP_GY
    } else {
        ID_OPP_GY_V2
    }
}

pub fn id_leg_for(layout: u32) -> usize {
    if layout >= LAYOUT_VERSION_V4 {
        ID_LEG_V4
    } else if layout >= LAYOUT_VERSION_V3 {
        ID_LEG
    } else {
        ID_LEG_V2
    }
}

/// Start index of the global block in the dense vector.
pub fn dense_global_for(layout: u32) -> usize {
    DENSE_HAND
        + N_HAND * hand_dense_for(layout)
        + n_opp_hand_for(layout) * opp_hand_dense_for(layout)
}

/// Number of concatenated input units to the first linear layer for embedding dim `e`.
pub fn in_dim(e: usize) -> usize {
    in_dim_for(e, LAYOUT_VERSION)
}

pub fn in_dim_for(e: usize, layout: u32) -> usize {
    in_dim_full(
        e,
        global_dense_for(layout),
        hand_dense_for(layout),
        n_opp_hand_for(layout),
        opp_hand_dense_for(layout),
        n_bags_for(layout),
    )
}

/// Trunk input width for the opt-in set architecture (`arch.kind = "set"`).
///
/// Concat order: 3 location vectors (`set_loc` each), own-hand sum+max
/// (`2 * set_hand`), opponent-hand sum+max when the layout has opp-hand slots,
/// bag embeddings, then global dense. Layout 4 uses χ for both hands (no ω)
/// and five bags. Board empty slots still run through the shared unit encoder.
pub fn set_trunk_in_dim(e: usize, set_loc: usize, set_hand: usize, layout: u32) -> usize {
    let n_opp = n_opp_hand_for(layout);
    N_LOC * set_loc
        + 2 * set_hand
        + if n_opp > 0 { 2 * set_hand } else { 0 }
        + n_bags_for(layout) * e
        + global_dense_for(layout)
}

pub fn in_dim_globals(e: usize, global_dense: usize) -> usize {
    in_dim_full(e, global_dense, HAND_DENSE, N_HAND, OPP_HAND_DENSE, N_BAGS)
}

pub fn in_dim_hand(e: usize, global_dense: usize, hand_dense: usize) -> usize {
    in_dim_full(e, global_dense, hand_dense, 0, 0, N_BAGS)
}

fn in_dim_full(
    e: usize,
    global_dense: usize,
    hand_dense: usize,
    n_opp_hand: usize,
    opp_hand_dense: usize,
    n_bags: usize,
) -> usize {
    N_BOARD * (e + SLOT_DENSE)
        + N_LOC * (e + LOC_DENSE)
        + N_HAND * (e + hand_dense)
        + n_opp_hand * (e + opp_hand_dense)
        + n_bags * e
        + global_dense
}

/// Column in the concatenated vector `x` of dense feature `dense_idx`.
pub fn x_col_for_dense(dense_idx: usize, e: usize) -> usize {
    x_col_for_dense_for(dense_idx, e, LAYOUT_VERSION)
}

pub fn x_col_for_dense_globals(dense_idx: usize, e: usize, global_dense: usize) -> usize {
    let _ = global_dense;
    x_col_for_dense_for(dense_idx, e, LAYOUT_VERSION)
}

pub fn x_col_for_dense_for(dense_idx: usize, e: usize, layout: u32) -> usize {
    x_col_for_dense_hand(
        dense_idx,
        e,
        hand_dense_for(layout),
        n_opp_hand_for(layout),
        opp_hand_dense_for(layout),
        n_bags_for(layout),
    )
}

pub fn x_col_for_dense_hand(
    dense_idx: usize,
    e: usize,
    hand_dense: usize,
    n_opp_hand: usize,
    opp_hand_dense: usize,
    n_bags: usize,
) -> usize {
    let dense_own_end = DENSE_HAND + N_HAND * hand_dense;
    let dense_opp_end = dense_own_end + n_opp_hand * opp_hand_dense;
    if dense_idx < DENSE_LOC {
        let slot = dense_idx / SLOT_DENSE;
        let off = dense_idx % SLOT_DENSE;
        return slot * (e + SLOT_DENSE) + e + off;
    }
    if dense_idx < DENSE_HAND {
        let i = dense_idx - DENSE_LOC;
        let slot = i / LOC_DENSE;
        let off = i % LOC_DENSE;
        let base = N_BOARD * (e + SLOT_DENSE);
        return base + slot * (e + LOC_DENSE) + e + off;
    }
    if dense_idx < dense_own_end {
        let i = dense_idx - DENSE_HAND;
        let slot = i / hand_dense;
        let off = i % hand_dense;
        let base = N_BOARD * (e + SLOT_DENSE) + N_LOC * (e + LOC_DENSE);
        return base + slot * (e + hand_dense) + e + off;
    }
    if dense_idx < dense_opp_end {
        let i = dense_idx - dense_own_end;
        let slot = i / opp_hand_dense;
        let off = i % opp_hand_dense;
        let base = N_BOARD * (e + SLOT_DENSE) + N_LOC * (e + LOC_DENSE) + N_HAND * (e + hand_dense);
        return base + slot * (e + opp_hand_dense) + e + off;
    }
    let g = dense_idx - dense_opp_end;
    N_BOARD * (e + SLOT_DENSE)
        + N_LOC * (e + LOC_DENSE)
        + N_HAND * (e + hand_dense)
        + n_opp_hand * (e + opp_hand_dense)
        + n_bags * e
        + g
}

/// Start column of the `E`-dim embedding for a board/loc/hand slot (`0..N_SLOTS`).
pub fn x_col_slot_emb(slot: usize, e: usize) -> usize {
    x_col_slot_emb_for(slot, e, LAYOUT_VERSION)
}

pub fn x_col_slot_emb_for(slot: usize, e: usize, layout: u32) -> usize {
    x_col_slot_emb_hand(
        slot,
        e,
        hand_dense_for(layout),
        n_opp_hand_for(layout),
        opp_hand_dense_for(layout),
    )
}

pub fn x_col_slot_emb_hand(
    slot: usize,
    e: usize,
    hand_dense: usize,
    n_opp_hand: usize,
    opp_hand_dense: usize,
) -> usize {
    if slot < N_BOARD {
        return slot * (e + SLOT_DENSE);
    }
    let slot = slot - N_BOARD;
    let mut base = N_BOARD * (e + SLOT_DENSE);
    if slot < N_LOC {
        return base + slot * (e + LOC_DENSE);
    }
    let slot = slot - N_LOC;
    base += N_LOC * (e + LOC_DENSE);
    if slot < N_HAND {
        return base + slot * (e + hand_dense);
    }
    let slot = slot - N_HAND;
    base += N_HAND * (e + hand_dense);
    debug_assert!(n_opp_hand == 0 || slot < n_opp_hand);
    let _ = n_opp_hand;
    base + slot * (e + opp_hand_dense)
}

/// Start column of bag zone `z` in `0..N_BAGS`.
pub fn x_col_bag(z: usize, e: usize) -> usize {
    x_col_bag_for(z, e, LAYOUT_VERSION)
}

pub fn x_col_bag_for(z: usize, e: usize, layout: u32) -> usize {
    x_col_bag_hand(
        z,
        e,
        hand_dense_for(layout),
        n_opp_hand_for(layout),
        opp_hand_dense_for(layout),
    )
}

pub fn x_col_bag_hand(
    z: usize,
    e: usize,
    hand_dense: usize,
    n_opp_hand: usize,
    opp_hand_dense: usize,
) -> usize {
    N_BOARD * (e + SLOT_DENSE)
        + N_LOC * (e + LOC_DENSE)
        + N_HAND * (e + hand_dense)
        + n_opp_hand * (e + opp_hand_dense)
        + z * e
}

/// Concatenated-x indices of the new v3 columns: own-hand power/health deltas
/// and the whole opponent-hand block (id embeddings + present/delta dense).
/// Zero-initialising these input columns of a v2 first layer yields a v3 net
/// that matches the v2 net on every state.
pub fn v3_inserted_x_cols(e: usize) -> Vec<usize> {
    let hd = HAND_DENSE;
    let ohd = OPP_HAND_DENSE;
    let base = N_BOARD * (e + SLOT_DENSE) + N_LOC * (e + LOC_DENSE);
    let mut cols = Vec::with_capacity(N_HAND * 2 + N_HAND * (e + ohd));
    for i in 0..N_HAND {
        let slot = base + i * (e + hd);
        cols.push(slot + e + HAND_POWER_DELTA);
        cols.push(slot + e + HAND_HEALTH_DELTA);
    }
    let opp0 = base + N_HAND * (e + hd);
    for i in 0..(N_HAND * (e + ohd)) {
        cols.push(opp0 + i);
    }
    cols
}

pub const N_SLOTS_V2: usize = N_BOARD + N_LOC + N_HAND;
pub const N_SLOTS: usize = N_BOARD + N_LOC + N_HAND + N_HAND;

/// Fixed-size observation: numeric features plus vocab indices.
/// Arrays are sized for layout 4 (the longest). Layouts 1–3 write a prefix
/// and leave the tail zero, so v1–v3 encodings stay bit-identical in that prefix.
#[derive(Clone, Debug)]
pub struct Obs {
    pub dense: [f32; DENSE_LEN_V4],
    pub ids: [u16; IDS_LEN_V4],
}

impl Default for Obs {
    fn default() -> Self {
        Obs {
            dense: [0.0; DENSE_LEN_V4],
            ids: [0; IDS_LEN_V4],
        }
    }
}

impl PartialEq for Obs {
    fn eq(&self, other: &Self) -> bool {
        self.ids == other.ids
            && self
                .dense
                .iter()
                .zip(other.dense.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

impl Eq for Obs {}

/// String-id vocabulary. Index 0 = empty, 1 = unknown, 2 = unrevealed location,
/// then every card and location string id from the db in sorted order.
#[derive(Clone, Debug)]
pub struct Vocab {
    pub strings: Vec<String>,
    by_str: HashMap<String, u16>,
    /// Token per `CardId`, filled by `from_db`. Empty when built from strings.
    card_tok: Vec<u16>,
    /// Token per `LocId`, filled by `from_db`.
    loc_tok: Vec<u16>,
}

impl Vocab {
    pub fn from_db(db: &CardDb) -> Self {
        let mut ids: Vec<String> = db.cards.iter().map(|c| c.id.clone()).collect();
        ids.extend(db.locations.iter().map(|l| l.id.clone()));
        ids.sort();
        ids.dedup();
        let mut strings = vec![
            VOCAB_EMPTY_STR.to_string(),
            VOCAB_UNKNOWN_STR.to_string(),
            VOCAB_UNREVEALED_STR.to_string(),
        ];
        strings.extend(ids);
        let mut v = Self::from_strings(strings);
        v.card_tok = db.cards.iter().map(|c| v.get(&c.id)).collect();
        v.loc_tok = db.locations.iter().map(|l| v.get(&l.id)).collect();
        v
    }

    pub fn from_strings(strings: Vec<String>) -> Self {
        let mut by_str = HashMap::with_capacity(strings.len());
        for (i, s) in strings.iter().enumerate() {
            by_str.insert(s.clone(), i as u16);
        }
        Vocab {
            strings,
            by_str,
            card_tok: Vec::new(),
            loc_tok: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.strings.len()
    }

    pub fn get(&self, s: &str) -> u16 {
        self.by_str.get(s).copied().unwrap_or(VOCAB_UNKNOWN)
    }

    pub fn card(&self, db: &CardDb, id: CardId) -> u16 {
        if let Some(&t) = self.card_tok.get(id as usize) {
            return t;
        }
        if (id as usize) >= db.cards.len() {
            return VOCAB_UNKNOWN;
        }
        self.get(&db.card(id).id)
    }

    pub fn loc(&self, db: &CardDb, id: LocId) -> u16 {
        if let Some(&t) = self.loc_tok.get(id as usize) {
            return t;
        }
        if (id as usize) >= db.locations.len() {
            return VOCAB_UNKNOWN;
        }
        self.get(&db.location(id).id)
    }
}

/// Encode `st` from `me`'s information set into `out`. Terminal positions are
/// not encoded by the bot (they are scored exactly); this still produces a
/// vector so tests can inspect any Plan-phase state.
pub fn encode(st: &State, db: &CardDb, me: usize, vocab: &Vocab, out: &mut Obs) {
    encode_layout(st, db, me, vocab, out, LAYOUT_VERSION);
}

/// Layout v1 observation (no synergy globals). Used when scoring a v1 net.
pub fn encode_v1(st: &State, db: &CardDb, me: usize, vocab: &Vocab, out: &mut Obs) {
    encode_layout(st, db, me, vocab, out, LAYOUT_VERSION_V1);
}

/// Layout v2 observation (synergy globals, 4-wide hand slots). Used when scoring a v2 net.
pub fn encode_v2(st: &State, db: &CardDb, me: usize, vocab: &Vocab, out: &mut Obs) {
    encode_layout(st, db, me, vocab, out, LAYOUT_VERSION_V2);
}

/// Encode with an explicit layout version. Layout 2 is byte-identical to the
/// v2 encoder that shipped before v3 (hand slots stay 4-wide; `hand_deltas` ignored).
pub fn encode_layout(
    st: &State,
    db: &CardDb,
    me: usize,
    vocab: &Vocab,
    out: &mut Obs,
    layout: u32,
) {
    out.dense = [0.0; DENSE_LEN_V4];
    out.ids = [0; IDS_LEN_V4];
    let opp = 1 - me;
    let hand_dense = hand_dense_for(layout);
    let opp_hand_dense = opp_hand_dense_for(layout);
    let dense_global = dense_global_for(layout);
    let id_deck = id_deck_for(layout);
    let id_own_gy = id_own_gy_for(layout);
    let id_opp_gy = id_opp_gy_for(layout);
    let id_leg = id_leg_for(layout);
    let snap = game::statics_snap(db, st);

    // Board: me then opponent, location-major then space.
    for (side, p) in [me, opp].into_iter().enumerate() {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                let slot = side * (LOCATIONS * SPACES) + l * SPACES + s;
                let d0 = DENSE_BOARD + slot * SLOT_DENSE;
                if st.board[p][l][s].is_some() {
                    let u = st.board[p][l][s].as_ref().unwrap();
                    let pow = game::unit_power_snap(st, p, l, s, &snap) as f32;
                    let rem = game::unit_remaining_snap(st, p, l, s, &snap) as f32;
                    let tr = game::unit_traits_snap(db, st, p, l, s, &snap);
                    out.ids[ID_BOARD + slot] = vocab.card(db, u.card);
                    out.dense[d0] = 1.0;
                    out.dense[d0 + 1] = pow / 10.0;
                    out.dense[d0 + 2] = rem / 10.0;
                    out.dense[d0 + 3] = u.damage as f32 / 10.0;
                    out.dense[d0 + 4] = flag(u.doomed);
                    out.dense[d0 + 5] = flag(u.muted);
                    out.dense[d0 + 6] = flag(tr.stun);
                    out.dense[d0 + 7] = flag(tr.defender);
                    out.dense[d0 + 8] = flag(tr.trample);
                    out.dense[d0 + 9] = flag(tr.first_strike);
                    out.dense[d0 + 10] = flag(tr.double_attack);
                    out.dense[d0 + 11] = flag(tr.deathtouch);
                    out.dense[d0 + 12] = flag(tr.shield);
                    out.dense[d0 + 13] = flag(tr.rebirth);
                    out.dense[d0 + 14] = flag(tr.movable);
                    out.dense[d0 + 15] = tr.snipe.unwrap_or(0) as f32 / 5.0;
                    out.dense[d0 + 16] = flag(u.moved_this_round);
                    out.dense[d0 + 17] = flag(tr.temporary);
                }
            }
        }
    }

    for l in 0..LOCATIONS {
        let loc = &st.locations[l];
        out.ids[ID_LOC + l] = if loc.revealed {
            vocab.loc(db, loc.id)
        } else {
            VOCAB_UNREVEALED
        };
        let d0 = DENSE_LOC + l * LOC_DENSE;
        let mb = st.players[me].barriers[l];
        let ob = st.players[opp].barriers[l];
        out.dense[d0] = flag(loc.revealed);
        out.dense[d0 + 1] = flag(loc.ruined);
        out.dense[d0 + 2] = mb.hp as f32 / BARRIER_RESPAWN as f32;
        out.dense[d0 + 3] = mb.max as f32 / BARRIER_RESPAWN as f32;
        out.dense[d0 + 4] = flag(mb.respawned);
        out.dense[d0 + 5] = ob.hp as f32 / BARRIER_RESPAWN as f32;
        out.dense[d0 + 6] = ob.max as f32 / BARRIER_RESPAWN as f32;
        out.dense[d0 + 7] = flag(ob.respawned);
    }

    fill_own_hand(
        st, db, me, vocab, &snap, layout, hand_dense, ID_HAND, DENSE_HAND, out,
    );

    if layout >= LAYOUT_VERSION_V4 {
        fill_own_hand(
            st,
            db,
            opp,
            vocab,
            &snap,
            layout,
            opp_hand_dense,
            ID_OPP_HAND,
            DENSE_OPP_HAND,
            out,
        );
    } else if layout >= LAYOUT_VERSION_V3 {
        let known = known_hand(st, me, opp);
        let opp_hand = &st.players[opp].hand;
        for i in 0..N_HAND {
            if i >= opp_hand.len() {
                break;
            }
            let h = &opp_hand[i];
            let Some((_, card)) = known.iter().find(|(u, _)| *u == h.uid) else {
                continue;
            };
            out.ids[ID_OPP_HAND + i] = vocab.card(db, *card);
            let d0 = DENSE_OPP_HAND + i * OPP_HAND_DENSE;
            let (pd, hd) = st
                .hand_deltas
                .iter()
                .find(|(u, _, _)| *u == h.uid)
                .map(|(_, p, h)| (*p, *h))
                .unwrap_or((0, 0));
            out.dense[d0 + OPP_HAND_PRESENT] = 1.0;
            out.dense[d0 + OPP_HAND_POWER_DELTA] = pd as f32 / 10.0;
            out.dense[d0 + OPP_HAND_HEALTH_DELTA] = hd as f32 / 10.0;
        }
    }

    fill_sorted_multiset(
        &st.players[me].deck,
        db,
        vocab,
        &mut out.ids[id_deck..id_deck + N_DECK],
    );
    if let Some(id_opp_deck) = id_opp_deck_for(layout) {
        fill_sorted_multiset(
            &st.players[opp].deck,
            db,
            vocab,
            &mut out.ids[id_opp_deck..id_opp_deck + N_DECK],
        );
    }
    fill_sorted_multiset(
        &st.players[me].graveyard,
        db,
        vocab,
        &mut out.ids[id_own_gy..id_own_gy + N_GY],
    );
    fill_sorted_multiset(
        &st.players[opp].graveyard,
        db,
        vocab,
        &mut out.ids[id_opp_gy..id_opp_gy + N_GY],
    );
    out.ids[id_leg] = vocab.card(db, st.players[me].legendary);
    out.ids[id_leg + 1] = vocab.card(db, st.players[opp].legendary);

    let g = dense_global;
    let mp = &st.players[me];
    let op = &st.players[opp];
    out.dense[g] = st.round as f32 / 20.0;
    out.dense[g + 1] = flag(st.priority as usize == me);
    out.dense[g + 2] = mp.mana as f32 / MANA_CAP as f32;
    out.dense[g + 3] = mp.max_mana as f32 / MANA_CAP as f32;
    out.dense[g + 4] = mp.bonus_next_round as f32 / 5.0;
    out.dense[g + 5] = op.mana as f32 / MANA_CAP as f32;
    out.dense[g + 6] = op.max_mana as f32 / MANA_CAP as f32;
    out.dense[g + 7] = op.bonus_next_round as f32 / 5.0;
    out.dense[g + 8] = mp.hand.len() as f32 / N_HAND as f32;
    out.dense[g + 9] = op.hand.len() as f32 / N_HAND as f32;
    out.dense[g + 10] = mp.deck.len() as f32 / 25.0;
    out.dense[g + 11] = op.deck.len() as f32 / 25.0;
    out.dense[g + 12] = mp.fatigue as f32 / 10.0;
    out.dense[g + 13] = op.fatigue as f32 / 10.0;
    out.dense[g + 14] = mp.destroyed as f32 / 2.0;
    out.dense[g + 15] = op.destroyed as f32 / 2.0;
    out.dense[g + 16] = mp.emblems.len() as f32 / 4.0;
    out.dense[g + 17] = op.emblems.len() as f32 / 4.0;

    if layout >= LAYOUT_VERSION_V2 {
        encode_synergy(st, db, me, opp, &mut out.dense[g + GLOBAL_DENSE_V1..]);
    }
    if layout >= LAYOUT_VERSION_V4 {
        let mut opp_syn = [0.0f32; SYNERGY_DENSE];
        encode_synergy(st, db, opp, me, &mut opp_syn);
        let dst = g + GLOBAL_DENSE;
        out.dense[dst..dst + PRIVATE_SYNERGY_DENSE]
            .copy_from_slice(&opp_syn[SYNERGY_PUBLIC..SYNERGY_PUBLIC + PRIVATE_SYNERGY_DENSE]);
    }
}

fn fill_own_hand(
    st: &State,
    db: &CardDb,
    owner: usize,
    vocab: &Vocab,
    snap: &game::StaticsSnap,
    layout: u32,
    hand_dense: usize,
    id0: usize,
    dense0: usize,
    out: &mut Obs,
) {
    let hand = &st.players[owner].hand;
    for i in 0..N_HAND {
        if i >= hand.len() {
            break;
        }
        let h = &hand[i];
        out.ids[id0 + i] = vocab.card(db, h.card);
        let d0 = dense0 + i * hand_dense;
        let cost = game::card_cost_snap(st, db, owner, h, snap) as f32;
        out.dense[d0] = 1.0;
        out.dense[d0 + 1] = cost / 10.0;
        out.dense[d0 + 2] = h.cost_delta as f32 / 5.0;
        out.dense[d0 + 3] = flag(h.temporary);
        if layout >= LAYOUT_VERSION_V3 && hand_dense >= HAND_DENSE {
            let (pd, hd) = st
                .hand_deltas
                .iter()
                .find(|(u, _, _)| *u == h.uid)
                .map(|(_, p, h)| (*p, *h))
                .unwrap_or((0, 0));
            out.dense[d0 + HAND_POWER_DELTA] = pd as f32 / 10.0;
            out.dense[d0 + HAND_HEALTH_DELTA] = hd as f32 / 10.0;
        }
    }
}

thread_local! {
    /// Per-db `CardSynergy` table. Pure function of `CardDef`, so it does not
    /// leak between nets or games; keyed by `CardDb::instance_id`.
    static CARD_SYNERGY: RefCell<(u32, Vec<CardSynergy>)> = const { RefCell::new((0, Vec::new())) };
}

fn card_synergy(db: &CardDb, id: CardId) -> CardSynergy {
    CARD_SYNERGY.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.0 != db.instance_id() || slot.1.len() != db.cards.len() {
            slot.0 = db.instance_id();
            slot.1 = db.cards.iter().map(CardSynergy::of).collect();
        }
        slot.1
            .get(id as usize)
            .copied()
            .unwrap_or_else(|| CardSynergy::of(db.card(id)))
    })
}

fn encode_synergy(st: &State, db: &CardDb, me: usize, opp: usize, dest: &mut [f32]) {
    debug_assert!(dest.len() >= SYNERGY_DENSE);
    let mut own_board_align = [0.0f32; N_ALIGN];
    let mut own_board_trig = [0.0f32; N_BOARD_TRIG];
    let mut opp_board_align = [0.0f32; N_ALIGN];
    let mut opp_board_trig = [0.0f32; N_BOARD_TRIG];
    let mut hand_enabler = [0.0f32; N_ENABLER];
    let mut hand_trig = [0.0f32; N_TRIG];
    let mut deck_align = [0.0f32; N_ALIGN];
    let mut deck_kind = [0.0f32; N_KIND];

    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = &st.board[me][l][s] {
                let syn = card_synergy(db, u.card);
                own_board_align[syn.align] += 1.0;
                for (i, on) in syn.board_trigs.iter().enumerate() {
                    if *on {
                        own_board_trig[i] += 1.0;
                    }
                }
            }
            if let Some(u) = &st.board[opp][l][s] {
                let syn = card_synergy(db, u.card);
                opp_board_align[syn.align] += 1.0;
                for (i, on) in syn.board_trigs.iter().enumerate() {
                    if *on {
                        opp_board_trig[i] += 1.0;
                    }
                }
            }
        }
    }
    for h in &st.players[me].hand {
        let syn = card_synergy(db, h.card);
        for (i, on) in syn.enablers.iter().enumerate() {
            if *on {
                hand_enabler[i] += 1.0;
            }
        }
        for (i, on) in syn.hand_trigs.iter().enumerate() {
            if *on {
                hand_trig[i] += 1.0;
            }
        }
    }
    for &id in &st.players[me].deck {
        let c = db.card(id);
        let syn = card_synergy(db, id);
        deck_align[syn.align] += 1.0;
        match c.kind {
            Kind::Unit => deck_kind[0] += 1.0,
            Kind::Spell => deck_kind[1] += 1.0,
        }
    }

    let board_n = (LOCATIONS * SPACES) as f32;
    let mut i = 0;
    for v in own_board_align {
        dest[i] = v / board_n;
        i += 1;
    }
    for v in own_board_trig {
        dest[i] = v / board_n;
        i += 1;
    }
    for v in opp_board_align {
        dest[i] = v / board_n;
        i += 1;
    }
    for v in opp_board_trig {
        dest[i] = v / board_n;
        i += 1;
    }
    for v in hand_enabler {
        dest[i] = v / N_HAND as f32;
        i += 1;
    }
    for v in hand_trig {
        dest[i] = v / N_HAND as f32;
        i += 1;
    }
    for v in deck_align {
        dest[i] = v / 25.0;
        i += 1;
    }
    for v in deck_kind {
        dest[i] = v / 25.0;
        i += 1;
    }
    debug_assert_eq!(i, SYNERGY_DENSE);
}

fn flag(b: bool) -> f32 {
    if b {
        1.0
    } else {
        0.0
    }
}

fn fill_sorted_multiset(cards: &[CardId], db: &CardDb, vocab: &Vocab, dest: &mut [u16]) {
    if cards.len() <= dest.len() {
        for (i, &id) in cards.iter().enumerate() {
            dest[i] = vocab.card(db, id);
        }
        dest[..cards.len()].sort_unstable();
        return;
    }
    // Overflow is rare (gy > 40). Keep a stack buffer so the leaf encoder
    // does not heap-allocate; fall back to Vec only past this cap.
    const CAP: usize = 128;
    if cards.len() <= CAP {
        let mut buf = [0u16; CAP];
        for (i, &id) in cards.iter().enumerate() {
            buf[i] = vocab.card(db, id);
        }
        buf[..cards.len()].sort_unstable();
        dest.copy_from_slice(&buf[..dest.len()]);
        return;
    }
    let mut v: Vec<u16> = cards.iter().map(|&id| vocab.card(db, id)).collect();
    v.sort_unstable();
    dest.copy_from_slice(&v[..dest.len()]);
}

/// Build the layout-4 row of `me` from the two layout-3 rows of `me` and the
/// opponent for the same state. Bit-identical to `encode_layout(..., 4)`.
pub fn join_layout4(me: &Obs, opp: &Obs, out: &mut Obs) {
    out.dense = [0.0; DENSE_LEN_V4];
    out.ids = [0; IDS_LEN_V4];
    // Board, locations, own hand: from me.
    out.ids[..ID_OPP_HAND].copy_from_slice(&me.ids[..ID_OPP_HAND]);
    out.dense[..DENSE_OPP_HAND].copy_from_slice(&me.dense[..DENSE_OPP_HAND]);
    // Opponent hand (full 6-wide) = opponent's own-hand block.
    out.ids[ID_OPP_HAND..ID_OPP_HAND + N_HAND].copy_from_slice(&opp.ids[ID_HAND..ID_HAND + N_HAND]);
    out.dense[DENSE_OPP_HAND..DENSE_OPP_HAND + N_HAND * HAND_DENSE]
        .copy_from_slice(&opp.dense[DENSE_HAND..DENSE_HAND + N_HAND * HAND_DENSE]);
    // Own deck from me; opponent remaining deck from opponent's own-deck block.
    out.ids[ID_DECK..ID_DECK + N_DECK].copy_from_slice(&me.ids[ID_DECK..ID_DECK + N_DECK]);
    out.ids[ID_OPP_DECK..ID_OPP_DECK + N_DECK].copy_from_slice(&opp.ids[ID_DECK..ID_DECK + N_DECK]);
    // Graveyards and legendaries from me (same public view).
    out.ids[ID_OWN_GY_V4..ID_OWN_GY_V4 + N_GY]
        .copy_from_slice(&me.ids[ID_OWN_GY..ID_OWN_GY + N_GY]);
    out.ids[ID_OPP_GY_V4..ID_OPP_GY_V4 + N_GY]
        .copy_from_slice(&me.ids[ID_OPP_GY..ID_OPP_GY + N_GY]);
    out.ids[ID_LEG_V4..ID_LEG_V4 + N_LEG].copy_from_slice(&me.ids[ID_LEG..ID_LEG + N_LEG]);
    // Globals 72 from me, then opponent private synergy.
    out.dense[DENSE_GLOBAL_V4..DENSE_GLOBAL_V4 + GLOBAL_DENSE]
        .copy_from_slice(&me.dense[DENSE_GLOBAL..DENSE_GLOBAL + GLOBAL_DENSE]);
    let priv0 = DENSE_GLOBAL + GLOBAL_DENSE_V1 + SYNERGY_PUBLIC;
    out.dense[DENSE_GLOBAL_V4 + GLOBAL_DENSE..DENSE_LEN_V4]
        .copy_from_slice(&opp.dense[priv0..priv0 + PRIVATE_SYNERGY_DENSE]);
}

/// JSON object describing this compiled layout (stored in shards and nets).
pub fn layout_json() -> serde_json::Value {
    layout_json_for(LAYOUT_VERSION)
}

/// Encoding metadata for layout v1 (406 dense), v2 (460), v3 (510), or v4 (578).
pub fn layout_json_for(layout: u32) -> serde_json::Value {
    let dense_len = dense_len_for(layout);
    let global_dense = global_dense_for(layout);
    let hand_dense = hand_dense_for(layout);
    let dense_global = dense_global_for(layout);
    let n_opp = n_opp_hand_for(layout);
    let ohd = opp_hand_dense_for(layout);
    let mut v = serde_json::json!({
        "layout_version": layout,
        "dense_len": dense_len,
        "ids_len": ids_len_for(layout),
        "n_board": N_BOARD,
        "n_loc": N_LOC,
        "n_hand": N_HAND,
        "n_opp_hand": n_opp,
        "n_deck": N_DECK,
        "n_gy": N_GY,
        "n_leg": N_LEG,
        "n_bags": n_bags_for(layout),
        "n_slots": n_slots_for(layout),
        "slot_dense": SLOT_DENSE,
        "loc_dense": LOC_DENSE,
        "hand_dense": hand_dense,
        "opp_hand_dense": ohd,
        "global_dense": global_dense,
        "id_board": ID_BOARD,
        "id_loc": ID_LOC,
        "id_hand": ID_HAND,
        "id_deck": id_deck_for(layout),
        "id_own_gy": id_own_gy_for(layout),
        "id_opp_gy": id_opp_gy_for(layout),
        "id_leg": id_leg_for(layout),
        "dense_board": DENSE_BOARD,
        "dense_loc": DENSE_LOC,
        "dense_hand": DENSE_HAND,
        "dense_global": dense_global,
    });
    if layout >= LAYOUT_VERSION_V3 {
        v["id_opp_hand"] = serde_json::json!(ID_OPP_HAND);
        v["dense_opp_hand"] = serde_json::json!(DENSE_OPP_HAND);
    }
    if layout >= LAYOUT_VERSION_V4 {
        v["id_opp_deck"] = serde_json::json!(ID_OPP_DECK);
    }
    v
}
