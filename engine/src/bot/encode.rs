//! Perspective-masked observation of a `Phase::Plan` position.
//!
//! Layout version [`LAYOUT_VERSION`]. See `docs/value-net.md` for the full
//! diagram. `me` is always encoded first; the opponent's hand contents, deck
//! contents/order, unrevealed location ids, and `st.rng` are never written.

use std::collections::HashMap;

use crate::bot::features::{CardSynergy, N_ALIGN, N_BOARD_TRIG, N_ENABLER, N_KIND, N_TRIG, SYNERGY_DENSE};
use crate::card::Kind;
use crate::db::{CardDb, CardId, LocId};
use crate::game;
use crate::state::{State, BARRIER_RESPAWN, HAND_LIMIT, LOCATIONS, MANA_CAP, SPACES};

/// Bumped when `DENSE_LEN`, `IDS_LEN`, or the meaning of any slot changes.
pub const LAYOUT_VERSION: u32 = 2;
pub const LAYOUT_VERSION_V1: u32 = 1;

pub const N_BOARD: usize = 2 * LOCATIONS * SPACES; // 18
pub const N_LOC: usize = LOCATIONS; // 3
pub const N_HAND: usize = HAND_LIMIT; // 10
pub const N_DECK: usize = 30;
pub const N_GY: usize = 40;
pub const N_LEG: usize = 2;
pub const N_BAGS: usize = 4; // own deck, own gy, opp gy, legendaries

pub const SLOT_DENSE: usize = 18;
pub const LOC_DENSE: usize = 8;
pub const HAND_DENSE: usize = 4;
pub const GLOBAL_DENSE_V1: usize = 18;
pub const GLOBAL_DENSE: usize = GLOBAL_DENSE_V1 + SYNERGY_DENSE;

pub const DENSE_LEN_V1: usize =
    N_BOARD * SLOT_DENSE + N_LOC * LOC_DENSE + N_HAND * HAND_DENSE + GLOBAL_DENSE_V1;
pub const DENSE_LEN: usize =
    N_BOARD * SLOT_DENSE + N_LOC * LOC_DENSE + N_HAND * HAND_DENSE + GLOBAL_DENSE;
pub const IDS_LEN: usize = N_BOARD + N_LOC + N_HAND + N_DECK + N_GY + N_GY + N_LEG;

pub const ID_BOARD: usize = 0;
pub const ID_LOC: usize = ID_BOARD + N_BOARD;
pub const ID_HAND: usize = ID_LOC + N_LOC;
pub const ID_DECK: usize = ID_HAND + N_HAND;
pub const ID_OWN_GY: usize = ID_DECK + N_DECK;
pub const ID_OPP_GY: usize = ID_OWN_GY + N_GY;
pub const ID_LEG: usize = ID_OPP_GY + N_GY;

pub const DENSE_BOARD: usize = 0;
pub const DENSE_LOC: usize = DENSE_BOARD + N_BOARD * SLOT_DENSE;
pub const DENSE_HAND: usize = DENSE_LOC + N_LOC * LOC_DENSE;
pub const DENSE_GLOBAL: usize = DENSE_HAND + N_HAND * HAND_DENSE;

pub const VOCAB_EMPTY: u16 = 0;
pub const VOCAB_UNKNOWN: u16 = 1;
pub const VOCAB_UNREVEALED: u16 = 2;

pub const VOCAB_EMPTY_STR: &str = "";
pub const VOCAB_UNKNOWN_STR: &str = "<unknown>";
pub const VOCAB_UNREVEALED_STR: &str = "<unrevealed>";

/// Number of concatenated input units to the first linear layer for embedding dim `e`.
pub fn in_dim(e: usize) -> usize {
    in_dim_globals(e, GLOBAL_DENSE)
}

pub fn in_dim_globals(e: usize, global_dense: usize) -> usize {
    N_BOARD * (e + SLOT_DENSE)
        + N_LOC * (e + LOC_DENSE)
        + N_HAND * (e + HAND_DENSE)
        + N_BAGS * e
        + global_dense
}

/// Column in the concatenated vector `x` of dense feature `dense_idx`.
pub fn x_col_for_dense(dense_idx: usize, e: usize) -> usize {
    x_col_for_dense_globals(dense_idx, e, GLOBAL_DENSE)
}

pub fn x_col_for_dense_globals(dense_idx: usize, e: usize, global_dense: usize) -> usize {
    let _ = global_dense;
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
    if dense_idx < DENSE_GLOBAL {
        let i = dense_idx - DENSE_HAND;
        let slot = i / HAND_DENSE;
        let off = i % HAND_DENSE;
        let base = N_BOARD * (e + SLOT_DENSE) + N_LOC * (e + LOC_DENSE);
        return base + slot * (e + HAND_DENSE) + e + off;
    }
    let g = dense_idx - DENSE_GLOBAL;
    N_BOARD * (e + SLOT_DENSE)
        + N_LOC * (e + LOC_DENSE)
        + N_HAND * (e + HAND_DENSE)
        + N_BAGS * e
        + g
}

/// Start column of the `E`-dim embedding for a board/loc/hand slot (`0..N_SLOTS`).
pub fn x_col_slot_emb(slot: usize, e: usize) -> usize {
    if slot < N_BOARD {
        return slot * (e + SLOT_DENSE);
    }
    let slot = slot - N_BOARD;
    let base = N_BOARD * (e + SLOT_DENSE);
    if slot < N_LOC {
        return base + slot * (e + LOC_DENSE);
    }
    let slot = slot - N_LOC;
    let base = base + N_LOC * (e + LOC_DENSE);
    base + slot * (e + HAND_DENSE)
}

/// Start column of bag zone `z` in `0..N_BAGS`.
pub fn x_col_bag(z: usize, e: usize) -> usize {
    N_BOARD * (e + SLOT_DENSE) + N_LOC * (e + LOC_DENSE) + N_HAND * (e + HAND_DENSE) + z * e
}

pub const N_SLOTS: usize = N_BOARD + N_LOC + N_HAND;

/// Fixed-size observation: numeric features plus vocab indices.
#[derive(Clone, Debug)]
pub struct Obs {
    pub dense: [f32; DENSE_LEN],
    pub ids: [u16; IDS_LEN],
}

impl Default for Obs {
    fn default() -> Self {
        Obs {
            dense: [0.0; DENSE_LEN],
            ids: [0; IDS_LEN],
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
        Self::from_strings(strings)
    }

    pub fn from_strings(strings: Vec<String>) -> Self {
        let mut by_str = HashMap::with_capacity(strings.len());
        for (i, s) in strings.iter().enumerate() {
            by_str.insert(s.clone(), i as u16);
        }
        Vocab { strings, by_str }
    }

    pub fn len(&self) -> usize {
        self.strings.len()
    }

    pub fn get(&self, s: &str) -> u16 {
        self.by_str.get(s).copied().unwrap_or(VOCAB_UNKNOWN)
    }

    pub fn card(&self, db: &CardDb, id: CardId) -> u16 {
        if (id as usize) >= db.cards.len() {
            return VOCAB_UNKNOWN;
        }
        self.get(&db.card(id).id)
    }

    pub fn loc(&self, db: &CardDb, id: LocId) -> u16 {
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

fn encode_layout(st: &State, db: &CardDb, me: usize, vocab: &Vocab, out: &mut Obs, layout: u32) {
    out.dense = [0.0; DENSE_LEN];
    out.ids = [0; IDS_LEN];
    let opp = 1 - me;

    // Board: me then opponent, location-major then space.
    for (side, p) in [me, opp].into_iter().enumerate() {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                let slot = side * (LOCATIONS * SPACES) + l * SPACES + s;
                let d0 = DENSE_BOARD + slot * SLOT_DENSE;
                if st.board[p][l][s].is_some() {
                    let u = st.board[p][l][s].as_ref().unwrap();
                    let pow = game::unit_power(db, st, p, l, s) as f32;
                    let rem = game::unit_remaining(db, st, p, l, s) as f32;
                    let tr = game::unit_traits(db, st, p, l, s);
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

    let my_hand = &st.players[me].hand;
    for i in 0..N_HAND {
        if i >= my_hand.len() {
            break;
        }
        let h = &my_hand[i];
        out.ids[ID_HAND + i] = vocab.card(db, h.card);
        let d0 = DENSE_HAND + i * HAND_DENSE;
        let cost = game::card_cost(st, db, me, h) as f32;
        out.dense[d0] = 1.0;
        out.dense[d0 + 1] = cost / 10.0;
        out.dense[d0 + 2] = h.cost_delta as f32 / 5.0;
        out.dense[d0 + 3] = flag(h.temporary);
    }

    fill_sorted_multiset(
        &st.players[me].deck,
        db,
        vocab,
        &mut out.ids[ID_DECK..ID_DECK + N_DECK],
    );
    fill_sorted_multiset(
        &st.players[me].graveyard,
        db,
        vocab,
        &mut out.ids[ID_OWN_GY..ID_OWN_GY + N_GY],
    );
    fill_sorted_multiset(
        &st.players[opp].graveyard,
        db,
        vocab,
        &mut out.ids[ID_OPP_GY..ID_OPP_GY + N_GY],
    );
    out.ids[ID_LEG] = vocab.card(db, st.players[me].legendary);
    out.ids[ID_LEG + 1] = vocab.card(db, st.players[opp].legendary);

    let g = DENSE_GLOBAL;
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

    if layout >= LAYOUT_VERSION {
        encode_synergy(st, db, me, opp, &mut out.dense[g + GLOBAL_DENSE_V1..]);
    }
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
                let syn = CardSynergy::of(db.card(u.card));
                own_board_align[syn.align] += 1.0;
                for (i, on) in syn.board_trigs.iter().enumerate() {
                    if *on {
                        own_board_trig[i] += 1.0;
                    }
                }
            }
            if let Some(u) = &st.board[opp][l][s] {
                let syn = CardSynergy::of(db.card(u.card));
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
        let syn = CardSynergy::of(db.card(h.card));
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
        let syn = CardSynergy::of(c);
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
    let mut v: Vec<u16> = cards.iter().map(|&id| vocab.card(db, id)).collect();
    v.sort_unstable();
    let n = v.len().min(dest.len());
    dest[..n].copy_from_slice(&v[..n]);
}

/// JSON object describing this compiled layout (stored in shards and nets).
pub fn layout_json() -> serde_json::Value {
    layout_json_for(LAYOUT_VERSION)
}

/// Encoding metadata for layout v1 (406 dense) or v2 (460 dense).
pub fn layout_json_for(layout: u32) -> serde_json::Value {
    let (dense_len, global_dense) = match layout {
        LAYOUT_VERSION_V1 => (DENSE_LEN_V1, GLOBAL_DENSE_V1),
        _ => (DENSE_LEN, GLOBAL_DENSE),
    };
    serde_json::json!({
        "layout_version": layout,
        "dense_len": dense_len,
        "ids_len": IDS_LEN,
        "n_board": N_BOARD,
        "n_loc": N_LOC,
        "n_hand": N_HAND,
        "n_deck": N_DECK,
        "n_gy": N_GY,
        "n_leg": N_LEG,
        "n_bags": N_BAGS,
        "n_slots": N_SLOTS,
        "slot_dense": SLOT_DENSE,
        "loc_dense": LOC_DENSE,
        "hand_dense": HAND_DENSE,
        "global_dense": global_dense,
        "id_board": ID_BOARD,
        "id_loc": ID_LOC,
        "id_hand": ID_HAND,
        "id_deck": ID_DECK,
        "id_own_gy": ID_OWN_GY,
        "id_opp_gy": ID_OPP_GY,
        "id_leg": ID_LEG,
        "dense_board": DENSE_BOARD,
        "dense_loc": DENSE_LOC,
        "dense_hand": DENSE_HAND,
        "dense_global": DENSE_GLOBAL,
    })
}
