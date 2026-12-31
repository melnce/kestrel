//! Opponent hidden cards: open decklists vs a Closed prior over the card pool.
//!
//! Public-knowledge cards (bounced/returned to hand, named `addToHand`, named
//! shuffle-into-deck) are pinned via `State::known_hand` / `known_deck`.
//! Hand-limit overflow (the card never enters a zone) and random creates
//! (Genie, Morgan le Fay's discounted spell) stay unknown, including
//! temporary / cost-modified cards that were never public. Closed sampling
//! reconstructs a legal remainder from the Legendary, public board/graveyard,
//! the tracker, and `OppPrior`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::card::{Ability, Effect};
use crate::db::{CardDb, CardId};
use crate::rng::Rng;
use crate::state::{HandCard, State, Uid, LOCATIONS, SPACES};

/// Down-weight a community list by this factor for each distinct seen card
/// that is not in the list. Effective weight is `w * LIST_MISMATCH_DECAY^k`.
pub const LIST_MISMATCH_DECAY: f64 = 0.1;
/// Probability that a filled (non-seen) slot is replaced by a uniformly
/// random pool card that is not already in the sampled 12.
pub const SLOT_REPLACE_P: f32 = 0.05;

/// Whether the bot may treat the opponent's remaining decklist as known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeckInfo {
    /// Previous behaviour: the opponent's remaining multiset (unknown hand +
    /// deck) is known; only the split is resampled. The pool is sorted so the
    /// true split cannot leak through Fisher–Yates.
    Open,
    /// Only the opponent Legendary and seen public cards are known; the rest
    /// is sampled from `OppPrior` (uniform over the collectible pool, or a
    /// known deck that matches).
    Closed,
}

/// `sample_opponent_cards` invocations (for integration tests).
pub static SAMPLE_OPPONENT_CALLS: AtomicU64 = AtomicU64::new(0);
/// Invocations where the sampled remainder was shorter than unknown hand + deck.
pub static SAMPLE_OPPONENT_PAD_EVENTS: AtomicU64 = AtomicU64::new(0);

/// Non-token, non-Legendary card ids of player `p` that are public: units on
/// the board and cards in the graveyard. Each id is capped at 2 copies (a copy
/// effect can put a third on the board).
///
/// Cards that left the game unseen (hand-limit overflow) are not in this list.
/// Collectible ids that effects can create (`OppPrior::generated`)
/// are skipped — they may be on the board without coming from the decklist.
pub fn seen_cards(st: &State, db: &CardDb, p: usize, prior: &OppPrior) -> Vec<CardId> {
    let mut counts: HashMap<CardId, usize> = HashMap::new();
    let mut bump = |id: CardId| {
        let c = db.card(id);
        if c.token || c.legendary || prior.is_generated(id) {
            return;
        }
        let e = counts.entry(id).or_insert(0);
        if *e < 2 {
            *e += 1;
        }
    };
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = &st.board[p][l][s] {
                if u.owner == p as u8 {
                    bump(u.card);
                }
            }
        }
    }
    for &id in &st.players[p].graveyard {
        bump(id);
    }
    let mut ids: Vec<CardId> = counts.keys().copied().collect();
    ids.sort_unstable();
    let mut out = Vec::new();
    for id in ids {
        for _ in 0..counts[&id] {
            out.push(id);
        }
    }
    out
}

/// Closed-mode guess at the opponent's remaining cards.
#[derive(Debug, Clone)]
pub struct OppPrior {
    /// Collectible (`!token && !legendary`) card ids.
    pub pool: Vec<CardId>,
    /// Full decklists as `db.deck(..)` returns them (Legendary first).
    pub known_decks: Vec<Vec<CardId>>,
    /// Probability of drawing a matching known deck instead of the uniform pool.
    pub known_deck_weight: f32,
    /// Collectible ids any card/location effect can create (sorted).
    pub generated: Vec<CardId>,
    /// Weighted community lists. `None` keeps today's known-deck / uniform path
    /// bit-identical, including the number of RNG draws.
    pub weighted: Option<Arc<WeightedLists>>,
    /// Exact `db.deck` vectors skipped this sample (leave-one-out). Length 0–2.
    /// Compared without cloning the list store.
    pub exclude: Vec<Vec<CardId>>,
}

impl OppPrior {
    /// Pool of every collectible card; no known decks; weight 0.5.
    pub fn from_db(db: &CardDb) -> Self {
        let pool: Vec<CardId> = (0..db.cards.len() as CardId)
            .filter(|&id| {
                let c = db.card(id);
                !c.token && !c.legendary && c.unsupported().is_none()
            })
            .collect();
        OppPrior {
            pool,
            known_decks: Vec::new(),
            known_deck_weight: 0.5,
            generated: collect_generated_collectibles(db),
            weighted: None,
            exclude: Vec::new(),
        }
    }

    pub fn is_generated(&self, id: CardId) -> bool {
        self.generated.binary_search(&id).is_ok()
    }

    /// Attach a parsed weighted list store. Does not change today's path until
    /// [`sample_decklist`] sees lists for the opponent Legendary.
    pub fn with_weighted(mut self, lists: Arc<WeightedLists>) -> Self {
        self.weighted = Some(lists);
        self
    }

    /// Clone with a small exclude set. `weighted` stays shared (`Arc`).
    pub fn with_exclude(&self, decks: &[Vec<CardId>]) -> Self {
        let mut p = self.clone();
        p.exclude = decks.to_vec();
        p
    }

    fn deck_excluded(&self, deck: &[CardId]) -> bool {
        self.exclude.iter().any(|e| e.as_slice() == deck)
    }

    fn list_excluded(&self, legendary: CardId, cards_sorted: &[CardId; 12]) -> bool {
        self.exclude.iter().any(|e| {
            deck_signature(e).is_some_and(|(leg, sig)| leg == legendary && &sig == cards_sorted)
        })
    }
}

/// Bitset over `CardId` (word `id / 64`). Built once per list at parse time.
#[derive(Debug, Clone)]
struct CardBits {
    words: Vec<u64>,
}

impl CardBits {
    fn new(n_ids: usize) -> Self {
        CardBits {
            words: vec![0; ((n_ids + 63) / 64).max(1)],
        }
    }

    fn insert(&mut self, id: CardId) {
        let i = id as usize;
        let w = i / 64;
        if w < self.words.len() {
            self.words[w] |= 1u64 << (i % 64);
        }
    }

    fn contains(&self, id: CardId) -> bool {
        let i = id as usize;
        let w = i / 64;
        w < self.words.len() && (self.words[w] & (1u64 << (i % 64))) != 0
    }
}

/// One community list: Legendary is the map key in [`WeightedLists`].
#[derive(Debug, Clone)]
struct WeightedList {
    weight: f32,
    /// JSON order of the 12 collectible ids.
    cards: [CardId; 12],
    /// Same 12, sorted, for leave-out identity.
    cards_sorted: [CardId; 12],
    bits: CardBits,
}

/// Parsed `priors/closed-decks.json`. Shared via `Arc` so per-game exclude
/// clones do not copy the lists.
#[derive(Debug)]
pub struct WeightedLists {
    by_leg: HashMap<CardId, Vec<WeightedList>>,
    /// Lists skipped because a card is unknown or unsupported.
    pub skipped: usize,
    /// Lists kept after the skip filter.
    pub kept: usize,
    /// Default [`LIST_MISMATCH_DECAY`]; tests may set this to 1.0 to sabotage.
    pub mismatch_decay: f64,
    /// Default [`SLOT_REPLACE_P`].
    pub slot_replace_p: f32,
}

impl WeightedLists {
    pub fn load(path: &Path, db: &CardDb) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&text, db)
    }

    pub fn from_json(text: &str, db: &CardDb) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("weighted prior json: {e}"))?;
        let cards_json = v
            .get("cards")
            .and_then(|c| c.as_array())
            .ok_or_else(|| "weighted prior: missing cards array".to_string())?;
        let mut names: Vec<String> = Vec::with_capacity(cards_json.len());
        for (i, c) in cards_json.iter().enumerate() {
            let s = c
                .as_str()
                .ok_or_else(|| format!("weighted prior: cards[{i}] is not a string"))?;
            names.push(s.to_string());
        }
        let lists_json = v
            .get("lists")
            .and_then(|l| l.as_object())
            .ok_or_else(|| "weighted prior: missing lists object".to_string())?;

        let n_ids = db.cards.len();
        let mut by_leg: HashMap<CardId, Vec<WeightedList>> = HashMap::new();
        let mut skipped = 0usize;
        let mut kept = 0usize;

        for (leg_name, rows) in lists_json {
            let Some(rows) = rows.as_array() else {
                return Err(format!("weighted prior: lists.{leg_name} is not an array"));
            };
            let Ok(leg) = db.id(leg_name) else {
                skipped += rows.len();
                continue;
            };
            let lc = db.card(leg);
            if !lc.legendary || lc.unsupported().is_some() {
                skipped += rows.len();
                continue;
            }
            let mut kept_for_leg = Vec::new();
            for (ri, row) in rows.iter().enumerate() {
                let Some(arr) = row.as_array() else {
                    return Err(format!(
                        "weighted prior: lists.{leg_name}[{ri}] is not an array"
                    ));
                };
                if arr.len() != 13 {
                    return Err(format!(
                        "weighted prior: lists.{leg_name}[{ri}] has {} entries, want 13",
                        arr.len()
                    ));
                }
                let weight = json_f32(&arr[0]).ok_or_else(|| {
                    format!("weighted prior: lists.{leg_name}[{ri}] weight is not a number")
                })?;
                if !weight.is_finite() || weight < 0.0 {
                    return Err(format!(
                        "weighted prior: lists.{leg_name}[{ri}] weight must be >= 0"
                    ));
                }
                let mut cards = [0u16; 12];
                let mut bad = false;
                for k in 0..12 {
                    let idx = json_usize(&arr[k + 1]).ok_or_else(|| {
                        format!("weighted prior: lists.{leg_name}[{ri}] index {k} is not an int")
                    })?;
                    if idx >= names.len() {
                        skipped += 1;
                        bad = true;
                        break;
                    }
                    let Ok(id) = db.id(&names[idx]) else {
                        skipped += 1;
                        bad = true;
                        break;
                    };
                    let c = db.card(id);
                    if c.token || c.legendary || c.unsupported().is_some() {
                        skipped += 1;
                        bad = true;
                        break;
                    }
                    cards[k] = id;
                }
                if bad {
                    continue;
                }
                let mut uniq = cards;
                uniq.sort_unstable();
                if uniq.windows(2).any(|w| w[0] == w[1]) {
                    skipped += 1;
                    continue;
                }
                let mut bits = CardBits::new(n_ids);
                for &id in &cards {
                    bits.insert(id);
                }
                let mut cards_sorted = cards;
                cards_sorted.sort_unstable();
                kept_for_leg.push(WeightedList {
                    weight,
                    cards,
                    cards_sorted,
                    bits,
                });
                kept += 1;
            }
            if !kept_for_leg.is_empty() {
                by_leg.insert(leg, kept_for_leg);
            }
        }

        Ok(WeightedLists {
            by_leg,
            skipped,
            kept,
            mismatch_decay: LIST_MISMATCH_DECAY,
            slot_replace_p: SLOT_REPLACE_P,
        })
    }

    pub fn has_lists(&self, legendary: CardId) -> bool {
        self.by_leg.get(&legendary).is_some_and(|v| !v.is_empty())
    }
}

fn json_f32(v: &serde_json::Value) -> Option<f32> {
    v.as_f64().map(|x| x as f32)
}

fn json_usize(v: &serde_json::Value) -> Option<usize> {
    if let Some(u) = v.as_u64() {
        return Some(u as usize);
    }
    if let Some(i) = v.as_i64() {
        if i >= 0 {
            return Some(i as usize);
        }
    }
    None
}

/// Legendary + sorted unique non-legendary 12 from a `db.deck` vector.
fn deck_signature(deck: &[CardId]) -> Option<(CardId, [CardId; 12])> {
    if deck.len() != 25 {
        return None;
    }
    let leg = deck[0];
    let mut cards = [0u16; 12];
    for i in 0..12 {
        let a = deck[1 + 2 * i];
        let b = deck[2 + 2 * i];
        if a != b {
            return None;
        }
        cards[i] = a;
    }
    cards.sort_unstable();
    Some((leg, cards))
}

/// Opponent hand card `me` cannot identify: not in the public-knowledge
/// tracker and without a non-zero `hand_deltas` entry (public returns).
/// Temporary and `cost_delta` alone are not knowledge — Morgan's random
/// discounted spell and similar hidden creates stay unknown.
pub fn unknown_hand_card(st: &State, owner: usize, h: &HandCard) -> bool {
    !nonzero_hand_delta(&st.hand_deltas, h.uid)
        && !st.known_hand[owner].iter().any(|&(u, _)| u == h.uid)
}

fn nonzero_hand_delta(hand_deltas: &[(Uid, i32, i32)], uid: Uid) -> bool {
    hand_deltas
        .iter()
        .any(|&(u, p, h)| u == uid && (p != 0 || h != 0))
}

/// Cards in `owner`'s hand that `viewer` can identify.
/// Own hand is fully known; the opponent's is the public-knowledge tracker
/// (and non-zero `hand_deltas` cards from public returns).
pub fn known_hand(st: &State, viewer: usize, owner: usize) -> Vec<(Uid, CardId)> {
    if viewer == owner {
        return st.players[owner]
            .hand
            .iter()
            .map(|h| (h.uid, h.card))
            .collect();
    }
    st.players[owner]
        .hand
        .iter()
        .filter(|h| !unknown_hand_card(st, owner, h))
        .map(|h| (h.uid, h.card))
        .collect()
}

/// Copies of public deck cards still physically in `owner`'s deck, as `viewer`
/// knows them (own deck is the true list; opponent's is the tracker ∩ deck).
pub fn known_deck(st: &State, viewer: usize, owner: usize) -> Vec<CardId> {
    if viewer == owner {
        return st.players[owner].deck.clone();
    }
    known_deck_present(st, owner)
}

/// Tracker copies that still exist in `owner`'s deck (min of tracked vs actual).
pub fn known_deck_present(st: &State, owner: usize) -> Vec<CardId> {
    let mut counts: HashMap<CardId, usize> = HashMap::new();
    for &id in &st.players[owner].deck {
        *counts.entry(id).or_insert(0) += 1;
    }
    let mut out = Vec::new();
    for &id in &st.known_deck[owner] {
        if let Some(c) = counts.get_mut(&id) {
            if *c > 0 {
                out.push(id);
                *c -= 1;
            }
        }
    }
    out
}

fn unknown_hand_indices(st: &State, opp: usize) -> Vec<usize> {
    st.players[opp]
        .hand
        .iter()
        .enumerate()
        .filter(|(_, h)| unknown_hand_card(st, opp, h))
        .map(|(i, _)| i)
        .collect()
}

fn drop_hand_deltas_for_resampled(st: &mut State, opp: usize, unknown_idx: &[usize]) {
    if unknown_idx.is_empty() {
        return;
    }
    let uids: Vec<Uid> = unknown_idx
        .iter()
        .map(|&i| st.players[opp].hand[i].uid)
        .collect();
    st.hand_deltas.retain(|(u, _, _)| !uids.contains(u));
}

/// Known hand cards are still in the decklist remainder until we subtract
/// them; leaving them in would deal a second copy into the unknown pool.
fn subtract_known_hand_from_remaining(remaining: &mut Vec<CardId>, st: &State, opp: usize) {
    for h in &st.players[opp].hand {
        if unknown_hand_card(st, opp, h) {
            continue;
        }
        if let Some(i) = remaining.iter().position(|&id| id == h.card) {
            remaining.swap_remove(i);
        }
    }
}

fn deck_without_known(deck: &[CardId], known: &[CardId]) -> Vec<CardId> {
    let mut skip = known.to_vec();
    let mut rest = Vec::new();
    for &id in deck {
        if let Some(i) = skip.iter().position(|&k| k == id) {
            skip.swap_remove(i);
        } else {
            rest.push(id);
        }
    }
    rest
}

/// Copy of `st` in which the opponent's unknown hand entries
/// (`unknown_hand_card`) and their whole `deck` are replaced by
/// cards from a sampled decklist. `me`'s side, the board, barriers, mana,
/// locations and `st.rng` are left unchanged. Opponent `deck_delta` is cleared.
pub fn sample_opponent_cards(
    st: &State,
    db: &CardDb,
    me: usize,
    prior: &OppPrior,
    rng: &mut Rng,
) -> State {
    sample_opponent_cards_inner(st, db, me, prior, rng, true)
}

fn sample_opponent_cards_inner(
    st: &State,
    db: &CardDb,
    me: usize,
    prior: &OppPrior,
    rng: &mut Rng,
    count_stats: bool,
) -> State {
    if count_stats {
        SAMPLE_OPPONENT_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    let mut out = st.clone();
    let opp = 1 - me;
    let unknown_idx = unknown_hand_indices(&out, opp);
    let n_unknown = unknown_idx.len();
    let known_d = known_deck_present(&out, opp);
    let n_unknown_deck = out.players[opp].deck.len().saturating_sub(known_d.len());
    let n_need = n_unknown + n_unknown_deck;

    let seen = seen_cards(&out, db, opp, prior);
    let legendary = out.players[opp].legendary;
    let decklist = sample_decklist(db, legendary, &seen, prior, rng);
    let mut remaining = remaining_from_decklist(&decklist, &seen, legendary, &out, opp);
    subtract_known_hand_from_remaining(&mut remaining, &out, opp);

    // Size mismatches vs n_unknown+deck.len() are expected when unseen
    // discards, tokens, or copy effects drift from 25 cards. Drop or pad;
    // never panic. (drop = remaining too large; pad = remaining too small.)
    if remaining.len() > n_need {
        while remaining.len() > n_need {
            let i = rng.below(remaining.len());
            remaining.swap_remove(i);
        }
    } else if remaining.len() < n_need {
        if count_stats {
            SAMPLE_OPPONENT_PAD_EVENTS.fetch_add(1, Ordering::Relaxed);
        }
        while remaining.len() < n_need {
            if let Some(id) = pad_from_decklist(&decklist, &remaining, &seen, legendary, &out, opp)
            {
                remaining.push(id);
                continue;
            }
            if prior.pool.is_empty() {
                break;
            }
            remaining.push(prior.pool[rng.below(prior.pool.len())]);
        }
    }

    shuffle(&mut remaining, rng);
    for (k, &idx) in unknown_idx.iter().enumerate() {
        if k < remaining.len() {
            out.players[opp].hand[idx].card = remaining[k];
        }
    }
    let mut deck = if remaining.len() > n_unknown {
        remaining[n_unknown..].to_vec()
    } else {
        Vec::new()
    };
    deck.extend_from_slice(&known_d);
    out.players[opp].deck = deck;
    let had_mark = st.known_first_char[opp].is_some();
    let mark_buff = st
        .known_first_char[opp]
        .and_then(|i| st.deck_delta[opp].get(i as usize).copied())
        .unwrap_or((2, 2));
    out.deck_delta[opp].clear();
    out.known_first_char[opp] = None;
    drop_hand_deltas_for_resampled(&mut out, opp, &unknown_idx);
    if had_mark {
        crate::game::place_known_first_char(&mut out, db, opp, rng, mark_buff);
    }
    out
}

/// Pick one decklist card that may be added without exceeding deck copy limits.
pub fn pad_from_decklist(
    decklist: &[CardId],
    remaining: &[CardId],
    seen: &[CardId],
    legendary: CardId,
    st: &State,
    opp: usize,
) -> Option<CardId> {
    for &id in decklist {
        let n = id_count(seen, id) + id_count(remaining, id);
        if id == legendary {
            let public = usize::from(legendary_public(st, opp, legendary));
            if n + public < 1 {
                return Some(id);
            }
        } else if n < 2 {
            return Some(id);
        }
    }
    None
}

fn id_count(v: &[CardId], id: CardId) -> usize {
    v.iter().filter(|&&x| x == id).count()
}

fn walk_generated_effects(effects: &[Effect], names: &mut std::collections::HashSet<String>) {
    for e in effects {
        match e {
            Effect::Summon {
                card: Some(name), ..
            } => {
                names.insert(name.clone());
            }
            Effect::AddToHand {
                card: Some(name), ..
            } => {
                names.insert(name.clone());
            }
            Effect::Transform {
                into: Some(name), ..
            } => {
                names.insert(name.clone());
            }
            Effect::ShuffleIntoDeck { card, .. } => {
                names.insert(card.clone());
            }
            Effect::Cast { card, .. } => {
                names.insert(card.clone());
            }
            Effect::Choose { options } => {
                for branch in options {
                    walk_generated_effects(branch, names);
                }
            }
            Effect::If {
                then, otherwise, ..
            } => {
                walk_generated_effects(then, names);
                if let Some(el) = otherwise {
                    walk_generated_effects(el, names);
                }
            }
            Effect::Delayed { effects, .. } | Effect::Chance { effects, .. } => {
                walk_generated_effects(effects, names);
            }
            Effect::Emblem { ability, .. } => walk_generated_ability(ability, names),
            Effect::Destroy { then: Some(t), .. } => walk_generated_effects(t, names),
            _ => {}
        }
    }
}

fn walk_generated_ability(ab: &Ability, names: &mut std::collections::HashSet<String>) {
    if let Ability::Triggered { effects, .. } = ab {
        walk_generated_effects(effects, names);
    }
}

/// Collectible ids named by `Summon`, `AddToHand`, `Transform` (`into`),
/// `ShuffleIntoDeck`, and `Cast` in card/location effect trees.
fn collect_generated_collectibles(db: &CardDb) -> Vec<CardId> {
    use std::collections::HashSet;
    let mut names = HashSet::new();
    for c in &db.cards {
        for ab in &c.abilities {
            walk_generated_ability(ab, &mut names);
        }
        for b in c.spell.iter().chain(c.game_start.iter()) {
            walk_generated_effects(&b.effects, &mut names);
        }
    }
    for loc in &db.locations {
        for ab in &loc.abilities {
            walk_generated_ability(ab, &mut names);
        }
    }
    let mut ids: Vec<CardId> = names
        .iter()
        .filter_map(|name| db.id(name).ok())
        .filter(|&id| {
            let c = db.card(id);
            !c.token && !c.legendary
        })
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Open-mode resample: true remaining multiset, sorted, then a new split.
pub fn resample_open_split(st: &State, db: &CardDb, me: usize, rng: &mut Rng) -> State {
    let mut out = st.clone();
    let opp = 1 - me;
    let unknown_idx = unknown_hand_indices(&out, opp);
    let known_d = known_deck_present(&out, opp);
    let mut pool: Vec<CardId> = unknown_idx
        .iter()
        .map(|&i| out.players[opp].hand[i].card)
        .collect();
    pool.extend(deck_without_known(&out.players[opp].deck, &known_d));
    // Canonical order so the true hand/deck split cannot leak through Fisher–Yates.
    pool.sort_unstable();
    for i in 0..unknown_idx.len() {
        if pool.is_empty() {
            break;
        }
        let j = i + rng.below(pool.len() - i);
        pool.swap(i, j);
        out.players[opp].hand[unknown_idx[i]].card = pool[i];
    }
    let mut deck = if pool.len() > unknown_idx.len() {
        pool[unknown_idx.len()..].to_vec()
    } else {
        Vec::new()
    };
    deck.extend_from_slice(&known_d);
    out.players[opp].deck = deck;
    let had_mark = st.known_first_char[opp].is_some();
    let mark_buff = st
        .known_first_char[opp]
        .and_then(|i| st.deck_delta[opp].get(i as usize).copied())
        .unwrap_or((2, 2));
    out.known_first_char[opp] = None;
    drop_hand_deltas_for_resampled(&mut out, opp, &unknown_idx);
    if had_mark {
        crate::game::place_known_first_char(&mut out, db, opp, rng, mark_buff);
    }
    out
}

/// Sample a 25-card decklist (Legendary + 2×12) from `prior`.
///
/// When `prior.weighted` is `None`, this is today's path and is bit-identical
/// to it, including the number of RNG draws. When it is set and the opponent
/// Legendary has kept lists (after leave-out), the weighted rule is used.
pub fn sample_decklist(
    db: &CardDb,
    legendary: CardId,
    seen: &[CardId],
    prior: &OppPrior,
    rng: &mut Rng,
) -> Vec<CardId> {
    if let Some(w) = prior.weighted.as_ref() {
        if w.has_lists(legendary) {
            if let Some(deck) = sample_weighted_decklist(db, legendary, seen, prior, w, rng) {
                return deck;
            }
        }
    }
    let matching: Vec<&Vec<CardId>> = prior
        .known_decks
        .iter()
        .filter(|d| deck_matches(d, legendary, seen) && !prior.deck_excluded(d))
        .collect();
    if !matching.is_empty() && unit_f32(rng) < prior.known_deck_weight {
        return matching[rng.below(matching.len())].clone();
    }

    let mut ids: Vec<CardId> = Vec::new();
    for &id in seen {
        let c = db.card(id);
        if c.token || c.legendary {
            continue;
        }
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    if ids.len() > 12 {
        ids.truncate(12);
    }
    let mut unused: Vec<CardId> = prior
        .pool
        .iter()
        .copied()
        .filter(|id| !ids.contains(id))
        .collect();
    while ids.len() < 12 && !unused.is_empty() {
        let i = rng.below(unused.len());
        ids.push(unused.swap_remove(i));
    }
    let mut deck = vec![legendary];
    for id in ids {
        deck.push(id);
        deck.push(id);
    }
    deck
}

fn sample_weighted_decklist(
    db: &CardDb,
    legendary: CardId,
    seen: &[CardId],
    prior: &OppPrior,
    w: &WeightedLists,
    rng: &mut Rng,
) -> Option<Vec<CardId>> {
    let lists = w.by_leg.get(&legendary)?;
    let mut s: Vec<CardId> = Vec::new();
    for &id in seen {
        let c = db.card(id);
        if c.token || c.legendary {
            continue;
        }
        if !s.contains(&id) {
            s.push(id);
        }
    }
    if s.len() > 12 {
        s.truncate(12);
    }
    let list = pick_weighted_list(lists, &s, prior, legendary, w.mismatch_decay, rng)?;
    let mut extras: Vec<CardId> = list
        .cards
        .iter()
        .copied()
        .filter(|id| !s.contains(id))
        .collect();
    shuffle(&mut extras, rng);
    let added_from = s.len();
    for id in extras {
        if s.len() >= 12 {
            break;
        }
        s.push(id);
    }
    for i in added_from..s.len() {
        if unit_f32(rng) < w.slot_replace_p {
            if let Some(r) = pick_unused_pool(&prior.pool, &s, rng) {
                s[i] = r;
            }
        }
    }
    let mut deck = vec![legendary];
    for id in s {
        deck.push(id);
        deck.push(id);
    }
    Some(deck)
}

fn pick_weighted_list<'a>(
    lists: &'a [WeightedList],
    s: &[CardId],
    prior: &OppPrior,
    legendary: CardId,
    decay: f64,
    rng: &mut Rng,
) -> Option<&'a WeightedList> {
    let mut total = 0.0f64;
    let mut last = None;
    for list in lists {
        if prior.list_excluded(legendary, &list.cards_sorted) {
            continue;
        }
        total += (list.weight as f64) * decay.powi(mismatch_count(list, s) as i32);
        last = Some(list);
    }
    let last = last?;
    if total <= 0.0 {
        return Some(last);
    }
    let mut x = unit_f64(rng) * total;
    for list in lists {
        if prior.list_excluded(legendary, &list.cards_sorted) {
            continue;
        }
        let w = (list.weight as f64) * decay.powi(mismatch_count(list, s) as i32);
        if x < w {
            return Some(list);
        }
        x -= w;
    }
    Some(last)
}

fn mismatch_count(list: &WeightedList, s: &[CardId]) -> u32 {
    s.iter().filter(|&&id| !list.bits.contains(id)).count() as u32
}

/// Uniform pool card not among the current distinct ids (the slot being
/// replaced still counts as occupied, so a replacement is always a new id).
fn pick_unused_pool(pool: &[CardId], ids: &[CardId], rng: &mut Rng) -> Option<CardId> {
    if pool.is_empty() {
        return None;
    }
    for _ in 0..48 {
        let id = pool[rng.below(pool.len())];
        if !ids.contains(&id) {
            return Some(id);
        }
    }
    let unused: Vec<CardId> = pool
        .iter()
        .copied()
        .filter(|id| !ids.contains(id))
        .collect();
    if unused.is_empty() {
        None
    } else {
        Some(unused[rng.below(unused.len())])
    }
}

fn unit_f64(rng: &mut Rng) -> f64 {
    rng.next_u64() as f64 / (u64::MAX as f64 + 1.0)
}

fn deck_matches(deck: &[CardId], legendary: CardId, seen: &[CardId]) -> bool {
    if deck.first().copied() != Some(legendary) {
        return false;
    }
    let mut have: HashMap<CardId, usize> = HashMap::new();
    for &id in deck {
        *have.entry(id).or_insert(0) += 1;
    }
    let mut need: HashMap<CardId, usize> = HashMap::new();
    for &id in seen {
        *need.entry(id).or_insert(0) += 1;
    }
    need.into_iter()
        .all(|(id, n)| have.get(&id).copied().unwrap_or(0) >= n)
}

fn remaining_from_decklist(
    decklist: &[CardId],
    seen: &[CardId],
    legendary: CardId,
    st: &State,
    opp: usize,
) -> Vec<CardId> {
    let mut counts: HashMap<CardId, usize> = HashMap::new();
    for &id in decklist {
        *counts.entry(id).or_insert(0) += 1;
    }
    for &id in seen {
        if let Some(c) = counts.get_mut(&id) {
            *c = c.saturating_sub(1);
        }
    }
    if legendary_public(st, opp, legendary) {
        if let Some(c) = counts.get_mut(&legendary) {
            *c = c.saturating_sub(1);
        }
    }
    let mut ids: Vec<CardId> = counts.keys().copied().collect();
    ids.sort_unstable();
    let mut remaining = Vec::new();
    for id in ids {
        for _ in 0..counts[&id] {
            remaining.push(id);
        }
    }
    remaining
}

fn legendary_public(st: &State, p: usize, legendary: CardId) -> bool {
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if st.board[p][l][s]
                .as_ref()
                .is_some_and(|u| u.card == legendary && u.owner == p as u8)
            {
                return true;
            }
        }
    }
    st.players[p].graveyard.contains(&legendary)
}

fn shuffle(v: &mut [CardId], rng: &mut Rng) {
    if v.len() < 2 {
        return;
    }
    for i in 0..v.len() {
        let j = i + rng.below(v.len() - i);
        v.swap(i, j);
    }
}

fn unit_f32(rng: &mut Rng) -> f32 {
    (rng.next_u64() as f64 / (u64::MAX as f64 + 1.0)) as f32
}
