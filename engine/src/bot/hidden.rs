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
use std::sync::atomic::{AtomicU64, Ordering};

use crate::card::{Ability, Effect};
use crate::db::{CardDb, CardId};
use crate::rng::Rng;
use crate::state::{HandCard, State, Uid, LOCATIONS, SPACES};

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
        }
    }

    pub fn is_generated(&self, id: CardId) -> bool {
        self.generated.binary_search(&id).is_ok()
    }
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
    out.deck_delta[opp].clear();
    drop_hand_deltas_for_resampled(&mut out, opp, &unknown_idx);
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
pub fn resample_open_split(st: &State, me: usize, rng: &mut Rng) -> State {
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
    drop_hand_deltas_for_resampled(&mut out, opp, &unknown_idx);
    out
}

fn sample_decklist(
    db: &CardDb,
    legendary: CardId,
    seen: &[CardId],
    prior: &OppPrior,
    rng: &mut Rng,
) -> Vec<CardId> {
    let matching: Vec<&Vec<CardId>> = prior
        .known_decks
        .iter()
        .filter(|d| deck_matches(d, legendary, seen))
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
