//! Rules: game setup, the round loop, effects, combat, barriers.
//! Section numbers refer to `rules/rulebook.md`.

use std::cell::RefCell;

use serde::Serialize;

use crate::card::{Ability, Amount, Condition, Effect, Filter, HealAmount, Kind, Modifier, Of, Pick, Rarity, Scope, Selector, Side, Traits, Trigger, Where, Zone};
use crate::db::{CardDb, CardId, LocId};
use crate::plan::{Plan, Play, Target};
use crate::rng::Rng;
use crate::state::*;

/// Hard cap on nested triggers inside one resolution (bug guard, not a rule).
const MAX_DEPTH: u32 = 64;

pub use crate::state::TRIGGER_BUDGET;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DamageKind {
    Combat,
    SpellOrAbility,
    Fatigue,
    /// Combat Snipe hit on a barrier. Redirected by Boitata. [game data 0.9.1]
    Snipe,
    /// Combat Trample overflow onto a barrier. Redirected by Boitata. [game data 0.9.1]
    TrampleOverflow,
}

#[derive(Debug, Clone, Copy)]
struct DamageSrc {
    player: Option<usize>,
    uid: Option<Uid>,
    kind: DamageKind,
    deathtouch: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Ref {
    Unit(usize, usize, usize),
    Barrier(usize, usize),
    Hand(usize, Uid),
    Deck(usize, usize),
    Graveyard(usize, usize),
    Location(usize),
}

#[derive(Debug, Clone, Copy)]
enum Bound {
    Unit(Uid),
    /// Card and original space of a unit at the moment `destroy` bound it
    /// (A74). Later effects in the same list use this after that death is
    /// processed; they must not follow a Rebirth replacement.
    Dead { card: CardId, loc: u8, space: u8 },
    Hand(usize, Uid),
    /// Snapshot of a discarded card and the current cost it had at that moment
    /// (A75 / game data 0.9.1). Tokens that vanish still deal this cost.
    Card(CardId, i32),
}

/// Who is acting and where, for one resolution.
#[derive(Debug, Clone)]
struct Ctx {
    player: usize,
    card: CardId,
    self_uid: Option<Uid>,
    loc: Option<usize>,
    space: Option<usize>,
    subject: Option<Uid>,
    subject_card: Option<CardId>,
    targets: Vec<Target>,
    choices: Vec<u8>,
    bindings: Vec<(String, Bound)>,
    depth: u32,
    target_survived: bool,
    /// Zone the listening card currently sits in.
    listen_zone: Zone,
    ability_index: u16,
    prev_loc: Option<usize>,
    prev_space: Option<usize>,
    /// Set when a resolving spell returns itself to hand (Eeyore's Tail).
    spell_to_hand: bool,
    /// `Target::Char` positions → uid. Per-player snapshot of that player's
    /// planning view (own Moves applied, opponent's not); own units that
    /// enter from this plan are inserted at their planned space (A39).
    chosen_chars: ChosenChars,
    /// Power of an eventSubject snapshotted just before it was destroyed.
    /// Human Cannon deals this after On Death. [game data 0.9.1]
    event_power: Option<i32>,
}

/// 18 board slots: `p * 9 + l * 3 + s`.
type ChosenChars = [Option<Uid>; 18];

#[inline]
fn chosen_idx(p: u8, l: u8, s: u8) -> usize {
    debug_assert!((p as usize) < 2 && (l as usize) < LOCATIONS && (s as usize) < SPACES);
    (p as usize) * (LOCATIONS * SPACES) + (l as usize) * SPACES + (s as usize)
}

impl Ctx {
    fn new(player: usize, card: CardId) -> Self {
        Ctx {
            player,
            card,
            self_uid: None,
            loc: None,
            space: None,
            subject: None,
            subject_card: None,
            targets: Vec::new(),
            choices: Vec::new(),
            bindings: Vec::new(),
            depth: 0,
            target_survived: false,
            listen_zone: Zone::Field,
            ability_index: 0,
            prev_loc: None,
            prev_space: None,
            spell_to_hand: false,
            chosen_chars: [None; 18],
            event_power: None,
        }
    }

    fn bind(&mut self, name: String, val: Bound) {
        if let Some((_, b)) = self.bindings.iter_mut().find(|(n, _)| *n == name) {
            *b = val;
        } else {
            self.bindings.push((name, val));
        }
    }

    fn bound(&self, name: &str) -> Option<Bound> {
        self.bindings
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, b)| *b)
    }
}

/// A player's setup for one game.
pub struct Setup {
    pub decks: [Vec<CardId>; 2],
    /// Pool to draw the three locations from. Weighted by rarity (A76) unless
    /// `UNIFORM_LOCATION_DRAW` is on. Duplicates in the pool are a multiset
    /// (tests pass `vec![well; 3]`). Unknown rarity counts as common.
    pub location_pool: Vec<LocId>,
    pub seed: u64,
}

/// When true, location draws stay uniform over the remaining pool (pre-A76).
/// Used only to prove old goldens locally; keep false in committed code.
const UNIFORM_LOCATION_DRAW: bool = false;

/// When true, batch-A 0.9.1 card-rule fixes are off (pre-batch-A goldens).
/// Used only to prove old goldens locally; keep false in committed code.
pub(crate) const LEGACY_RULES_091A: bool = false;

/// Common, rare, veryRare, ultraRare. Unknown rarity uses the common bucket. [A76]
const RARITY_WEIGHTS: [u32; 4] = [530, 400, 60, 10];

fn rarity_bucket(r: Rarity) -> usize {
    match r {
        Rarity::Unknown | Rarity::Common => 0,
        Rarity::Rare => 1,
        Rarity::VeryRare => 2,
        Rarity::UltraRare => 3,
    }
}

/// Draw one location from `pool` (remaining multiset), remove it, return it.
/// Pick a rarity by weight among rarities that still have a copy, then a
/// location of that rarity uniformly. Empty pool → 0. Shared by `new_game`
/// and the determinizer. [A76]
pub fn draw_location_from_pool(db: &CardDb, rng: &mut Rng, pool: &mut Vec<LocId>) -> LocId {
    if pool.is_empty() {
        return 0;
    }
    if UNIFORM_LOCATION_DRAW {
        return pool.swap_remove(rng.below(pool.len()));
    }
    let mut counts = [0u32; 4];
    for &id in pool.iter() {
        counts[rarity_bucket(db.location(id).rarity)] += 1;
    }
    let mut total_w = 0u32;
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            total_w += RARITY_WEIGHTS[i];
        }
    }
    let mut roll = rng.below(total_w as usize) as u32;
    let mut bucket = 0usize;
    for i in 0..4 {
        if counts[i] == 0 {
            continue;
        }
        if roll < RARITY_WEIGHTS[i] {
            bucket = i;
            break;
        }
        roll -= RARITY_WEIGHTS[i];
    }
    let n = counts[bucket] as usize;
    let mut pick = rng.below(n);
    let mut idx = 0usize;
    for (i, &id) in pool.iter().enumerate() {
        if rarity_bucket(db.location(id).rarity) != bucket {
            continue;
        }
        if pick == 0 {
            idx = i;
            break;
        }
        pick -= 1;
    }
    pool.swap_remove(idx)
}

pub fn card_cost(state: &State, db: &CardDb, p: usize, h: &HandCard) -> i32 {
    cost_with_statics(state, db, p, h.card, h.cost_delta)
}

/// One board snapshot of continuous statics, taken through the exact-key cache.
/// Planning holds `&State`, so one snap covers a `legal_plays` call.
/// `None` is the empty overlay (no 1 KB `BoardView` copy).
#[derive(Clone, Copy)]
pub struct StaticsSnap {
    view: Option<BoardView>,
}

pub fn statics_snap(db: &CardDb, st: &State) -> StaticsSnap {
    if view_is_empty(db, st) {
        return StaticsSnap { view: None };
    }
    with_view_cached(db, st, |v| StaticsSnap { view: Some(*v) })
}

fn snap_view(snap: &StaticsSnap) -> &BoardView {
    snap.view.as_ref().unwrap_or(&EMPTY_VIEW)
}

pub fn card_cost_snap(state: &State, db: &CardDb, p: usize, h: &HandCard, snap: &StaticsSnap) -> i32 {
    cost_from(snap_view(snap), state, db, p, h.card, h.cost_delta)
}

pub fn unit_traits_snap(db: &CardDb, st: &State, p: usize, l: usize, s: usize, snap: &StaticsSnap) -> Traits {
    traits_from(snap_view(snap), db, st, p, l, s)
}

pub fn unit_power_snap(st: &State, p: usize, l: usize, s: usize, snap: &StaticsSnap) -> i32 {
    power_from(snap_view(snap), st, p, l, s)
}

pub fn unit_remaining_snap(st: &State, p: usize, l: usize, s: usize, snap: &StaticsSnap) -> i32 {
    remaining_from(snap_view(snap), st, p, l, s)
}

fn kind_ok(db: &CardDb, card: CardId, kind: Option<&str>) -> bool {
    match kind {
        None | Some("card") => true,
        Some("character" | "unit") => db.card(card).kind == Kind::Unit,
        Some("spell") => db.card(card).kind == Kind::Spell,
        _ => true,
    }
}

fn card_filter(db: &CardDb, card: CardId, f: &Filter) -> bool {
    card_filter_opts(db, card, f, true, None, false)
}

fn card_filter_opts(
    db: &CardDb,
    card: CardId,
    f: &Filter,
    check_printed_trait: bool,
    live_cost: Option<i32>,
    skip_no_abilities: bool,
) -> bool {
    let c = db.card(card);
    if let Some(a) = f.alignment {
        if c.alignment != a {
            return false;
        }
    }
    if !kind_ok(db, card, f.kind.as_deref()) {
        return false;
    }
    let cost = if LEGACY_RULES_091A {
        c.cost
    } else {
        live_cost.unwrap_or(c.cost)
    };
    if let Some(min) = f.cost_min {
        if cost < min as i32 {
            return false;
        }
    }
    if let Some(max) = f.cost_max {
        if cost > max as i32 {
            return false;
        }
    }
    if let Some(p) = f.cost_parity.as_deref() {
        let even = cost % 2 == 0;
        if (p == "even" && !even) || (p == "odd" && even) {
            return false;
        }
    }
    if f.legendary == Some(true) && !c.legendary {
        return false;
    }
    if f.legendary == Some(false) && c.legendary {
        return false;
    }
    if f.no_abilities == Some(true)
        && !skip_no_abilities
        && (!c.abilities.is_empty() || !c.traits.is_empty())
    {
        return false;
    }
    if let Some(n) = &f.name {
        if &c.id != n {
            return false;
        }
    }
    if check_printed_trait {
        if let Some(t) = f.has_trait.as_deref() {
            if !trait_named(&c.traits, t) {
                return false;
            }
        }
    }
    true
}

fn trait_named(t: &Traits, name: &str) -> bool {
    match name {
        "firstStrike" => t.first_strike,
        "doubleAttack" => t.double_attack,
        "trample" => t.trample,
        "deathtouch" => t.deathtouch,
        "defender" => t.defender,
        "shield" => t.shield,
        "rebirth" => t.rebirth,
        "movable" => t.movable,
        "stun" => t.stun,
        "snipe" => t.snipe.is_some(),
        "temporary" => t.temporary,
        _ => false,
    }
}

/// Keywords that count as abilities for The Old Woman's Shoe (`noAbilities`).
/// Stun is a status; Temporary is a lifetime marker. [game data 0.9.1]
fn has_keyword_ability(t: &Traits) -> bool {
    t.first_strike
        || t.double_attack
        || t.trample
        || t.deathtouch
        || t.defender
        || t.shield
        || t.rebirth
        || t.movable
        || t.snipe.is_some()
}

fn has_own_printed_abilities(db: &CardDb, card: CardId) -> bool {
    let c = db.card(card);
    !c.abilities.is_empty() || has_keyword_ability(&c.traits)
}

/// Drop stored keywords (printed or granted so far). Stun stays; a granted
/// Temporary stays; a printed Temporary is stripped. [A33]
fn strip_stored_keywords(db: &CardDb, u: &mut Unit) {
    let printed = db.card(u.card).traits;
    let stun = u.traits.stun;
    let temporary = u.traits.temporary && !printed.temporary;
    u.traits = Traits {
        stun,
        temporary,
        ..Traits::default()
    };
}

/// True when the unit currently has no abilities: stripped/muted, or printed
/// blank with no granted keywords. [A94]
fn without_abilities(db: &CardDb, u: &Unit, abilities_removed: bool) -> bool {
    if abilities_removed {
        return true;
    }
    let c = db.card(u.card);
    if !c.abilities.is_empty() || has_keyword_ability(&c.traits) {
        return false;
    }
    !has_keyword_ability(&u.traits)
}

pub fn matches_filter(db: &CardDb, st: &State, u: &Unit, f: Option<&Filter>, self_uid: Option<Uid>) -> bool {
    let pos = st.find_uid(u.uid);
    let stripped = pos
        .map(|(p, l, s)| u.muted || unit_silenced(db, st, p, l, s))
        .unwrap_or(u.muted);
    matches_filter_inner(db, u, f, self_uid, true, pos.map(|(p, l, s)| (st, p, l, s)), stripped)
}

fn matches_filter_inner<'a>(
    db: &CardDb,
    u: &Unit,
    f: Option<&Filter>,
    self_uid: Option<Uid>,
    hp: bool,
    effective: Option<(&'a State, usize, usize, usize)>,
    abilities_removed: bool,
) -> bool {
    let Some(f) = f else { return true };
    // Board `hasTrait` uses effective traits (Don Quixote's "Enemies here have
    // Defender", grants). Overlay targeting keeps printed/stored traits so
    // static evaluation cannot recurse through `unit_traits`.
    if !card_filter_opts(db, u.card, f, effective.is_none(), None, !LEGACY_RULES_091A) {
        return false;
    }
    if f.no_abilities == Some(true) && !LEGACY_RULES_091A && !without_abilities(db, u, abilities_removed) {
        return false;
    }
    if f.other == Some(true) && self_uid == Some(u.uid) {
        // Lady of the Lake's played filter is `other: true` (she does not
        // grant Defender to herself). LEGACY restores the old self-grant so
        // goldens with this card can be reproduced with the switch on.
        if !(LEGACY_RULES_091A && db.card(u.card).id == "lady-of-the-lake") {
            return false;
        }
    }
    if hp {
        if f.damaged == Some(true) && u.damage == 0 {
            return false;
        }
        if f.undamaged == Some(true) && u.damage > 0 {
            return false;
        }
    }
    if let Some(m) = f.power_min {
        if u.power < m as i32 {
            return false;
        }
    }
    if f.moved_this_round == Some(true) && !u.moved_this_round {
        return false;
    }
    if f.played_this_round == Some(true) && !u.played_this_round {
        return false;
    }
    if f.played_this_round == Some(false) && u.played_this_round {
        return false;
    }
    if let Some(t) = f.has_trait.as_deref() {
        let has = match effective {
            Some((st, p, l, s)) => trait_named(&unit_traits(db, st, p, l, s), t),
            None => trait_named(&u.traits, t),
        };
        if !has {
            return false;
        }
    }
    if let Some(t) = f.lacks_trait.as_deref() {
        if LEGACY_RULES_091A {
            return true;
        }
        let has = match effective {
            Some((st, p, l, s)) => trait_named(&unit_traits(db, st, p, l, s), t),
            None => trait_named(&u.traits, t),
        };
        if has {
            return false;
        }
    }
    true
}

/// Overlay targeting ignores current damage/remaining health so a damage tick
/// does not invalidate the exact-key cache. `powerEqualsHealth` (current
/// health) and remaining HP are applied in `unit_power` / `unit_health` /
/// `unit_remaining`.
fn overlay_filter(db: &CardDb, u: &Unit, f: Option<&Filter>, self_uid: Option<Uid>) -> bool {
    // Overlay must not call `unit_silenced` (that rebuilds the view). Holy Water
    // / Prince Charming stamp `muted`; Anti-Magic Vault is a different location
    // so it cannot share a space with The Old Woman's Shoe.
    matches_filter_inner(db, u, f, self_uid, false, None, u.muted)
}

// ---------------------------------------------------------------- setup

/// 4.1–4.2: coin flip for priority, locations, opening hands. Ends in the
/// mulligan phase; call `mulligan` for both players.
pub fn new_game(db: &CardDb, setup: &Setup) -> State {
    let mut rng = Rng::new(setup.seed);
    let priority = rng.below(2) as u8;
    let mut pool = setup.location_pool.clone();
    let mut locs = Vec::new();
    for _ in 0..LOCATIONS {
        let id = draw_location_from_pool(db, &mut rng, &mut pool);
        locs.push(Location { id, revealed: false, ruined: false });
    }
    let mk = |deck: &Vec<CardId>| Player {
        hand: Vec::new(),
        deck: deck[1..].to_vec(),
        graveyard: Vec::new(),
        mana: 0,
        max_mana: 0,
        bonus_next_round: 0,
        mana_perm: 0,
        barriers: [Barrier { hp: BARRIER_START, max: BARRIER_START, respawned: false, shield: false }; LOCATIONS],
        destroyed: 0,
        fatigue: 0,
        legendary: deck[0],
        emblems: Vec::new(),
        mulliganed: false,
    };
    let mut st = State {
        round: 0,
        priority,
        phase: Phase::Mulligan,
        players: [mk(&setup.decks[0]), mk(&setup.decks[1])],
        board: Default::default(),
        locations: [locs[0].clone(), locs[1].clone(), locs[2].clone()],
        rng,
        next_uid: 0,
        outcome: None,
        moves_this_game: [0; 2],
        played_this_round: [[false; LOCATIONS]; 2],
        played_chars_this_round: Vec::new(),
        planned_here: [[false; LOCATIONS]; 2],
        any_moved_this_round: false,
        returned_to_hand_this_game: 0,
        discarded_this_round: 0,
        times_discarded_this_game: [0; 2],
        loc_first_only: [0; LOCATIONS],
        first_only_fired: Vec::new(),
        once_per_round: Vec::new(),
        hand_deltas: Vec::new(),
        gy_delta: [Vec::new(), Vec::new()],
        gy_muted: [Vec::new(), Vec::new()],
        deck_delta: [Vec::new(), Vec::new()],
        deck_muted: [Vec::new(), Vec::new()],
        known_first_char: [None, None],
        repeat_next_spell: [0; 2],
        spells_this_round: [0; 2],
        repeat_first_spell_used: Vec::new(),
        face_down: Default::default(),
        face_down_hand: Default::default(),
        face_down_seq: Default::default(),
        known_hand: [Vec::new(), Vec::new()],
        known_deck: [Vec::new(), Vec::new()],
        triggers: TriggerBook::default(),
        revealing: None,
        planned_aside: [Vec::new(), Vec::new()],
        pending_kills: Vec::new(),
        defer_kills: false,
    };
    // The Legendary starts in the deck with the rest (it is a playable card).
    for p in 0..2 {
        let leg = st.players[p].legendary;
        st.players[p].deck.push(leg);
    }
    for p in 0..2 {
        for _ in 0..4 {
            let card = draw_card_id(&mut st, p).expect("deck has 25 cards");
            let uid = st.alloc_uid();
            st.players[p].hand.push(HandCard { uid, card, cost_delta: 0, temporary: false, discard_before_combat: None, muted: false, paid_cost: 0 });
        }
    }
    st
}

fn draw_card_id(st: &mut State, p: usize) -> Option<CardId> {
    let n = st.players[p].deck.len();
    if n == 0 {
        return None;
    }
    let i = st.rng.below(n);
    Some(st.players[p].deck.swap_remove(i))
}

/// 4.2: swap the cards whose bit is set in `mask` (bit i = hand index i).
/// The replacements are drawn first, then the swapped cards are shuffled back
/// into the deck, so a swapped card can never come straight back (A5).
pub fn mulligan(db: &CardDb, st: &mut State, p: usize, mask: u8) {
    assert_eq!(st.phase, Phase::Mulligan);
    assert!(!st.players[p].mulliganed, "player {p} already mulliganed");
    let hand = std::mem::take(&mut st.players[p].hand);
    let mut keep = Vec::new();
    let mut back = Vec::new();
    for (i, h) in hand.into_iter().enumerate() {
        if mask & (1 << i) != 0 {
            st.forget_known_hand(p, h.uid);
            back.push(h);
        } else {
            keep.push(h);
        }
    }
    st.players[p].hand = keep;
    for _ in 0..back.len() {
        let Some(card) = draw_card_id(st, p) else { break };
        let uid = st.alloc_uid();
        st.players[p].hand.push(HandCard { uid, card, cost_delta: 0, temporary: false, discard_before_combat: None, muted: false, paid_cost: 0 });
    }
    // Draws pick a uniformly random deck index, so appending is a shuffle-in.
    st.known_first_char[p] = None;
    for h in back {
        pad_deck(st, p);
        st.players[p].deck.push(h.card);
        st.deck_delta[p].push((0, 0));
        st.deck_muted[p].push(h.muted);
    }
    st.players[p].mulliganed = true;
    if st.players[0].mulliganed && st.players[1].mulliganed {
        // 4.3 Game Start powers, priority player first (A6).
        let order = [st.priority as usize, 1 - st.priority as usize];
        for p in order {
            let leg = st.players[p].legendary;
            if let Some(b) = &db.card(leg).game_start {
                let mut ctx = Ctx::new(p, leg);
                run(db, st, &b.effects, &mut ctx);
                settle(db, st);
            }
        }
        begin_round(db, st);
    }
}

// ---------------------------------------------------------------- round loop

#[inline]
fn loc_live(st: &State, l: usize) -> bool {
    st.locations[l].revealed && !st.locations[l].ruined
}

fn location_has(db: &CardDb, st: &State, l: usize, f: impl Fn(&Modifier) -> bool) -> bool {
    let loc = &st.locations[l];
    loc_live(st, l)
        && db.location_abilities(loc.id).iter().any(|a| matches!(a, Ability::Static { modifier, .. } if f(&modifier)))
}

// ---------------------------------------------------------------- static modifiers (A32, A33)
// Recomputed from the live board: a source that dies, is silenced, or whose
// location is ruined/unrevealed stops applying.

fn scope_covers(scope: Option<Scope>, src_l: usize, tgt_l: usize) -> bool {
    match scope.unwrap_or(Scope::Everywhere) {
        Scope::Here => src_l == tgt_l,
        Scope::OtherLocations => src_l != tgt_l,
        Scope::Everywhere => true,
    }
}

fn loc_revealed_this_round(st: &State, l: usize) -> bool {
    st.round == l as u32 + 1
}

/// Precomputed mute / `removeAbilities` (A33). Built in one board pass so
/// overlay and trigger checks stay O(board), not O(board³).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Silence {
    unit: [[[bool; SPACES]; LOCATIONS]; 2],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Overlay {
    dp: i32,
    dh: i32,
    peq: bool,
    extra: Traits,
    strip_printed: bool,
    suppress_rebirth: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BoardView {
    sil: Silence,
    ov: [[[Overlay; SPACES]; LOCATIONS]; 2],
    suppress_reveal: [bool; LOCATIONS],
    suppress_death: [bool; LOCATIONS],
    suppress_discard: [bool; LOCATIONS],
    repeat_reveal: [[u8; LOCATIONS]; 2],
    repeat_death: [[u8; LOCATIONS]; 2],
    heal_enemy: [bool; 2],
    heal_ally: [bool; 2],
    repeat_first_spell: [bool; 2],
    has_cost: bool,
}

const EMPTY_TRAITS: Traits = Traits {
    first_strike: false,
    double_attack: false,
    trample: false,
    deathtouch: false,
    defender: false,
    shield: false,
    rebirth: false,
    movable: false,
    stun: false,
    snipe: None,
    temporary: false,
};

const EMPTY_OVERLAY: Overlay = Overlay {
    dp: 0,
    dh: 0,
    peq: false,
    extra: EMPTY_TRAITS,
    strip_printed: false,
    suppress_rebirth: false,
};

const EMPTY_VIEW: BoardView = BoardView {
    sil: Silence { unit: [[[false; SPACES]; LOCATIONS]; 2] },
    ov: [[[EMPTY_OVERLAY; SPACES]; LOCATIONS]; 2],
    suppress_reveal: [false; LOCATIONS],
    suppress_death: [false; LOCATIONS],
    suppress_discard: [false; LOCATIONS],
    repeat_reveal: [[0; LOCATIONS]; 2],
    repeat_death: [[0; LOCATIONS]; 2],
    heal_enemy: [false; 2],
    heal_ally: [false; 2],
    repeat_first_spell: [false; 2],
    has_cost: false,
};

/// Inputs `board_view` reads after the overlay/read split. Damage, remaining
/// health, doomed, and eor stamps are applied in `unit_power` / `unit_health`
/// at read time, so a damage tick does not change this key.
///
/// Packed for cheap `==`: occupancy bitmask first, then integer fields only
/// on occupied slots. Same contents as the previous `UnitSnap`/`LocSnap` key.
///
/// Hit path (`key_matches`) compares live fields to the stored pack; it does
/// not call `pack_unit`. Packing is only for writing the key on a miss.
#[derive(Clone, Copy)]
struct StaticsKey {
    /// `CardDb` instance, not a pointer (addresses reuse).
    db_id: u32,
    /// `moves_this_game[0] | moves_this_game[1] << 32`.
    moves: u64,
    /// `times_discarded_this_game[0] | [1] << 32`.
    discarded: u64,
    returned_to_hand_this_game: u32,
    /// Three `LocId`s in the low 48 bits, then revealed (bits 48..51) and
    /// ruined (bits 51..54).
    loc_pack: u64,
    occ: u32,
    units: [PackedUnit; 18],
    emblem_n: [u8; 2],
    emblems: [[CardId; 8]; 2],
    /// More than 8 emblems: never hit the cache (recompute). Exact, just slow.
    overflow: bool,
    /// `State.revealing` (0 = none). Overlay for that unit omits foreign auras.
    revealing: Uid,
}

/// One occupied slot. `uid`/`power` first: they change more often than card
/// or traits. Compared field-by-field on a cache probe (see `unit_matches`).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct PackedUnit {
    uid: Uid,
    power: i32,
    card: CardId,
    flags: u8,
    trait_bits: u16,
    snipe: u32,
}

#[inline]
fn pack_traits(t: &Traits) -> (u16, u32) {
    let mut b = 0u16;
    b |= t.first_strike as u16;
    b |= (t.double_attack as u16) << 1;
    b |= (t.trample as u16) << 2;
    b |= (t.deathtouch as u16) << 3;
    b |= (t.defender as u16) << 4;
    b |= (t.shield as u16) << 5;
    b |= (t.rebirth as u16) << 6;
    b |= (t.movable as u16) << 7;
    b |= (t.stun as u16) << 8;
    b |= (t.temporary as u16) << 9;
    b |= (t.snipe.is_some() as u16) << 10;
    (b, t.snipe.unwrap_or(0))
}

#[inline]
fn pack_flags(u: &Unit) -> u8 {
    (u.owner != 0) as u8
        | ((u.muted as u8) << 1)
        | ((u.moved_this_round as u8) << 2)
        | ((u.move_used as u8) << 3)
}

#[inline]
fn pack_unit(u: &Unit) -> PackedUnit {
    let (trait_bits, snipe) = pack_traits(&u.traits);
    PackedUnit {
        uid: u.uid,
        power: u.power,
        card: u.card,
        flags: pack_flags(u),
        trait_bits,
        snipe,
    }
}

/// Live unit vs stored pack. `uid`/`power` first; no `PackedUnit` is built.
#[inline]
fn unit_matches(u: &Unit, pu: &PackedUnit) -> bool {
    if u.uid != pu.uid || u.power != pu.power {
        return false;
    }
    if u.card != pu.card || pack_flags(u) != pu.flags {
        return false;
    }
    if pu.trait_bits == 0 && pu.snipe == 0 {
        return u.traits.is_empty();
    }
    let (tb, sn) = pack_traits(&u.traits);
    tb == pu.trait_bits && sn == pu.snipe
}

#[inline]
fn slot_index(p: usize, l: usize, s: usize) -> usize {
    p * 9 + l * 3 + s
}

#[inline]
fn occupancy(st: &State) -> u32 {
    let mut occ = 0u32;
    let mut bit = 1u32;
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if st.board[p][l][s].is_some() {
                    occ |= bit;
                }
                bit <<= 1;
            }
        }
    }
    occ
}

#[inline]
fn loc_pack(st: &State) -> u64 {
    let mut p = 0u64;
    for l in 0..LOCATIONS {
        p |= (st.locations[l].id as u64) << (l * 16);
        if st.locations[l].revealed {
            p |= 1u64 << (48 + l);
        }
        if st.locations[l].ruined {
            p |= 1u64 << (51 + l);
        }
    }
    p
}

#[inline]
fn pair_u32(a: [u32; 2]) -> u64 {
    a[0] as u64 | ((a[1] as u64) << 32)
}

fn emblems_overflow(st: &State) -> bool {
    st.players[0].emblems.len() > 8 || st.players[1].emblems.len() > 8
}

/// Exact `==` of every input `board_view` reads. No hash, no pointer.
/// Occupancy first: a summon/death misses without packing units.
#[inline]
fn key_matches(db: &CardDb, st: &State, k: &StaticsKey) -> bool {
    if k.db_id != db.instance_id() {
        return false;
    }
    if k.overflow {
        return false;
    }
    let occ = occupancy(st);
    if occ != k.occ {
        return false;
    }
    if k.moves != pair_u32(st.moves_this_game)
        || k.discarded != pair_u32(st.times_discarded_this_game)
        || k.returned_to_hand_this_game != st.returned_to_hand_this_game
    {
        return false;
    }
    if k.loc_pack != loc_pack(st) {
        return false;
    }
    if k.revealing != st.revealing.unwrap_or(0) {
        return false;
    }
    for p in 0..2 {
        let emblems = &st.players[p].emblems;
        if emblems.len() > 8 || k.emblem_n[p] as usize != emblems.len() {
            return false;
        }
        for (i, e) in emblems.iter().enumerate() {
            if k.emblems[p][i] != e.card {
                return false;
            }
        }
    }
    let mut bit = 1u32;
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if occ & bit != 0 {
                    let u = st.board[p][l][s].as_ref().unwrap();
                    if !unit_matches(u, &k.units[slot_index(p, l, s)]) {
                        return false;
                    }
                }
                bit <<= 1;
            }
        }
    }
    true
}

fn statics_key(db: &CardDb, st: &State) -> StaticsKey {
    let occ = occupancy(st);
    let mut units = [PackedUnit::default(); 18];
    let mut bit = 1u32;
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if occ & bit != 0 {
                    units[slot_index(p, l, s)] = pack_unit(st.board[p][l][s].as_ref().unwrap());
                }
                bit <<= 1;
            }
        }
    }
    let mut emblem_n = [0u8; 2];
    let mut emblems = [[0; 8]; 2];
    for p in 0..2 {
        let n = st.players[p].emblems.len();
        emblem_n[p] = n.min(8) as u8;
        for (i, e) in st.players[p].emblems.iter().take(8).enumerate() {
            emblems[p][i] = e.card;
        }
    }
    StaticsKey {
        db_id: db.instance_id(),
        moves: pair_u32(st.moves_this_game),
        discarded: pair_u32(st.times_discarded_this_game),
        returned_to_hand_this_game: st.returned_to_hand_this_game,
        loc_pack: loc_pack(st),
        occ,
        units,
        emblem_n,
        emblems,
        overflow: emblems_overflow(st),
        revealing: st.revealing.unwrap_or(0),
    }
}

/// True when `board_view` would be empty: no overlay/silence static on a live
/// location or unsilenced unit, and no emblem whose ability is itself static.
/// KeepMana / damageMultiplier / barrierRespawn / redirect are walked at use
/// and do not populate the view, so they do not disable this path.
///
/// No memo: proving a packed key still matches cost more than this scan
/// (occupancy + card ids + emblems), and the scan early-exits on the first
/// view-static source. Created / copied / transformed cards and location
/// changes are visible because we read live `card` / `loc` ids.
#[inline]
fn view_is_empty(db: &CardDb, st: &State) -> bool {
    view_is_empty_scan(db, st)
}

#[inline]
fn view_is_empty_scan(db: &CardDb, st: &State) -> bool {
    if db.any_loc_view_statics {
        let locs = &db.locations;
        let sl = &st.locations;
        // Three locations, unrolled: the common empty-view path still hits these.
        if sl[0].revealed && !sl[0].ruined && locs[sl[0].id as usize].has_view_statics {
            return false;
        }
        if sl[1].revealed && !sl[1].ruined && locs[sl[1].id as usize].has_view_statics {
            return false;
        }
        if sl[2].revealed && !sl[2].ruined && locs[sl[2].id as usize].has_view_statics {
            return false;
        }
    }
    for p in 0..2 {
        if st.players[p].emblems.is_empty() {
            continue;
        }
        for e in &st.players[p].emblems {
            if matches!(emblem_ability(db, e.card), Some(Ability::Static { .. })) {
                return false;
            }
        }
    }
    if !db.any_unit_view_statics {
        return true;
    }
    let cards = &db.cards;
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if let Some(u) = st.board[p][l][s].as_ref() {
                    if cards[u.card as usize].has_view_statics {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn silence_live(db: &CardDb, st: &State) -> bool {
    for l in 0..LOCATIONS {
        if loc_live(st, l) && db.location(st.locations[l].id).has_silence {
            return true;
        }
    }
    if !db.any_unit_silence {
        return false;
    }
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if let Some(u) = st.board[p][l][s].as_ref() {
                    if !u.muted && db.card(u.card).has_silence {
                        return true;
                    }
                }
            }
        }
    }
    false
}

thread_local! {
    static STATICS_CACHE: RefCell<Option<(StaticsKey, BoardView)>> = const { RefCell::new(None) };
}

fn silence(db: &CardDb, st: &State) -> Silence {
    let mut loc_strip = [false; LOCATIONS];
    for l in 0..LOCATIONS {
        if !loc_live(st, l) {
            continue;
        }
        for a in db.location_abilities(st.locations[l].id) {
            if let Ability::Static { modifier: Modifier::RemoveAbilities { scope }, .. } = a {
                for tgt in 0..LOCATIONS {
                    if scope_covers(*scope, l, tgt) {
                        loc_strip[tgt] = true;
                    }
                }
            }
        }
    }
    let mut loc_or_mute = [[[false; SPACES]; LOCATIONS]; 2];
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if st.board[p][l][s].is_some() {
                    // Mute is Holy Water / Charming (own abilities). Do not
                    // treat it as Vault `strip_printed`: ongoing auras and
                    // later grants must still apply. [A33]
                    // [game data 0.9.1; owner 2026-12-31]
                    loc_or_mute[p][l][s] = loc_strip[l];
                }
            }
        }
    }
    let mut unit = loc_or_mute;
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if loc_or_mute[p][l][s] {
                    continue;
                }
                let Some(src) = st.board[p][l][s].as_ref() else { continue };
                for a in &db.card(src.card).abilities {
                    if let Ability::Static { modifier: Modifier::RemoveAbilities { scope }, .. } = a {
                        for qp in 0..2 {
                            for ql in 0..LOCATIONS {
                                if !scope_covers(*scope, l, ql) {
                                    continue;
                                }
                                for qs in 0..SPACES {
                                    if qp == p && ql == l && qs == s {
                                        continue;
                                    }
                                    if st.board[qp][ql][qs].is_some() {
                                        unit[qp][ql][qs] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Silence { unit }
}

fn board_view(db: &CardDb, st: &State) -> BoardView {
    let mut v = EMPTY_VIEW;
    if silence_live(db, st) {
        v.sil = silence(db, st);
        for p in 0..2 {
            for l in 0..LOCATIONS {
                for s in 0..SPACES {
                    if st.board[p][l][s].is_some() && !unit_is_revealing(st, p, l, s) {
                        v.ov[p][l][s].strip_printed = v.sil.unit[p][l][s];
                    }
                }
            }
        }
    }
    let sil = v.sil;
    each_live_static_sil(db, st, &sil, |src, m| {
        let sp = src.player();
        let sl = src.loc();
        let ss = src.space();
        match m {
            Modifier::Stats { target, power, health, power_amount, health_amount, power_equals_health } => {
                let dp = power.unwrap_or(0) + power_amount.as_ref().map_or(0, |a| static_amount(st, a, sp));
                let dh = health.unwrap_or(0) + health_amount.as_ref().map_or(0, |a| static_amount(st, a, sp));
                let peq = *power_equals_health == Some(true);
                for p in 0..2 {
                    for l in 0..LOCATIONS {
                        for s in 0..SPACES {
                            if st.board[p][l][s].is_none() {
                                continue;
                            }
                            if skip_foreign_overlay(st, src, p, l, s) {
                                continue;
                            }
                            if static_hits(db, st, target, sp, sl, ss, p, l, s) {
                                v.ov[p][l][s].dp += dp;
                                v.ov[p][l][s].dh += dh;
                                v.ov[p][l][s].peq |= peq;
                            }
                        }
                    }
                }
            }
            Modifier::Traits { target, traits } => {
                for p in 0..2 {
                    for l in 0..LOCATIONS {
                        for s in 0..SPACES {
                            if st.board[p][l][s].is_none() {
                                continue;
                            }
                            if skip_foreign_overlay(st, src, p, l, s) {
                                continue;
                            }
                            if static_hits(db, st, target, sp, sl, ss, p, l, s) {
                                v.ov[p][l][s].extra.merge(traits);
                            }
                        }
                    }
                }
            }
            Modifier::AcrossHasTraits { traits } => {
                if let StaticFrom::Unit(sp, sl, ss) = src {
                    if !skip_foreign_overlay(st, src, 1 - sp, sl, ss) {
                        v.ov[1 - sp][sl][ss].extra.merge(traits);
                    }
                }
            }
            Modifier::Suppress { abilities, scope } => {
                for l in 0..LOCATIONS {
                    if !scope_covers(*scope, sl, l) {
                        continue;
                    }
                    for a in abilities {
                        match a.as_str() {
                            "reveal" => v.suppress_reveal[l] = true,
                            "death" => v.suppress_death[l] = true,
                            "discard" => v.suppress_discard[l] = true,
                            "rebirth" => {
                                for p in 0..2 {
                                    for s in 0..SPACES {
                                        if skip_foreign_overlay(st, src, p, l, s) {
                                            continue;
                                        }
                                        v.ov[p][l][s].suppress_rebirth = true;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            Modifier::RepeatAbilities { abilities, scope } => {
                let table = match abilities.as_str() {
                    "reveal" => &mut v.repeat_reveal,
                    "death" => &mut v.repeat_death,
                    _ => return,
                };
                for l in 0..LOCATIONS {
                    if !scope_covers(*scope, sl, l) {
                        continue;
                    }
                    if src.ally_only() {
                        table[sp][l] = table[sp][l].saturating_add(1);
                    } else {
                        table[0][l] = table[0][l].saturating_add(1);
                        table[1][l] = table[1][l].saturating_add(1);
                    }
                }
            }
            Modifier::HealBecomesDamage { side } => {
                if src.ally_only() {
                    match side {
                        Side::Enemy => v.heal_enemy[sp] = true,
                        Side::Ally => v.heal_ally[sp] = true,
                        Side::Any => {
                            v.heal_enemy[sp] = true;
                            v.heal_ally[sp] = true;
                        }
                    }
                }
            }
            Modifier::RepeatFirstSpellEachRound => {
                if src.ally_only() {
                    v.repeat_first_spell[sp] = true;
                }
            }
            Modifier::Cost { .. } => v.has_cost = true,
            _ => {}
        }
    });
    v
}

#[inline]
fn with_view<R>(db: &CardDb, st: &State, f: impl FnOnce(&BoardView) -> R) -> R {
    if view_is_empty(db, st) {
        return f(&EMPTY_VIEW);
    }
    with_view_cached(db, st, f)
}

fn with_view_cached<R>(db: &CardDb, st: &State, f: impl FnOnce(&BoardView) -> R) -> R {
    if emblems_overflow(st) {
        let v = board_view(db, st);
        return f(&v);
    }
    let mut f = Some(f);
    let hit = STATICS_CACHE.with(|c| {
        c.borrow().as_ref().and_then(|(k, v)| {
            if key_matches(db, st, k) {
                debug_assert_eq!(
                    *v,
                    board_view(db, st),
                    "statics cache drifted from a fresh board_view"
                );
                Some((f.take().unwrap())(v))
            } else {
                None
            }
        })
    });
    if let Some(r) = hit {
        return r;
    }
    let f = f.take().unwrap();
    let v = board_view(db, st);
    let r = f(&v);
    STATICS_CACHE.with(|c| {
        *c.borrow_mut() = Some((statics_key(db, st), v));
    });
    r
}

/// Triggered and printed static abilities of this unit do not run (A33).
pub fn unit_silenced(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> bool {
    if st.board[p][l][s].as_ref().is_some_and(|u| u.muted) {
        return true;
    }
    if !silence_live(db, st) {
        return false;
    }
    with_view(db, st, |v| v.sil.unit[p][l][s])
}

fn static_hits(
    db: &CardDb,
    st: &State,
    sel: &Selector,
    src_p: usize,
    src_l: usize,
    src_s: Option<usize>,
    tgt_p: usize,
    tgt_l: usize,
    tgt_s: usize,
) -> bool {
    let Some(u) = st.board[tgt_p][tgt_l][tgt_s].as_ref() else { return false };
    match sel.pick {
        Pick::This => src_s == Some(tgt_s) && src_p == tgt_p && src_l == tgt_l,
        Pick::All => {
            match sel.side.unwrap_or(Side::Any) {
                Side::Ally if tgt_p != src_p => return false,
                Side::Enemy if tgt_p == src_p => return false,
                _ => {}
            }
            if !scope_covers(sel.scope, src_l, tgt_l) {
                return false;
            }
            overlay_filter(db, u, sel.filter.as_ref(), src_s.and_then(|s| st.board[src_p][src_l][s].as_ref().map(|u| u.uid)))
        }
        _ => false,
    }
}

fn static_amount(st: &State, amount: &Amount, player: usize) -> i32 {
    match amount {
        Amount::Fixed(n) => *n,
        Amount::Counter { counter, times } => {
            let n = match counter.as_str() {
                "alliesMovedThisGame" => st.moves_this_game[player] as i32,
                "timesDiscardedThisGame" => st.times_discarded_this_game[player] as i32,
                "returnedToHandThisGame" => st.returned_to_hand_this_game as i32,
                _ => 0,
            };
            n * times.unwrap_or(1)
        }
        _ => 0,
    }
}

#[derive(Clone, Copy)]
enum StaticFrom {
    Loc(usize),
    Unit(usize, usize, usize),
    Emblem(usize),
}

impl StaticFrom {
    fn player(self) -> usize {
        match self {
            StaticFrom::Loc(_) => 0,
            StaticFrom::Unit(p, _, _) | StaticFrom::Emblem(p) => p,
        }
    }

    fn is_unit_at(self, p: usize, l: usize, s: usize) -> bool {
        matches!(self, StaticFrom::Unit(sp, sl, ss) if sp == p && sl == l && ss == s)
    }
    fn loc(self) -> usize {
        match self {
            StaticFrom::Loc(l) | StaticFrom::Unit(_, l, _) => l,
            StaticFrom::Emblem(_) => 0,
        }
    }
    fn space(self) -> Option<usize> {
        match self {
            StaticFrom::Unit(_, _, s) => Some(s),
            _ => None,
        }
    }
    fn ally_only(self) -> bool {
        matches!(self, StaticFrom::Unit(..) | StaticFrom::Emblem(_))
    }
}

/// True while `p,l,s` is the character whose own On Reveal is resolving.
fn unit_is_revealing(st: &State, p: usize, l: usize, s: usize) -> bool {
    st.revealing.is_some_and(|uid| st.board[p][l][s].as_ref().is_some_and(|u| u.uid == uid))
}

/// Other units' auras, location statics, and emblems do not apply to a
/// character while its own On Reveal resolves. Its printed traits and its
/// own statics still do.
fn skip_foreign_overlay(st: &State, src: StaticFrom, p: usize, l: usize, s: usize) -> bool {
    unit_is_revealing(st, p, l, s) && !src.is_unit_at(p, l, s)
}

fn each_live_static(db: &CardDb, st: &State, f: impl FnMut(StaticFrom, &Modifier)) {
    with_view(db, st, |v| {
        each_live_static_sil(db, st, &v.sil, f);
    })
}

fn each_live_static_sil(db: &CardDb, st: &State, sil: &Silence, mut f: impl FnMut(StaticFrom, &Modifier)) {
    for l in 0..LOCATIONS {
        if !loc_live(st, l) {
            continue;
        }
        for a in db.location_abilities(st.locations[l].id) {
            if let Ability::Static { modifier, .. } = a {
                f(StaticFrom::Loc(l), modifier);
            }
        }
    }
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                let Some(u) = st.board[p][l][s].as_ref() else { continue };
                if u.muted || sil.unit[p][l][s] {
                    continue;
                }
                for a in &db.card(u.card).abilities {
                    if let Ability::Static { modifier, .. } = a {
                        f(StaticFrom::Unit(p, l, s), modifier);
                    }
                }
            }
        }
        for e in &st.players[p].emblems {
            if let Some(ab) = emblem_ability(db, e.card) {
                if let Ability::Static { modifier, .. } = ab {
                    f(StaticFrom::Emblem(p), modifier);
                }
            }
        }
    }
}

fn suppress_kind(db: &CardDb, st: &State, _p: usize, l: usize, kind: &str) -> bool {
    with_view(db, st, |v| match kind {
        "reveal" => v.suppress_reveal[l],
        "death" => v.suppress_death[l],
        "discard" => v.suppress_discard[l],
        _ => false,
    })
}

fn trigger_suppressed(db: &CardDb, st: &State, p: usize, l: usize, on: &Trigger) -> bool {
    match on {
        Trigger::Reveal => suppress_kind(db, st, p, l, "reveal"),
        Trigger::Death | Trigger::DeathOrDiscarded => suppress_kind(db, st, p, l, "death"),
        Trigger::Discard { .. } | Trigger::Discarded | Trigger::FirstDiscardEachRound { .. } => {
            suppress_kind(db, st, p, l, "discard")
        }
        _ => false,
    }
}

/// Extra resolutions of an ally (unit/emblem) or anyone (location) ability. [A35]
fn repeat_extras(db: &CardDb, st: &State, kind: &str, actor: usize, event_l: usize) -> u32 {
    with_view(db, st, |v| {
        let table = match kind {
            "reveal" => &v.repeat_reveal,
            "death" => &v.repeat_death,
            _ => return 0,
        };
        table[actor][event_l] as u32
    })
}

#[inline]
fn power_from(v: &BoardView, st: &State, p: usize, l: usize, s: usize) -> i32 {
    let Some(u) = st.board[p][l][s].as_ref() else { return 0 };
    let o = &v.ov[p][l][s];
    if o.peq {
        (u.health + o.dh - u.damage).max(0)
    } else {
        u.power + o.dp
    }
}

#[inline]
fn health_from(v: &BoardView, st: &State, p: usize, l: usize, s: usize) -> i32 {
    let Some(u) = st.board[p][l][s].as_ref() else { return 0 };
    u.health + v.ov[p][l][s].dh
}

#[inline]
fn remaining_from(v: &BoardView, st: &State, p: usize, l: usize, s: usize) -> i32 {
    let Some(u) = st.board[p][l][s].as_ref() else { return 0 };
    u.health + v.ov[p][l][s].dh - u.damage
}

/// Printed + permanent + static + end-of-round; `powerEqualsHealth` last (A32).
pub fn unit_power(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> i32 {
    with_view(db, st, |v| power_from(v, st, p, l, s))
}

pub fn unit_health(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> i32 {
    with_view(db, st, |v| health_from(v, st, p, l, s))
}

pub fn unit_remaining(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> i32 {
    with_view(db, st, |v| remaining_from(v, st, p, l, s))
}

pub fn unit_traits(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> Traits {
    with_view(db, st, |v| traits_from(v, db, st, p, l, s))
}

/// Keyword Move still available: once per game, except `moveEachRound` (Dorothy).
pub fn unit_can_keyword_move(db: &CardDb, u: &Unit) -> bool {
    if db.card(u.card).move_each_round {
        !u.moved_this_round
    } else {
        !u.move_used
    }
}

fn traits_from(v: &BoardView, db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> Traits {
    let Some(u) = st.board[p][l][s].as_ref() else { return Traits::default() };
    let printed = db.card(u.card).traits;
    let o = &v.ov[p][l][s];
    let mut t = u.traits;
    let vault = o.strip_printed;
    let full_strip = vault || (LEGACY_RULES_091A && u.muted);
    if full_strip {
        // Anti-Magic Vault (and legacy Holy Water): no keywords at all,
        // including ongoing auras/locations, while this applies. [A33]
        return Traits {
            stun: t.stun || o.extra.stun,
            temporary: (t.temporary && !printed.temporary) || o.extra.temporary,
            ..Traits::default()
        };
    }
    if u.muted {
        // Holy Water / Prince Charming: own printed and granted-so-far
        // keywords were stripped at mute; later grants live in `u.traits`;
        // ongoing extra (aura, location) still apply. [A33]
        // [game data 0.9.1; owner 2026-12-31]
        t.merge(&o.extra);
        return t;
    }
    if o.suppress_rebirth && printed.rebirth {
        t.rebirth = false;
    }
    t.merge(&o.extra);
    t
}

fn cost_with_statics(st: &State, db: &CardDb, p: usize, card: CardId, cost_delta: i32) -> i32 {
    with_view(db, st, |v| cost_from(v, st, db, p, card, cost_delta))
}

fn cost_from(v: &BoardView, st: &State, db: &CardDb, p: usize, card: CardId, cost_delta: i32) -> i32 {
    let mut cost = db.card(card).cost + cost_delta;
    if !v.has_cost {
        return cost.max(0);
    }
    let mut set_to: Option<i32> = None;
    each_live_static_sil(db, st, &v.sil, |src, m| {
        if let Modifier::Cost { cards, delta, set_to: sto, player, round, this_round } = m {
            if let Some(r) = round {
                if st.round != *r {
                    return;
                }
            }
            if this_round == &Some(true) {
                match src {
                    StaticFrom::Loc(l) if loc_revealed_this_round(st, l) => {}
                    _ => return,
                }
            }
            if let Some(pl) = player.as_deref() {
                // Location cost with no viewpoint applies to both; unit/emblem use controller.
                let sp = src.player();
                let ok = match (src, pl) {
                    (StaticFrom::Loc(_), _) => true,
                    (_, "self") => sp == p,
                    (_, "opponent") => sp != p,
                    _ => true,
                };
                if !ok {
                    return;
                }
            }
            if let Some(f) = cards {
                if !card_filter(db, card, f) {
                    return;
                }
            }
            if let Some(d) = delta {
                cost += *d;
            }
            if let Some(v) = sto {
                set_to = Some(*v as i32);
            }
        }
    });
    if let Some(v) = set_to {
        cost = v;
    }
    // A41: while an unsilenced own Sandman is in play, spells with printed
    // cost ≥ 1 cannot cost less than 1 after all reductions. Printed 0 stays 0.
    if db.card(card).kind == Kind::Spell && db.card(card).cost >= 1 {
        let mut sandman = false;
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if let Some(u) = st.board[p][l][s].as_ref() {
                    if db.card(u.card).id == "sandman" && !u.muted && !v.sil.unit[p][l][s] {
                        sandman = true;
                    }
                }
            }
        }
        if sandman {
            cost = cost.max(1);
        }
    }
    cost.max(0)
}

fn has_repeat_first_spell(db: &CardDb, st: &State, p: usize) -> bool {
    with_view(db, st, |v| v.repeat_first_spell[p])
}

fn unit_has_repeat_first_spell(db: &CardDb, card: CardId) -> bool {
    db.card(card).abilities.iter().any(|a| {
        matches!(
            a,
            Ability::Static {
                modifier: Modifier::RepeatFirstSpellEachRound,
                ..
            }
        )
    })
}

/// A Merlin (or copy) in play whose first-spell repeat has not fired this round.
fn unmarked_repeat_first_spell(db: &CardDb, st: &State, p: usize) -> bool {
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            let Some(u) = st.board[p][l][s].as_ref() else {
                continue;
            };
            if !unit_has_repeat_first_spell(db, u.card) {
                continue;
            }
            if unit_silenced(db, st, p, l, s) {
                continue;
            }
            if !st.repeat_first_spell_used.contains(&u.uid) {
                return true;
            }
        }
    }
    false
}

fn mark_repeat_first_spell(db: &CardDb, st: &mut State, p: usize) {
    let mut add = Vec::new();
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            let Some(u) = st.board[p][l][s].as_ref() else {
                continue;
            };
            if !unit_has_repeat_first_spell(db, u.card) {
                continue;
            }
            if unit_silenced(db, st, p, l, s) {
                continue;
            }
            if !st.repeat_first_spell_used.contains(&u.uid) {
                add.push(u.uid);
            }
        }
    }
    st.repeat_first_spell_used.extend(add);
}

fn heal_becomes_damage(db: &CardDb, st: &State, _healer: usize, target_p: usize) -> bool {
    with_view(db, st, |v| {
        for sp in 0..2 {
            let enemy = target_p != sp;
            if enemy && v.heal_enemy[sp] {
                return true;
            }
            if !enemy && v.heal_ally[sp] {
                return true;
            }
        }
        false
    })
}

/// 5.1–5.2.
fn begin_round(db: &CardDb, st: &mut State) {
    if st.is_over() {
        st.phase = Phase::Over;
        return;
    }
    st.round += 1;
    st.played_this_round = [[false; LOCATIONS]; 2];
    st.played_chars_this_round.clear();
    st.planned_here = [[false; LOCATIONS]; 2];
    st.any_moved_this_round = false;
    st.discarded_this_round = 0;
    st.once_per_round.clear();
    st.repeat_next_spell = [0; 2];
    st.spells_this_round = [0; 2];
    st.repeat_first_spell_used.clear();
    let keep = (0..LOCATIONS).any(|l| location_has(db, st, l, |m| matches!(m, Modifier::KeepMana)));
    for p in 0..2 {
        let pl = &mut st.players[p];
        let leftover = if keep { pl.mana.max(0) } else { 0 };
        pl.max_mana = if st.round == 1 { 2 } else { (pl.max_mana + 1).min(MANA_CAP) };
        pl.mana = (pl.max_mana + pl.bonus_next_round + leftover + pl.mana_perm).max(0);
        pl.bonus_next_round = 0;
    }
    let newly = if st.round as usize <= LOCATIONS {
        let i = st.round as usize - 1;
        st.locations[i].revealed = true;
        Some(i)
    } else {
        None
    };
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if let Some(u) = st.board[p][l][s].as_mut() {
                    u.moved_this_round = false;
                    u.played_this_round = false;
                }
            }
        }
    }
    // Start-of-round abilities, priority player first (A7).
    let order = [st.priority as usize, 1 - st.priority as usize];
    if let Some(l) = newly {
        stamp_location_mute(db, st, l);
        fire_location_event(db, st, l, |t| matches!(t, Trigger::Reveal), None, None, order[0], 0);
        // Knowledge Vault / Overloaded Circuit: a side already full when the
        // location is revealed fires now (before planning), not at the start
        // of the reveal phase. Both sides full → both get it. [game data 0.9.1]
        if !LEGACY_RULES_091A {
            check_fills(db, st, 0);
        }
    }
    for p in order {
        for l in 0..LOCATIONS {
            if !st.locations[l].revealed {
                continue;
            }
            let round = st.round;
            fire_location_event(db, st, l, |t| matches!(t, Trigger::AtRound { round: r } if *r == round), None, None, p, 0);
        }
    }
    // Location round-start once per live location (Sultan's Court). Actor is
    // priority so `player: self/opponent` in the JSON is well-defined.
    for l in 0..LOCATIONS {
        if loc_live(st, l) {
            fire_location_event(db, st, l, |t| matches!(t, Trigger::RoundStart), None, None, order[0], 0);
        }
    }
    for p in order {
        let emblems = st.players[p].emblems.clone();
        for e in emblems {
            if let Some(ab) = emblem_ability(db, e.card) {
                if let Ability::Triggered { on: Trigger::RoundStart, effects, .. } = ab {
                    if !consume_trigger_budget(st) {
                        continue;
                    }
                    let mut ctx = Ctx::new(p, e.card);
                    run(db, st, effects.as_slice(), &mut ctx);
                }
            }
        }
        for (uid, l, s) in units_of(st, p) {
            let card = st.board[p][l][s].as_ref().unwrap().card;
            for ab in &db.card(card).abilities {
                if let Ability::Triggered { on: Trigger::RoundStart, effects, zone: None | Some(crate::card::Zone::Field), .. } = ab {
                    if !consume_trigger_budget(st) {
                        continue;
                    }
                    let mut ctx = unit_ctx(st, p, l, s, uid);
                    run(db, st, effects.as_slice(), &mut ctx);
                }
            }
        }
    }
    settle(db, st);
    for p in order {
        draw(db, st, p);
    }
    settle(db, st);
    st.phase = if st.is_over() { Phase::Over } else { Phase::Plan };
}

fn emblem_ability(db: &CardDb, card: CardId) -> Option<&Ability> {
    db.card(card).spell.as_ref()?.effects.iter().find_map(|e| match e {
        Effect::Emblem { ability, .. } => Some(ability.as_ref()),
        _ => None,
    })
}

fn units_of(st: &State, p: usize) -> Vec<(Uid, usize, usize)> {
    let mut v = Vec::new();
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = &st.board[p][l][s] {
                v.push((u.uid, l, s));
            }
        }
    }
    v
}

fn unit_ctx(st: &State, p: usize, l: usize, s: usize, uid: Uid) -> Ctx {
    let card = st.board[p][l][s].as_ref().map(|u| u.card).unwrap_or(0);
    let mut c = Ctx::new(p, card);
    c.self_uid = Some(uid);
    c.loc = Some(l);
    c.space = Some(s);
    c
}

/// One resolved moment inside a round, with the state after it.
#[derive(Debug, Clone, Serialize)]
pub struct Step {
    pub label: String,
    pub state: State,
}

/// 5.3–5.6: resolve both plans, fight, end the round, start the next.
/// Plans are validated; an illegal play and everything after it are dropped.
pub fn resolve_round(db: &CardDb, st: &mut State, plans: [&Plan; 2]) -> [usize; 2] {
    resolve_round_inner(db, st, plans, None)
}

/// Same as [`resolve_round`], plus a step after each resolved play, after each
/// combat space pair that attacked, after combat (including after-combat
/// abilities), and after the next round begins.
pub fn resolve_round_steps(db: &CardDb, st: &mut State, plans: [&Plan; 2]) -> ([usize; 2], Vec<Step>) {
    let _guard = RevealLogGuard::enter();
    let mut steps = Vec::new();
    let accepted = resolve_round_inner(db, st, plans, Some(&mut steps));
    (accepted, steps)
}

/// Discard/return lines appended to a step label. Empty unless
/// [`resolve_round_steps`] is recording — `resolve_round` never allocates.
enum RevealNote {
    Discarded { player: usize, name: String },
    Returned { player: usize, name: String, pd: i32, hd: i32 },
}

thread_local! {
    static REVEAL_NOTES: RefCell<Option<Vec<RevealNote>>> = const { RefCell::new(None) };
}

thread_local! {
    static AFTER_SET_ASIDE: RefCell<Option<fn(&mut State)>> = const { RefCell::new(None) };
}

/// Test helper: run after accepted plans are set aside, before Moves.
/// Occupying a planned space with a real unit is how A8 (location full) is
/// reached under A38, which otherwise blocks summons/moves onto that space.
pub fn with_after_set_aside<R>(hook: fn(&mut State), body: impl FnOnce() -> R) -> R {
    AFTER_SET_ASIDE.with(|s| *s.borrow_mut() = Some(hook));
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            AFTER_SET_ASIDE.with(|s| *s.borrow_mut() = None);
        }
    }
    let _reset = Reset;
    body()
}

struct RevealLogGuard;

impl RevealLogGuard {
    fn enter() -> Self {
        REVEAL_NOTES.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
        RevealLogGuard
    }
}

impl Drop for RevealLogGuard {
    fn drop(&mut self) {
        REVEAL_NOTES.with(|slot| *slot.borrow_mut() = None);
    }
}

fn reveal_log_active() -> bool {
    REVEAL_NOTES.with(|slot| slot.borrow().is_some())
}

fn record_discard(db: &CardDb, p: usize, card: CardId) {
    REVEAL_NOTES.with(|slot| {
        if let Some(buf) = slot.borrow_mut().as_mut() {
            buf.push(RevealNote::Discarded { player: p, name: db.card(card).name.clone() });
        }
    });
}

fn record_return(db: &CardDb, st: &State, p: usize, card: CardId, uid: Uid) {
    REVEAL_NOTES.with(|slot| {
        let mut g = slot.borrow_mut();
        let Some(buf) = g.as_mut() else { return };
        let (pd, hd) = st.hand_deltas.iter().find(|(u, _, _)| *u == uid).map(|(_, a, b)| (*a, *b)).unwrap_or((0, 0));
        buf.push(RevealNote::Returned { player: p, name: db.card(card).name.clone(), pd, hd });
    });
}

fn format_notes(notes: &[RevealNote]) -> String {
    let mut discarded: [Vec<&str>; 2] = [Vec::new(), Vec::new()];
    let mut returns = Vec::new();
    for n in notes {
        match n {
            RevealNote::Discarded { player, name } => discarded[*player].push(name.as_str()),
            RevealNote::Returned { player, name, pd, hd } => {
                let who = owner_letter(*player);
                if *pd == 0 && *hd == 0 {
                    returns.push(format!("{name} returned to {who}'s hand"));
                } else {
                    let ps = if *pd >= 0 { format!("+{pd}") } else { pd.to_string() };
                    let hs = if *hd >= 0 { format!("+{hd}") } else { hd.to_string() };
                    returns.push(format!("{name} returned to {who}'s hand {ps}/{hs}"));
                }
            }
        }
    }
    let mut parts = Vec::new();
    for p in 0..2 {
        if !discarded[p].is_empty() {
            parts.push(format!("{} discarded: {}", owner_letter(p), discarded[p].join(", ")));
        }
    }
    parts.extend(returns);
    parts.join(" — ")
}

fn append_taken_notes(label: String) -> String {
    REVEAL_NOTES.with(|slot| {
        let mut g = slot.borrow_mut();
        match g.as_mut() {
            Some(buf) if !buf.is_empty() => {
                let extra = format_notes(&std::mem::take(buf));
                if label.is_empty() { extra } else { format!("{label} — {extra}") }
            }
            _ => label,
        }
    })
}

fn push_step(steps: &mut Option<&mut Vec<Step>>, label: String, st: &State) {
    if let Some(out) = steps {
        out.push(Step { label, state: st.clone() });
    }
}

fn push_labeled(steps: &mut Option<&mut Vec<Step>>, label: String, st: &State) {
    if steps.is_none() {
        return;
    }
    push_step(steps, append_taken_notes(label), st);
}

fn push_notes_if_any(steps: &mut Option<&mut Vec<Step>>, st: &State) {
    if steps.is_none() {
        return;
    }
    let label = append_taken_notes(String::new());
    if !label.is_empty() {
        push_step(steps, label, st);
    }
}

fn hand_or_planned(st: &State, p: usize, uid: Uid) -> Option<&HandCard> {
    st.players[p]
        .hand
        .iter()
        .find(|h| h.uid == uid)
        .or_else(|| st.planned_aside[p].iter().find(|h| h.uid == uid))
}

fn hand_name(db: &CardDb, st: &State, p: usize, uid: Uid) -> String {
    hand_or_planned(st, p, uid)
        .map(|h| db.card(h.card).name.clone())
        .unwrap_or_else(|| "?".into())
}

fn play_label(db: &CardDb, st: &State, p: usize, play: &Play) -> String {
    match play {
        Play::Unit { hand, l, s, .. } => format!(
            "{} plays {} at L{l} S{s}",
            owner_letter(p),
            hand_name(db, st, p, *hand)
        ),
        Play::Spell { hand, .. } => format!("{} casts {}", owner_letter(p), hand_name(db, st, p, *hand)),
        Play::Move { unit, l, s } => {
            let name = st
                .find_uid(*unit)
                .and_then(|(q, a, b)| st.board[q][a][b].as_ref())
                .map(|u| db.card(u.card).name.clone())
                .unwrap_or_else(|| "?".into());
            format!("{} moves {name} to L{l} S{s}", owner_letter(p))
        }
    }
}

fn resolve_round_inner(db: &CardDb, st: &mut State, plans: [&Plan; 2], mut steps: Option<&mut Vec<Step>>) -> [usize; 2] {
    assert_eq!(st.phase, Phase::Plan);
    st.triggers.remaining = TRIGGER_BUDGET;
    st.triggers.fired = 0;
    let mut accepted = [0usize; 2];
    let mut checked: [Plan; 2] = [Vec::new(), Vec::new()];
    for p in 0..2 {
        let plan = plans[p];
        let n = match crate::plan::validate(st, db, p, plan) {
            Ok(()) => plan.len(),
            Err(i) => i,
        };
        checked[p] = plan[..n].to_vec();
        accepted[p] = n;
    }
    // 5.4 Reveal. Face-down planned characters occupy their spaces from the
    // start of reveal (A38) and count toward `filled`. Planned Moves still
    // resolve before any card (owner 2026-12-14), after those marks, so a
    // Move can complete a fill while another planned unit is still face-down
    // (owner 2026-12-21, live client). Character targets bind from each
    // player's planning view (own Moves applied, opponent's not; 5.3/5.4),
    // then track by uid. A39 then binds own planned units into that player's
    // map as they enter.
    let order = [st.priority as usize, 1 - st.priority as usize];
    let mut chosen_chars = [
        snapshot_char_targets(st, &checked[0], 0),
        snapshot_char_targets(st, &checked[1], 1),
    ];
    place_face_down_plans(st, &checked);
    set_aside_planned(db, st, &checked);
    snapshot_planned_here(st, &checked);
    AFTER_SET_ASIDE.with(|s| {
        if let Some(f) = *s.borrow() {
            f(st);
        }
    });
    check_fills(db, st, 0);
    let mut move_chars: ChosenChars = [None; 18];
    for p in order {
        for play in &checked[p] {
            if st.is_over() {
                break;
            }
            if !matches!(play, Play::Move { .. }) {
                continue;
            }
            let label = steps.is_some().then(|| play_label(db, st, p, play));
            resolve_play(db, st, p, play, &mut move_chars);
            settle(db, st);
            if let Some(label) = label {
                push_labeled(&mut steps, label, st);
            }
        }
    }
    for p in order {
        for play in &checked[p] {
            if st.is_over() {
                break;
            }
            if matches!(play, Play::Move { .. }) {
                continue;
            }
            let label = steps.is_some().then(|| play_label(db, st, p, play));
            resolve_play(db, st, p, play, &mut chosen_chars[p]);
            settle(db, st);
            if let Some(label) = label {
                push_labeled(&mut steps, label, st);
            }
        }
    }
    restore_unresolved_planned(st);
    st.face_down = Default::default();
    st.face_down_hand = Default::default();
    st.face_down_seq = Default::default();
    let fight = !st.is_over();
    if fight {
        // Impundulu / Sultan's Court / King Shahryar: still after reveals and
        // before `beforeCombat`. Temporary cards wait until after beforeCombat.
        // [A40] [game data 0.9.1; owner 2026-12-31]
        let round = st.round;
        discard_matching_hand(db, st, &order, |h| {
            h.discard_before_combat == Some(round)
                || (LEGACY_RULES_091A && h.temporary)
        });
        // A23: after both reveals, before combat, priority order.
        fire_before_combat(db, st);
        if !LEGACY_RULES_091A {
            discard_matching_hand(db, st, &order, |h| h.temporary);
        }
        push_notes_if_any(&mut steps, st);
        combat(db, st, &mut steps);
        clear_stun(st); // Stun lasts one combat
    }
    if !st.is_over() {
        after_combat(db, st);
    }
    if fight && steps.is_some() {
        push_labeled(&mut steps, "combat".into(), st);
    }
    end_round(db, st);
    if steps.is_some() {
        let end_label = if st.phase == Phase::Over {
            "game over".into()
        } else {
            format!("round {} begins", st.round)
        };
        push_labeled(&mut steps, end_label, st);
    }
    if st.triggers.fired > st.triggers.max {
        st.triggers.max = st.triggers.fired;
    }
    accepted
}

fn place_face_down_plans(st: &mut State, plans: &[Plan; 2]) {
    st.face_down = Default::default();
    st.face_down_hand = Default::default();
    st.face_down_seq = Default::default();
    for p in 0..2 {
        let mut seq = 0u8;
        for play in &plans[p] {
            if let Play::Unit { hand, l, s, .. } = play {
                seq = seq.saturating_add(1);
                st.occupy_face_down(p, *l as usize, *s as usize, *hand, seq);
            }
        }
    }
}

/// Per-player, per-location snapshot of accepted planned Unit plays (not Moves).
/// Little John / Sherlock / Watson read this; a later Jabberwock pull or death
/// does not unset it. [game data 0.9.1]
fn snapshot_planned_here(st: &mut State, plans: &[Plan; 2]) {
    st.planned_here = [[false; LOCATIONS]; 2];
    if LEGACY_RULES_091A {
        return;
    }
    for p in 0..2 {
        for play in &plans[p] {
            if let Play::Unit { l, .. } = play {
                st.planned_here[p][*l as usize] = true;
            }
        }
    }
}

/// Pull accepted planned Unit/Spell cards out of each hand (A70) and pay
/// each card's planning-time price (A73). Prices match `plan::validate` /
/// `legal_plays`: own planned Moves applied, earlier card plays of this plan
/// not on the board. No-op — no allocations — when neither plan has a card play.
fn set_aside_planned(db: &CardDb, st: &mut State, plans: &[Plan; 2]) {
    debug_assert!(st.planned_aside[0].is_empty() && st.planned_aside[1].is_empty());
    let any = plans.iter().any(|pl| {
        pl.iter().any(|play| matches!(play, Play::Unit { .. } | Play::Spell { .. }))
    });
    if !any {
        return;
    }
    for p in 0..2 {
        let mut ps = crate::plan::PlanState::new(st, p);
        for play in &plans[p] {
            if let Play::Unit { hand, .. } | Play::Spell { hand, .. } = play {
                let cost = crate::plan::plan_card_cost(st, db, p, &ps, *hand);
                if let Some(h) = st.players[p].hand.iter_mut().find(|h| h.uid == *hand) {
                    h.paid_cost = cost;
                }
                st.players[p].mana -= cost;
            }
            ps.apply(st, db, p, play);
        }
        for play in &plans[p] {
            let uid = match play {
                Play::Unit { hand, .. } | Play::Spell { hand, .. } => *hand,
                Play::Move { .. } => continue,
            };
            if let Some(i) = st.players[p].hand.iter().position(|h| h.uid == uid) {
                st.planned_aside[p].push(st.players[p].hand.remove(i));
            }
        }
    }
}

fn take_planned(st: &mut State, p: usize, uid: Uid) -> Option<HandCard> {
    let i = st.planned_aside[p].iter().position(|h| h.uid == uid)?;
    Some(st.planned_aside[p].swap_remove(i))
}

/// Fizzle: back to the end of the hand. Not `entersHand`. Vanishes if full.
fn return_planned_to_hand(st: &mut State, p: usize, h: HandCard) {
    if st.players[p].hand.len() >= HAND_LIMIT {
        st.forget_known_hand(p, h.uid);
        st.hand_deltas.retain(|(u, _, _)| *u != h.uid);
        return;
    }
    st.players[p].hand.push(h);
}

/// Game ended mid-reveal, or a play was skipped: unresolved set-aside cards
/// return so the final state loses nothing. Prepaid mana is not refunded
/// (A73: the price was paid at planning).
fn restore_unresolved_planned(st: &mut State) {
    for p in 0..2 {
        if st.planned_aside[p].is_empty() {
            continue;
        }
        for mut h in st.planned_aside[p].drain(..) {
            h.paid_cost = 0;
            st.players[p].hand.push(h);
        }
    }
}

/// Bind this player's `Target::Char`s from the board as they planned it:
/// their own planned Moves applied, the opponent's not (rulebook 5.3/5.4).
///
/// Same answer as looking up `planning_view` uids, without cloning `State`.
fn snapshot_char_targets(st: &State, plan: &Plan, planner: usize) -> ChosenChars {
    let mut has_char = false;
    for play in plan {
        let targets: &[Target] = match play {
            Play::Unit { targets, .. } | Play::Spell { targets, .. } => targets,
            Play::Move { .. } => continue,
        };
        if targets.iter().any(|t| matches!(t, Target::Char { .. })) {
            has_char = true;
            break;
        }
    }
    if !has_char {
        return [None; 18];
    }

    let mut overlay = [[[None; SPACES]; LOCATIONS]; 2];
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if let Some(u) = st.board[p][l][s].as_ref() {
                    overlay[p][l][s] = Some(u.uid);
                }
            }
        }
    }
    for play in plan {
        if let Play::Move { unit, l, s } = play {
            // Same skip rules as `plan::relocate_planned_moves`.
            let Some((q, l0, s0)) = find_uid_overlay(&overlay, *unit) else {
                continue;
            };
            if q != planner {
                continue;
            }
            let (l, s) = (*l as usize, *s as usize);
            if (l0, s0) == (l, s) || overlay[planner][l][s].is_some() {
                continue;
            }
            let u = overlay[planner][l0][s0].take();
            overlay[planner][l][s] = u;
        }
    }

    let mut m: ChosenChars = [None; 18];
    for play in plan {
        let targets: &[Target] = match play {
            Play::Unit { targets, .. } | Play::Spell { targets, .. } => targets,
            Play::Move { .. } => continue,
        };
        for t in targets {
            if let Target::Char { p, l, s } = *t {
                if let Some(uid) = overlay[p as usize][l as usize][s as usize] {
                    m[chosen_idx(p, l, s)] = Some(uid);
                }
            }
        }
    }
    m
}

fn find_uid_overlay(
    board: &[[[Option<Uid>; SPACES]; LOCATIONS]; 2],
    uid: Uid,
) -> Option<(usize, usize, usize)> {
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if board[p][l][s] == Some(uid) {
                    return Some((p, l, s));
                }
            }
        }
    }
    None
}

fn resolve_play(db: &CardDb, st: &mut State, p: usize, play: &Play, chosen_chars: &mut ChosenChars) {
    match play {
        Play::Unit { hand, l, s, targets, choices } => {
            let planned_l = *l;
            let planned_s = *s;
            // After a face-down pull the card sits at a new space; reveal there.
            // A39 still binds Chosen targets to the originally planned space.
            let (l, mut s) = st
                .find_face_down_hand(p, *hand)
                .unwrap_or((*l as usize, *s as usize));
            // A38: this play's face-down mark lifts whether it enters or fizzles.
            st.clear_face_down(p, l, s);
            let Some(h) = take_planned(st, p, *hand) else { return };
            let cost = h.paid_cost;
            if st.board[p][l][s].is_some() {
                // A8: the planned space was filled; take a random empty one there.
                let empty = st.empty_spaces(p, l);
                match st.rng.pick(&empty) {
                    Some(e) => s = e,
                    None => {
                        st.players[p].mana += cost;
                        let mut h = h;
                        h.paid_cost = 0;
                        return_planned_to_hand(st, p, h);
                        return;
                    }
                }
            }
            st.forget_known_hand(p, h.uid);
            let uid = place_unit(db, st, p, l, s, h.card);
            if let Some(u) = st.board[p][l][s].as_mut() {
                u.muted = h.muted;
            }
            stamp_muted_if_stripped(db, st, p, l, s);
            // A39: later Chosen targets on this own planned space bind to this uid.
            // Keep an existing snapshot entry (a character already stood there).
            // Use the originally planned space, not a face-down-pulled destination.
            let slot = chosen_idx(p as u8, planned_l, planned_s);
            if chosen_chars[slot].is_none() {
                chosen_chars[slot] = Some(uid);
            }
            apply_hand_deltas(st, uid, h.uid);
            st.played_this_round[p][l] = true;
            if let Some(u) = st.board[p][l][s].as_mut() {
                u.played_this_round = true;
            }
            st.played_chars_this_round.push((uid, p as u8, l as u8));
            // On Reveal (rulebook 5.4), then reactions to the entry.
            let mut ctx = unit_ctx(st, p, l, s, uid);
            ctx.targets = targets.clone();
            ctx.choices = choices.clone();
            ctx.chosen_chars = chosen_chars.clone();
            run_own_reveal(db, st, uid, &mut ctx);
            fire_enters_play(db, st, uid, 0);
            fire_played(db, st, uid, p, l);
            fire_filled(db, st, p, l, 0);
        }
        Play::Spell { hand, targets, choices } => {
            let Some(h) = take_planned(st, p, *hand) else { return };
            st.forget_known_hand(p, h.uid);
            // Characters the spell itself puts into play do not react to this
            // spellPlayed (Broomstick, Glinda, …). [game data 0.9.1]
            let witnesses = if LEGACY_RULES_091A {
                None
            } else {
                Some(board_unit_uids(st))
            };
            let mut ctx = Ctx::new(p, h.card);
            ctx.targets = targets.clone();
            ctx.choices = choices.clone();
            ctx.chosen_chars = chosen_chars.clone();
            if let Some(b) = &db.card(h.card).spell {
                let pending = st.repeat_next_spell[p];
                let merlin = if LEGACY_RULES_091A {
                    st.spells_this_round[p] == 0 && has_repeat_first_spell(db, st, p)
                } else {
                    unmarked_repeat_first_spell(db, st, p)
                };
                st.spells_this_round[p] = st.spells_this_round[p].saturating_add(1);
                run(db, st, &b.effects, &mut ctx);
                if merlin {
                    if !LEGACY_RULES_091A {
                        mark_repeat_first_spell(db, st, p);
                    }
                    let mut ctxm = Ctx::new(p, h.card);
                    ctxm.targets = targets.clone();
                    ctxm.choices = choices.clone();
                    ctxm.chosen_chars = chosen_chars.clone();
                    run(db, st, &b.effects, &mut ctxm);
                }
                // A prophecy sets the flag; it is not itself the "next spell".
                // Stacked prophecies all apply to that next spell.
                if st.repeat_next_spell[p] == pending && pending > 0 {
                    st.repeat_next_spell[p] = 0;
                    for _ in 0..pending {
                        let mut ctx2 = Ctx::new(p, h.card);
                        ctx2.targets = targets.clone();
                        ctx2.choices = choices.clone();
                        ctx2.chosen_chars = chosen_chars.clone();
                        run(db, st, &b.effects, &mut ctx2);
                    }
                }
            } else {
                st.spells_this_round[p] = st.spells_this_round[p].saturating_add(1);
            }
            if !db.card(h.card).token && !ctx.spell_to_hand {
                push_gy(st, p, h.card, 0, 0, h.muted);
            }
            fire_spell_played(db, st, p, h.card, witnesses.as_deref());
        }
        Play::Move { unit, l, s } => {
            let Some((q, l0, s0)) = st.find_uid(*unit) else { return };
            if q != p || !st.space_free(p, *l as usize, *s as usize) {
                return;
            }
            let ok = st.board[p][l0][s0].as_ref().is_some_and(|u| {
                unit_traits(db, st, p, l0, s0).movable && unit_can_keyword_move(db, u)
            });
            if ok {
                if let Some(u) = st.board[p][l0][s0].as_mut() {
                    u.move_used = true;
                }
                let _ = move_unit(db, st, p, (l0, s0), (*l as usize, *s as usize), 0);
            }
        }
    }
}

fn place_unit(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, card: CardId) -> Uid {
    let c = db.card(card);
    let uid = st.alloc_uid();
    st.clear_face_down(p, l, s);
    st.board[p][l][s] = Some(Unit {
        uid,
        card,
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
        eor_grant: Traits::default(),
    });
    uid
}

fn fire_moved(db: &CardDb, st: &mut State, uid: Uid, from: (usize, usize), depth: u32) {
    if depth > MAX_DEPTH {
        return;
    }
    let Some((p, l, s)) = st.find_uid(uid) else { return };
    let mut ctx = unit_ctx(st, p, l, s, uid);
    ctx.depth = depth + 1;
    ctx.prev_loc = Some(from.0);
    ctx.prev_space = Some(from.1);
    run_own_trigger(db, st, uid, |t| matches!(t, Trigger::Moved { .. }), &mut ctx);
    fire_location_event(db, st, l, |t| matches!(t, Trigger::Moved { .. }), Some(uid), None, p, depth);
    fire_field_listeners(
        db,
        st,
        |t| matches!(t, Trigger::Moved { .. }),
        p,
        Some(l),
        Some(uid),
        None,
        depth,
        true,
        Some(from),
        None,
    );
}

fn move_dest(
    st: &mut State,
    to: &str,
    dest: Option<(usize, usize)>,
    ctx: &Ctx,
    q: usize,
    l: usize,
    s: usize,
) -> Option<(usize, usize)> {
    match to {
        "left" => {
            if s > 0 {
                st.space_free(q, l, s - 1).then_some((l, s - 1))
            } else if l > 0 && st.space_free(q, l - 1, SPACES - 1) {
                Some((l - 1, SPACES - 1))
            } else {
                None
            }
        }
        "right" => {
            if s + 1 < SPACES {
                st.space_free(q, l, s + 1).then_some((l, s + 1))
            } else if l + 1 < LOCATIONS && st.space_free(q, l + 1, 0) {
                Some((l + 1, 0))
            } else {
                None
            }
        }
        "chosenSpace" | "anySpaceSwap" => dest,
        "randomSpaceHere" => {
            let here = ctx.loc.unwrap_or(l);
            let empty = st.empty_spaces(q, here);
            st.rng.pick(&empty).map(|e| (here, e))
        }
        "anotherLocation" => {
            let opts: Vec<(usize, usize)> = (0..LOCATIONS)
                .filter(|&x| x != l)
                .flat_map(|x| st.empty_spaces(q, x).into_iter().map(move |e| (x, e)))
                .collect();
            st.rng.pick(&opts)
        }
        "randomSpace" => {
            let opts: Vec<(usize, usize)> = (0..LOCATIONS)
                .flat_map(|loc| st.empty_spaces(q, loc).into_iter().map(move |e| (loc, e)))
                .filter(|&pos| pos != (l, s))
                .collect();
            st.rng.pick(&opts)
        }
        // Uniform over free spaces at this location; skip if already here
        // (Jabberwock). Distinct from `randomSpaceHere`, which re-rolls a card
        // already at the location (Flying Monkey).
        "randomFreeHere" => {
            let here = ctx.loc.unwrap_or(l);
            if here == l {
                None
            } else {
                let empty = st.empty_spaces(q, here);
                st.rng.pick(&empty).map(|e| (here, e))
            }
        }
        _ => None,
    }
}

/// Slide face-down planned characters of `target.side` to a free space at
/// `ctx.loc`. Occupies the new space and frees the old one immediately
/// (`face_down` marks). Not a `moved` event. [A38] [A52]
fn pull_face_down_targets(
    db: &CardDb,
    st: &mut State,
    target: &Selector,
    to: &str,
    dest: Option<(usize, usize)>,
    ctx: &Ctx,
) {
    let mut slots: Vec<(u8, usize, usize, usize)> = Vec::new();
    for q in players_for(ctx.player, target.side) {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if st.face_down[q][l][s] {
                    slots.push((st.face_down_seq[q][l][s], q, l, s));
                }
            }
        }
    }
    slots.sort_by_key(|t| (t.1, t.0));
    for (_, q, l, s) in slots {
        if !st.face_down[q][l][s] {
            continue;
        }
        let Some(t) = move_dest(st, to, dest, ctx, q, l, s) else {
            continue;
        };
        if t == (l, s) || !st.space_free(q, t.0, t.1) {
            continue;
        }
        let hand = st.face_down_hand[q][l][s];
        let seq = st.face_down_seq[q][l][s];
        st.clear_face_down(q, l, s);
        st.occupy_face_down(q, t.0, t.1, hand, seq);
        // Not a `moved` trigger (no revealed unit), but Moriarty counts it
        // as a card that moved this round. [A49] [game data 0.9.1]
        if !LEGACY_RULES_091A {
            st.any_moved_this_round = true;
        }
        check_fills(db, st, ctx.depth);
    }
}

fn move_unit(db: &CardDb, st: &mut State, p: usize, from: (usize, usize), to: (usize, usize), depth: u32) -> bool {
    if from == to || !st.space_free(p, to.0, to.1) {
        return false;
    }
    stamp_muted_if_stripped(db, st, p, from.0, from.1);
    let mut u = st.board[p][from.0][from.1].take().expect("unit to move");
    u.moved_this_round = true;
    let uid = u.uid;
    st.board[p][to.0][to.1] = Some(u);
    stamp_muted_if_stripped(db, st, p, to.0, to.1);
    st.moves_this_game[p] += 1;
    st.any_moved_this_round = true;
    fire_moved(db, st, uid, from, depth);
    check_fills(db, st, depth);
    true
}

fn swap_units(
    db: &CardDb,
    st: &mut State,
    p: usize,
    from: (usize, usize),
    to: (usize, usize),
    depth: u32,
    allow_face_down: bool,
) -> bool {
    if from == to {
        return false;
    }
    // Twister Toss may swap with a face-down planned ally; other moves cannot.
    // [A38] [game data 0.9.1; owner 2026-12-31]
    let dest_face_down =
        st.board[p][to.0][to.1].is_none() && st.face_down[p][to.0][to.1];
    if dest_face_down && !allow_face_down {
        return false;
    }
    stamp_muted_if_stripped(db, st, p, from.0, from.1);
    stamp_muted_if_stripped(db, st, p, to.0, to.1);
    let a = st.board[p][from.0][from.1].take();
    let b = st.board[p][to.0][to.1].take();
    let Some(mut ua) = a else { return false };
    ua.moved_this_round = true;
    let uid_a = ua.uid;
    if let Some(mut ub) = b {
        ub.moved_this_round = true;
        let uid_b = ub.uid;
        st.board[p][from.0][from.1] = Some(ub);
        st.board[p][to.0][to.1] = Some(ua);
        stamp_muted_if_stripped(db, st, p, from.0, from.1);
        stamp_muted_if_stripped(db, st, p, to.0, to.1);
        st.moves_this_game[p] += 2;
        st.any_moved_this_round = true;
        fire_moved(db, st, uid_a, from, depth);
        fire_moved(db, st, uid_b, to, depth);
        check_fills(db, st, depth);
    } else {
        st.board[p][to.0][to.1] = Some(ua);
        stamp_muted_if_stripped(db, st, p, to.0, to.1);
        if dest_face_down {
            let hand = st.face_down_hand[p][to.0][to.1];
            let seq = st.face_down_seq[p][to.0][to.1];
            st.clear_face_down(p, to.0, to.1);
            st.occupy_face_down(p, from.0, from.1, hand, seq);
        }
        st.moves_this_game[p] += 1;
        st.any_moved_this_round = true;
        fire_moved(db, st, uid_a, from, depth);
        check_fills(db, st, depth);
    }
    true
}

fn end_round(db: &CardDb, st: &mut State) {
    for p in 0..2 {
        // Fallback: a Temporary card can still enter hand after the pre-combat
        // discard (after-combat addToHand with temporary). Those never saw the
        // 5.5 discard window, so drop them here without going through discard_card.
        st.players[p].hand.retain(|h| {
            if h.temporary {
                record_discard(db, p, h.card);
                false
            } else {
                true
            }
        });
        let live: Vec<Uid> = st.players[p].hand.iter().map(|h| h.uid).collect();
        st.known_hand[p].retain(|(u, _)| live.contains(u));
        st.players[p].emblems.retain(|e| !e.until_end_of_round);
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if let Some(u) = st.board[p][l][s].as_mut() {
                    u.power = (u.power - u.eor_power).max(0);
                    u.health -= u.eor_health;
                    if u.eor_grant.first_strike {
                        u.traits.first_strike = false;
                    }
                    if u.eor_grant.double_attack {
                        u.traits.double_attack = false;
                    }
                    if u.eor_grant.trample {
                        u.traits.trample = false;
                    }
                    if u.eor_grant.deathtouch {
                        u.traits.deathtouch = false;
                    }
                    if u.eor_grant.defender {
                        u.traits.defender = false;
                    }
                    if u.eor_grant.shield {
                        u.traits.shield = false;
                    }
                    if u.eor_grant.rebirth {
                        u.traits.rebirth = false;
                    }
                    if u.eor_grant.movable {
                        u.traits.movable = false;
                    }
                    if u.eor_grant.stun {
                        u.traits.stun = false;
                    }
                    if u.eor_grant.temporary {
                        u.traits.temporary = false;
                    }
                    if u.eor_grant.snipe.is_some() {
                        u.traits.snipe = None;
                    }
                    u.eor_power = 0;
                    u.eor_health = 0;
                    u.eor_grant = Traits::default();
                }
            }
        }
    }
    settle(db, st);
    st.priority ^= 1;
    if st.is_over() {
        st.phase = Phase::Over;
        return;
    }
    begin_round(db, st);
}

// ---------------------------------------------------------------- cards in hand

fn draw(db: &CardDb, st: &mut State, p: usize) {
    let _ = draw_from(db, st, p, p, None, None, None, 0);
}

fn draw_from(
    db: &CardDb,
    st: &mut State,
    hand_player: usize,
    deck_player: usize,
    filter: Option<&Filter>,
    pick: Option<&str>,
    set_cost: Option<u32>,
    depth: u32,
) -> Option<Uid> {
    if st.players[deck_player].deck.is_empty() {
        if filter.is_none() && hand_player == deck_player {
            st.players[hand_player].fatigue += 1;
            let n = st.players[hand_player].fatigue;
            let src = DamageSrc { player: None, uid: None, kind: DamageKind::Fatigue, deathtouch: false };
            for l in 0..LOCATIONS {
                damage_barrier(db, st, hand_player, l, n, src, depth);
            }
            check_outcome(st);
        }
        return None;
    }
    pad_deck(st, deck_player);
    let idxs: Vec<usize> = st.players[deck_player]
        .deck
        .iter()
        .enumerate()
        .filter(|(_, &c)| filter.map_or(true, |f| card_filter(db, c, f)))
        .map(|(i, _)| i)
        .collect();
    if idxs.is_empty() {
        return None;
    }
    let i = if pick == Some("highestCost") {
        let best = idxs.iter().map(|&i| db.card(st.players[deck_player].deck[i]).cost).max().unwrap();
        let ties: Vec<usize> = idxs.into_iter().filter(|&i| db.card(st.players[deck_player].deck[i]).cost == best).collect();
        ties[st.rng.below(ties.len())]
    } else if !LEGACY_RULES_091A && filter.is_none() {
        top_draw_index(db, st, deck_player)
    } else if !LEGACY_RULES_091A
        && !draw_filter_is_search(filter, pick)
        && known_first_char_index(db, st, deck_player).is_some_and(|m| idxs.contains(&m))
    {
        // "Draw a character" from the top: the marked card is first.
        known_first_char_index(db, st, deck_player).unwrap()
    } else {
        idxs[st.rng.below(idxs.len())]
    };
    let (card, (pd, hd), muted) = take_deck_swap(st, deck_player, i);
    // wouldBeDrawn (Pumpkin): burn instead of drawing, then run the ability.
    let burn = db.card(card).abilities.iter().any(|a| {
        matches!(a, Ability::Triggered { on: Trigger::WouldBeDrawn, zone: Some(Zone::Deck), .. })
    });
    if burn {
        let mut ctx = Ctx::new(deck_player, card);
        ctx.listen_zone = Zone::Deck;
        ctx.depth = depth + 1;
        for (ai, ab) in db.card(card).abilities.iter().enumerate() {
            if let Ability::Triggered { on: Trigger::WouldBeDrawn, effects, cond, first_only, once_per_round, zone: Some(Zone::Deck), .. } = ab {
                ctx.ability_index = ai as u16;
                run_triggered(db, st, effects.as_slice(), cond.as_ref(), *first_only, *once_per_round, false, &mut ctx);
            }
        }
        return None;
    }
    let delta = set_cost.map(|c| c as i32 - db.card(card).cost).unwrap_or(0);
    let uid = add_to_hand(db, st, hand_player, card, delta, false, muted, depth);
    if let Some(uid) = uid {
        if pd != 0 || hd != 0 {
            add_hand_delta(st, uid, pd, hd);
        }
    }
    uid
}

/// Returns the new hand uid, or None when the hand was full (the card vanishes).
fn add_to_hand(
    db: &CardDb,
    st: &mut State,
    p: usize,
    card: CardId,
    cost_delta: i32,
    temporary: bool,
    muted: bool,
    depth: u32,
) -> Option<Uid> {
    if st.players[p].hand.len() >= HAND_LIMIT {
        return None;
    }
    let uid = st.alloc_uid();
    st.players[p].hand.push(HandCard { uid, card, cost_delta, temporary, discard_before_combat: None, muted, paid_cost: 0 });
    fire_field_listeners(db, st, |t| matches!(t, Trigger::EntersHand { .. }), p, None, None, None, depth, false, None, None);
    Some(uid)
}

// ---------------------------------------------------------------- triggers

fn subj_side_scope_filter(
    on: &Trigger,
) -> Option<(Option<Side>, Option<Scope>, Option<&Filter>, Option<&str>)> {
    match on {
        Trigger::Played { side, scope, filter, player }
        | Trigger::SpellPlayed { side, scope, filter, player }
        | Trigger::Discard { side, scope, filter, player }
        | Trigger::BarrierDamaged { side, scope, filter, player }
        | Trigger::Healed { side, scope, filter, player }
        | Trigger::FirstDiscardEachRound { side, scope, filter, player }
        | Trigger::Filled { side, scope, filter, player } => {
            Some((*side, *scope, filter.as_ref(), player.as_deref()))
        }
        Trigger::EntersPlay { side, scope, filter } | Trigger::Summoned { side, scope, filter } => {
            Some((*side, *scope, filter.as_ref(), None))
        }
        Trigger::EntersHand { player } => Some((None, None, None, player.as_deref())),
        Trigger::SurvivedDamage { side, scope, filter, player }
        | Trigger::Moved { side, scope, filter, player }
        | Trigger::ReturnedToHand { side, scope, filter, player } => {
            Some((*side, *scope, filter.as_ref(), player.as_deref()))
        }
        _ => None,
    }
}

fn trigger_own_only(on: &Trigger) -> bool {
    match on {
        Trigger::SurvivedDamage { side, scope, filter, player }
        | Trigger::Moved { side, scope, filter, player } => {
            side.is_none() && scope.is_none() && filter.is_none() && player.is_none()
        }
        _ => false,
    }
}

fn player_ok(listener: usize, actor: usize, player: Option<&str>, side: Option<Side>) -> bool {
    if let Some(pl) = player {
        return match pl {
            "self" => actor == listener,
            "opponent" => actor != listener,
            "both" => true,
            _ => true,
        };
    }
    match side.unwrap_or(Side::Any) {
        Side::Ally => actor == listener,
        Side::Enemy => actor != listener,
        Side::Any => true,
    }
}

fn scope_ok(scope: Option<Scope>, event_loc: Option<usize>, listener_loc: Option<usize>) -> bool {
    match (scope.unwrap_or(Scope::Everywhere), event_loc, listener_loc) {
        (Scope::Here, Some(a), Some(b)) => a == b,
        (Scope::OtherLocations, Some(a), Some(b)) => a != b,
        (Scope::Here, _, None) => false,
        _ => true,
    }
}

fn ability_gates(st: &mut State, ctx: &Ctx, first_only: bool, once_per_round: bool, loc_global: bool) -> bool {
    if once_per_round {
        if let Some(uid) = ctx.self_uid {
            if st.once_per_round.iter().any(|&(u, i)| u == uid && i == ctx.ability_index) {
                return false;
            }
        } else if let Some(l) = ctx.loc {
            let key = 10_000 + l as Uid;
            if st.once_per_round.iter().any(|&(u, i)| u == key && i == ctx.ability_index) {
                return false;
            }
        }
    }
    if first_only {
        if let Some(l) = ctx.loc {
            if ctx.self_uid.is_none() {
                let bits = st.loc_first_only[l];
                if loc_global {
                    if bits != 0 {
                        return false;
                    }
                } else if bits & (1 << ctx.player) != 0 {
                    return false;
                }
            } else if let Some(uid) = ctx.self_uid {
                if st.first_only_fired.iter().any(|&(u, i)| u == uid && i == ctx.ability_index) {
                    return false;
                }
            }
        } else if let Some(uid) = ctx.self_uid {
            if st.first_only_fired.iter().any(|&(u, i)| u == uid && i == ctx.ability_index) {
                return false;
            }
        }
    }
    true
}

fn mark_ability_fired(st: &mut State, ctx: &Ctx, first_only: bool, once_per_round: bool, loc_global: bool) {
    if once_per_round {
        if let Some(uid) = ctx.self_uid {
            st.once_per_round.push((uid, ctx.ability_index));
        } else if let Some(l) = ctx.loc {
            st.once_per_round.push((10_000 + l as Uid, ctx.ability_index));
        }
    }
    if first_only {
        if let Some(l) = ctx.loc {
            if ctx.self_uid.is_none() {
                if loc_global {
                    st.loc_first_only[l] = 0x80;
                } else {
                    st.loc_first_only[l] |= 1 << ctx.player;
                }
            } else if let Some(uid) = ctx.self_uid {
                st.first_only_fired.push((uid, ctx.ability_index));
            }
        } else if let Some(uid) = ctx.self_uid {
            st.first_only_fired.push((uid, ctx.ability_index));
        }
    }
}

/// Spend one slot of the per-round trigger budget. False once the round is
/// exhausted: the calling effect finishes, but no further triggers fire.
fn consume_trigger_budget(st: &mut State) -> bool {
    if st.triggers.remaining == 0 {
        return false;
    }
    st.triggers.remaining -= 1;
    st.triggers.fired = st.triggers.fired.saturating_add(1);
    if st.triggers.remaining == 0 {
        st.triggers.hits = st.triggers.hits.saturating_add(1);
    }
    true
}

fn run_triggered(
    db: &CardDb,
    st: &mut State,
    effects: &[Effect],
    cond: Option<&Condition>,
    first_only: bool,
    once_per_round: bool,
    loc_global: bool,
    ctx: &mut Ctx,
) {
    if !ability_gates(st, ctx, first_only, once_per_round, loc_global) {
        return;
    }
    if let Some(c) = cond {
        if !cond_ok(db, st, c, ctx) {
            return;
        }
    }
    if !consume_trigger_budget(st) {
        return;
    }
    mark_ability_fired(st, ctx, first_only, once_per_round, loc_global);
    run(db, st, effects, ctx);
}

/// A played or `reveal:true` summoned character's On Reveal. Suppression
/// (Morgiana), muted units, Mirror Dimension repeats, and A69 (`revealing`)
/// all live in `run_own_trigger`; callers must not duplicate them.
fn run_own_reveal(db: &CardDb, st: &mut State, uid: Uid, ctx: &mut Ctx) {
    run_own_trigger(db, st, uid, |t| matches!(t, Trigger::Reveal), ctx);
}

fn ctx_pos(ctx: &Ctx, uid: Uid) -> Option<(usize, usize, usize)> {
    if ctx.self_uid != Some(uid) {
        return None;
    }
    Some((ctx.player, ctx.loc?, ctx.space?))
}

fn run_own_trigger(db: &CardDb, st: &mut State, uid: Uid, want: impl Fn(&Trigger) -> bool, ctx: &mut Ctx) {
    let Some((p, l, s)) = st.find_uid_hint(uid, ctx_pos(ctx, uid)) else { return };
    if unit_silenced(db, st, p, l, s) {
        return;
    }
    let card = st.board[p][l][s].as_ref().unwrap().card;
    if db.card(card).abilities.is_empty() {
        return;
    }
    // While this unit's own On Reveal resolves, other sources' auras do not
    // apply to it. Nested triggers restore the previous marker.
    let prev = st.revealing;
    if want(&Trigger::Reveal) {
        st.revealing = Some(uid);
    }
    run_own_trigger_body(db, st, uid, card, want, ctx);
    st.revealing = prev;
}

fn run_own_trigger_body(
    db: &CardDb,
    st: &mut State,
    uid: Uid,
    card: CardId,
    want: impl Fn(&Trigger) -> bool,
    ctx: &mut Ctx,
) {
    let extras = if db.card(card).abilities.iter().any(|a| {
        matches!(a, Ability::Triggered { on: Trigger::Reveal, zone: None | Some(Zone::Field), .. } if want(&Trigger::Reveal))
    }) {
        let Some((p, l, _)) = st.find_uid_hint(uid, ctx_pos(ctx, uid)) else { return };
        if trigger_suppressed(db, st, p, l, &Trigger::Reveal) {
            0
        } else {
            repeat_extras(db, st, "reveal", p, l)
        }
    } else {
        0
    };
    // Repeats run the whole On Reveal again with the original chosen targets
    // and spaces. Pick::Chosen / chosenSpace consume `ctx.targets`. [game data 0.9.1]
    let saved_targets = ctx.targets.clone();
    let saved_choices = ctx.choices.clone();
    let mut ran_reveal = false;
    for (i, ab) in db.card(card).abilities.iter().enumerate() {
        if let Ability::Triggered { on, effects, cond, zone, first_only, once_per_round, .. } = ab {
            if matches!(zone, None | Some(Zone::Field)) && want(on) {
                let Some((p, l, s)) = st.find_uid_hint(uid, ctx_pos(ctx, uid)) else { return };
                if trigger_suppressed(db, st, p, l, on) {
                    continue;
                }
                // Eeyore +3 only if he survives. Other `damaged` triggers still
                // fire on lethal (A21). [game data 0.9.1]
                if !LEGACY_RULES_091A
                    && matches!(on, Trigger::Damaged)
                    && db.card(card).id == "eeyore"
                    && unit_remaining(db, st, p, l, s) <= 0
                {
                    continue;
                }
                ctx.player = p;
                ctx.card = card;
                ctx.self_uid = Some(uid);
                ctx.loc = Some(l);
                ctx.space = Some(s);
                ctx.listen_zone = Zone::Field;
                ctx.ability_index = i as u16;
                run_triggered(db, st, effects.as_slice(), cond.as_ref(), *first_only, *once_per_round, false, ctx);
                if matches!(on, Trigger::Reveal) {
                    ran_reveal = true;
                }
            }
        }
    }
    if ran_reveal && extras > 0 {
        for _ in 0..extras {
            if !LEGACY_RULES_091A {
                ctx.targets = saved_targets.clone();
                ctx.choices = saved_choices.clone();
            }
            let Some((p, l, s)) = st.find_uid_hint(uid, ctx_pos(ctx, uid)) else { return };
            if unit_silenced(db, st, p, l, s) || trigger_suppressed(db, st, p, l, &Trigger::Reveal) {
                break;
            }
            for (i, ab) in db.card(card).abilities.iter().enumerate() {
                if let Ability::Triggered { on: Trigger::Reveal, effects, cond, zone: None | Some(Zone::Field), .. } = ab {
                    let Some((p, l, s)) = st.find_uid_hint(uid, ctx_pos(ctx, uid)) else { return };
                    ctx.player = p;
                    ctx.card = card;
                    ctx.self_uid = Some(uid);
                    ctx.loc = Some(l);
                    ctx.space = Some(s);
                    ctx.listen_zone = Zone::Field;
                    ctx.ability_index = i as u16;
                    if let Some(c) = cond {
                        if !cond_ok(db, st, c, ctx) {
                            continue;
                        }
                    }
                    if !consume_trigger_budget(st) {
                        return;
                    }
                    run(db, st, effects.as_slice(), ctx);
                }
            }
        }
    }
}

fn fire_own(db: &CardDb, st: &mut State, uid: Uid, want: fn(&Trigger) -> bool, depth: u32) {
    if depth > MAX_DEPTH {
        return;
    }
    let Some((p, l, s)) = st.find_uid(uid) else { return };
    let mut ctx = unit_ctx(st, p, l, s, uid);
    ctx.depth = depth + 1;
    run_own_trigger(db, st, uid, want, &mut ctx);
}

fn trigger_matches_unit(
    db: &CardDb,
    st: &State,
    on: &Trigger,
    want: impl Fn(&Trigger) -> bool,
    listener: usize,
    listener_loc: Option<usize>,
    actor: usize,
    event_loc: Option<usize>,
    subject: Option<&Unit>,
    subject_card: Option<CardId>,
    listener_uid: Option<Uid>,
    event_from: Option<(usize, usize)>,
    subject_uid: Option<Uid>,
) -> bool {
    if !want(on) {
        return false;
    }
    if trigger_own_only(on) {
        return listener_uid.is_some() && listener_uid == subject_uid;
    }
    if let Some((side, scope, filter, player)) = subj_side_scope_filter(on) {
        if !player_ok(listener, actor, player, side) {
            return false;
        }
        if !scope_ok(scope, event_loc, listener_loc) {
            return false;
        }
        if filter.as_ref().is_some_and(|f| f.changed_location == Some(true)) {
            match (event_from, event_loc) {
                (Some((from_l, _)), Some(to_l)) if from_l != to_l => {}
                _ => return false,
            }
        }
        if let Some(u) = subject {
            if !matches_filter(db, st, u, filter, listener_uid) {
                return false;
            }
        } else if let Some(c) = subject_card {
            if let Some(f) = filter {
                if !card_filter(db, c, f) {
                    return false;
                }
            }
        } else if let Some(f) = filter {
            if f.kind.as_deref() == Some("character") || f.kind.as_deref() == Some("unit") {
                return false;
            }
        }
    }
    true
}

fn fire_one_unit_at(
    db: &CardDb,
    st: &mut State,
    p: usize,
    l: usize,
    s: usize,
    uid: Uid,
    want: &impl Fn(&Trigger) -> bool,
    actor: usize,
    event_loc: Option<usize>,
    subject_uid: Option<Uid>,
    subject: Option<&Unit>,
    subject_card: Option<CardId>,
    depth: u32,
    event_from: Option<(usize, usize)>,
) {
    let Some(u) = st.board[p][l][s].as_ref() else { return };
    if u.uid != uid {
        return;
    }
    let card = u.card;
    if !db.card(card).has_triggered {
        return;
    }
    if unit_silenced(db, st, p, l, s) {
        return;
    }
    for (i, ab) in db.card(card).abilities.iter().enumerate() {
        if let Ability::Triggered { on, effects, cond, zone, first_only, once_per_round, .. } = ab {
            if !matches!(zone, None | Some(Zone::Field)) {
                continue;
            }
            if trigger_suppressed(db, st, p, l, on) {
                continue;
            }
            if trigger_matches_unit(
                db,
                st,
                on,
                want,
                p,
                Some(l),
                actor,
                event_loc,
                subject,
                subject_card,
                Some(uid),
                event_from,
                subject_uid,
            ) {
                let Some((p, l, s)) = st.find_uid(uid) else { return };
                let mut ctx = unit_ctx(st, p, l, s, uid);
                ctx.depth = depth + 1;
                ctx.subject = subject_uid;
                ctx.subject_card = subject_card.or_else(|| subject.map(|u| u.card));
                ctx.ability_index = i as u16;
                if let Some((fl, fs)) = event_from {
                    ctx.prev_loc = Some(fl);
                    ctx.prev_space = Some(fs);
                }
                let once = *once_per_round
                    || (!LEGACY_RULES_091A
                        && matches!(on, Trigger::FirstDiscardEachRound { .. }));
                run_triggered(db, st, effects.as_slice(), cond.as_ref(), *first_only, once, false, &mut ctx);
            }
        }
    }
}

fn fire_field_listeners(
    db: &CardDb,
    st: &mut State,
    want: impl Fn(&Trigger) -> bool,
    actor: usize,
    event_loc: Option<usize>,
    subject_uid: Option<Uid>,
    subject_card: Option<CardId>,
    depth: u32,
    skip_subject: bool,
    event_from: Option<(usize, usize)>,
    only_uids: Option<&[Uid]>,
) {
    if depth > MAX_DEPTH {
        return;
    }
    let subject = subject_uid.and_then(|u| st.find_uid(u)).and_then(|(p, l, s)| st.board[p][l][s].clone());
    let subject_card = subject_card.or_else(|| subject.as_ref().map(|u| u.card));
    // A17: event card first, then the acting player's others L→R, then the opponent's.
    if !skip_subject {
        if let Some(uid) = subject_uid {
            if let Some((p, l, s)) = st.find_uid(uid) {
                fire_one_unit_at(
                    db, st, p, l, s, uid, &want, actor, event_loc, subject_uid, subject.as_ref(), subject_card, depth,
                    event_from,
                );
            }
        }
    }
    for p in [actor, 1 - actor] {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                let Some(u) = st.board[p][l][s].as_ref() else { continue };
                let uid = u.uid;
                if Some(uid) == subject_uid {
                    continue;
                }
                if only_uids.is_some_and(|a| !a.contains(&uid)) {
                    continue;
                }
                if !db.card(u.card).has_triggered {
                    continue;
                }
                fire_one_unit_at(
                    db, st, p, l, s, uid, &want, actor, event_loc, subject_uid, subject.as_ref(), subject_card, depth,
                    event_from,
                );
            }
        }
    }
}

fn fire_zone_listeners(
    db: &CardDb,
    st: &mut State,
    zone: Zone,
    want: impl Fn(&Trigger) -> bool,
    actor: usize,
    event_loc: Option<usize>,
    subject_card: Option<CardId>,
    depth: u32,
) {
    if depth > MAX_DEPTH {
        return;
    }
    let order = [st.priority as usize, 1 - st.priority as usize];
    for p in order {
        match zone {
            Zone::Graveyard => {
                let n = st.players[p].graveyard.len();
                if n == 0 {
                    continue;
                }
                for gi in 0..n {
                    if gi >= st.players[p].graveyard.len() {
                        break;
                    }
                    let card = st.players[p].graveyard[gi];
                    for (i, ab) in db.card(card).abilities.iter().enumerate() {
                        if let Ability::Triggered { on, effects, cond, zone: Some(Zone::Graveyard), first_only, once_per_round, .. } = ab {
                            if want(on) {
                                if let Some((side, _, _, player)) = subj_side_scope_filter(on) {
                                    if !player_ok(p, actor, player, side) {
                                        continue;
                                    }
                                }
                                let mut ctx = Ctx::new(p, card);
                                ctx.depth = depth + 1;
                                ctx.listen_zone = Zone::Graveyard;
                                ctx.ability_index = i as u16;
                                ctx.subject_card = subject_card;
                                ctx.loc = event_loc;
                                run_triggered(db, st, effects.as_slice(), cond.as_ref(), *first_only, *once_per_round, false, &mut ctx);
                            }
                        }
                    }
                }
            }
            Zone::Hand => {
                let uids: Vec<Uid> = st.players[p].hand.iter().map(|h| h.uid).collect();
                for uid in uids {
                    let Some(h) = st.players[p].hand.iter().find(|h| h.uid == uid) else { continue };
                    let card = h.card;
                    for (i, ab) in db.card(card).abilities.iter().enumerate() {
                        if let Ability::Triggered { on, effects, cond, zone: Some(Zone::Hand), first_only, once_per_round, .. } = ab {
                            if want(on) {
                                let mut ctx = Ctx::new(p, card);
                                ctx.self_uid = Some(uid);
                                ctx.depth = depth + 1;
                                ctx.listen_zone = Zone::Hand;
                                ctx.ability_index = i as u16;
                                ctx.subject_card = subject_card;
                                run_triggered(db, st, effects.as_slice(), cond.as_ref(), *first_only, *once_per_round, false, &mut ctx);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn fire_location_event(
    db: &CardDb,
    st: &mut State,
    l: usize,
    want: impl Fn(&Trigger) -> bool,
    subject_uid: Option<Uid>,
    subject_card: Option<CardId>,
    actor: usize,
    depth: u32,
) {
    if depth > MAX_DEPTH || !loc_live(st, l) {
        return;
    }
    let id = st.locations[l].id;
    let subject = subject_uid.and_then(|u| st.find_uid(u)).and_then(|(p, loc, s)| st.board[p][loc][s].clone());
    for (i, ab) in db.location_abilities(id).iter().enumerate() {
        if let Ability::Triggered { on, effects, cond, first_only, once_per_round, .. } = ab {
            if !want(&on) {
                continue;
            }
            // `filled` + `firstOnly` is owned by `check_fills` (once per game,
            // both sides on a same-checkpoint tie). Skip the per-event gate.
            let is_filled = matches!(&on, Trigger::Filled { .. });
            if let Some((side, scope, filter, player)) = subj_side_scope_filter(&on) {
                // `actor` is the event owner; `side` is relative to the location's
                // "you" (the acting player). Filter the event subject when present.
                let subject_owner = subject.as_ref().map(|u| u.owner as usize).unwrap_or(actor);
                if !player_ok(actor, subject_owner, player, side) {
                    continue;
                }
                if !scope_ok(scope, Some(l), Some(l)) {
                    continue;
                }
                if let Some(u) = subject.as_ref() {
                    if !matches_filter(db, st, u, filter, None) {
                        continue;
                    }
                }
            }
            let mut ctx = Ctx::new(actor, 0);
            ctx.loc = Some(l);
            ctx.depth = depth + 1;
            ctx.subject = subject_uid;
            ctx.subject_card = subject_card.or_else(|| subject.as_ref().map(|u| u.card));
            ctx.ability_index = i as u16;
            run_triggered(
                db,
                st,
                effects.as_slice(),
                cond.as_ref(),
                if is_filled { false } else { *first_only },
                *once_per_round,
                false,
                &mut ctx,
            );
        }
    }
}

fn fire_enters_play(db: &CardDb, st: &mut State, entered: Uid, depth: u32) {
    let Some((ep, el, _)) = st.find_uid(entered) else { return };
    fire_field_listeners(db, st, |t| matches!(t, Trigger::EntersPlay { .. }), ep, Some(el), Some(entered), None, depth, false, None, None);
    fire_location_event(db, st, el, |t| matches!(t, Trigger::EntersPlay { .. }), Some(entered), None, ep, depth);
}

fn board_unit_uids(st: &State) -> Vec<Uid> {
    let mut v = Vec::new();
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if let Some(u) = &st.board[p][l][s] {
                    v.push(u.uid);
                }
            }
        }
    }
    v
}

fn fire_summoned(db: &CardDb, st: &mut State, entered: Uid, depth: u32, skip_garden: bool) {
    let Some((ep, el, _)) = st.find_uid(entered) else { return };
    fire_field_listeners(db, st, |t| matches!(t, Trigger::Summoned { .. }), ep, Some(el), Some(entered), None, depth, false, None, None);
    // Reflecting Pool / Cloning Lab copies get no Royal Rose Garden bonus.
    // [game data 0.9.1]
    if skip_garden && db.location(st.locations[el].id).id == "loc-royal-rose-garden" {
        return;
    }
    fire_location_event(db, st, el, |t| matches!(t, Trigger::Summoned { .. }), Some(entered), None, ep, depth);
}

fn fire_played(db: &CardDb, st: &mut State, uid: Uid, p: usize, l: usize) {
    let card = st.find_uid(uid).and_then(|(a, b, c)| st.board[a][b][c].as_ref().map(|u| u.card));
    fire_field_listeners(db, st, |t| matches!(t, Trigger::Played { .. }), p, Some(l), Some(uid), None, 0, false, None, None);
    fire_location_event(db, st, l, |t| matches!(t, Trigger::Played { .. }), Some(uid), card, p, 0);
}

fn fire_spell_played(db: &CardDb, st: &mut State, p: usize, card: CardId, witnesses: Option<&[Uid]>) {
    fire_field_listeners(db, st, |t| matches!(t, Trigger::SpellPlayed { .. }), p, None, None, Some(card), 0, false, None, witnesses);
    for l in 0..LOCATIONS {
        fire_location_event(db, st, l, |t| matches!(t, Trigger::SpellPlayed { .. }), None, Some(card), p, 0);
    }
}

fn location_has_filled(db: &CardDb, st: &State, l: usize) -> bool {
    db.location_abilities(st.locations[l].id).iter().any(|ab| {
        matches!(ab, Ability::Triggered { on: Trigger::Filled { .. }, .. })
    })
}

fn filled_is_first_only(db: &CardDb, st: &State, l: usize) -> bool {
    db.location_abilities(st.locations[l].id).iter().any(|ab| {
        matches!(ab, Ability::Triggered { on: Trigger::Filled { .. }, first_only: true, .. })
    })
}

/// After any occupation that can fill a side (play, summon, rebirth, token,
/// planned Move, effect move, face-down marks): fire `filled` for every live
/// location whose ability has not yet fired. Same check-point + both sides
/// filled = both fire, priority first. `firstOnly` is once per game except
/// that tie. Face-down planned characters count (A38).
fn check_fills(db: &CardDb, st: &mut State, depth: u32) {
    if depth > MAX_DEPTH {
        return;
    }
    let order = [st.priority as usize, 1 - st.priority as usize];
    for l in 0..LOCATIONS {
        if !loc_live(st, l) || !location_has_filled(db, st, l) {
            continue;
        }
        let first_only = filled_is_first_only(db, st, l);
        if first_only && st.loc_first_only[l] & 0x80 != 0 {
            continue;
        }
        let prio_filled = st.empty_spaces(order[0], l).is_empty();
        let other_filled = st.empty_spaces(order[1], l).is_empty();
        if !prio_filled && !other_filled {
            continue;
        }
        if first_only {
            st.loc_first_only[l] = 0x80;
        }
        if prio_filled && other_filled {
            fire_location_event(db, st, l, |t| matches!(t, Trigger::Filled { .. }), None, None, order[0], depth);
            fire_location_event(db, st, l, |t| matches!(t, Trigger::Filled { .. }), None, None, order[1], depth);
        } else if prio_filled {
            fire_location_event(db, st, l, |t| matches!(t, Trigger::Filled { .. }), None, None, order[0], depth);
        } else {
            fire_location_event(db, st, l, |t| matches!(t, Trigger::Filled { .. }), None, None, order[1], depth);
        }
    }
}

fn fire_filled(db: &CardDb, st: &mut State, _p: usize, _l: usize, depth: u32) {
    check_fills(db, st, depth);
}

fn discard_matching_hand(
    db: &CardDb,
    st: &mut State,
    order: &[usize; 2],
    pred: impl Fn(&HandCard) -> bool,
) {
    for &p in order {
        let (gone, keep): (Vec<HandCard>, Vec<HandCard>) =
            std::mem::take(&mut st.players[p].hand)
                .into_iter()
                .partition(&pred);
        st.players[p].hand = keep;
        for h in gone {
            discard_card(db, st, p, h, true, 0);
        }
    }
}

fn fire_before_combat(db: &CardDb, st: &mut State) {
    let order = [st.priority as usize, 1 - st.priority as usize];
    for p in order {
        for (uid, _, _) in units_of(st, p) {
            fire_own(db, st, uid, |t| matches!(t, Trigger::BeforeCombat), 0);
        }
        for l in 0..LOCATIONS {
            fire_location_event(db, st, l, |t| matches!(t, Trigger::BeforeCombat), None, None, p, 0);
        }
    }
    settle(db, st);
}

fn fire_healed(db: &CardDb, st: &mut State, owner: usize, loc: usize, subject: Option<Uid>, depth: u32) {
    fire_field_listeners(db, st, |t| matches!(t, Trigger::Healed { .. }), owner, Some(loc), subject, None, depth, false, None, None);
    fire_location_event(db, st, loc, |t| matches!(t, Trigger::Healed { .. }), subject, None, owner, depth);
}

fn fire_this_gy_card(
    db: &CardDb,
    st: &mut State,
    p: usize,
    card: CardId,
    want: impl Fn(&Trigger) -> bool,
    event_loc: Option<usize>,
    depth: u32,
) {
    if depth > MAX_DEPTH {
        return;
    }
    for (i, ab) in db.card(card).abilities.iter().enumerate() {
        if let Ability::Triggered { on, effects, cond, zone: Some(Zone::Graveyard), first_only, once_per_round, .. } = ab {
            if want(on) {
                let mut ctx = Ctx::new(p, card);
                ctx.depth = depth + 1;
                ctx.listen_zone = Zone::Graveyard;
                ctx.ability_index = i as u16;
                ctx.loc = event_loc;
                run_triggered(db, st, effects.as_slice(), cond.as_ref(), *first_only, *once_per_round, false, &mut ctx);
            }
        }
    }
}

fn fire_discard_triggers(db: &CardDb, st: &mut State, p: usize, card: CardId, depth: u32) {
    let first = st.discarded_this_round == 0;
    st.discarded_this_round |= 1 << p;
    st.times_discarded_this_game[p] += 1;
    fire_field_listeners(db, st, |t| matches!(t, Trigger::Discard { .. }), p, None, None, Some(card), depth, false, None, None);
    fire_zone_listeners(db, st, Zone::Graveyard, |t| matches!(t, Trigger::Discard { .. }), p, None, Some(card), depth);
    fire_this_gy_card(db, st, p, card, |t| matches!(t, Trigger::Discarded | Trigger::DeathOrDiscarded), None, depth);
    if LEGACY_RULES_091A {
        if first {
            fire_field_listeners(db, st, |t| matches!(t, Trigger::FirstDiscardEachRound { .. }), p, None, None, Some(card), depth, false, None, None);
        }
    } else {
        fire_field_listeners(db, st, |t| matches!(t, Trigger::FirstDiscardEachRound { .. }), p, None, None, Some(card), depth, false, None, None);
    }
}

fn pad_gy(st: &mut State, p: usize) {
    let n = st.players[p].graveyard.len();
    while st.gy_delta[p].len() < n {
        st.gy_delta[p].push((0, 0));
    }
    while st.gy_muted[p].len() < n {
        st.gy_muted[p].push(false);
    }
    st.gy_delta[p].truncate(n);
    st.gy_muted[p].truncate(n);
}

fn pad_deck(st: &mut State, p: usize) {
    let n = st.players[p].deck.len();
    while st.deck_delta[p].len() < n {
        st.deck_delta[p].push((0, 0));
    }
    while st.deck_muted[p].len() < n {
        st.deck_muted[p].push(false);
    }
    st.deck_delta[p].truncate(n);
    st.deck_muted[p].truncate(n);
}

fn is_deck_character(db: &CardDb, card: CardId) -> bool {
    db.card(card).kind == Kind::Unit
}

fn known_first_char_index(db: &CardDb, st: &State, p: usize) -> Option<usize> {
    if LEGACY_RULES_091A {
        return None;
    }
    let i = st.known_first_char[p]? as usize;
    if i < st.players[p].deck.len() && is_deck_character(db, st.players[p].deck[i]) {
        Some(i)
    } else {
        None
    }
}

fn note_deck_swap_remove(st: &mut State, p: usize, i: usize, old_len: usize) {
    let Some(m) = st.known_first_char[p] else { return };
    let m = m as usize;
    if m == i {
        st.known_first_char[p] = None;
    } else if old_len > 0 && m == old_len - 1 {
        st.known_first_char[p] = Some(i as u16);
    }
}

fn note_deck_vec_remove(st: &mut State, p: usize, i: usize) {
    let Some(m) = st.known_first_char[p] else { return };
    let m = m as usize;
    if m == i {
        st.known_first_char[p] = None;
    } else if m > i {
        st.known_first_char[p] = Some((m - 1) as u16);
    }
}

fn take_deck_swap(st: &mut State, p: usize, i: usize) -> (CardId, (i32, i32), bool) {
    pad_deck(st, p);
    let old_len = st.players[p].deck.len();
    let card = st.players[p].deck.swap_remove(i);
    let delta = if i < st.deck_delta[p].len() {
        st.deck_delta[p].swap_remove(i)
    } else {
        (0, 0)
    };
    let muted = if i < st.deck_muted[p].len() {
        st.deck_muted[p].swap_remove(i)
    } else {
        false
    };
    st.forget_known_deck_card(p, card);
    note_deck_swap_remove(st, p, i, old_len);
    (card, delta, muted)
}

fn take_deck_remove(st: &mut State, p: usize, i: usize) -> (CardId, (i32, i32), bool) {
    pad_deck(st, p);
    let card = st.players[p].deck.remove(i);
    let delta = if i < st.deck_delta[p].len() {
        st.deck_delta[p].remove(i)
    } else {
        (0, 0)
    };
    let muted = if i < st.deck_muted[p].len() {
        st.deck_muted[p].remove(i)
    } else {
        false
    };
    st.forget_known_deck_card(p, card);
    note_deck_vec_remove(st, p, i);
    (card, delta, muted)
}

/// Draw index for an unfiltered top-of-deck draw. With a mark: probability
/// `c/n` the marked character, otherwise a uniform non-character. Without a
/// mark: `rng.below(n)` exactly as today. [A1] [game data 0.9.1]
fn top_draw_index(db: &CardDb, st: &mut State, p: usize) -> usize {
    let n = st.players[p].deck.len();
    let Some(m) = known_first_char_index(db, st, p) else {
        return st.rng.below(n);
    };
    let c = st.players[p]
        .deck
        .iter()
        .filter(|&&id| is_deck_character(db, id))
        .count();
    let r = st.rng.below(n);
    if r < c {
        return m;
    }
    let mut k = r - c;
    for (i, &id) in st.players[p].deck.iter().enumerate() {
        if !is_deck_character(db, id) {
            if k == 0 {
                return i;
            }
            k -= 1;
        }
    }
    m
}

fn deck_char_indices(db: &CardDb, st: &State, p: usize) -> Vec<usize> {
    st.players[p]
        .deck
        .iter()
        .enumerate()
        .filter(|(_, &c)| is_deck_character(db, c))
        .map(|(i, _)| i)
        .collect()
}

/// Put `buff` on a uniformly random character in `p`'s deck and mark it.
/// No RNG if the deck has no character. [A1] [game data 0.9.1]
pub fn place_known_first_char(
    st: &mut State,
    db: &CardDb,
    p: usize,
    rng: &mut Rng,
    buff: (i32, i32),
) {
    pad_deck(st, p);
    let chars = deck_char_indices(db, st, p);
    if chars.is_empty() {
        st.known_first_char[p] = None;
        return;
    }
    let i = chars[rng.below(chars.len())];
    st.known_first_char[p] = Some(i as u16);
    if i < st.deck_delta[p].len() {
        st.deck_delta[p][i] = buff;
    }
}

/// Re-sample which of `p`'s remaining characters is the known first, moving
/// that slot's delta. One `rng.below` only when a mark exists, so unmarked
/// RNG is unchanged. The bot sees some character on top and buffed, not which
/// one. [A1] [game data 0.9.1]
pub fn resample_own_known_first(
    st: &mut State,
    db: &CardDb,
    p: usize,
    rng: &mut Rng,
) {
    if LEGACY_RULES_091A {
        return;
    }
    let Some(i) = st.known_first_char[p] else {
        return;
    };
    let i = i as usize;
    pad_deck(st, p);
    let chars = deck_char_indices(db, st, p);
    if chars.is_empty() {
        st.known_first_char[p] = None;
        return;
    }
    let j = chars[rng.below(chars.len())];
    if i != j && i < st.players[p].deck.len() {
        let b = st.deck_delta[p].get(i).copied().unwrap_or((0, 0));
        if i < st.deck_delta[p].len() {
            st.deck_delta[p][i] = (0, 0);
        }
        if j < st.deck_delta[p].len() {
            st.deck_delta[p][j].0 += b.0;
            st.deck_delta[p][j].1 += b.1;
        }
    }
    st.known_first_char[p] = Some(j as u16);
}

/// Fisher–Yates the deck together with deltas, mutes, and the known-first
/// index. Same `rng.below` sequence as shuffling the card vec alone.
pub fn shuffle_deck_keeping_mark(st: &mut State, p: usize, rng: &mut Rng) {
    pad_deck(st, p);
    let n = st.players[p].deck.len();
    if n < 2 {
        return;
    }
    for i in 0..n - 1 {
        let j = i + rng.below(n - i);
        st.players[p].deck.swap(i, j);
        st.deck_delta[p].swap(i, j);
        st.deck_muted[p].swap(i, j);
        if let Some(m) = st.known_first_char[p] {
            let m = m as usize;
            if m == i {
                st.known_first_char[p] = Some(j as u16);
            } else if m == j {
                st.known_first_char[p] = Some(i as u16);
            }
        }
    }
}

/// Draw one card from `p`'s deck into `p`'s hand. Same path as the `draw` effect.
pub fn draw_one(db: &CardDb, st: &mut State, p: usize) -> Option<Uid> {
    draw_from(db, st, p, p, None, None, None, 0)
}

/// Search-style deck draws: keep their own uniform / highest-cost rule.
/// They do not mean "from the top", so another matching character may be
/// drawn even when a known first character exists. [A1] [game data 0.9.1]
fn draw_filter_is_search(filter: Option<&Filter>, pick: Option<&str>) -> bool {
    if pick == Some("highestCost") {
        return true;
    }
    let Some(f) = filter else {
        return false;
    };
    if matches!(f.kind.as_deref(), Some("character" | "unit"))
        && f.alignment.is_none()
        && f.cost_min.is_none()
        && f.cost_max.is_none()
        && f.cost_parity.is_none()
        && f.legendary.is_none()
        && f.name.is_none()
        && f.has_trait.is_none()
    {
        return false;
    }
    filter.is_some()
}

/// Steam v0.9.1: standing at a revealed Anti-Magic Vault. A character with
/// its own abilities is permanently muted (those stay gone after leaving).
/// A character without printed abilities gets no mute mark, so it can
/// receive keywords after leaving; grants received while here are wiped.
/// [A33] [game data 0.9.1; owner 2026-12-31]
fn stamp_muted_if_stripped(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize) {
    if !unit_silenced(db, st, p, l, s) {
        return;
    }
    let Some(u) = st.board[p][l][s].as_mut() else { return };
    if LEGACY_RULES_091A {
        u.muted = true;
        return;
    }
    strip_stored_keywords(db, u);
    if has_own_printed_abilities(db, u.card) {
        u.muted = true;
    }
}

fn stamp_location_mute(db: &CardDb, st: &mut State, l: usize) {
    for p in 0..2 {
        for s in 0..SPACES {
            stamp_muted_if_stripped(db, st, p, l, s);
        }
    }
}

fn push_gy(st: &mut State, p: usize, card: CardId, pd: i32, hd: i32, muted: bool) {
    st.players[p].graveyard.push(card);
    st.gy_delta[p].push((pd, hd));
    st.gy_muted[p].push(muted);
}

fn pop_gy(st: &mut State, p: usize) -> Option<(CardId, i32, i32, bool)> {
    pad_gy(st, p);
    let c = st.players[p].graveyard.pop()?;
    let d = st.gy_delta[p].pop().unwrap_or((0, 0));
    let muted = st.gy_muted[p].pop().unwrap_or(false);
    Some((c, d.0, d.1, muted))
}

fn take_gy_card(st: &mut State, p: usize, card: CardId) -> Option<(i32, i32, bool)> {
    let i = st.players[p].graveyard.iter().rposition(|&c| c == card)?;
    pad_gy(st, p);
    st.players[p].graveyard.remove(i);
    let d = if i < st.gy_delta[p].len() { st.gy_delta[p].remove(i) } else { (0, 0) };
    let muted = if i < st.gy_muted[p].len() { st.gy_muted[p].remove(i) } else { false };
    Some((d.0, d.1, muted))
}

fn apply_hand_deltas(st: &mut State, unit_uid: Uid, hand_uid: Uid) {
    if let Some(i) = st.hand_deltas.iter().position(|&(u, _, _)| u == hand_uid) {
        let (_, pd, hd) = st.hand_deltas.remove(i);
        if let Some((p, l, s)) = st.find_uid(unit_uid) {
            if let Some(u) = st.board[p][l][s].as_mut() {
                u.power = (u.power + pd).max(0);
                u.health += hd;
            }
        }
    }
}

fn add_hand_delta(st: &mut State, uid: Uid, pd: i32, hd: i32) {
    if let Some((_, p, h)) = st.hand_deltas.iter_mut().find(|(u, _, _)| *u == uid) {
        *p += pd;
        *h += hd;
    } else {
        st.hand_deltas.push((uid, pd, hd));
    }
}

fn discard_card(db: &CardDb, st: &mut State, p: usize, h: HandCard, fire: bool, depth: u32) {
    st.forget_known_hand(p, h.uid);
    let card = h.card;
    let (pd, hd) = st
        .hand_deltas
        .iter()
        .position(|&(u, _, _)| u == h.uid)
        .map(|i| st.hand_deltas.remove(i))
        .map(|(_, a, b)| (a, b))
        .unwrap_or((0, 0));
    if !db.card(card).token {
        push_gy(st, p, card, pd, hd, h.muted);
    }
    record_discard(db, p, card);
    if fire {
        let log = reveal_log_active();
        let before: Vec<Uid> = if log {
            st.players[p].hand.iter().map(|x| x.uid).collect()
        } else {
            Vec::new()
        };
        fire_discard_triggers(db, st, p, card, depth);
        if log {
            if let Some(back) = st.players[p].hand.iter().rev().find(|x| x.card == card && !before.contains(&x.uid)) {
                record_return(db, st, p, card, back.uid);
            }
        }
    }
}

// ---------------------------------------------------------------- effects

#[derive(Clone, Copy)]
struct PlayersFor {
    a: usize,
    b: usize,
    n: u8,
}

impl PlayersFor {
    fn contains(self, q: &usize) -> bool {
        (self.n >= 1 && self.a == *q) || (self.n == 2 && self.b == *q)
    }
}

impl IntoIterator for PlayersFor {
    type Item = usize;
    type IntoIter = core::iter::Take<core::array::IntoIter<usize, 2>>;
    fn into_iter(self) -> Self::IntoIter {
        [self.a, self.b].into_iter().take(self.n as usize)
    }
}

fn players_for(p: usize, side: Option<Side>) -> PlayersFor {
    match side.unwrap_or(Side::Any) {
        Side::Ally => PlayersFor { a: p, b: p, n: 1 },
        Side::Enemy => PlayersFor {
            a: 1 - p,
            b: 1 - p,
            n: 1,
        },
        Side::Any => PlayersFor { a: p, b: 1 - p, n: 2 },
    }
}

#[derive(Clone, Copy)]
struct LocsFor {
    data: [usize; 3],
    n: u8,
}

impl IntoIterator for LocsFor {
    type Item = usize;
    type IntoIter = core::iter::Take<core::array::IntoIter<usize, 3>>;
    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter().take(self.n as usize)
    }
}

fn locs_for(scope: Option<Scope>, here: Option<usize>) -> LocsFor {
    match (scope.unwrap_or(Scope::Everywhere), here) {
        (Scope::Here, Some(l)) => LocsFor {
            data: [l, 0, 0],
            n: 1,
        },
        (Scope::OtherLocations, Some(l)) => {
            let mut data = [0; 3];
            let mut n = 0u8;
            for x in 0..LOCATIONS {
                if x != l {
                    data[n as usize] = x;
                    n += 1;
                }
            }
            LocsFor { data, n }
        }
        _ => LocsFor {
            data: [0, 1, 2],
            n: LOCATIONS as u8,
        },
    }
}

fn sort_played_this_round(st: &State, v: &mut [Ref]) {
    v.sort_by_key(|r| {
        let uid = match r {
            Ref::Unit(q, l, s) => st.board[*q][*l][*s].as_ref().map(|u| u.uid),
            _ => None,
        };
        uid.and_then(|u| st.played_chars_this_round.iter().position(|&(id, _, _)| id == u))
            .unwrap_or(usize::MAX)
    });
}

fn bound_loc(st: &State, ctx: &Ctx, name: &str) -> Option<(usize, usize)> {
    match ctx.bound(name)? {
        Bound::Unit(uid) => st.find_uid(uid).map(|(_, l, s)| (l, s)),
        Bound::Dead { loc, space, .. } => Some((loc as usize, space as usize)),
        Bound::Hand(..) | Bound::Card(..) => None,
    }
}

fn bound_card(st: &State, db: &CardDb, b: Bound) -> Option<CardId> {
    match b {
        Bound::Unit(uid) => st.find_uid(uid).and_then(|(p, l, s)| st.board[p][l][s].as_ref().map(|u| u.card)),
        Bound::Dead { card, .. } => Some(card),
        Bound::Hand(q, uid) => st.players[q].hand.iter().find(|h| h.uid == uid).map(|h| h.card),
        Bound::Card(c, _) => {
            let _ = db;
            Some(c)
        }
    }
}

fn select(db: &CardDb, st: &mut State, sel: &Selector, ctx: &mut Ctx) -> Vec<Ref> {
    let p = ctx.player;
    let (here_l, here_s) = match &sel.at_ref {
        Some(r) => match bound_loc(st, ctx, r) {
            Some((l, s)) => (Some(l), Some(s)),
            None => return Vec::new(),
        },
        None => (ctx.loc, ctx.space),
    };
    let of = sel.of.unwrap_or(Of::Character);
    // `atRef` means "there": the bound card's location, unless the selector
    // names another scope.
    let scope = if sel.at_ref.is_some() { sel.scope.or(Some(Scope::Here)) } else { sel.scope };
    // Board objects are selected on the field even when the listening card is
    // in deck/hand/graveyard (Pumpkin, Esmeralda). `pick: self` still uses the
    // listener's zone so a GY card can return itself to hand (Dracula).
    let zone = sel.zone.unwrap_or(if matches!(sel.pick, Pick::This) && ctx.listen_zone != Zone::Field {
        ctx.listen_zone
    } else if matches!(of, Of::Character | Of::CharacterOrBarrier | Of::Barrier) {
        Zone::Field
    } else {
        ctx.listen_zone
    });
    if let Some(zones) = &sel.zones {
        let mut out = Vec::new();
        for z in zones {
            match z {
                Zone::Field => {
                    let mut field_sel = sel.clone();
                    field_sel.zones = None;
                    field_sel.zone = Some(Zone::Field);
                    out.extend(select(db, st, &field_sel, ctx));
                }
                other => out.extend(select_zone(db, st, sel, ctx, *other)),
            }
        }
        return out;
    }
    if of == Of::Location {
        return locs_for(scope, here_l).into_iter().map(Ref::Location).collect();
    }
    if zone != Zone::Field
        && matches!(
            sel.pick,
            Pick::This
                | Pick::All
                | Pick::Random
                | Pick::Leftmost
                | Pick::Rightmost
                | Pick::Top
                | Pick::Lowest
                | Pick::Highest
                | Pick::AllExceptHighest
        )
    {
        return select_zone(db, st, sel, ctx, zone);
    }
    match sel.pick {
        Pick::This => {
            if ctx.listen_zone != Zone::Field {
                return select_zone(db, st, sel, ctx, ctx.listen_zone);
            }
            ctx.self_uid.and_then(|u| st.find_uid(u)).map(|(a, b, c)| vec![Ref::Unit(a, b, c)]).unwrap_or_default()
        }
        Pick::Across => {
            let (Some(l), Some(s)) = (here_l, here_s) else { return Vec::new() };
            players_for(p, sel.side.or(Some(Side::Enemy)))
                .into_iter()
                .filter(|&q| q != p)
                .filter(|&q| st.board[q][l][s].is_some())
                .map(|q| Ref::Unit(q, l, s))
                .collect()
        }
        Pick::Chosen => {
            if ctx.targets.is_empty() {
                return Vec::new();
            }
            let t = ctx.targets.remove(0);
            match t {
                Target::Char { p: q, l, s } => {
                    let planned = (q, l, s);
                    let q = q as usize;
                    let side_ok = players_for(p, sel.side).contains(&q);
                    let Some(uid) = ctx.chosen_chars[chosen_idx(planned.0, planned.1, planned.2)] else {
                        return Vec::new();
                    };
                    let Some((aq, al, as_)) = st.find_uid(uid) else {
                        return Vec::new(); // destroyed, returned, or a new uid
                    };
                    match &st.board[aq][al][as_] {
                        Some(u)
                            if u.uid == uid
                                && side_ok
                                && matches_filter(db, st, u, sel.filter.as_ref(), ctx.self_uid) =>
                        {
                            vec![Ref::Unit(aq, al, as_)]
                        }
                        _ => Vec::new(),
                    }
                }
                Target::Barrier { p: q, l } => {
                    if matches!(of, Of::Barrier | Of::CharacterOrBarrier) && players_for(p, sel.side).contains(&(q as usize)) {
                        vec![Ref::Barrier(q as usize, l as usize)]
                    } else {
                        Vec::new()
                    }
                }
                Target::Space { .. } => Vec::new(),
            }
        }
        Pick::Bound => match sel.reference.as_ref().and_then(|r| ctx.bound(r)) {
            Some(Bound::Unit(uid)) => st.find_uid(uid).map(|(a, b, c)| vec![Ref::Unit(a, b, c)]).unwrap_or_default(),
            // A74: the unit has left; `copyOf` reads the snapshot, not a
            // Rebirth replacement occupying the same space.
            Some(Bound::Dead { .. }) => Vec::new(),
            Some(Bound::Hand(q, uid)) => {
                if st.players[q].hand.iter().any(|h| h.uid == uid) {
                    vec![Ref::Hand(q, uid)]
                } else {
                    Vec::new()
                }
            }
            Some(Bound::Card(c, _)) => {
                if let Some((q, uid)) = players_for(p, sel.side).into_iter().find_map(|q| {
                    st.players[q].hand.iter().find(|h| h.card == c).map(|h| (q, h.uid))
                }) {
                    vec![Ref::Hand(q, uid)]
                } else if let Some(q) = players_for(p, sel.side).into_iter().find(|&q| st.players[q].graveyard.contains(&c)) {
                    let i = st.players[q].graveyard.iter().rposition(|&x| x == c).unwrap();
                    vec![Ref::Graveyard(q, i)]
                } else {
                    Vec::new()
                }
            }
            None => Vec::new(),
        },
        Pick::EventSubject => {
            if of == Of::Barrier {
                let loc = ctx
                    .subject
                    .and_then(|uid| st.find_uid(uid).map(|(_, l, _)| l))
                    .or(ctx.prev_loc);
                let Some(l) = loc else { return Vec::new() };
                return players_for(p, sel.side.or(Some(Side::Enemy)))
                    .into_iter()
                    .map(|q| Ref::Barrier(q, l))
                    .collect();
            }
            if let Some(uid) = ctx.subject {
                if let Some(pos) = st.find_uid(uid) {
                    return vec![Ref::Unit(pos.0, pos.1, pos.2)];
                }
            }
            if let Some(card) = ctx.subject_card {
                if let Some(i) = st.players[p].graveyard.iter().rposition(|&c| c == card) {
                    return vec![Ref::Graveyard(p, i)];
                }
            }
            Vec::new()
        }
        Pick::Leftmost | Pick::Rightmost | Pick::Top => select_zone(db, st, sel, ctx, zone),
        Pick::All | Pick::Random | Pick::Lowest | Pick::Highest | Pick::AllExceptHighest => {
            let mut v = Vec::new();
            for q in players_for(p, sel.side) {
                for l in locs_for(scope, here_l) {
                    if matches!(of, Of::Character | Of::CharacterOrBarrier) {
                        for s in 0..SPACES {
                            if let Some(u) = &st.board[q][l][s] {
                                if matches_filter(db, st, u, sel.filter.as_ref(), ctx.self_uid) {
                                    v.push(Ref::Unit(q, l, s));
                                }
                            }
                        }
                    }
                    if matches!(of, Of::Barrier | Of::CharacterOrBarrier) {
                        v.push(Ref::Barrier(q, l));
                    }
                }
            }
            match sel.pick {
                Pick::All => {
                    if sel.filter.as_ref().is_some_and(|f| f.played_this_round == Some(true)) {
                        sort_played_this_round(st, &mut v);
                    }
                    v
                }
                Pick::AllExceptHighest => {
                    let keys = with_view(db, st, |view| {
                        v.iter()
                            .map(|r| match r {
                                Ref::Unit(q, l, s) => match sel.by.as_deref() {
                                    Some("health") => remaining_from(view, st, *q, *l, *s),
                                    Some("cost") => st.board[*q][*l][*s].as_ref().map_or(0, |u| db.card(u.card).cost),
                                    _ => power_from(view, st, *q, *l, *s),
                                },
                                _ => 0,
                            })
                            .collect::<Vec<_>>()
                    });
                    let Some(&best) = keys.iter().max() else { return Vec::new() };
                    v.into_iter().zip(keys).filter(|(_, k)| *k != best).map(|(r, _)| r).collect()
                }
                Pick::Random => {
                    let n = sel.count.unwrap_or(1) as usize;
                    let mut out = Vec::new();
                    while out.len() < n && !v.is_empty() {
                        let i = st.rng.below(v.len());
                        out.push(v.swap_remove(i));
                    }
                    out
                }
                _ => {
                    let keys = with_view(db, st, |view| {
                        v.iter()
                            .map(|r| match r {
                                Ref::Unit(q, l, s) => match sel.by.as_deref() {
                                    Some("health") => remaining_from(view, st, *q, *l, *s),
                                    Some("cost") => st.board[*q][*l][*s].as_ref().map_or(0, |u| db.card(u.card).cost),
                                    _ => power_from(view, st, *q, *l, *s),
                                },
                                _ => 0,
                            })
                            .collect::<Vec<_>>()
                    });
                    let best = if sel.pick == Pick::Lowest { keys.iter().min().copied() } else { keys.iter().max().copied() };
                    let Some(best) = best else { return Vec::new() };
                    let mut ties: Vec<Ref> = v.iter().copied().zip(keys.iter()).filter(|(_, k)| **k == best).map(|(r, _)| r).collect();
                    // Boogeyman: equal lowest Power → lowest remaining Health, then random.
                    // Quasimodo (hand lowest cost) and Highest / allExceptHighest unchanged.
                    if !LEGACY_RULES_091A
                        && sel.pick == Pick::Lowest
                        && sel.by.as_deref() != Some("cost")
                        && ties.len() > 1
                    {
                        let hp: Vec<i32> = with_view(db, st, |view| {
                            ties.iter()
                                .map(|r| match r {
                                    Ref::Unit(q, l, s) => remaining_from(view, st, *q, *l, *s),
                                    _ => i32::MAX,
                                })
                                .collect()
                        });
                        if let Some(&lo) = hp.iter().min() {
                            ties = ties
                                .into_iter()
                                .zip(hp)
                                .filter(|(_, h)| *h == lo)
                                .map(|(r, _)| r)
                                .collect();
                        }
                    }
                    let i = st.rng.below(ties.len());
                    vec![ties[i]]
                }
            }
        }
    }
}

fn select_zone(db: &CardDb, st: &mut State, sel: &Selector, ctx: &mut Ctx, zone: Zone) -> Vec<Ref> {
    let p = ctx.player;
    let mut v = Vec::new();
    for q in players_for(p, sel.side) {
        match zone {
            Zone::Hand => {
                for h in &st.players[q].hand {
                    if sel.filter.as_ref().map_or(true, |f| {
                        let live = if LEGACY_RULES_091A {
                            None
                        } else {
                            Some(card_cost(st, db, q, h))
                        };
                        card_filter_opts(db, h.card, f, true, live, false)
                    }) {
                        v.push(Ref::Hand(q, h.uid));
                    }
                }
            }
            Zone::Deck => {
                for (i, &c) in st.players[q].deck.iter().enumerate() {
                    if sel.filter.as_ref().map_or(true, |f| card_filter(db, c, f)) {
                        v.push(Ref::Deck(q, i));
                    }
                }
            }
            Zone::Graveyard => {
                for (i, &c) in st.players[q].graveyard.iter().enumerate() {
                    if sel.filter.as_ref().map_or(true, |f| card_filter(db, c, f)) {
                        v.push(Ref::Graveyard(q, i));
                    }
                }
            }
            Zone::Field => {}
        }
    }
    if matches!(sel.pick, Pick::This) {
        match ctx.listen_zone {
            Zone::Hand => {
                if let Some(uid) = ctx.self_uid {
                    return v.into_iter().filter(|r| matches!(r, Ref::Hand(_, u) if *u == uid)).collect();
                }
            }
            Zone::Graveyard => {
                return st.players[p]
                    .graveyard
                    .iter()
                    .rposition(|&c| c == ctx.card)
                    .map(|i| vec![Ref::Graveyard(p, i)])
                    .unwrap_or_default();
            }
            Zone::Deck => {
                return st.players[p]
                    .deck
                    .iter()
                    .position(|&c| c == ctx.card)
                    .map(|i| vec![Ref::Deck(p, i)])
                    .unwrap_or_default();
            }
            Zone::Field => {}
        }
    }
    match sel.pick {
        Pick::All | Pick::This => v,
        Pick::Random => {
            let n = sel.count.unwrap_or(1) as usize;
            let mut out = Vec::new();
            while out.len() < n && !v.is_empty() {
                let i = st.rng.below(v.len());
                out.push(v.swap_remove(i));
            }
            out
        }
        // Hand storage: index 0 = oldest = rightmost on screen; last = newest
        // = leftmost. Other zones keep first = leftmost, last = rightmost.
        Pick::Leftmost => {
            if zone == Zone::Hand {
                v.last().copied().into_iter().collect()
            } else {
                v.first().copied().into_iter().collect()
            }
        }
        Pick::Rightmost => {
            if zone == Zone::Hand {
                v.first().copied().into_iter().collect()
            } else {
                v.last().copied().into_iter().collect()
            }
        }
        Pick::Top => {
            if v.is_empty() {
                Vec::new()
            } else if !LEGACY_RULES_091A {
                let marked = v.iter().copied().find(|r| {
                    if let Ref::Deck(q, i) = *r {
                        st.known_first_char[q] == Some(i as u16)
                    } else {
                        false
                    }
                });
                if let Some(r) = marked {
                    vec![r]
                } else {
                    let i = st.rng.below(v.len());
                    let r = v[i];
                    if let Ref::Deck(q, idx) = r {
                        st.known_first_char[q] = Some(idx as u16);
                    }
                    vec![r]
                }
            } else {
                let i = st.rng.below(v.len());
                vec![v[i]]
            }
        }
        Pick::Lowest | Pick::Highest => {
            if v.is_empty() {
                return Vec::new();
            }
            let keys: Vec<i32> = v.iter().map(|r| zone_sort_key(db, st, r, sel.by.as_deref())).collect();
            let best = if sel.pick == Pick::Lowest { keys.iter().min().copied() } else { keys.iter().max().copied() };
            let Some(best) = best else { return Vec::new() };
            let ties: Vec<Ref> = v.iter().copied().zip(keys.iter()).filter(|(_, k)| **k == best).map(|(r, _)| r).collect();
            let i = st.rng.below(ties.len());
            vec![ties[i]]
        }
        Pick::AllExceptHighest => {
            if v.is_empty() {
                return Vec::new();
            }
            let keys: Vec<i32> = v.iter().map(|r| zone_sort_key(db, st, r, sel.by.as_deref())).collect();
            let Some(best) = keys.iter().max().copied() else { return Vec::new() };
            v.into_iter().zip(keys).filter(|(_, k)| *k != best).map(|(r, _)| r).collect()
        }
        _ => v,
    }
}

fn zone_sort_key(db: &CardDb, st: &State, r: &Ref, by: Option<&str>) -> i32 {
    match r {
        Ref::Hand(q, uid) => {
            let Some(h) = st.players[*q].hand.iter().find(|h| h.uid == *uid) else {
                return 0;
            };
            match by {
                Some("power") => db.card(h.card).power,
                Some("health") => db.card(h.card).health,
                _ if LEGACY_RULES_091A => db.card(h.card).cost,
                _ => card_cost(st, db, *q, h),
            }
        }
        Ref::Deck(q, i) => {
            let Some(&card) = st.players[*q].deck.get(*i) else { return 0 };
            match by {
                Some("power") => db.card(card).power,
                Some("health") => db.card(card).health,
                _ => db.card(card).cost,
            }
        }
        Ref::Graveyard(q, i) => {
            let Some(&card) = st.players[*q].graveyard.get(*i) else { return 0 };
            match by {
                Some("power") => db.card(card).power,
                Some("health") => db.card(card).health,
                _ => db.card(card).cost,
            }
        }
        Ref::Unit(q, l, s) => {
            let Some(u) = st.board[*q][*l][*s].as_ref() else { return 0 };
            match by {
                Some("power") => db.card(u.card).power,
                Some("health") => db.card(u.card).health,
                _ => db.card(u.card).cost,
            }
        }
        _ => 0,
    }
}

/// Face-down planned characters count for `Amount::count` / `exists` when the
/// selector is `pick: all` of characters and has no alignment/cost/name (or
/// other printed/stat) filter. They never appear in targeting `select`. [A38]
fn count_face_down(st: &State, sel: &Selector, ctx: &Ctx) -> usize {
    if !matches!(sel.pick, Pick::All) {
        return 0;
    }
    let of = sel.of.unwrap_or(Of::Character);
    if !matches!(of, Of::Character | Of::CharacterOrBarrier) {
        return 0;
    }
    if matches!(sel.zone, Some(Zone::Hand | Zone::Deck | Zone::Graveyard)) {
        return 0;
    }
    if let Some(z) = &sel.zones {
        if !z.contains(&Zone::Field) {
            return 0;
        }
    }
    if !face_down_passes_filter(sel.filter.as_ref()) {
        return 0;
    }
    let here_l = match &sel.at_ref {
        Some(r) => match bound_loc(st, ctx, r) {
            Some((l, _)) => Some(l),
            None => return 0,
        },
        None => ctx.loc,
    };
    let scope = if sel.at_ref.is_some() { sel.scope.or(Some(Scope::Here)) } else { sel.scope };
    let mut n = 0;
    for q in players_for(ctx.player, sel.side) {
        for l in locs_for(scope, here_l) {
            for s in 0..SPACES {
                if st.face_down[q][l][s] {
                    n += 1;
                }
            }
        }
    }
    n
}

fn face_down_passes_filter(f: Option<&Filter>) -> bool {
    let Some(f) = f else { return true };
    // Face-down cards have no alignment, cost, or name. Any filter on those —
    // or on other printed/stat attributes — excludes them. `other` alone still
    // matches: a face-down card is never the source.
    f.alignment.is_none()
        && f.kind.is_none()
        && f.cost_min.is_none()
        && f.cost_max.is_none()
        && f.cost_parity.is_none()
        && f.power_min.is_none()
        && f.damaged.is_none()
        && f.undamaged.is_none()
        && f.no_abilities.is_none()
        && f.name.is_none()
        && f.moved_this_round.is_none()
        && f.played_this_round.is_none()
        && f.changed_location.is_none()
        && f.legendary.is_none()
        && f.has_trait.is_none()
}

/// Count characters a selector sees, including unfiltered face-down cards. [A38]
pub fn count_characters(db: &CardDb, st: &mut State, player: usize, loc: Option<usize>, sel: &Selector) -> i32 {
    let mut ctx = Ctx::new(player, 0);
    ctx.loc = loc;
    eval(db, st, &Amount::Count { count: Box::new(sel.clone()), times: None }, &mut ctx)
}

fn eval(db: &CardDb, st: &mut State, a: &Amount, ctx: &mut Ctx) -> i32 {
    match a {
        Amount::Fixed(n) => *n,
        Amount::Stat { stat, of } => {
            // Cost of a bound discarded card is the current cost snapshotted at
            // discard (tokens that vanish still deal it). LEGACY uses printed.
            // Power, health, and damage keep looking the card up where it is now.
            if stat.as_str() == "cost" && matches!(of.pick, Pick::Bound) {
                return of
                    .reference
                    .as_ref()
                    .and_then(|r| ctx.bound(r))
                    .map(|b| match b {
                        Bound::Card(_, cost) if !LEGACY_RULES_091A => cost,
                        other => bound_card(st, db, other)
                            .map(|c| db.card(c).cost)
                            .unwrap_or(0),
                    })
                    .unwrap_or(0);
            }
            let refs = select(db, st, of, ctx);
            match refs.first() {
                Some(Ref::Unit(q, l, s)) => {
                    let u = st.board[*q][*l][*s].as_ref().unwrap();
                    match stat.as_str() {
                        "power" => unit_power(db, st, *q, *l, *s),
                        "health" => unit_remaining(db, st, *q, *l, *s),
                        "damage" => u.damage,
                        _ => db.card(u.card).cost,
                    }
                }
                Some(Ref::Hand(q, uid)) => st.players[*q].hand.iter().find(|h| h.uid == *uid).map_or(0, |h| {
                    if LEGACY_RULES_091A {
                        db.card(h.card).cost
                    } else {
                        card_cost(st, db, *q, h)
                    }
                }),
                Some(Ref::Deck(q, i)) => st.players[*q].deck.get(*i).map_or(0, |&c| db.card(c).cost),
                Some(Ref::Graveyard(q, i)) => {
                    if !LEGACY_RULES_091A
                        && stat.as_str() == "power"
                        && matches!(of.pick, Pick::EventSubject)
                    {
                        ctx.event_power.unwrap_or(0)
                    } else {
                        st.players[*q].graveyard.get(*i).map_or(0, |&c| db.card(c).cost)
                    }
                }
                _ if !LEGACY_RULES_091A
                    && stat.as_str() == "power"
                    && matches!(of.pick, Pick::EventSubject) =>
                {
                    ctx.event_power.unwrap_or(0)
                }
                _ => 0,
            }
        }
        Amount::Count { count, times } => {
            (select(db, st, count, ctx).len() as i32 + count_face_down(st, count, ctx) as i32) * times.unwrap_or(1)
        }
        Amount::Counter { counter, times } => {
            let n = match counter.as_str() {
                "alliesMovedThisGame" => st.moves_this_game[ctx.player] as i32,
                "timesDiscardedThisGame" => st.times_discarded_this_game[ctx.player] as i32,
                "returnedToHandThisGame" => st.returned_to_hand_this_game as i32,
                _ => 0,
            };
            n * times.unwrap_or(1)
        }
        Amount::Event { .. } => 0,
    }
}

/// Original barrier (`!respawned`) ranks above a respawned one; same state, higher HP wins.
/// Owner ruling 2026-12-16. Compared lexicographically by `WinningHere` / `LosingHere`.
fn lane_standing(st: &State, p: usize, l: usize) -> (bool, i32) {
    let b = st.players[p].barriers[l];
    (!b.respawned, b.hp)
}

fn cond_ok(db: &CardDb, st: &mut State, cond: &Condition, ctx: &mut Ctx) -> bool {
    match cond {
        Condition::OnMiddleSpace => ctx.space == Some(1),
        Condition::TargetSurvived => ctx.target_survived,
        Condition::Exists { what } => !select(db, st, what, ctx).is_empty() || count_face_down(st, what, ctx) > 0,
        Condition::WinningHere => {
            let Some(l) = ctx.loc else { return false };
            lane_standing(st, ctx.player, l) > lane_standing(st, 1 - ctx.player, l)
        }
        Condition::LosingHere => {
            let Some(l) = ctx.loc else { return false };
            lane_standing(st, ctx.player, l) < lane_standing(st, 1 - ctx.player, l)
        }
        Condition::AnyMovedThisRound => st.any_moved_this_round,
        Condition::EnemyPlayedHereThisRound => {
            let Some(l) = ctx.loc else { return false };
            if LEGACY_RULES_091A {
                st.played_this_round[1 - ctx.player][l]
            } else {
                st.planned_here[1 - ctx.player][l]
            }
        }
        Condition::EnemyPlayedHerePresent => {
            let Some(l) = ctx.loc else { return false };
            let enemy = 1 - ctx.player;
            if LEGACY_RULES_091A {
                if st.face_down[enemy][l].iter().any(|&x| x) {
                    return true;
                }
                st.played_chars_this_round.iter().any(|&(uid, owner, loc)| {
                    owner as usize == enemy && loc as usize == l && st.find_uid(uid).is_some()
                })
            } else {
                // [game data 0.9.1] same snapshot as Little John / Watson: the
                // enemy need not still be on the board (A50).
                st.planned_here[enemy][l]
            }
        }
        Condition::DidNotPlayHereThisRound { player } => {
            let Some(l) = ctx.loc else { return false };
            let who = match player.as_deref() {
                Some("opponent") => 1 - ctx.player,
                _ => ctx.player,
            };
            !st.played_this_round[who][l]
        }
        Condition::BoundMatches { reference, filter } => ctx
            .bound(reference)
            .and_then(|b| bound_card(st, db, b))
            .is_some_and(|c| card_filter(db, c, filter)),
        Condition::NotInHand { card } => {
            let Ok(id) = db.id(card) else { return true };
            !st.players[ctx.player].hand.iter().any(|h| h.card == id)
        }
        Condition::InHand => st.players[ctx.player].hand.iter().any(|h| h.card == ctx.card),
        Condition::Unknown => false,
    }
}

fn any_doomed(st: &State) -> bool {
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if st.board[p][l][s].as_ref().is_some_and(|u| u.doomed) {
                    return true;
                }
            }
        }
    }
    false
}

/// Walk one effect list. A74: a `destroy` that is not last, and that actually
/// doomed a unit, fully processes that death (On Death with repeats, location
/// death triggers, Rebirth, graveyard) before the next effect. Combat deaths
/// and `damage_unit` are unchanged; a last-in-list `destroy` still settles
/// after the play.
fn run(db: &CardDb, st: &mut State, effects: &[Effect], ctx: &mut Ctx) {
    let cannon = !LEGACY_RULES_091A
        && ctx.loc.is_some_and(|l| db.location(st.locations[l].id).id == "loc-human-cannon");
    let reordered: Vec<Effect> = if cannon {
        let mut dest = Vec::new();
        let mut rest = Vec::new();
        for e in effects {
            if matches!(e, Effect::Destroy { .. }) {
                dest.push(e.clone());
            } else {
                rest.push(e.clone());
            }
        }
        dest.extend(rest);
        dest
    } else {
        Vec::new()
    };
    let effects = if cannon { reordered.as_slice() } else { effects };
    let n = effects.len();
    for (i, e) in effects.iter().enumerate() {
        if st.is_over() {
            return;
        }
        apply(db, st, e, ctx);
        if matches!(e, Effect::Destroy { .. }) && i + 1 < n && any_doomed(st) {
            settle(db, st);
        }
    }
}

fn apply(db: &CardDb, st: &mut State, e: &Effect, ctx: &mut Ctx) {
    let p = ctx.player;
    match e {
        Effect::Damage { target, amount, source, bind } => {
            // Source first so `source.as` is bound before amount/target read it.
            let src_uid = match source {
                Some(sel) => {
                    let src_refs = select(db, st, sel, ctx);
                    if let Some(name) = &sel.bind {
                        match src_refs.first() {
                            Some(Ref::Unit(q, l, s)) => {
                                if let Some(u) = st.board[*q][*l][*s].as_ref() {
                                    ctx.bind(name.clone(), Bound::Unit(u.uid));
                                }
                            }
                            Some(Ref::Hand(q, uid)) => {
                                ctx.bind(name.clone(), Bound::Hand(*q, *uid));
                            }
                            _ => {}
                        }
                    }
                    match src_refs.first() {
                        Some(Ref::Unit(q, l, s)) => st.board[*q][*l][*s].as_ref().map(|u| u.uid),
                        _ => None,
                    }
                }
                None => ctx.self_uid,
            };
            let refs = select(db, st, target, ctx);
            let n = eval(db, st, amount, ctx);
            let deathtouch = src_uid.and_then(|u| st.find_uid(u)).is_some_and(|(q, l, s)| unit_traits(db, st, q, l, s).deathtouch);
            let src = DamageSrc { player: Some(p), uid: src_uid, kind: DamageKind::SpellOrAbility, deathtouch };
            for r in refs {
                match r {
                    Ref::Unit(q, l, s) => {
                        let uid = st.board[q][l][s].as_ref().map(|u| u.uid);
                        let (_dealt, _ex, survived) = damage_unit(db, st, q, l, s, n, src, ctx.depth);
                        ctx.target_survived = survived;
                        ctx.loc = Some(l);
                        ctx.space = Some(s);
                        if let (Some(b), Some(uid)) = (bind, uid) {
                            ctx.bind(b.clone(), Bound::Unit(uid));
                        }
                    }
                    Ref::Barrier(q, l) => damage_barrier(db, st, q, l, n, src, ctx.depth),
                    Ref::Hand(..) | Ref::Deck(..) | Ref::Graveyard(..) | Ref::Location(_) => {}
                }
            }
            check_outcome(st);
        }
        Effect::Destroy { target, bind, then } => {
            let mut hit = false;
            for r in select(db, st, target, ctx) {
                if let Ref::Unit(q, l, s) = r {
                    if st.board[q][l][s].is_some()
                        && !LEGACY_RULES_091A
                        && ctx.event_power.is_none()
                    {
                        ctx.event_power = Some(unit_power(db, st, q, l, s));
                    }
                    if let Some(u) = st.board[q][l][s].as_mut() {
                        u.doomed = true;
                        hit = true;
                        if let Some(b) = bind {
                            // Snapshot the card and space now: later ops in this
                            // list (A74) must not pick up a Rebirth replacement.
                            ctx.bind(b.clone(), Bound::Dead { card: u.card, loc: l as u8, space: s as u8 });
                        }
                        // Spells have no "here"; later `eachOther` is relative to this unit
                        // (Off With Your Head).
                        ctx.loc = Some(l);
                        ctx.space = Some(s);
                    }
                }
            }
            if let Some(then) = then {
                if hit || LEGACY_RULES_091A {
                    if hit && any_doomed(st) {
                        settle(db, st);
                    }
                    run(db, st, then.as_slice(), ctx);
                }
            }
        }
        Effect::Heal { target, amount } => {
            let refs = select(db, st, target, ctx);
            let n = match amount {
                HealAmount::All(_) => i32::MAX,
                HealAmount::Amount(a) => eval(db, st, a, ctx),
            };
            for r in refs {
                match r {
                    Ref::Unit(q, l, s) => {
                        if n > 0 && heal_becomes_damage(db, st, p, q) {
                            let amt = if n == i32::MAX {
                                st.board[q][l][s].as_ref().map_or(0, |u| u.damage)
                            } else {
                                n
                            };
                            let src = DamageSrc { player: Some(p), uid: ctx.self_uid, kind: DamageKind::SpellOrAbility, deathtouch: false };
                            damage_unit(db, st, q, l, s, amt, src, ctx.depth);
                            continue;
                        }
                        let uid = st.board[q][l][s].as_ref().map(|u| u.uid);
                        let mut healed = false;
                        if let Some(u) = st.board[q][l][s].as_mut() {
                            if u.damage > 0 && n > 0 {
                                u.damage = (u.damage - n).max(0);
                                healed = true;
                            }
                        }
                        if healed {
                            fire_healed(db, st, q, l, uid, ctx.depth);
                        }
                    }
                    Ref::Barrier(q, l) => {
                        if n > 0 && heal_becomes_damage(db, st, p, q) {
                            let amt = if n == i32::MAX {
                                let b = &st.players[q].barriers[l];
                                b.max - b.hp
                            } else {
                                n
                            };
                            let src = DamageSrc { player: Some(p), uid: ctx.self_uid, kind: DamageKind::SpellOrAbility, deathtouch: false };
                            damage_barrier(db, st, q, l, amt, src, ctx.depth);
                            continue;
                        }
                        let b = &mut st.players[q].barriers[l];
                        if b.hp <= 0 {
                            continue; // a losing (broken, not respawned) barrier cannot be healed
                        }
                        let before = b.hp;
                        b.hp = (b.hp.saturating_add(n)).min(b.max); // A4
                        if b.hp > before {
                            fire_healed(db, st, q, l, None, ctx.depth);
                        }
                    }
                    Ref::Hand(..) | Ref::Deck(..) | Ref::Graveyard(..) | Ref::Location(_) => {}
                }
            }
        }
        Effect::Buff { target, power, health, power_amount, health_amount, multiply_power, until } => {
            let refs = select(db, st, target, ctx);
            let empty_refs = refs.is_empty();
            let dp = power.unwrap_or(0) + power_amount.as_ref().map_or(0, |a| eval(db, st, a, ctx));
            let dh = health.unwrap_or(0) + health_amount.as_ref().map_or(0, |a| eval(db, st, a, ctx));
            let eor = until.as_deref() == Some("endOfRound");
            for r in refs {
                match r {
                    Ref::Unit(q, l, s) => {
                        if let Some(u) = st.board[q][l][s].as_mut() {
                            if let Some(m) = multiply_power {
                                if LEGACY_RULES_091A {
                                    u.power *= m;
                                } else {
                                    // Permanent Power only: skip end-of-round and
                                    // static (aura/location) bonuses. [game data 0.9.1]
                                    let perm = (u.power - u.eor_power).max(0);
                                    u.power = perm * m + u.eor_power;
                                }
                            }
                            u.power = (u.power + dp).max(0);
                            u.health += dh;
                            if eor {
                                u.eor_power += dp;
                                u.eor_health += dh;
                            }
                        }
                    }
                    Ref::Hand(q, uid) => {
                        let mut pd = dp;
                        let hd = dh;
                        if let Some(m) = multiply_power {
                            let printed = st.players[q]
                                .hand
                                .iter()
                                .find(|h| h.uid == uid)
                                .map(|h| db.card(h.card).power)
                                .unwrap_or(0);
                            let p0 = st.hand_deltas.iter().find(|(u, _, _)| *u == uid).map(|(_, p, _)| *p).unwrap_or(0);
                            pd += (printed + p0) * (m - 1);
                        }
                        add_hand_delta(st, uid, pd, hd);
                    }
                    Ref::Deck(q, i) => add_deck_delta(st, q, i, dp, dh),
                    Ref::Graveyard(q, i) => {
                        pad_gy(st, q);
                        if i < st.gy_delta[q].len() {
                            st.gy_delta[q][i].0 += dp;
                            st.gy_delta[q][i].1 += dh;
                        }
                    }
                    _ => {}
                }
            }
            if empty_refs && ctx.listen_zone != Zone::Field {
                // Koschei: buff self after returning to hand; pick:self may miss if uid isn't set yet.
                if let Some(uid) = ctx.self_uid {
                    add_hand_delta(st, uid, dp, dh);
                }
            }
        }
        Effect::Grant { target, traits, until, random_of, among_missing } => {
            let eor = until.as_deref() == Some("endOfRound");
            let shared = if !random_of.is_empty() && !*among_missing {
                let i = st.rng.below(random_of.len());
                Some(trait_from_key(&random_of[i]))
            } else {
                None
            };
            let refs = select(db, st, target, ctx);
            for r in refs {
                match r {
                    Ref::Unit(q, l, s) => {
                        let mut grant = *traits;
                        if let Some(t) = &shared {
                            grant.merge(t);
                        } else if *among_missing && !random_of.is_empty() {
                            if let Some(k) = pick_missing_trait_key(db, st, q, l, s, random_of) {
                                grant.merge(&trait_from_key(k));
                            }
                        }
                        if let Some(u) = st.board[q][l][s].as_mut() {
                            if eor {
                                grant_until_eor(u, &grant);
                            } else if !LEGACY_RULES_091A {
                                // Nottingham: Snipe adds (Snipe 1 → 3). [game data 0.9.1]
                                if let Some(add) = grant.snipe {
                                    let cur = u.traits.snipe.unwrap_or(0);
                                    let mut g = grant;
                                    g.snipe = None;
                                    u.traits.merge(&g);
                                    u.traits.snipe = Some(cur + add);
                                } else {
                                    u.traits.merge(&grant);
                                }
                            } else {
                                u.traits.merge(&grant);
                            }
                        }
                    }
                    Ref::Barrier(q, l) => {
                        let mut grant = *traits;
                        if let Some(t) = &shared {
                            grant.merge(t);
                        }
                        if grant.shield {
                            st.players[q].barriers[l].shield = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        Effect::Summon { card, copy_of, from_graveyard, from_deck, place, count, traits, base, power, health, reveal } => {
            let n = count.unwrap_or(1);
            for _ in 0..n {
                let spec = if let Some(sel) = copy_of {
                    copy_spec(db, st, sel, ctx, *base)
                } else if let Some(sel) = from_graveyard {
                    gy_summon_spec(db, st, sel, ctx)
                } else if let Some(sel) = from_deck {
                    deck_summon_spec(db, st, sel, ctx, place)
                } else if let Some(name) = card {
                    db.id(name).ok().map(|cid| spec_from_card(db, cid))
                } else {
                    None
                };
                let Some(mut spec) = spec else { continue };
                // `card` + `copyOf`: Tweedledee is a copy of Tweedledum — keep the
                // source's current stats/traits but the named card's identity.
                if copy_of.is_some() {
                    if let Some(name) = card {
                        if let Ok(cid) = db.id(name) {
                            spec.card = cid;
                        }
                    }
                }
                if let Some(t) = traits {
                    spec.traits.merge(t);
                }
                if let Some(pw) = power {
                    spec.power = *pw;
                }
                if let Some(hp) = health {
                    spec.health = *hp;
                }
                let overflow_card = spec.card;
                let overflow_muted = spec.muted;
                let overflow_temp = spec.traits.temporary;
                let skip_garden = !LEGACY_RULES_091A
                    && copy_of.is_some()
                    && ctx.loc.is_some_and(|l| {
                        matches!(
                            db.location(st.locations[l].id).id.as_str(),
                            "loc-reflecting-pool" | "loc-cloning-lab"
                        )
                    });
                let placed = summon_spec(
                    db,
                    st,
                    ctx,
                    spec,
                    place,
                    from_graveyard.is_some(),
                    *reveal,
                    skip_garden,
                );
                // Necromancer: a Zombie that finds no empty space goes to hand
                // (and vanishes if the hand is full). [game data 0.9.1]
                if !placed
                    && !LEGACY_RULES_091A
                    && db.card(ctx.card).id == "necromancer"
                {
                    if let Some(uid) = add_to_hand(
                        db,
                        st,
                        ctx.player,
                        overflow_card,
                        0,
                        overflow_temp,
                        overflow_muted,
                        ctx.depth,
                    ) {
                        st.note_known_hand(ctx.player, uid, overflow_card);
                    }
                }
            }
        }
        Effect::AddToHand { card, random, count, cost_delta, traits, from_graveyard, bind } => {
            for _ in 0..count.unwrap_or(1) {
                let (cid, pd, hd, muted) = if let Some(sel) = from_graveyard {
                    match select(db, st, sel, ctx).first().copied() {
                        Some(Ref::Graveyard(q, i)) if i < st.players[q].graveyard.len() => {
                            pad_gy(st, q);
                            let card = st.players[q].graveyard.remove(i);
                            let d = if i < st.gy_delta[q].len() { st.gy_delta[q].remove(i) } else { (0, 0) };
                            let muted = if i < st.gy_muted[q].len() { st.gy_muted[q].remove(i) } else { false };
                            (Some(card), d.0, d.1, muted)
                        }
                        _ => (None, 0, 0, false),
                    }
                } else {
                    let cid = match (card, random) {
                        (Some(n), _) => db.id(n).ok(),
                        (None, Some(f)) => {
                            let exclude_self = !LEGACY_RULES_091A
                                && matches!(db.card(ctx.card).id.as_str(), "humpty" | "spellbook");
                            let pool: Vec<CardId> = db
                                .cards
                                .iter()
                                .enumerate()
                                .filter(|(i, c)| {
                                    if exclude_self && *i as CardId == ctx.card {
                                        return false;
                                    }
                                    !c.token && !c.legendary && !c.uncastable && card_filter(db, *i as CardId, f)
                                })
                                .map(|(i, _)| i as CardId)
                                .collect();
                            let mut pool = if pool.is_empty() { db.random_spells.clone() } else { pool };
                            if exclude_self {
                                pool.retain(|&c| c != ctx.card);
                            }
                            st.rng.pick(&pool)
                        }
                        _ => None,
                    };
                    (cid, 0, 0, false)
                };
                let Some(cid) = cid else { continue };
                let temp = traits.as_ref().is_some_and(|t| t.temporary);
                if let Some(uid) = add_to_hand(db, st, p, cid, cost_delta.unwrap_or(0), temp, muted, ctx.depth) {
                    if pd != 0 || hd != 0 {
                        add_hand_delta(st, uid, pd, hd);
                    }
                    // Named or from-graveyard creates are public; random (Genie) is not.
                    if card.is_some() || from_graveyard.is_some() {
                        st.note_known_hand(p, uid, cid);
                    }
                    if let Some(b) = bind {
                        ctx.bind(b.clone(), Bound::Hand(p, uid));
                    }
                }
            }
        }
        Effect::Draw { count, player, from, filter, pick, set_cost, bind } => {
            let who: Vec<usize> = match player.as_deref() {
                Some("opponent") => vec![1 - p],
                Some("both") => vec![p, 1 - p],
                _ => vec![p],
            };
            for &w in &who {
                let deck_owner = match from.as_deref() {
                    Some("opponentDeck") => 1 - w,
                    _ => w,
                };
                for _ in 0..count.unwrap_or(1) {
                    if let Some(uid) = draw_from(db, st, w, deck_owner, filter.as_ref(), pick.as_deref(), *set_cost, ctx.depth) {
                        if let Some(b) = bind {
                            ctx.bind(b.clone(), Bound::Hand(w, uid));
                        }
                    }
                }
            }
        }
        Effect::Discard { target, bind, player } => {
            let per_player = matches!(player.as_deref(), Some("both" | "opponent" | "self"));
            let actors: Vec<usize> = match player.as_deref() {
                Some("both") => vec![p, 1 - p],
                Some("opponent") => vec![1 - p],
                Some("self") => vec![p],
                _ => vec![p],
            };
            let saved = ctx.player;
            for &w in &actors {
                if per_player {
                    ctx.player = w;
                }
                let mut sel = target.clone();
                if per_player && sel.side.is_none() {
                    sel.side = Some(Side::Ally);
                }
                for r in select(db, st, &sel, ctx) {
                    if let Ref::Hand(q, uid) = r {
                        if let Some(i) = st.players[q].hand.iter().position(|h| h.uid == uid) {
                            let h = st.players[q].hand.remove(i);
                            let cid = h.card;
                            let live = card_cost(st, db, q, &h);
                            discard_card(db, st, q, h, true, ctx.depth);
                            if let Some(b) = bind {
                                ctx.bind(b.clone(), Bound::Card(cid, live));
                            }
                        }
                    }
                }
                if !per_player {
                    break;
                }
            }
            ctx.player = saved;
        }
        Effect::Move { target, to, bind, include_face_down } => {
            let mut refs = select(db, st, target, ctx);
            if to == "right" {
                refs.reverse(); // the rightmost moves first, making room
            }
            let dest = if to == "chosenSpace" || to == "anySpaceSwap" {
                match ctx.targets.first().copied() {
                    Some(Target::Space { l, s }) => {
                        ctx.targets.remove(0);
                        Some((l as usize, s as usize))
                    }
                    _ => None,
                }
            } else {
                None
            };
            for r in refs {
                let Ref::Unit(q, l, s) = r else { continue };
                let uid = st.board[q][l][s].as_ref().unwrap().uid;
                let to_pos = move_dest(st, to, dest, ctx, q, l, s);
                let moved = if let Some(t) = to_pos {
                    if to == "anySpaceSwap" {
                        swap_units(
                            db,
                            st,
                            q,
                            (l, s),
                            t,
                            ctx.depth,
                            !LEGACY_RULES_091A,
                        )
                    } else {
                        move_unit(db, st, q, (l, s), t, ctx.depth)
                    }
                } else {
                    false
                };
                // Bind only if the unit actually moved, so later `{"pick":"bound"}`
                // no-ops when the move failed. [C 2026-12-14]
                // En Passant is the exception: occupied dest (unit or face-down)
                // still binds the standing ally so it deals Power from where it
                // stands. Other move effects stay bind-on-success. [A16]
                // [game data 0.9.1; owner 2026-12-31]
                if moved
                    || (!LEGACY_RULES_091A
                        && db.card(ctx.card).id == "en-passant"
                        && st.find_uid(uid).is_some())
                {
                    if let Some(b) = bind {
                        ctx.bind(b.clone(), Bound::Unit(uid));
                    }
                }
            }
            // Jabberwock: also pull enemy face-down planned characters, in plan
            // order, after already-revealed ones (A7). Not a `moved` event — a
            // face-down card cannot be reacted to. [A38] [A52]
            if *include_face_down {
                pull_face_down_targets(db, st, target, to, dest, ctx);
            }
        }
        Effect::ReturnToHand { target, bind, and_across } => {
            let mut refs = select(db, st, target, ctx);
            if and_across == &Some(true) {
                let mut extra = Vec::new();
                for r in &refs {
                    if let Ref::Unit(q, l, s) = r {
                        let opp = 1 - q;
                        if st.board[opp][*l][*s].is_some() {
                            extra.push(Ref::Unit(opp, *l, *s));
                        }
                    }
                }
                refs.extend(extra);
            }
            if refs.is_empty() && matches!(target.pick, Pick::This) && ctx.self_uid.is_none() {
                if let Some(uid) = add_to_hand(db, st, p, ctx.card, 0, false, false, ctx.depth) {
                    st.note_known_hand(p, uid, ctx.card);
                    ctx.spell_to_hand = true;
                    if let Some(b) = bind {
                        ctx.bind(b.clone(), Bound::Hand(p, uid));
                    }
                }
            }
            for r in refs {
                match r {
                    Ref::Unit(q, l, s) => {
                        stamp_muted_if_stripped(db, st, q, l, s);
                        let Some(u) = st.board[q][l][s].take() else { continue };
                        st.returned_to_hand_this_game = st.returned_to_hand_this_game.saturating_add(1);
                        let pd = u.power - db.card(u.card).power;
                        let hd = u.health - db.card(u.card).health;
                        let subject = u.uid;
                        let card = u.card;
                        let muted = u.muted;
                        fire_field_listeners(
                            db,
                            st,
                            |t| matches!(t, Trigger::ReturnedToHand { .. }),
                            q,
                            Some(l),
                            Some(subject),
                            Some(card),
                            ctx.depth,
                            true,
                            Some((l, s)),
                            None,
                        );
                        // Tokens go to hand like any other character (A71). Dying or
                        // discarded tokens still skip the graveyard.
                        if let Some(uid) = add_to_hand(db, st, q, card, 0, false, muted, ctx.depth) {
                            add_hand_delta(st, uid, pd, hd);
                            st.note_known_hand(q, uid, card);
                            ctx.self_uid = Some(uid);
                            if let Some(b) = bind {
                                ctx.bind(b.clone(), Bound::Hand(q, uid));
                            }
                        }
                    }
                    Ref::Graveyard(q, i) => {
                        if i < st.players[q].graveyard.len() {
                            let card = st.players[q].graveyard[i];
                            if let Some((pd, hd, muted)) = take_gy_card(st, q, card) {
                                if let Some(uid) = add_to_hand(db, st, q, card, 0, false, muted, ctx.depth) {
                                    add_hand_delta(st, uid, pd, hd);
                                    st.note_known_hand(q, uid, card);
                                    ctx.self_uid = Some(uid);
                                    ctx.listen_zone = Zone::Hand;
                                    if let Some(b) = bind {
                                        ctx.bind(b.clone(), Bound::Hand(q, uid));
                                    }
                                }
                            }
                        }
                    }
                    Ref::Hand(..) => {}
                    _ => {}
                }
            }
        }
        Effect::Mana { amount, when, player } => {
            let who: Vec<usize> = match player.as_deref() {
                Some("opponent") => vec![1 - p],
                Some("both") => vec![p, 1 - p],
                _ => vec![p],
            };
            for w in who {
                let pl = &mut st.players[w];
                match when.as_str() {
                    "now" => pl.mana = (pl.mana + amount).max(0),
                    "nextRound" => pl.bonus_next_round += amount,
                    _ => pl.mana_perm = (pl.mana_perm + amount).max(0),
                }
            }
        }
        Effect::Choose { options } => {
            let i = if ctx.choices.is_empty() { 0 } else { ctx.choices.remove(0) as usize };
            if let Some(opt) = options.get(i.min(options.len() - 1)) {
                run(db, st, opt, ctx);
            }
        }
        Effect::If { cond, then, otherwise } => {
            // Missing bind is not "the bound card failed the filter": skip
            // both branches (Necromancer empty hand does nothing). [game data 0.9.1]
            let skip_unbound = !LEGACY_RULES_091A
                && matches!(cond, Condition::BoundMatches { reference, .. } if ctx.bound(reference).is_none());
            if skip_unbound {
            } else if cond_ok(db, st, cond, ctx) {
                run(db, st, then, ctx);
            } else if let Some(o) = otherwise {
                run(db, st, o, ctx);
            }
        }
        Effect::Delayed { at, effects } => {
            // Discard a bound hand card before combat this round or next. [A31]
            let round = if at == "beforeCombat" {
                st.round
            } else if at == "beforeCombatNextRound" {
                st.round + 1
            } else {
                return;
            };
            for e in effects {
                if let Effect::Discard { target, .. } = e {
                    if let Some(Bound::Hand(q, uid)) = target.reference.as_ref().and_then(|r| ctx.bound(r)) {
                        if let Some(h) = st.players[q].hand.iter_mut().find(|h| h.uid == uid) {
                            h.discard_before_combat = Some(round);
                        }
                    }
                }
            }
        }
        Effect::Emblem { until, .. } => {
            st.players[p].emblems.push(Emblem { card: ctx.card, until_end_of_round: until == "endOfRound" });
        }
        Effect::Transform { target, into, copy_of } => {
            let spec = if let Some(sel) = copy_of {
                copy_spec(db, st, sel, ctx, false)
            } else if let Some(name) = into {
                db.id(name).ok().map(|cid| spec_from_card(db, cid))
            } else {
                None
            };
            let Some(spec) = spec else { return };
            for r in select(db, st, target, ctx) {
                transform_ref(db, st, r, spec.clone());
            }
        }
        Effect::Chance { percent, effects } => {
            if st.rng.chance(*percent) {
                run(db, st, effects, ctx);
            }
        }
        Effect::DestroyDeck { player } => {
            let who: Vec<usize> = match player.as_str() {
                "opponent" => vec![1 - p],
                "both" => vec![p, 1 - p],
                _ => vec![p],
            };
            for w in who {
                pad_deck(st, w);
                let cards: Vec<CardId> = st.players[w].deck.drain(..).collect();
                let deltas = std::mem::take(&mut st.deck_delta[w]);
                let muteds = std::mem::take(&mut st.deck_muted[w]);
                st.known_first_char[w] = None;
                st.known_deck[w].clear();
                if LEGACY_RULES_091A {
                    continue;
                }
                // Destroyed, not discarded: owners' graveyards, no on-discard.
                // [game data 0.9.1]
                for (i, card) in cards.into_iter().enumerate() {
                    if db.card(card).token {
                        continue;
                    }
                    let (pd, hd) = deltas.get(i).copied().unwrap_or((0, 0));
                    let muted = muteds.get(i).copied().unwrap_or(false);
                    push_gy(st, w, card, pd, hd, muted);
                }
            }
        }
        Effect::RuinLocation { target } => {
            for r in select(db, st, target, ctx) {
                if let Ref::Location(l) = r {
                    st.locations[l].ruined = true;
                }
            }
            if let Some(l) = ctx.loc {
                // "Ruin this location" with pick:all of:location scope:here
                if matches!(target.pick, Pick::All) && target.of == Some(Of::Location) {
                    st.locations[l].ruined = true;
                }
            }
        }
        Effect::RemoveAbilities { target } => {
            for r in select(db, st, target, ctx) {
                if let Ref::Unit(q, l, s) = r {
                    if let Some(u) = st.board[q][l][s].as_mut() {
                        if !LEGACY_RULES_091A {
                            strip_stored_keywords(db, u);
                        }
                        u.muted = true;
                    }
                }
            }
        }
        Effect::Repeat { what } => {
            if what == "nextSpell" {
                st.repeat_next_spell[p] = st.repeat_next_spell[p].saturating_add(1);
            }
        }
        Effect::ShuffleIntoDeck { card, count, player } => {
            let Ok(cid) = db.id(card) else { return };
            let who: Vec<usize> = match player.as_str() {
                "opponent" => vec![1 - p],
                "both" => vec![p, 1 - p],
                _ => vec![p],
            };
            for w in who {
                st.known_first_char[w] = None;
                for _ in 0..*count {
                    pad_deck(st, w);
                    st.players[w].deck.push(cid);
                    st.deck_delta[w].push((0, 0));
                    st.deck_muted[w].push(false);
                }
                st.note_known_deck(w, cid, *count as usize);
            }
        }
        Effect::Cast { card } => {
            let Ok(cid) = db.id(card) else { return };
            if let Some(b) = &db.card(cid).spell {
                let mut nested = ctx.clone();
                nested.card = cid;
                run(db, st, &b.effects, &mut nested);
                ctx.targets = nested.targets;
                ctx.choices = nested.choices;
                ctx.bindings = nested.bindings;
            }
        }
        Effect::Unknown => {}
    }
}

#[derive(Clone)]
struct SummonSpec {
    card: CardId,
    power: i32,
    health: i32,
    traits: Traits,
    muted: bool,
}

fn spec_from_card(db: &CardDb, card: CardId) -> SummonSpec {
    let c = db.card(card);
    SummonSpec { card, power: c.power, health: c.health, traits: c.traits.clone(), muted: false }
}

fn copy_spec(db: &CardDb, st: &mut State, sel: &Selector, ctx: &mut Ctx, base: bool) -> Option<SummonSpec> {
    // A74: `copyOf` a destroyed cost uses the snapshot from the moment of
    // destruction, not the unit currently on that space (Rebirth).
    if matches!(sel.pick, Pick::Bound) {
        if let Some(Bound::Dead { card, .. }) = sel.reference.as_ref().and_then(|r| ctx.bound(r)) {
            let _ = base;
            return Some(spec_from_card(db, card));
        }
    }
    let r = select(db, st, sel, ctx).into_iter().next();
    match r {
        Some(Ref::Unit(q, l, s)) => {
            let u = st.board[q][l][s].as_ref()?;
            if base {
                Some(spec_from_card(db, u.card))
            } else {
                Some(with_view(db, st, |v| SummonSpec {
                    card: u.card,
                    power: power_from(v, st, q, l, s),
                    health: health_from(v, st, q, l, s),
                    traits: traits_from(v, db, st, q, l, s),
                    muted: u.muted,
                }))
            }
        }
        Some(Ref::Graveyard(q, i)) => {
            let card = *st.players[q].graveyard.get(i)?;
            if base {
                Some(spec_from_card(db, card))
            } else {
                let (pd, hd) = st.gy_delta[q].get(i).copied().unwrap_or((0, 0));
                let muted = st.gy_muted[q].get(i).copied().unwrap_or(false);
                let c = db.card(card);
                Some(SummonSpec { card, power: c.power + pd, health: c.health + hd, traits: c.traits.clone(), muted })
            }
        }
        Some(Ref::Hand(q, uid)) => {
            let h = st.players[q].hand.iter().find(|h| h.uid == uid)?;
            if base {
                Some(spec_from_card(db, h.card))
            } else {
                let (pd, hd) = st.hand_deltas.iter().find(|(u, _, _)| *u == uid).map(|(_, a, b)| (*a, *b)).unwrap_or((0, 0));
                let c = db.card(h.card);
                Some(SummonSpec { card: h.card, power: c.power + pd, health: c.health + hd, traits: c.traits.clone(), muted: h.muted })
            }
        }
        None if matches!(sel.pick, Pick::EventSubject) => {
            let card = ctx.subject_card?;
            if base {
                Some(spec_from_card(db, card))
            } else {
                // Discarded character: printed + gy deltas of the top matching GY card.
                let p = ctx.player;
                if let Some(i) = st.players[p].graveyard.iter().rposition(|&c| c == card) {
                    let (pd, hd) = st.gy_delta[p].get(i).copied().unwrap_or((0, 0));
                    let muted = st.gy_muted[p].get(i).copied().unwrap_or(false);
                    let c = db.card(card);
                    Some(SummonSpec { card, power: c.power + pd, health: c.health + hd, traits: c.traits.clone(), muted })
                } else {
                    Some(spec_from_card(db, card))
                }
            }
        }
        _ => None,
    }
}

fn deck_summon_spec(
    db: &CardDb,
    st: &mut State,
    sel: &Selector,
    ctx: &mut Ctx,
    place: &Where,
) -> Option<SummonSpec> {
    let p = match place.side {
        Some(Side::Enemy) => 1 - ctx.player,
        _ => ctx.player,
    };
    let loc = match place.location.as_deref().unwrap_or("here") {
        "here" => ctx.loc?,
        _ => return None,
    };
    if st.empty_spaces(p, loc).is_empty() {
        return None;
    }
    let r = select(db, st, sel, ctx).into_iter().next()?;
    match r {
        Ref::Deck(q, i) => {
            if i >= st.players[q].deck.len() {
                return None;
            }
            let (card, (pd, hd), muted) = take_deck_remove(st, q, i);
            let c = db.card(card);
            Some(SummonSpec {
                card,
                power: c.power + pd,
                health: c.health + hd,
                traits: c.traits.clone(),
                muted,
            })
        }
        _ => None,
    }
}

fn gy_summon_spec(db: &CardDb, st: &mut State, sel: &Selector, ctx: &mut Ctx) -> Option<SummonSpec> {
    let r = select(db, st, sel, ctx).into_iter().next()?;
    match r {
        Ref::Graveyard(q, i) => {
            if i >= st.players[q].graveyard.len() {
                return None;
            }
            pad_gy(st, q);
            let card = st.players[q].graveyard.remove(i);
            let (pd, hd) = if i < st.gy_delta[q].len() { st.gy_delta[q].remove(i) } else { (0, 0) };
            let muted = if i < st.gy_muted[q].len() { st.gy_muted[q].remove(i) } else { false };
            let c = db.card(card);
            Some(SummonSpec { card, power: c.power + pd, health: c.health + hd, traits: c.traits.clone(), muted })
        }
        Ref::Unit(..) | _ => {
            // pick:self from a GY listener: take this card from GY.
            let card = ctx.card;
            let p = ctx.player;
            let (pd, hd, muted) = take_gy_card(st, p, card)?;
            let c = db.card(card);
            Some(SummonSpec { card, power: c.power + pd, health: c.health + hd, traits: c.traits.clone(), muted })
        }
    }
}

fn summon_spec(
    db: &CardDb,
    st: &mut State,
    ctx: &mut Ctx,
    spec: SummonSpec,
    w: &Where,
    from_gy: bool,
    reveal: bool,
    skip_garden: bool,
) -> bool {
    let p = match w.side {
        Some(Side::Enemy) => 1 - ctx.player,
        _ => ctx.player,
    };
    // `space: random` + `location: random` / `anotherRandom`: one uniform draw
    // over empty (location, space) pairs, not location-then-space. Several
    // summons redraw each time. [game data 0.9.1]
    let uniform_slot: Option<(usize, usize)> = if !LEGACY_RULES_091A && w.space == "random" {
        match w.location.as_deref() {
            Some("random") => {
                let opts: Vec<(usize, usize)> = (0..LOCATIONS)
                    .flat_map(|l| st.empty_spaces(p, l).into_iter().map(move |s| (l, s)))
                    .collect();
                st.rng.pick(&opts)
            }
            Some("anotherRandom") | Some("other") => {
                let here = ctx.loc;
                let opts: Vec<(usize, usize)> = (0..LOCATIONS)
                    .filter(|&l| Some(l) != here)
                    .flat_map(|l| st.empty_spaces(p, l).into_iter().map(move |s| (l, s)))
                    .collect();
                st.rng.pick(&opts)
            }
            _ => None,
        }
    } else {
        None
    };
    let locs: Vec<usize> = if let Some((l, _)) = uniform_slot {
        vec![l]
    } else if w.space == "previous" {
        ctx.prev_loc.into_iter().collect()
    } else if w.space == "chosen" {
        (0..LOCATIONS).collect()
    } else {
        match w.location.as_deref().unwrap_or("here") {
            "here" => ctx.loc.into_iter().collect(),
            "each" => (0..LOCATIONS).collect(),
            "eachOther" => (0..LOCATIONS).filter(|&l| Some(l) != ctx.loc).collect(),
            "random" => {
                let opts: Vec<usize> = (0..LOCATIONS).filter(|&l| !st.empty_spaces(p, l).is_empty()).collect();
                st.rng.pick(&opts).into_iter().collect()
            }
            "anotherRandom" | "other" => {
                let opts: Vec<usize> = (0..LOCATIONS).filter(|&l| Some(l) != ctx.loc && !st.empty_spaces(p, l).is_empty()).collect();
                st.rng.pick(&opts).into_iter().collect()
            }
            _ => Vec::new(),
        }
    };
    // `reveal: false` (tokens, GY/deck, Tweedledum, Echo Cavern, …): place one,
    // `after_summon`, then the next. `reveal: true` (Cloning Lab / Reflecting
    // Pool): place every copy first, then On Reveal left to right, then
    // `after_summon`. Copies are summoned, not played: no `played` events, no
    // `played_this_round`.
    let mut placed: Vec<(Uid, usize, usize)> = Vec::new();
    let mut any = false;
    for l in locs {
        let spaces: Vec<usize> = match w.space.as_str() {
            "this" => ctx.space.filter(|&s| st.space_free(p, l, s)).into_iter().collect(),
            "previous" => ctx.prev_space.filter(|&s| st.space_free(p, l, s)).into_iter().collect(),
            "chosen" => match ctx.targets.first().copied() {
                Some(Target::Space { l: tl, s }) => {
                    ctx.targets.remove(0);
                    let l2 = tl as usize;
                    let s = s as usize;
                    if l2 == l && st.space_free(p, l, s) {
                        vec![s]
                    } else if st.space_free(p, l2, s) {
                        let uid = place_copied(db, st, p, l2, s, &spec);
                        any = true;
                        if reveal {
                            placed.push((uid, p, l2));
                        } else {
                            after_summon(db, st, uid, p, l2, from_gy, ctx.depth, skip_garden);
                        }
                        Vec::new()
                    } else {
                        Vec::new()
                    }
                }
                _ => Vec::new(),
            },
            "random" => {
                if let Some((_, s)) = uniform_slot {
                    if st.space_free(p, l, s) {
                        vec![s]
                    } else {
                        Vec::new()
                    }
                } else {
                    st.rng.pick(&st.empty_spaces(p, l)).into_iter().collect()
                }
            }
            "each" | "fill" => st.empty_spaces(p, l),
            _ => Vec::new(),
        };
        for s in spaces {
            let uid = place_copied(db, st, p, l, s, &spec);
            any = true;
            if reveal {
                placed.push((uid, p, l));
            } else {
                after_summon(db, st, uid, p, l, from_gy, ctx.depth, skip_garden);
            }
        }
    }
    if reveal {
        for &(uid, _, _) in &placed {
            reveal_summoned(db, st, uid, ctx.depth);
        }
        for &(uid, p, l) in &placed {
            after_summon(db, st, uid, p, l, from_gy, ctx.depth, skip_garden);
        }
    }
    any
}

/// On Reveal for a `reveal:true` summon. Empty targets/choices: a copy has no
/// player-chosen target or space (ASSUMED), so that part does nothing and
/// cannot consume the original's or later plays' targets.
fn reveal_summoned(db: &CardDb, st: &mut State, uid: Uid, depth: u32) {
    let Some((p, l, s)) = st.find_uid(uid) else { return };
    let mut ctx = unit_ctx(st, p, l, s, uid);
    ctx.depth = depth + 1;
    run_own_reveal(db, st, uid, &mut ctx);
}

fn place_copied(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, spec: &SummonSpec) -> Uid {
    let uid = place_unit(db, st, p, l, s, spec.card);
    if let Some(u) = st.board[p][l][s].as_mut() {
        u.power = spec.power;
        u.health = spec.health;
        u.traits = spec.traits.clone();
        u.damage = 0;
        u.muted = spec.muted;
    }
    stamp_muted_if_stripped(db, st, p, l, s);
    uid
}

fn after_summon(
    db: &CardDb,
    st: &mut State,
    uid: Uid,
    p: usize,
    l: usize,
    from_gy: bool,
    depth: u32,
    skip_garden: bool,
) {
    fire_enters_play(db, st, uid, depth);
    fire_summoned(db, st, uid, depth, skip_garden);
    if from_gy {
        fire_own(db, st, uid, |t| matches!(t, Trigger::EnterFromGraveyard), depth);
        fire_location_event(db, st, l, |t| matches!(t, Trigger::EnterFromGraveyard), Some(uid), None, p, depth);
    }
    fire_filled(db, st, p, l, depth);
}

fn transform_ref(db: &CardDb, st: &mut State, r: Ref, spec: SummonSpec) {
    match r {
        Ref::Unit(q, l, s) => {
            if let Some(u) = st.board[q][l][s].as_mut() {
                u.card = spec.card;
                u.power = spec.power;
                u.health = spec.health;
                u.traits = spec.traits;
                u.damage = 0;
                u.muted = false;
                u.eor_power = 0;
                u.eor_health = 0;
                u.eor_grant = Traits::default();
                u.doomed = false;
            }
        }
        Ref::Hand(q, uid) => {
            if let Some(h) = st.players[q].hand.iter_mut().find(|h| h.uid == uid) {
                h.card = spec.card;
            }
            st.hand_deltas.retain(|(u, _, _)| *u != uid);
            st.note_known_hand(q, uid, spec.card);
        }
        _ => {}
    }
    let _ = db;
}

fn grant_until_eor(u: &mut Unit, g: &Traits) {
    let mut added = Traits::default();
    if g.first_strike && !u.traits.first_strike {
        added.first_strike = true;
        u.traits.first_strike = true;
    }
    if g.double_attack && !u.traits.double_attack {
        added.double_attack = true;
        u.traits.double_attack = true;
    }
    if g.trample && !u.traits.trample {
        added.trample = true;
        u.traits.trample = true;
    }
    if g.deathtouch && !u.traits.deathtouch {
        added.deathtouch = true;
        u.traits.deathtouch = true;
    }
    if g.defender && !u.traits.defender {
        added.defender = true;
        u.traits.defender = true;
    }
    if g.shield && !u.traits.shield {
        added.shield = true;
        u.traits.shield = true;
    }
    if g.rebirth && !u.traits.rebirth {
        added.rebirth = true;
        u.traits.rebirth = true;
    }
    if g.movable && !u.traits.movable {
        added.movable = true;
        u.traits.movable = true;
    }
    if g.stun && !u.traits.stun {
        added.stun = true;
        u.traits.stun = true;
    }
    if g.temporary && !u.traits.temporary {
        added.temporary = true;
        u.traits.temporary = true;
    }
    if let Some(n) = g.snipe {
        if u.traits.snipe.is_none() {
            added.snipe = Some(n);
            u.traits.snipe = Some(n);
        }
    }
    u.eor_grant.merge(&added);
}

fn add_deck_delta(st: &mut State, p: usize, i: usize, dp: i32, dh: i32) {
    pad_deck(st, p);
    if i < st.deck_delta[p].len() {
        st.deck_delta[p][i].0 += dp;
        st.deck_delta[p][i].1 += dh;
    }
}

fn trait_from_key(k: &str) -> Traits {
    let mut t = Traits::default();
    match k {
        "firstStrike" => t.first_strike = true,
        "doubleAttack" => t.double_attack = true,
        "trample" => t.trample = true,
        "deathtouch" => t.deathtouch = true,
        "defender" => t.defender = true,
        "shield" => t.shield = true,
        "rebirth" => t.rebirth = true,
        "movable" => t.movable = true,
        "stun" => t.stun = true,
        "snipe" => t.snipe = Some(1),
        "temporary" => t.temporary = true,
        _ => {}
    }
    t
}

fn trait_key_present(t: &Traits, k: &str) -> bool {
    match k {
        "firstStrike" => t.first_strike,
        "doubleAttack" => t.double_attack,
        "trample" => t.trample,
        "deathtouch" => t.deathtouch,
        "defender" => t.defender,
        "shield" => t.shield,
        "rebirth" => t.rebirth,
        "movable" => t.movable,
        "stun" => t.stun,
        "snipe" => t.snipe.is_some(),
        "temporary" => t.temporary,
        _ => false,
    }
}

/// Uniform among `keys` the unit does not already have (printed, granted, or
/// static). None if it has all of them — no RNG consumed. Move is `movable`.
fn pick_missing_trait_key<'a>(
    db: &CardDb,
    st: &mut State,
    p: usize,
    l: usize,
    s: usize,
    keys: &'a [String],
) -> Option<&'a str> {
    let have = unit_traits(db, st, p, l, s);
    let mut n = 0usize;
    for k in keys {
        if !trait_key_present(&have, k) {
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let mut i = st.rng.below(n);
    for k in keys {
        if !trait_key_present(&have, k) {
            if i == 0 {
                return Some(k.as_str());
            }
            i -= 1;
        }
    }
    None
}

// ---------------------------------------------------------------- damage

fn damage_mult_live(db: &CardDb, st: &State) -> bool {
    for l in 0..LOCATIONS {
        if loc_live(st, l) && db.location(st.locations[l].id).has_damage_mult {
            return true;
        }
    }
    for p in 0..2 {
        for e in &st.players[p].emblems {
            if let Some(Ability::Static { modifier: Modifier::DamageMultiplier { .. }, .. }) = emblem_ability(db, e.card) {
                return true;
            }
        }
    }
    if !db.any_unit_damage_mult {
        return false;
    }
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if let Some(u) = st.board[p][l][s].as_ref() {
                    if !u.muted && db.card(u.card).has_damage_mult {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn multiplier(db: &CardDb, st: &State, dest_l: usize, src_player: Option<usize>) -> i32 {
    if !damage_mult_live(db, st) {
        return 1;
    }
    let mut m = 1;
    each_live_static(db, st, |src, modif| {
        if let Modifier::DamageMultiplier { factor, from, scope } = modif {
            if !scope_covers(*scope, src.loc(), dest_l) {
                return;
            }
            if let Some(from) = from {
                let Some(sp) = src_player else { return };
                let ally = match src {
                    StaticFrom::Unit(p, _, _) | StaticFrom::Emblem(p) => sp == p,
                    StaticFrom::Loc(_) => true, // location `from` is relative to the dealer vs anyone
                };
                let ok = match from {
                    Side::Any => true,
                    Side::Ally => match src {
                        StaticFrom::Loc(_) => true,
                        _ => ally,
                    },
                    Side::Enemy => match src {
                        StaticFrom::Loc(_) => true,
                        _ => !ally,
                    },
                };
                if !ok {
                    return;
                }
            }
            m *= factor;
        }
    });
    m
}

/// On Kill (Huntsman): fires only if the killer still has more than 0 Health
/// after the damage exchange. Simultaneous trades queue until both hits land.
/// No location currently uses `event: kill`. [game data 0.9.1]
fn fire_kill(db: &CardDb, st: &mut State, killer: Uid, depth: u32) {
    fire_own(db, st, killer, |t| matches!(t, Trigger::Kill), depth);
    if let Some((kp, kl, _)) = st.find_uid(killer) {
        fire_location_event(db, st, kl, |t| matches!(t, Trigger::Kill), Some(killer), None, kp, depth);
    }
}

fn fire_kill_if_alive(db: &CardDb, st: &mut State, killer: Uid, depth: u32) {
    let Some((kp, kl, ks)) = st.find_uid(killer) else { return };
    if unit_remaining(db, st, kp, kl, ks) <= 0 {
        return;
    }
    fire_kill(db, st, killer, depth);
}

fn queue_or_fire_kill(db: &CardDb, st: &mut State, killer: Uid, depth: u32) {
    if LEGACY_RULES_091A {
        fire_kill(db, st, killer, depth);
        return;
    }
    if st.defer_kills {
        st.pending_kills.push((killer, depth));
        return;
    }
    fire_kill_if_alive(db, st, killer, depth);
}

fn flush_kills(db: &CardDb, st: &mut State) {
    let pending = std::mem::take(&mut st.pending_kills);
    for (killer, depth) in pending {
        fire_kill_if_alive(db, st, killer, depth);
    }
}

fn with_deferred_kills(db: &CardDb, st: &mut State, f: impl FnOnce(&mut State)) {
    if LEGACY_RULES_091A {
        f(st);
        return;
    }
    st.defer_kills = true;
    f(st);
    st.defer_kills = false;
    flush_kills(db, st);
}

/// Deal damage to a character. Returns (dealt, excess beyond its remaining health, survived).
fn damage_unit(db: &CardDb, st: &mut State, q: usize, l: usize, s: usize, amount: i32, src: DamageSrc, depth: u32) -> (i32, i32, bool) {
    let amount = amount * multiplier(db, st, l, src.player);
    let before = unit_remaining(db, st, q, l, s).max(0);
    let doomed = st.board[q][l][s].as_ref().map_or(true, |u| u.doomed);
    if st.board[q][l][s].is_none() {
        return (0, 0, false);
    }
    if amount <= 0 {
        return (0, 0, before > 0 && !doomed);
    }
    if prevent_damage(db, st, q, l, s, src) {
        return (0, 0, before > 0 && !doomed);
    }
    // A10/A33: only an effective Shield absorbs. A printed Shield stripped by
    // removeAbilities / mute (Anti-Magic Vault, Holy Water) stays in the stored
    // traits but must not block the hit.
    let shielded = st.board[q][l][s].as_ref().is_some_and(|u| u.traits.shield)
        && unit_traits(db, st, q, l, s).shield;
    let Some(u) = st.board[q][l][s].as_mut() else { return (0, 0, false) };
    if shielded {
        u.traits.shield = false; // A10: one whole damage event
        return (0, 0, true);
    }
    u.damage += amount;
    if src.deathtouch {
        u.doomed = true;
    }
    let excess = (amount - before).max(0);
    let survived = (before - amount) > 0 && !u.doomed;
    let uid = u.uid;
    // A21: damaged fires even if this damage kills the unit.
    fire_own(db, st, uid, |t| matches!(t, Trigger::Damaged), depth);
    fire_location_event(db, st, l, |t| matches!(t, Trigger::Damaged), Some(uid), None, q, depth);
    if survived {
        fire_own(db, st, uid, |t| matches!(t, Trigger::SurvivedDamage { .. }), depth);
        fire_location_event(db, st, l, |t| matches!(t, Trigger::SurvivedDamage { .. }), Some(uid), None, q, depth);
        fire_field_listeners(
            db,
            st,
            |t| matches!(t, Trigger::SurvivedDamage { .. }),
            q,
            Some(l),
            Some(uid),
            None,
            depth,
            true,
            None,
            None,
        );
    } else if let Some(killer) = src.uid {
        if src.player.is_some_and(|sp| sp != q) {
            queue_or_fire_kill(db, st, killer, depth);
        }
    }
    (amount, excess, survived)
}

fn prevent_damage(db: &CardDb, st: &State, q: usize, l: usize, s: usize, src: DamageSrc) -> bool {
    let Some(src_uid) = src.uid else { return false };
    let Some((sp, sl, ss)) = st.find_uid(src_uid) else { return false };
    if unit_silenced(db, st, q, l, s) {
        return false;
    }
    let Some(u) = st.board[q][l][s].as_ref() else { return false };
    if u.muted {
        return false;
    }
    let src_traits = unit_traits(db, st, sp, sl, ss);
    for ab in &db.card(u.card).abilities {
        let Ability::Static { modifier: Modifier::PreventDamage { from, filter }, .. } = ab else {
            continue;
        };
        if let Some(from) = from {
            let ally = sp == q;
            // Billy Goats (the only preventDamage cards): ignore Defender
            // damage from any source, including an ally. [game data 0.9.1]
            let from = if LEGACY_RULES_091A {
                *from
            } else {
                Side::Any
            };
            let ok = match from {
                Side::Any => true,
                Side::Ally => ally,
                Side::Enemy => !ally,
            };
            if !ok {
                continue;
            }
        }
        if let Some(f) = filter {
            if f.has_trait.as_deref() == Some("defender") && !src_traits.defender {
                continue;
            }
        }
        return true;
    }
    false
}

fn redirects(db: &CardDb, st: &State, p: usize) -> bool {
    if !db.any_unit_redirect {
        return false;
    }
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            let Some(u) = st.board[p][l][s].as_ref() else { continue };
            if !db.card(u.card).has_redirect {
                continue;
            }
            if !unit_silenced(db, st, p, l, s) {
                return true;
            }
        }
    }
    false
}

/// 3.2–3.4: damage a barrier; a destroyed barrier respawns at once and excess is lost.
fn damage_barrier(db: &CardDb, st: &mut State, q: usize, l: usize, amount: i32, src: DamageSrc, depth: u32) {
    damage_barrier_ex(db, st, q, l, amount, src, depth, true);
}

/// `apply_mult`: location/card damage multipliers (Amplifying Amphitheatre, Bell Witch).
/// Trample overflow is already scaled with the unit hit; do not multiply again.
fn damage_barrier_ex(
    db: &CardDb,
    st: &mut State,
    mut q: usize,
    l: usize,
    amount: i32,
    src: DamageSrc,
    depth: u32,
    apply_mult: bool,
) {
    let amount = if apply_mult {
        amount * multiplier(db, st, l, src.player)
    } else {
        amount
    };
    if amount <= 0 {
        return;
    }
    let redirectable = match src.kind {
        DamageKind::SpellOrAbility => true,
        DamageKind::Snipe | DamageKind::TrampleOverflow if !LEGACY_RULES_091A => true,
        _ => false,
    };
    if redirectable && redirects(db, st, q) && !redirects(db, st, 1 - q) {
        q = 1 - q; // Boitata
    }
    let b = &mut st.players[q].barriers[l];
    if b.hp <= 0 {
        return; // the losing barrier stays broken (no respawn); nothing more to hit
    }
    if b.shield {
        b.shield = false;
        return;
    }
    b.hp -= amount;
    if b.hp <= 0 && st.players[q].destroyed + 1 >= BARRIERS_TO_LOSE {
        // 3.4: this destruction loses the game, so the barrier does not respawn;
        // it stays at 0 HP for the final board.
        b.hp = 0;
        st.players[q].destroyed += 1;
    } else if b.hp <= 0 {
        let respawn = st.locations[l].revealed
            && db.location_abilities(st.locations[l].id).iter().find_map(|a| match a {
                Ability::Static { modifier: Modifier::BarrierRespawn { health }, .. } => Some(*health),
                _ => None,
            }).is_some();
        let max = if respawn {
            db.location_abilities(st.locations[l].id).iter().find_map(|a| match a {
                Ability::Static { modifier: Modifier::BarrierRespawn { health }, .. } => Some(*health),
                _ => None,
            }).unwrap()
        } else {
            BARRIER_RESPAWN
        };
        let b = &mut st.players[q].barriers[l];
        *b = Barrier { hp: max, max, respawned: true, shield: false };
        st.players[q].destroyed += 1;
    }
    // `side` on barrierDamaged is whose barrier was hit (the listener's "you"),
    // not who dealt the damage. eventSubject is the damager.
    if let Some(sp) = src.player {
        if sp != q {
            if let Some(uid) = src.uid {
                fire_own(db, st, uid, |t| matches!(t, Trigger::DamagesBarrier), depth);
                if let Some((kp, kl, _)) = st.find_uid(uid) {
                    fire_location_event(db, st, kl, |t| matches!(t, Trigger::DamagesBarrier), Some(uid), None, kp, depth);
                }
            }
            fire_field_listeners(db, st, |t| matches!(t, Trigger::BarrierDamaged { .. }), q, Some(l), src.uid, None, depth, false, None, None);
            fire_location_event(db, st, l, |t| matches!(t, Trigger::BarrierDamaged { .. }), src.uid, None, q, depth);
        }
    }
}

fn check_outcome(st: &mut State) {
    if st.outcome.is_some() {
        return;
    }
    let lost = [st.players[0].destroyed >= BARRIERS_TO_LOSE, st.players[1].destroyed >= BARRIERS_TO_LOSE];
    st.outcome = match lost {
        [true, true] => Some(Outcome::Draw), // A3
        [true, false] => Some(Outcome::Win(1)),
        [false, true] => Some(Outcome::Win(0)),
        _ => None,
    };
    if st.outcome.is_some() {
        st.phase = Phase::Over;
    }
}

/// 6.2: remove dead characters, priority player's first, left to right; run
/// On Death; repeat until nothing more dies.
fn settle(db: &CardDb, st: &mut State) {
    check_outcome(st);
    for _ in 0..MAX_DEPTH {
        let order = [st.priority as usize, 1 - st.priority as usize];
        let dead = with_view(db, st, |v| {
            let mut dead = Vec::new();
            for p in order {
                for l in 0..LOCATIONS {
                    for s in 0..SPACES {
                        if let Some(u) = &st.board[p][l][s] {
                            if remaining_from(v, st, p, l, s) <= 0 || u.doomed {
                                dead.push((p, l, s));
                            }
                        }
                    }
                }
            }
            dead
        });
        if dead.is_empty() {
            break;
        }
        for (p, l, s) in dead {
            stamp_muted_if_stripped(db, st, p, l, s);
            let (silenced, death_off, rebirth) = with_view(db, st, |v| {
                let muted = st.board[p][l][s].as_ref().is_some_and(|u| u.muted);
                (muted || v.sil.unit[p][l][s], v.suppress_death[l], traits_from(v, db, st, p, l, s).rebirth)
            });
            let Some(u) = st.board[p][l][s].take() else { continue };
            let c = db.card(u.card);
            let pd = u.power - c.power;
            let hd = u.health - c.health;
            if !c.token {
                push_gy(st, p, u.card, pd, hd, u.muted);
            }
            if !silenced && !death_off {
                let extras = repeat_extras(db, st, "death", p, l);
                for (i, ab) in c.abilities.iter().enumerate() {
                    if let Ability::Triggered { on: Trigger::Death, effects, cond, first_only, once_per_round, .. } = ab {
                        let mut ctx = Ctx::new(p, u.card);
                        ctx.loc = Some(l);
                        ctx.space = Some(s);
                        ctx.ability_index = i as u16;
                        ctx.listen_zone = Zone::Graveyard;
                        run_triggered(db, st, effects.as_slice(), cond.as_ref(), *first_only, *once_per_round, false, &mut ctx);
                        for _ in 0..extras {
                            let mut ctx2 = Ctx::new(p, u.card);
                            ctx2.loc = Some(l);
                            ctx2.space = Some(s);
                            ctx2.listen_zone = Zone::Graveyard;
                            if let Some(cond) = cond {
                                if !cond_ok(db, st, cond, &mut ctx2) {
                                    continue;
                                }
                            }
                            if !consume_trigger_budget(st) {
                                break;
                            }
                            run(db, st, effects.as_slice(), &mut ctx2);
                        }
                    }
                }
                fire_this_gy_card(db, st, p, u.card, |t| matches!(t, Trigger::DeathOrDiscarded), Some(l), 0);
            }
            // Location death listens at the lane where the character died, even if
            // the unit's own On Death was silenced (A17: after the event card).
            fire_location_event(db, st, l, |t| matches!(t, Trigger::Death), Some(u.uid), Some(u.card), p, 0);
            if rebirth && st.board[p][l][s].is_none() {
                if !c.token {
                    let _ = pop_gy(st, p);
                }
                let uid = place_unit(db, st, p, l, s, u.card);
                let r = st.board[p][l][s].as_mut().unwrap();
                r.power = u.power;
                // Returns at 1 Health as damage, not as a lower max (6.6): the
                // client shows the reborn unit's Health in red and it can be healed.
                r.health = u.health.max(1);
                r.damage = r.health - 1;
                r.traits.rebirth = false;
                r.muted = u.muted;
                stamp_muted_if_stripped(db, st, p, l, s);
                // Rebirth is entering play (not a play from hand). [game data 0.9.1]
                if !LEGACY_RULES_091A {
                    fire_enters_play(db, st, uid, 0);
                }
                fire_own(db, st, uid, |t| matches!(t, Trigger::EnterFromGraveyard), 0);
                fire_location_event(db, st, l, |t| matches!(t, Trigger::EnterFromGraveyard), Some(uid), None, p, 0);
                fire_summoned(db, st, uid, 0, false);
                fire_filled(db, st, p, l, 0);
            }
        }
        check_outcome(st);
    }
}

// ---------------------------------------------------------------- combat

fn alive_from(v: &BoardView, st: &State, p: usize, l: usize, s: usize) -> bool {
    st.board[p][l][s].as_ref().is_some_and(|u| remaining_from(v, st, p, l, s) > 0 && !u.doomed)
}

fn attack_target_from(v: &BoardView, db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> Option<(usize, usize)> {
    let e = 1 - p;
    // A14 (playtest): a living character directly across takes the hit, Defender
    // or not. Defender only intercepts attacks that would otherwise hit the barrier.
    if alive_from(v, st, e, l, s) {
        return Some((l, s));
    }
    let guards = |x: usize| {
        st.board[e][l][x].as_ref().is_some_and(|u| {
            let t = traits_from(v, db, st, e, l, x);
            t.defender && !t.stun && remaining_from(v, st, e, l, x) > 0 && !u.doomed
        })
    };
    (0..SPACES).find(|&x| guards(x)).map(|d| (l, d))
}

struct StrikeSnap {
    uid: Uid,
    power: i32,
    snipe: Option<u32>,
    trample: bool,
    deathtouch: bool,
}

fn strike_snap_from(v: &BoardView, db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> Option<StrikeSnap> {
    let uid = st.board[p][l][s].as_ref()?.uid;
    let t = traits_from(v, db, st, p, l, s);
    Some(StrikeSnap {
        uid,
        power: power_from(v, st, p, l, s),
        snipe: t.snipe,
        trample: t.trample,
        deathtouch: t.deathtouch,
    })
}

fn read_strike_snap(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> Option<StrikeSnap> {
    if st.board[p][l][s].is_none() {
        return None;
    }
    with_view(db, st, |v| strike_snap_from(v, db, st, p, l, s))
}

/// `attack`: Snipe, Trample, and unblocked barrier hits. A Defender counter-strike
/// is not an attack: power (and Deathtouch) only, no Snipe/Trample to the barrier.
fn strike_with(
    db: &CardDb,
    st: &mut State,
    p: usize,
    l: usize,
    _s: usize,
    target: Option<(usize, usize)>,
    snap: StrikeSnap,
    attack: bool,
) {
    // The striker is identified by the snapshot, not by the space: in a
    // simultaneous pair the other hit may already have moved it (Wicked Witch's
    // survivedDamage move), and it still deals its snapshotted hit.
    let src = DamageSrc { player: Some(p), uid: Some(snap.uid), kind: DamageKind::Combat, deathtouch: snap.deathtouch };
    if attack {
        if let Some(n) = snap.snipe {
            let snipe_src = DamageSrc { kind: DamageKind::Snipe, ..src };
            damage_barrier(db, st, 1 - p, l, n as i32, snipe_src, 0);
        }
    }
    match target {
        Some((tl, ts)) if st.board[1 - p][tl][ts].is_some() => {
            let (_, excess, _) = damage_unit(db, st, 1 - p, tl, ts, snap.power, src, 0);
            if attack && snap.trample && excess > 0 {
                // Excess is from already-multiplied damage_unit; do not double it
                // again (5 into 2 HP at Amplifying = 10 dealt, 8 to the barrier).
                // [game data 0.9.1]
                let apply_mult = LEGACY_RULES_091A;
                let tramp_src = DamageSrc { kind: DamageKind::TrampleOverflow, ..src };
                damage_barrier_ex(db, st, 1 - p, l, excess, tramp_src, 0, apply_mult);
            }
        }
        _ if attack => damage_barrier(db, st, 1 - p, l, snap.power, src, 0),
        _ => {}
    }
    // The outcome is checked when the wave settles, so strikes in one wave
    // that destroy both players' second barriers make a draw (A3, A12).
}

/// One attack: Snipe hit, then the Power hit (blocked, trampling, or into the barrier).
fn strike(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, target: Option<(usize, usize)>) {
    let Some(snap) = read_strike_snap(db, st, p, l, s) else { return };
    strike_with(db, st, p, l, s, target, snap, true);
}

fn counter_strike(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, atk_s: usize) {
    let Some(snap) = read_strike_snap(db, st, p, l, s) else { return };
    strike_with(db, st, p, l, s, Some((l, atk_s)), snap, false);
}

/// A12 pair when an attack is redirected to a Defender on another space.
/// The Defender's hit is not an attack (no Snipe/Trample, no attack triggers, no
/// Double Attack). Simultaneous strikes snapshot power before either hit, so
/// survivedDamage (Berserker's Ring) does not raise the counter. Sequential
/// First Strike reads power when that strike resolves.
fn defender_exchange(db: &CardDb, st: &mut State, atk_p: usize, l: usize, atk_s: usize, def_s: usize) -> bool {
    let def_p = 1 - atk_p;
    let (atk_fs, def_alive, def_fs, atk_snap, def_snap) = with_view(db, st, |v| {
        let atk_fs = traits_from(v, db, st, atk_p, l, atk_s).first_strike;
        let def_alive = alive_from(v, st, def_p, l, def_s);
        let def_fs = def_alive && traits_from(v, db, st, def_p, l, def_s).first_strike;
        let atk_snap = strike_snap_from(v, db, st, atk_p, l, atk_s);
        let def_snap = if def_alive {
            strike_snap_from(v, db, st, def_p, l, def_s)
        } else {
            None
        };
        (atk_fs, def_alive, def_fs, atk_snap, def_snap)
    });
    if def_alive && atk_fs != def_fs {
        if atk_fs {
            strike(db, st, atk_p, l, atk_s, Some((l, def_s)));
            settle(db, st);
            if st.is_over() {
                return true;
            }
            if with_view(db, st, |v| alive_from(v, st, def_p, l, def_s)) {
                counter_strike(db, st, def_p, l, def_s, atk_s);
                settle(db, st);
            }
        } else {
            counter_strike(db, st, def_p, l, def_s, atk_s);
            settle(db, st);
            if st.is_over() {
                return true;
            }
            if with_view(db, st, |v| alive_from(v, st, atk_p, l, atk_s)) {
                strike(db, st, atk_p, l, atk_s, Some((l, def_s)));
                settle(db, st);
            }
        }
        return st.is_over();
    }
    with_deferred_kills(db, st, |st| {
        if let Some(snap) = atk_snap {
            strike_with(db, st, atk_p, l, atk_s, Some((l, def_s)), snap, true);
        }
        if let Some(snap) = def_snap {
            strike_with(db, st, def_p, l, def_s, Some((l, atk_s)), snap, false);
        }
    });
    settle(db, st);
    st.is_over()
}

/// One attack from `(p, l, s)`, including a Defender counter if the hit was redirected.
fn attack_from_space(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize) -> bool {
    let (alive, target) = with_view(db, st, |v| {
        (alive_from(v, st, p, l, s), attack_target_from(v, db, st, p, l, s))
    });
    if !alive {
        return st.is_over();
    }
    match target {
        Some((_, ts)) if ts != s => defender_exchange(db, st, p, l, s, ts),
        t => {
            strike(db, st, p, l, s, t);
            settle(db, st);
            st.is_over()
        }
    }
}

fn owner_letter(p: usize) -> char {
    if p == 0 { 'A' } else { 'B' }
}

/// Describe one (location, space) combat from a before/after snapshot.
/// Attribution: each attacker at this space caused the opponent's observed
/// unit damage/removals and barrier HP loss. No targeting rules are re-run.
fn combat_pair_label(db: &CardDb, l: usize, s: usize, attackers: &[usize], before: &State, after: &State) -> String {
    let mut parts: Vec<String> = Vec::new();
    for &p in attackers {
        let Some(att) = before.board[p][l][s].as_ref() else { continue };
        let aname = db.card(att.card).name.as_str();
        let aside = owner_letter(p);
        let e = 1 - p;
        let eside = owner_letter(e);
        for loc in 0..LOCATIONS {
            for sp in 0..SPACES {
                match (before.board[e][loc][sp].as_ref(), after.board[e][loc][sp].as_ref()) {
                    (Some(bu), Some(au)) if bu.uid == au.uid => {
                        let dealt = au.damage - bu.damage;
                        if dealt > 0 {
                            parts.push(format!(
                                "{aname} ({aside}) hits {} ({eside}) for {dealt}",
                                db.card(bu.card).name
                            ));
                        }
                    }
                    (Some(bu), after_u) => {
                        let gone = after_u.map_or(true, |au| au.uid != bu.uid);
                        if gone {
                            parts.push(format!(
                                "{aname} ({aside}) destroys {} ({eside})",
                                db.card(bu.card).name
                            ));
                        }
                    }
                    _ => {}
                }
            }
        }
        for loc in 0..LOCATIONS {
            let bb = before.players[e].barriers[loc];
            let ab = after.players[e].barriers[loc];
            let n = if ab.hp < bb.hp {
                bb.hp - ab.hp
            } else if after.players[e].destroyed > before.players[e].destroyed
                && ab.hp >= bb.hp
                && (ab.respawned && !bb.respawned || ab.hp > bb.hp || ab.max != bb.max)
            {
                bb.hp
            } else {
                continue;
            };
            if n <= 0 {
                continue;
            }
            if loc == l {
                parts.push(format!("{aname} ({aside}) hits {eside}'s barrier for {n}"));
            } else {
                parts.push(format!("{aname} ({aside}) hits {eside}'s L{loc} barrier for {n}"));
            }
        }
    }
    if parts.is_empty() {
        let who: Vec<String> = attackers
            .iter()
            .filter_map(|&p| {
                before.board[p][l][s].as_ref().map(|u| format!("{} ({})", db.card(u.card).name, owner_letter(p)))
            })
            .collect();
        if who.is_empty() {
            format!("combat L{l} S{s}")
        } else {
            format!("combat L{l} S{s}: {} attack", who.join(", "))
        }
    } else {
        format!("combat L{l} S{s}: {}", parts.join("; "))
    }
}

/// Put ` (Double Attack)` immediately after the `combat L{l} S{s}` head.
fn with_double_attack_head(label: String) -> String {
    match label.split_once(": ") {
        Some((head, rest)) => format!("{head} (Double Attack): {rest}"),
        None => format!("{label} (Double Attack)"),
    }
}

fn push_combat_pair(
    db: &CardDb,
    st: &State,
    steps: &mut Option<&mut Vec<Step>>,
    l: usize,
    s: usize,
    snap: Option<&(State, Vec<usize>)>,
    extra: bool,
) {
    let Some((before, atts)) = snap else { return };
    let label = combat_pair_label(db, l, s, atts, before, st);
    let label = if extra {
        with_double_attack_head(label)
    } else {
        label
    };
    push_labeled(steps, label, st);
}

/// 7: location by location, space by space; at each space both sides attack.
fn combat(db: &CardDb, st: &mut State, steps: &mut Option<&mut Vec<Step>>) {
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if st.is_over() {
                return;
            }
            // A stunned character neither attacks nor defends this combat.
            let mut attackers = with_view(db, st, |v| {
                let mut attackers = Vec::new();
                for p in [st.priority as usize, 1 - st.priority as usize] {
                    if let Some(u) = st.board[p][l][s].as_ref() {
                        let t = traits_from(v, db, st, p, l, s);
                        if !t.stun && remaining_from(v, st, p, l, s) > 0 && !u.doomed {
                            attackers.push(p);
                        }
                    }
                }
                attackers
            });
            let snapshot = (steps.is_some() && !attackers.is_empty()).then(|| (st.clone(), attackers.clone()));
            // Attack triggers can empty or doom the other attacker before it fires.
            // 7.1: only a character still at the space attacks.
            for &p in &attackers {
                let uid = match st.board[p][l][s].as_ref() {
                    Some(u) if !u.doomed => u.uid,
                    _ => continue,
                };
                if unit_remaining(db, st, p, l, s) <= 0 {
                    continue;
                }
                fire_own(db, st, uid, |t| matches!(t, Trigger::Attack), 0);
                fire_location_event(db, st, l, |t| matches!(t, Trigger::Attack), Some(uid), None, p, 0);
            }
            attackers.retain(|&p| with_view(db, st, |v| alive_from(v, st, p, l, s)));
            let mut waves: Vec<Vec<usize>> = Vec::new();
            match attackers.as_slice() {
                [a, b] => {
                    let (fa, fb) = with_view(db, st, |v| {
                        (traits_from(v, db, st, *a, l, s).first_strike, traits_from(v, db, st, *b, l, s).first_strike)
                    });
                    if fa != fb {
                        let (first, second) = if fa { (*a, *b) } else { (*b, *a) };
                        waves.push(vec![first]);
                        waves.push(vec![second]);
                    } else {
                        waves.push(attackers.clone());
                    }
                }
                // One attacker: may redirect to a Defender on another space, who
                // then strikes back (A12). Handled below, not as a lone wave.
                [_] => {}
                _ => waves.push(attackers.clone()),
            }
            if let [a] = attackers.as_slice() {
                if attack_from_space(db, st, *a, l, s) {
                    push_combat_pair(db, st, steps, l, s, snapshot.as_ref(), false);
                    return;
                }
            }
            for wave in waves {
                // A12: attackers in one wave pick targets, then all hit, then deaths settle.
                let plan: Vec<(usize, Option<(usize, usize)>)> = with_view(db, st, |v| {
                    wave.iter().copied().filter(|&p| alive_from(v, st, p, l, s)).map(|p| (p, attack_target_from(v, db, st, p, l, s))).collect()
                });
                // A12: read every striker's hit before any lands, so a trigger
                // from the first hit (a survivedDamage move) cannot cancel or
                // change the other side's simultaneous hit.
                let snaps: Vec<_> = plan.iter().map(|&(p, t)| (p, t, read_strike_snap(db, st, p, l, s))).collect();
                with_deferred_kills(db, st, |st| {
                    for (p, t, snap) in snaps {
                        if let Some(snap) = snap {
                            strike_with(db, st, p, l, s, t, snap, true);
                        }
                    }
                });
                settle(db, st);
                if st.is_over() {
                    push_combat_pair(db, st, steps, l, s, snapshot.as_ref(), false);
                    return;
                }
            }
            // Double Attack: a second attack right after (A13). A redirected
            // Double Attack is a new pair, so the Defender strikes back again.
            // 7.7: each extra attack fires attack triggers immediately before it.
            // Reveal/history only: flush the first strike as its own step before
            // each extra attack so the UI can play a second lunge. `pair_snap`
            // is None when `steps` is None (selfplay/bot), so this is free there.
            let mut pair_snap = snapshot;
            let mut extra = false;
            for p in attackers {
                let go = with_view(db, st, |v| {
                    alive_from(v, st, p, l, s) && traits_from(v, db, st, p, l, s).double_attack
                });
                if !go {
                    continue;
                }
                if let Some((before, atts)) = pair_snap.take() {
                    push_combat_pair(db, st, steps, l, s, Some(&(before, atts.clone())), extra);
                    pair_snap = Some((st.clone(), atts));
                    extra = true;
                }
                let uid = match st.board[p][l][s].as_ref() {
                    Some(u) if !u.doomed => u.uid,
                    _ => continue,
                };
                if unit_remaining(db, st, p, l, s) <= 0 {
                    continue;
                }
                fire_own(db, st, uid, |t| matches!(t, Trigger::Attack), 0);
                fire_location_event(db, st, l, |t| matches!(t, Trigger::Attack), Some(uid), None, p, 0);
                if !with_view(db, st, |v| alive_from(v, st, p, l, s)) {
                    continue;
                }
                if attack_from_space(db, st, p, l, s) {
                    push_combat_pair(db, st, steps, l, s, pair_snap.as_ref(), extra);
                    return;
                }
            }
            push_combat_pair(db, st, steps, l, s, pair_snap.as_ref(), extra);
        }
    }
}

fn clear_stun(st: &mut State) {
    for u in st.board.iter_mut().flatten().flatten().flatten() {
        u.traits.stun = false;
    }
}

fn after_combat(db: &CardDb, st: &mut State) {
    let order = [st.priority as usize, 1 - st.priority as usize];
    // Location abilities first, left to right (Conveyor Belt).
    for l in 0..LOCATIONS {
        if !loc_live(st, l) {
            continue;
        }
        let id = st.locations[l].id;
        for ab in db.location_abilities(id) {
            if let Ability::Triggered { on: Trigger::AfterCombat, effects, .. } = ab {
                if !consume_trigger_budget(st) {
                    continue;
                }
                let mut ctx = Ctx::new(order[0], 0);
                ctx.loc = Some(l);
                run(db, st, effects.as_slice(), &mut ctx);
            }
        }
    }
    settle(db, st);
    for p in order {
        for (uid, _, _) in units_of(st, p) {
            fire_own(db, st, uid, |t| matches!(t, Trigger::AfterCombat), 0);
        }
    }
    // fire_zone_listeners already walks both players in priority order.
    fire_zone_listeners(db, st, Zone::Hand, |t| matches!(t, Trigger::AfterCombat), order[0], None, None, 0);
    settle(db, st);
}

/// Kept for callers that need the trait set of a card as printed.
pub fn printed_traits(db: &CardDb, card: CardId) -> Traits {
    db.card(card).traits.clone()
}

/// Spells in hand cannot be played when unsupported; units still can (their
/// unsupported abilities do nothing). Used by tools to report coverage.
pub fn is_spell(db: &CardDb, card: CardId) -> bool {
    db.card(card).kind == Kind::Spell
}
