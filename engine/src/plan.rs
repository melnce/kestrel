//! Planning: what a player commits to in a round, and the legal next steps
//! while building that commitment.
//!
//! A plan is an ordered list of plays. Move actions are instant and must come
//! before any card: later plays in the same plan see this player's units at
//! their new spaces (owner ruling 2026-12-14). Neither player sees the other's
//! plan. Targets name places, not cards: a target on a space hits whatever
//! stands there when the play resolves (rulebook 5.3, A8).

use std::borrow::Cow;
use std::cell::RefCell;

use serde::{Deserialize, Serialize};

use crate::card::{Ability, Effect, Kind, Of, Pick, Scope, Selector, Side, Trigger};
use crate::db::CardDb;
use crate::state::{State, Uid, LOCATIONS, SPACES};

thread_local! {
    static PLAN_VIEW: RefCell<Option<State>> = const { RefCell::new(None) };
}

#[inline]
fn space_bit(l: u8, s: u8) -> u16 {
    1u16 << (l * SPACES as u8 + s)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "camelCase")]
pub enum Target {
    /// The character on player `p`'s space (l, s).
    Char { p: u8, l: u8, s: u8 },
    /// Player `p`'s barrier at location l.
    Barrier { p: u8, l: u8 },
    /// A space on the acting player's side (move destinations).
    Space { l: u8, s: u8 },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "play", rename_all = "camelCase")]
pub enum Play {
    Unit {
        hand: Uid,
        l: u8,
        s: u8,
        targets: Vec<Target>,
        choices: Vec<u8>,
    },
    Spell {
        hand: Uid,
        targets: Vec<Target>,
        choices: Vec<u8>,
    },
    Move {
        unit: Uid,
        l: u8,
        s: u8,
    },
}

pub type Plan = Vec<Play>;

/// Bookkeeping while a plan is being built.
#[derive(Debug, Clone, Default)]
pub struct PlanState {
    pub mana_left: i32,
    pub used_hand: Vec<Uid>,
    /// Bit `l * SPACES + s` of an own space reserved by a planned Unit or Move
    /// (or a chosen `Target::Space`). Same membership as the old `Vec<(l, s)>`.
    pub reserved: u16,
    pub moved: Vec<Uid>,
    /// Planned Moves as (unit, dest l, dest s), in plan order. Used to build
    /// the planning board view (plain relocation, no triggers).
    pub planned_moves: Vec<(Uid, u8, u8)>,
}

impl PlanState {
    pub fn new(state: &State, p: usize) -> Self {
        PlanState {
            mana_left: state.players[p].mana,
            ..Default::default()
        }
    }

    pub fn apply(&mut self, state: &State, db: &CardDb, p: usize, play: &Play) {
        match play {
            Play::Unit {
                hand,
                l,
                s,
                targets,
                ..
            } => {
                self.mana_left -= hand_cost(state, db, p, *hand);
                self.used_hand.push(*hand);
                self.reserved |= space_bit(*l, *s);
                reserve_chosen_spaces(self, targets);
            }
            Play::Spell { hand, targets, .. } => {
                self.mana_left -= hand_cost(state, db, p, *hand);
                self.used_hand.push(*hand);
                // Twister Toss dest can be a later own planned unit (face-down
                // swap partner). Other chosen spaces still reserve. Dest lists
                // come from this player's legal_plays only (own cards). [A38]
                // [game data 0.9.1; owner 2026-12-31]
                let skip_reserve = !crate::game::LEGACY_RULES_091A
                    && state.players[p]
                        .hand
                        .iter()
                        .find(|h| h.uid == *hand)
                        .is_some_and(|h| {
                            play_slots(db, h.card)
                                .iter()
                                .any(|s| matches!(s, Slot::SwapSpace))
                        });
                if !skip_reserve {
                    reserve_chosen_spaces(self, targets);
                }
            }
            Play::Move { unit, l, s } => {
                self.moved.push(*unit);
                self.planned_moves.push((*unit, *l, *s));
                self.reserved |= space_bit(*l, *s);
            }
        }
    }

    #[inline]
    fn space_reserved(&self, l: u8, s: u8) -> bool {
        self.reserved & space_bit(l, s) != 0
    }
}

fn reserve_chosen_spaces(ps: &mut PlanState, targets: &[Target]) {
    for t in targets {
        if let Target::Space { l, s } = *t {
            ps.reserved |= space_bit(l, s);
        }
    }
}

/// Relocate this player's planned Moves on a clone. No triggers, no
/// `moved_this_round` / `moves_this_game`. Skip a Move whose dest is taken.
fn relocate_planned_moves(st: &mut State, p: usize, moves: &[(Uid, u8, u8)]) {
    for &(uid, l, s) in moves {
        let Some((q, l0, s0)) = st.find_uid(uid) else {
            continue;
        };
        if q != p {
            continue;
        }
        let (l, s) = (l as usize, s as usize);
        if (l0, s0) == (l, s) || st.board[p][l][s].is_some() {
            continue;
        }
        let u = st.board[p][l0][s0].take();
        st.board[p][l][s] = u;
    }
}

fn board_for_plan<'a>(state: &'a State, p: usize, ps: &PlanState) -> Cow<'a, State> {
    if ps.planned_moves.is_empty() {
        Cow::Borrowed(state)
    } else {
        let mut view = state.clone();
        relocate_planned_moves(&mut view, p, &ps.planned_moves);
        Cow::Owned(view)
    }
}

fn with_plan_view<R>(state: &State, p: usize, ps: &PlanState, f: impl FnOnce(&State) -> R) -> R {
    if ps.planned_moves.is_empty() {
        return f(state);
    }
    PLAN_VIEW.with(|slot| {
        let mut slot = slot.borrow_mut();
        let view = slot.get_or_insert_with(|| state.clone());
        view.clone_from_reuse(state);
        relocate_planned_moves(view, p, &ps.planned_moves);
        f(view)
    })
}

/// Board as this player sees it while planning: own planned Moves applied
/// (plain relocation). Opponent plans are not applied.
pub fn planning_view(state: &State, p: usize, ps: &PlanState) -> State {
    board_for_plan(state, p, ps).into_owned()
}

pub fn hand_cost(state: &State, db: &CardDb, p: usize, uid: Uid) -> i32 {
    state.players[p]
        .hand
        .iter()
        .find(|h| h.uid == uid)
        .map(|h| crate::game::card_cost(state, db, p, h))
        .unwrap_or(i32::MAX)
}

/// Price `legal_plays` would assign this hand card given the plan prefix in
/// `ps` (own planned Moves applied; earlier card plays not on the board).
pub(crate) fn plan_card_cost(
    state: &State,
    db: &CardDb,
    p: usize,
    ps: &PlanState,
    uid: Uid,
) -> i32 {
    with_plan_view(state, p, ps, |st| {
        st.players[p]
            .hand
            .iter()
            .find(|h| h.uid == uid)
            .map(|h| {
                let snap = crate::game::statics_snap(db, st);
                crate::game::card_cost_snap(st, db, p, h, &snap)
            })
            .unwrap_or(0)
    })
}

/// One decision a play needs while planning.
#[derive(Debug, Clone)]
enum Slot<'a> {
    Target(&'a Selector),
    /// Empty, unreserved own spaces (`summon` with `place.space: "chosen"`).
    Space,
    /// Own spaces for `move ... to: "chosenSpace"` (En Passant). Occupied
    /// allowed; the move fizzles at resolution if dest is still taken.
    /// Owner 2026-12-17.
    MoveSpace,
    /// Own spaces, occupied allowed (Twister Toss), including a space this
    /// plan later occupies with a face-down ally. Only this player's cards.
    SwapSpace,
    Choice(usize),
    ChoiceBranches(Vec<Vec<Slot<'a>>>),
}

fn slots_in<'a>(db: &'a CardDb, effects: &'a [Effect], out: &mut Vec<Slot<'a>>) {
    for e in effects {
        match e {
            Effect::Damage { target, source, .. } => {
                if let Some(s) = source {
                    if s.pick == Pick::Chosen {
                        out.push(Slot::Target(s));
                    }
                }
                if target.pick == Pick::Chosen {
                    out.push(Slot::Target(target));
                }
            }
            Effect::Destroy { target, .. }
            | Effect::Heal { target, .. }
            | Effect::Buff { target, .. }
            | Effect::Grant { target, .. }
            | Effect::Discard { target, .. }
            | Effect::ReturnToHand { target, .. }
            | Effect::RemoveAbilities { target }
            | Effect::Transform { target, .. } => {
                if target.pick == Pick::Chosen {
                    out.push(Slot::Target(target));
                }
            }
            Effect::Move { target, to, .. } => {
                if target.pick == Pick::Chosen {
                    out.push(Slot::Target(target));
                }
                if to == "chosenSpace" {
                    out.push(Slot::MoveSpace);
                }
                if to == "anySpaceSwap" {
                    out.push(Slot::SwapSpace);
                }
            }
            Effect::Summon { place, .. } => {
                if place.space == "chosen" {
                    out.push(Slot::Space);
                }
            }
            Effect::Choose { options } => {
                let branches: Vec<Vec<Slot<'a>>> = options
                    .iter()
                    .map(|opt| {
                        let mut s = Vec::new();
                        slots_in(db, opt, &mut s);
                        s
                    })
                    .collect();
                if branches.iter().all(|b| b.is_empty()) {
                    out.push(Slot::Choice(options.len()));
                } else {
                    out.push(Slot::ChoiceBranches(branches));
                }
            }
            Effect::If {
                then, otherwise, ..
            } => {
                slots_in(db, then, out);
                if let Some(o) = otherwise {
                    slots_in(db, o, out);
                }
            }
            Effect::Chance { effects, .. } | Effect::Delayed { effects, .. } => {
                slots_in(db, effects, out)
            }
            Effect::Cast { card } => {
                if let Ok(id) = db.id(card) {
                    if let Some(b) = &db.card(id).spell {
                        slots_in(db, &b.effects, out);
                    }
                }
            }
            _ => {}
        }
    }
}

/// The decisions playing this card needs, in the order its effects consume them.
fn play_slots(db: &CardDb, card: crate::db::CardId) -> Vec<Slot<'_>> {
    let c = db.card(card);
    let mut out = Vec::with_capacity(4);
    match c.kind {
        Kind::Unit => {
            for a in &c.abilities {
                if let Ability::Triggered {
                    on: Trigger::Reveal,
                    effects,
                    ..
                } = a
                {
                    slots_in(db, effects, &mut out);
                }
            }
        }
        Kind::Spell => {
            if let Some(b) = &c.spell {
                slots_in(db, &b.effects, &mut out);
            }
        }
    }
    out
}

fn side_players(p: usize, side: Option<Side>) -> impl Iterator<Item = usize> {
    let (a, b, n) = match side.unwrap_or(Side::Any) {
        Side::Ally => (p, p, 1usize),
        Side::Enemy => (1 - p, 1 - p, 1),
        Side::Any => (p, 1 - p, 2),
    };
    [a, b].into_iter().take(n)
}

/// Candidate targets for one slot. `at` is the placement of the unit being
/// played (None for spells).
fn candidates(
    state: &State,
    db: &CardDb,
    p: usize,
    ps: &PlanState,
    slot: &Slot,
    at: Option<(u8, u8)>,
) -> Vec<Option<Target>> {
    match slot {
        Slot::Choice(n) => (0..*n).map(|_| None).collect(), // expanded by the caller
        Slot::ChoiceBranches(_) => Vec::new(),              // expanded by the caller
        Slot::Space => {
            let mut v = Vec::with_capacity(LOCATIONS * SPACES);
            for l in 0..LOCATIONS as u8 {
                for s in 0..SPACES as u8 {
                    if state.board[p][l as usize][s as usize].is_none()
                        && !ps.space_reserved(l, s)
                        && at != Some((l, s))
                    {
                        v.push(Some(Target::Space { l, s }));
                    }
                }
            }
            v
        }
        Slot::MoveSpace => {
            let mut v = Vec::with_capacity(LOCATIONS * SPACES);
            for l in 0..LOCATIONS as u8 {
                for s in 0..SPACES as u8 {
                    if at != Some((l, s)) {
                        v.push(Some(Target::Space { l, s }));
                    }
                }
            }
            v
        }
        Slot::SwapSpace => {
            let mut v = Vec::with_capacity(LOCATIONS * SPACES);
            for l in 0..LOCATIONS as u8 {
                for s in 0..SPACES as u8 {
                    v.push(Some(Target::Space { l, s }));
                }
            }
            v
        }
        Slot::Target(sel) => {
            let of = sel.of.unwrap_or(Of::Character);
            let other = sel.filter.as_ref().and_then(|f| f.other).unwrap_or(false);
            let (loc0, locn) = match (sel.scope.unwrap_or(Scope::Everywhere), at) {
                (Scope::Here, Some((l, _))) => (l, 1u8),
                _ => (0, LOCATIONS as u8),
            };
            let mut v = Vec::with_capacity(18);
            for q in side_players(p, sel.side) {
                for i in 0..locn {
                    let l = loc0 + i;
                    if matches!(of, Of::Character | Of::CharacterOrBarrier) {
                        for s in 0..SPACES as u8 {
                            if other && at == Some((l, s)) && q == p {
                                continue;
                            }
                            let present = match &state.board[q][l as usize][s as usize] {
                                Some(u) => crate::game::matches_filter(
                                    db,
                                    state,
                                    u,
                                    sel.filter.as_ref(),
                                    None,
                                ),
                                None => q == p && ps.space_reserved(l, s),
                            };
                            if present {
                                v.push(Some(Target::Char { p: q as u8, l, s }));
                            }
                        }
                    }
                    if matches!(of, Of::Barrier | Of::CharacterOrBarrier) {
                        v.push(Some(Target::Barrier { p: q as u8, l }));
                    }
                }
            }
            v
        }
    }
}

/// Expand all slot combinations into (targets, choices) pairs. Empty slots
/// (no legal target) make the play illegal, as a spell with no target cannot
/// be cast; an On Reveal with no target simply fizzles, so units stay legal.
fn expand(
    state: &State,
    db: &CardDb,
    p: usize,
    ps: &PlanState,
    slots: &[Slot],
    at: Option<(u8, u8)>,
    is_unit: bool,
) -> Vec<(Vec<Target>, Vec<u8>)> {
    let mut acc: Vec<(Vec<Target>, Vec<u8>)> = Vec::with_capacity(8);
    acc.push((Vec::new(), Vec::new()));
    let mut next = Vec::with_capacity(8);
    for slot in slots {
        next.clear();
        next.reserve(acc.len().saturating_mul(4));
        match slot {
            Slot::Choice(n) => {
                for (t, c) in &acc {
                    for i in 0..*n as u8 {
                        let mut c2 = c.clone();
                        c2.push(i);
                        next.push((t.clone(), c2));
                    }
                }
            }
            Slot::ChoiceBranches(branches) => {
                for (t, c) in &acc {
                    for (i, branch) in branches.iter().enumerate() {
                        let mut c2 = c.clone();
                        c2.push(i as u8);
                        if branch.is_empty() {
                            next.push((t.clone(), c2));
                        } else {
                            for (t3, c3) in expand(state, db, p, ps, branch, at, is_unit) {
                                let mut t4 = t.clone();
                                t4.extend(t3);
                                let mut c4 = c2.clone();
                                c4.extend(c3);
                                next.push((t4, c4));
                            }
                        }
                    }
                }
            }
            _ => {
                let cands = candidates(state, db, p, ps, slot, at);
                if cands.is_empty() {
                    if is_unit {
                        continue; // fizzles: no target recorded
                    }
                    return Vec::new();
                }
                if acc.len() == 1 && cands.len() == 1 {
                    acc[0].0.push(cands[0].expect("target slot"));
                    continue;
                }
                for (t, c) in &acc {
                    for cand in &cands {
                        let mut t2 = t.clone();
                        t2.push(cand.expect("target slot"));
                        next.push((t2, c.clone()));
                    }
                }
            }
        }
        std::mem::swap(&mut acc, &mut next);
    }
    acc
}

/// Every legal next play for player `p` given what is already planned.
/// Ending the plan ("Ready") is always legal and not listed.
pub fn legal_plays(state: &State, db: &CardDb, p: usize, ps: &PlanState) -> Vec<Play> {
    with_plan_view(state, p, ps, |st| legal_plays_on(st, db, p, ps))
}

fn legal_plays_on(state: &State, db: &CardDb, p: usize, ps: &PlanState) -> Vec<Play> {
    let mut out = Vec::with_capacity(48);
    let snap = crate::game::statics_snap(db, state);
    let pl = &state.players[p];
    for h in &pl.hand {
        if ps.used_hand.contains(&h.uid) {
            continue;
        }
        if db.unsupported.contains_key(&h.card) || db.card(h.card).uncastable {
            continue;
        }
        let cost = crate::game::card_cost_snap(state, db, p, h, &snap);
        if cost > ps.mana_left {
            continue;
        }
        // Every unused hand instance is listed. Copies are never interchangeable:
        // hand order (Ashen Grove) and per-instance fields (discard_before_combat) differ.
        let c = db.card(h.card);
        let slots = play_slots(db, h.card);
        match c.kind {
            Kind::Unit => {
                for l in 0..LOCATIONS as u8 {
                    for s in 0..SPACES as u8 {
                        if state.board[p][l as usize][s as usize].is_some()
                            || ps.space_reserved(l, s)
                        {
                            continue;
                        }
                        for (targets, choices) in
                            expand(state, db, p, ps, &slots, Some((l, s)), true)
                        {
                            out.push(Play::Unit {
                                hand: h.uid,
                                l,
                                s,
                                targets,
                                choices,
                            });
                        }
                    }
                }
            }
            Kind::Spell => {
                for (targets, choices) in expand(state, db, p, ps, &slots, None, false) {
                    out.push(Play::Spell {
                        hand: h.uid,
                        targets,
                        choices,
                    });
                }
            }
        }
    }
    // Moves are instant and must precede any card play (owner ruling 2026-12-14).
    if ps.used_hand.is_empty() {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if let Some(u) = &state.board[p][l][s] {
                    if crate::game::unit_traits_snap(db, state, p, l, s, &snap).movable
                        && crate::game::unit_can_keyword_move(db, u)
                        && !ps.moved.contains(&u.uid)
                    {
                        for l2 in 0..LOCATIONS as u8 {
                            for s2 in 0..SPACES as u8 {
                                if state.board[p][l2 as usize][s2 as usize].is_none()
                                    && !ps.space_reserved(l2, s2)
                                {
                                    out.push(Play::Move {
                                        unit: u.uid,
                                        l: l2,
                                        s: s2,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Check a whole plan step by step. Returns the index of the first illegal play.
pub fn validate(state: &State, db: &CardDb, p: usize, plan: &Plan) -> Result<(), usize> {
    let mut ps = PlanState::new(state, p);
    for (i, play) in plan.iter().enumerate() {
        let legal = legal_plays(state, db, p, &ps);
        let ok = legal.iter().any(|q| same_play(q, play));
        if !ok {
            return Err(i);
        }
        ps.apply(state, db, p, play);
    }
    Ok(())
}

/// Equal, comparing hand instance uids exactly. Copies are never interchangeable:
/// which copy you play can change hand order (Ashen Grove discards the rightmost
/// remaining card = oldest, storage index 0).
fn same_play(a: &Play, b: &Play) -> bool {
    match (a, b) {
        (
            Play::Unit {
                hand: h1,
                l: l1,
                s: s1,
                targets: t1,
                choices: c1,
            },
            Play::Unit {
                hand: h2,
                l: l2,
                s: s2,
                targets: t2,
                choices: c2,
            },
        ) => h1 == h2 && l1 == l2 && s1 == s2 && t1 == t2 && c1 == c2,
        (
            Play::Spell {
                hand: h1,
                targets: t1,
                choices: c1,
            },
            Play::Spell {
                hand: h2,
                targets: t2,
                choices: c2,
            },
        ) => h1 == h2 && t1 == t2 && c1 == c2,
        (a, b) => a == b,
    }
}
