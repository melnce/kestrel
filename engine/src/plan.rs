//! Planning: what a player commits to in a round, and the legal next steps
//! while building that commitment.
//!
//! A plan is an ordered list of plays. Both players build theirs against the
//! board as it stands at the start of planning; neither sees the other's.
//! Targets name places, not cards: a target on a space hits whatever stands
//! there when the play resolves (rulebook 5.3, A8).

use serde::{Deserialize, Serialize};

use crate::card::{Ability, Effect, Kind, Of, Pick, Scope, Selector, Side, Trigger};
use crate::db::CardDb;
use crate::state::{State, Uid, LOCATIONS, SPACES};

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
    Unit { hand: Uid, l: u8, s: u8, targets: Vec<Target>, choices: Vec<u8> },
    Spell { hand: Uid, targets: Vec<Target>, choices: Vec<u8> },
    Move { unit: Uid, l: u8, s: u8 },
}

pub type Plan = Vec<Play>;

/// Bookkeeping while a plan is being built.
#[derive(Debug, Clone, Default)]
pub struct PlanState {
    pub mana_left: i32,
    pub used_hand: Vec<Uid>,
    pub reserved: Vec<(u8, u8)>,
    pub moved: Vec<Uid>,
}

impl PlanState {
    pub fn new(state: &State, p: usize) -> Self {
        PlanState { mana_left: state.players[p].mana, ..Default::default() }
    }

    pub fn apply(&mut self, state: &State, db: &CardDb, p: usize, play: &Play) {
        match play {
            Play::Unit { hand, l, s, .. } => {
                self.mana_left -= hand_cost(state, db, p, *hand);
                self.used_hand.push(*hand);
                self.reserved.push((*l, *s));
            }
            Play::Spell { hand, .. } => {
                self.mana_left -= hand_cost(state, db, p, *hand);
                self.used_hand.push(*hand);
            }
            Play::Move { unit, l, s } => {
                self.moved.push(*unit);
                self.reserved.push((*l, *s));
            }
        }
    }
}

pub fn hand_cost(state: &State, db: &CardDb, p: usize, uid: Uid) -> i32 {
    state.players[p]
        .hand
        .iter()
        .find(|h| h.uid == uid)
        .map(|h| crate::game::card_cost(state, db, p, h))
        .unwrap_or(i32::MAX)
}

/// One decision a play needs while planning.
#[derive(Debug, Clone)]
enum Slot<'a> {
    Target(&'a Selector),
    Space,
    /// Own spaces, occupied allowed (Twister Toss).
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
            | Effect::ReturnToHand { target }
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
                    out.push(Slot::Space);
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
            Effect::If { then, otherwise, .. } => {
                slots_in(db, then, out);
                if let Some(o) = otherwise {
                    slots_in(db, o, out);
                }
            }
            Effect::Chance { effects, .. } | Effect::Delayed { effects, .. } => slots_in(db, effects, out),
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
    let mut out = Vec::new();
    match c.kind {
        Kind::Unit => {
            for a in &c.abilities {
                if let Ability::Triggered { on: Trigger::Reveal, effects, .. } = a {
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

fn side_players(p: usize, side: Option<Side>) -> Vec<usize> {
    match side.unwrap_or(Side::Any) {
        Side::Ally => vec![p],
        Side::Enemy => vec![1 - p],
        Side::Any => vec![p, 1 - p],
    }
}

/// Candidate targets for one slot. `at` is the placement of the unit being
/// played (None for spells).
fn candidates(state: &State, db: &CardDb, p: usize, ps: &PlanState, slot: &Slot, at: Option<(u8, u8)>) -> Vec<Option<Target>> {
    match slot {
        Slot::Choice(n) => (0..*n).map(|_| None).collect(), // expanded by the caller
        Slot::ChoiceBranches(_) => Vec::new(), // expanded by the caller
        Slot::Space => {
            let mut v = Vec::new();
            for l in 0..LOCATIONS as u8 {
                for s in 0..SPACES as u8 {
                    if state.board[p][l as usize][s as usize].is_none() && !ps.reserved.contains(&(l, s)) && at != Some((l, s)) {
                        v.push(Some(Target::Space { l, s }));
                    }
                }
            }
            v
        }
        Slot::SwapSpace => {
            let mut v = Vec::new();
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
            let locs: Vec<u8> = match (sel.scope.unwrap_or(Scope::Everywhere), at) {
                (Scope::Here, Some((l, _))) => vec![l],
                _ => (0..LOCATIONS as u8).collect(),
            };
            let mut v = Vec::new();
            for q in side_players(p, sel.side) {
                for &l in &locs {
                    if matches!(of, Of::Character | Of::CharacterOrBarrier) {
                        for s in 0..SPACES as u8 {
                            if other && at == Some((l, s)) && q == p {
                                continue;
                            }
                            let present = match &state.board[q][l as usize][s as usize] {
                                Some(u) => crate::game::matches_filter(db, u, sel.filter.as_ref(), None),
                                None => q == p && ps.reserved.contains(&(l, s)),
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
fn expand(state: &State, db: &CardDb, p: usize, ps: &PlanState, slots: &[Slot], at: Option<(u8, u8)>, is_unit: bool) -> Vec<(Vec<Target>, Vec<u8>)> {
    let mut acc: Vec<(Vec<Target>, Vec<u8>)> = vec![(Vec::new(), Vec::new())];
    for slot in slots {
        let mut next = Vec::new();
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
                for (t, c) in &acc {
                    for cand in &cands {
                        let mut t2 = t.clone();
                        t2.push(cand.expect("target slot"));
                        next.push((t2, c.clone()));
                    }
                }
            }
        }
        acc = next;
    }
    acc
}

/// Every legal next play for player `p` given what is already planned.
/// Ending the plan ("Ready") is always legal and not listed.
pub fn legal_plays(state: &State, db: &CardDb, p: usize, ps: &PlanState) -> Vec<Play> {
    let mut out = Vec::new();
    let snap = crate::game::statics_snap(db, state);
    let pl = &state.players[p];
    let mut seen_cards = Vec::new();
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
        // Identical cards in hand give identical plays: list the first copy only.
        let key = (h.card, h.cost_delta, h.temporary);
        if seen_cards.contains(&key) {
            continue;
        }
        seen_cards.push(key);
        let c = db.card(h.card);
        let slots = play_slots(db, h.card);
        match c.kind {
            Kind::Unit => {
                for l in 0..LOCATIONS as u8 {
                    for s in 0..SPACES as u8 {
                        if state.board[p][l as usize][s as usize].is_some() || ps.reserved.contains(&(l, s)) {
                            continue;
                        }
                        for (targets, choices) in expand(state, db, p, ps, &slots, Some((l, s)), true) {
                            out.push(Play::Unit { hand: h.uid, l, s, targets, choices });
                        }
                    }
                }
            }
            Kind::Spell => {
                for (targets, choices) in expand(state, db, p, ps, &slots, None, false) {
                    out.push(Play::Spell { hand: h.uid, targets, choices });
                }
            }
        }
    }
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = &state.board[p][l][s] {
                if crate::game::unit_traits_snap(db, state, p, l, s, &snap).movable && !ps.moved.contains(&u.uid) {
                    for l2 in 0..LOCATIONS as u8 {
                        for s2 in 0..SPACES as u8 {
                            if state.board[p][l2 as usize][s2 as usize].is_none() && !ps.reserved.contains(&(l2, s2)) {
                                out.push(Play::Move { unit: u.uid, l: l2, s: s2 });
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
    crate::game::with_statics_pin(db, state, || {
        let mut ps = PlanState::new(state, p);
        for (i, play) in plan.iter().enumerate() {
            let legal = legal_plays(state, db, p, &ps);
            let ok = legal.iter().any(|q| same_play(state, p, q, play));
            if !ok {
                return Err(i);
            }
            ps.apply(state, db, p, play);
        }
        Ok(())
    })
}

/// Equal, treating identical copies in hand as the same card.
fn same_play(state: &State, p: usize, a: &Play, b: &Play) -> bool {
    let card_of = |uid: Uid| state.players[p].hand.iter().find(|h| h.uid == uid).map(|h| (h.card, h.cost_delta, h.temporary));
    match (a, b) {
        (Play::Unit { hand: h1, l: l1, s: s1, targets: t1, choices: c1 }, Play::Unit { hand: h2, l: l2, s: s2, targets: t2, choices: c2 }) => {
            card_of(*h1) == card_of(*h2) && card_of(*h2).is_some() && l1 == l2 && s1 == s2 && t1 == t2 && c1 == c2
        }
        (Play::Spell { hand: h1, targets: t1, choices: c1 }, Play::Spell { hand: h2, targets: t2, choices: c2 }) => {
            card_of(*h1) == card_of(*h2) && card_of(*h2).is_some() && t1 == t2 && c1 == c2
        }
        (a, b) => a == b,
    }
}
