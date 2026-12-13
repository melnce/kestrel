//! Rules: game setup, the round loop, effects, combat, barriers.
//! Section numbers refer to `rules/rulebook.md`.

use std::collections::HashMap;

use serde::Serialize;

use crate::card::{Ability, Amount, Condition, Effect, Filter, HealAmount, Kind, Modifier, Of, Pick, Scope, Selector, Side, Traits, Trigger, Where};
use crate::db::{CardDb, CardId, LocId};
use crate::plan::{Plan, Play, Target};
use crate::rng::Rng;
use crate::state::*;

/// Hard cap on nested triggers inside one resolution (bug guard, not a rule).
const MAX_DEPTH: u32 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DamageKind {
    Combat,
    SpellOrAbility,
    Fatigue,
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
}

#[derive(Debug, Clone, Copy)]
enum Bound {
    Unit(Uid),
    Hand(usize, Uid),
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
    targets: Vec<Target>,
    choices: Vec<u8>,
    bindings: HashMap<String, Bound>,
    depth: u32,
}

impl Ctx {
    fn new(player: usize, card: CardId) -> Self {
        Ctx { player, card, self_uid: None, loc: None, space: None, subject: None, targets: Vec::new(), choices: Vec::new(), bindings: HashMap::new(), depth: 0 }
    }
}

/// A player's setup for one game.
pub struct Setup {
    pub decks: [Vec<CardId>; 2],
    /// Pool to draw the three locations from (uniform until weights are known).
    pub location_pool: Vec<LocId>,
    pub seed: u64,
}

pub fn card_cost(state: &State, db: &CardDb, _p: usize, h: &HandCard) -> i32 {
    let _ = state;
    (db.card(h.card).cost + h.cost_delta).max(0)
}

pub fn matches_filter(db: &CardDb, u: &Unit, f: Option<&Filter>, self_uid: Option<Uid>) -> bool {
    let Some(f) = f else { return true };
    let c = db.card(u.card);
    if let Some(a) = f.alignment {
        if c.alignment != a {
            return false;
        }
    }
    if f.other == Some(true) && self_uid == Some(u.uid) {
        return false;
    }
    if f.damaged == Some(true) && u.damage == 0 {
        return false;
    }
    if f.undamaged == Some(true) && u.damage > 0 {
        return false;
    }
    if let Some(m) = f.power_min {
        if u.power < m as i32 {
            return false;
        }
    }
    if f.moved_this_round == Some(true) && !u.moved_this_round {
        return false;
    }
    if let Some(n) = &f.name {
        if &c.id != n {
            return false;
        }
    }
    true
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
        let id = if pool.is_empty() { 0 } else { pool.swap_remove(rng.below(pool.len())) };
        locs.push(Location { id, revealed: false });
    }
    let mk = |deck: &Vec<CardId>| Player {
        hand: Vec::new(),
        deck: deck[1..].to_vec(),
        graveyard: Vec::new(),
        mana: 0,
        max_mana: 0,
        bonus_next_round: 0,
        barriers: [Barrier { hp: BARRIER_START, max: BARRIER_START, respawned: false }; LOCATIONS],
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
    };
    // The Legendary starts in the deck with the rest (it is a playable card).
    for p in 0..2 {
        let leg = st.players[p].legendary;
        st.players[p].deck.push(leg);
    }
    let _ = db;
    for p in 0..2 {
        for _ in 0..4 {
            let card = draw_card_id(&mut st, p).expect("deck has 25 cards");
            let uid = st.alloc_uid();
            st.players[p].hand.push(HandCard { uid, card, cost_delta: 0, temporary: false, discard_before_combat: None });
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
/// Swapped cards return to the deck before the replacements are drawn (A5).
pub fn mulligan(db: &CardDb, st: &mut State, p: usize, mask: u8) {
    assert_eq!(st.phase, Phase::Mulligan);
    assert!(!st.players[p].mulliganed, "player {p} already mulliganed");
    let hand = std::mem::take(&mut st.players[p].hand);
    let mut keep = Vec::new();
    let mut n = 0;
    for (i, h) in hand.into_iter().enumerate() {
        if mask & (1 << i) != 0 {
            st.players[p].deck.push(h.card);
            n += 1;
        } else {
            keep.push(h);
        }
    }
    st.players[p].hand = keep;
    for _ in 0..n {
        let card = draw_card_id(st, p).expect("deck refilled");
        let uid = st.alloc_uid();
        st.players[p].hand.push(HandCard { uid, card, cost_delta: 0, temporary: false, discard_before_combat: None });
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

fn location_has(db: &CardDb, st: &State, l: usize, f: impl Fn(&Modifier) -> bool) -> bool {
    let loc = &st.locations[l];
    loc.revealed
        && db.location_abilities(loc.id).iter().any(|a| matches!(a, Ability::Static { modifier, .. } if f(modifier)))
}

/// 5.1–5.2.
fn begin_round(db: &CardDb, st: &mut State) {
    if st.is_over() {
        st.phase = Phase::Over;
        return;
    }
    st.round += 1;
    let keep = (0..LOCATIONS).any(|l| location_has(db, st, l, |m| matches!(m, Modifier::KeepMana)));
    for p in 0..2 {
        let pl = &mut st.players[p];
        let leftover = if keep { pl.mana.max(0) } else { 0 };
        pl.max_mana = if st.round == 1 { 2 } else { (pl.max_mana + 1).min(MANA_CAP) };
        pl.mana = pl.max_mana + pl.bonus_next_round + leftover;
        pl.bonus_next_round = 0;
    }
    if st.round as usize <= LOCATIONS {
        st.locations[st.round as usize - 1].revealed = true;
    }
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if let Some(u) = st.board[p][l][s].as_mut() {
                    u.moved_this_round = false;
                }
            }
        }
    }
    // Start-of-round abilities, priority player first (A7).
    let order = [st.priority as usize, 1 - st.priority as usize];
    for p in order {
        let emblems = st.players[p].emblems.clone();
        for e in emblems {
            if let Some(ab) = emblem_ability(db, e.card) {
                if let Ability::Triggered { on: Trigger::RoundStart, effects, .. } = ab {
                    let mut ctx = Ctx::new(p, e.card);
                    run(db, st, effects, &mut ctx);
                }
            }
        }
        for (uid, l, s) in units_of(st, p) {
            let card = st.board[p][l][s].as_ref().unwrap().card;
            for ab in &db.card(card).abilities {
                if let Ability::Triggered { on: Trigger::RoundStart, effects, zone: None | Some(crate::card::Zone::Field), .. } = ab {
                    let mut ctx = unit_ctx(st, p, l, s, uid);
                    run(db, st, effects, &mut ctx);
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

/// Same as [`resolve_round`], plus a step after each resolved play, after
/// combat (including after-combat abilities), and after the next round begins.
pub fn resolve_round_steps(db: &CardDb, st: &mut State, plans: [&Plan; 2]) -> ([usize; 2], Vec<Step>) {
    let mut steps = Vec::new();
    let accepted = resolve_round_inner(db, st, plans, Some(&mut steps));
    (accepted, steps)
}

fn push_step(steps: &mut Option<&mut Vec<Step>>, label: String, st: &State) {
    if let Some(out) = steps {
        out.push(Step { label, state: st.clone() });
    }
}

fn hand_name(db: &CardDb, st: &State, p: usize, uid: Uid) -> String {
    st.players[p]
        .hand
        .iter()
        .find(|h| h.uid == uid)
        .map(|h| db.card(h.card).name.clone())
        .unwrap_or_else(|| "?".into())
}

fn play_label(db: &CardDb, st: &State, p: usize, play: &Play) -> String {
    match play {
        Play::Unit { hand, l, s, .. } => format!("P{p} plays {} at L{l} S{s}", hand_name(db, st, p, *hand)),
        Play::Spell { hand, .. } => format!("P{p} casts {}", hand_name(db, st, p, *hand)),
        Play::Move { unit, l, s } => {
            let name = st
                .find_uid(*unit)
                .and_then(|(q, a, b)| st.board[q][a][b].as_ref())
                .map(|u| db.card(u.card).name.clone())
                .unwrap_or_else(|| "?".into());
            format!("P{p} moves {name} to L{l} S{s}")
        }
    }
}

fn resolve_round_inner(db: &CardDb, st: &mut State, plans: [&Plan; 2], mut steps: Option<&mut Vec<Step>>) -> [usize; 2] {
    assert_eq!(st.phase, Phase::Plan);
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
    // 5.4 Reveal: priority player's whole list, then the other's.
    let order = [st.priority as usize, 1 - st.priority as usize];
    for p in order {
        for play in &checked[p] {
            if st.is_over() {
                break;
            }
            let label = steps.is_some().then(|| play_label(db, st, p, play));
            resolve_play(db, st, p, play);
            settle(db, st);
            if let Some(label) = label {
                push_step(&mut steps, label, st);
            }
        }
    }
    let fight = !st.is_over();
    if fight {
        // "Discard it before combat" cards.
        for p in order {
            let round = st.round;
            let (gone, keep): (Vec<HandCard>, Vec<HandCard>) =
                std::mem::take(&mut st.players[p].hand).into_iter().partition(|h| h.discard_before_combat == Some(round));
            st.players[p].hand = keep;
            for h in gone {
                st.players[p].graveyard.push(h.card);
            }
        }
        combat(db, st);
        clear_stun(st); // Stun lasts one combat
    }
    if !st.is_over() {
        after_combat(db, st);
    }
    if fight {
        push_step(&mut steps, "combat".into(), st);
    }
    end_round(db, st);
    let end_label = if st.phase == Phase::Over {
        "game over".into()
    } else {
        format!("round {} begins", st.round)
    };
    push_step(&mut steps, end_label, st);
    accepted
}

fn resolve_play(db: &CardDb, st: &mut State, p: usize, play: &Play) {
    match play {
        Play::Unit { hand, l, s, targets, choices } => {
            let Some(hi) = st.players[p].hand.iter().position(|h| h.uid == *hand) else { return };
            let h = st.players[p].hand[hi].clone();
            let cost = card_cost(st, db, p, &h);
            if cost > st.players[p].mana {
                return;
            }
            let (l, mut s) = (*l as usize, *s as usize);
            if st.board[p][l][s].is_some() {
                // A8: the planned space was filled; take a random empty one there.
                let empty = st.empty_spaces(p, l);
                match st.rng.pick(&empty) {
                    Some(e) => s = e,
                    None => return,
                }
            }
            st.players[p].mana -= cost;
            st.players[p].hand.remove(hi);
            let uid = place_unit(db, st, p, l, s, h.card);
            // On Reveal (rulebook 5.4), then reactions to the entry.
            let mut ctx = unit_ctx(st, p, l, s, uid);
            ctx.targets = targets.clone();
            ctx.choices = choices.clone();
            for ab in &db.card(h.card).abilities {
                if let Ability::Triggered { on: Trigger::Reveal, effects, .. } = ab {
                    if st.find_uid(uid).is_none() {
                        break;
                    }
                    run(db, st, effects, &mut ctx);
                }
            }
            fire_enters_play(db, st, uid);
        }
        Play::Spell { hand, targets, choices } => {
            let Some(hi) = st.players[p].hand.iter().position(|h| h.uid == *hand) else { return };
            let h = st.players[p].hand[hi].clone();
            let cost = card_cost(st, db, p, &h);
            if cost > st.players[p].mana {
                return;
            }
            st.players[p].mana -= cost;
            st.players[p].hand.remove(hi);
            let mut ctx = Ctx::new(p, h.card);
            ctx.targets = targets.clone();
            ctx.choices = choices.clone();
            if let Some(b) = &db.card(h.card).spell {
                run(db, st, &b.effects, &mut ctx);
            }
            if !db.card(h.card).token {
                st.players[p].graveyard.push(h.card);
            }
        }
        Play::Move { unit, l, s } => {
            let Some((q, l0, s0)) = st.find_uid(*unit) else { return };
            if q != p || st.board[p][*l as usize][*s as usize].is_some() {
                return;
            }
            let ok = st.board[p][l0][s0].as_ref().is_some_and(|u| u.traits.movable && !u.moved_this_round);
            if ok {
                move_unit(st, p, (l0, s0), (*l as usize, *s as usize));
            }
        }
    }
}

fn place_unit(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, card: CardId) -> Uid {
    let c = db.card(card);
    let uid = st.alloc_uid();
    st.board[p][l][s] = Some(Unit {
        uid,
        card,
        owner: p as u8,
        power: c.power,
        health: c.health,
        damage: 0,
        traits: c.traits.clone(),
        moved_this_round: false,
        doomed: false,
    });
    uid
}

fn move_unit(st: &mut State, p: usize, from: (usize, usize), to: (usize, usize)) {
    if from == to || st.board[p][to.0][to.1].is_some() {
        return;
    }
    let mut u = st.board[p][from.0][from.1].take().expect("unit to move");
    u.moved_this_round = true;
    st.board[p][to.0][to.1] = Some(u);
    st.moves_this_game[p] += 1;
}

fn end_round(db: &CardDb, st: &mut State) {
    for p in 0..2 {
        st.players[p].hand.retain(|h| !h.temporary);
        st.players[p].emblems.retain(|e| !e.until_end_of_round);
    }
    st.priority ^= 1;
    if st.is_over() {
        st.phase = Phase::Over;
        return;
    }
    begin_round(db, st);
}

// ---------------------------------------------------------------- cards in hand

fn draw(db: &CardDb, st: &mut State, p: usize) {
    match draw_card_id(st, p) {
        Some(card) => {
            add_to_hand(db, st, p, card, 0, false);
        }
        None => {
            // 5.2 fatigue: 1, 2, 3, ... to each of the player's barriers.
            st.players[p].fatigue += 1;
            let n = st.players[p].fatigue;
            let src = DamageSrc { player: None, uid: None, kind: DamageKind::Fatigue, deathtouch: false };
            for l in 0..LOCATIONS {
                damage_barrier(db, st, p, l, n, src);
            }
            check_outcome(st);
        }
    }
}

/// Returns the new hand uid, or None when the hand was full (the card vanishes).
fn add_to_hand(db: &CardDb, st: &mut State, p: usize, card: CardId, cost_delta: i32, temporary: bool) -> Option<Uid> {
    if st.players[p].hand.len() >= HAND_LIMIT {
        return None;
    }
    let uid = st.alloc_uid();
    st.players[p].hand.push(HandCard { uid, card, cost_delta, temporary, discard_before_combat: None });
    // Reactions: "When a card enters your hand" (Shahrazad).
    for (u, l, s) in units_of(st, p) {
        let Some(unit) = st.board[p][l][s].as_ref() else { continue };
        let ucard = unit.card;
        for ab in &db.card(ucard).abilities {
            if let Ability::Triggered { on: Trigger::EntersHand { .. }, effects, .. } = ab {
                if st.find_uid(u).is_none() {
                    break;
                }
                let mut ctx = unit_ctx(st, p, l, s, u);
                run(db, st, effects, &mut ctx);
            }
        }
    }
    Some(uid)
}

// ---------------------------------------------------------------- triggers

fn fire_own(db: &CardDb, st: &mut State, uid: Uid, want: fn(&Trigger) -> bool, depth: u32) {
    if depth > MAX_DEPTH {
        return;
    }
    let Some((p, l, s)) = st.find_uid(uid) else { return };
    let card = st.board[p][l][s].as_ref().unwrap().card;
    for ab in &db.card(card).abilities {
        if let Ability::Triggered { on, effects, zone: None | Some(crate::card::Zone::Field), .. } = ab {
            if want(on) {
                let Some((p, l, s)) = st.find_uid(uid) else { return };
                let mut ctx = unit_ctx(st, p, l, s, uid);
                ctx.depth = depth + 1;
                run(db, st, effects, &mut ctx);
            }
        }
    }
}

fn fire_enters_play(db: &CardDb, st: &mut State, entered: Uid) {
    let Some((ep, el, _)) = st.find_uid(entered) else { return };
    let entered_card = st.board[ep][el].iter().flatten().find(|u| u.uid == entered).map(|u| u.card).unwrap();
    let _ = entered_card;
    let order = [st.priority as usize, 1 - st.priority as usize];
    for p in order {
        for (uid, l, s) in units_of(st, p) {
            let Some(listener) = st.board[p][l][s].as_ref() else { continue };
            let lcard = listener.card;
            for ab in &db.card(lcard).abilities {
                if let Ability::Triggered { on: Trigger::EntersPlay { side, scope, filter }, effects, .. } = ab {
                    let Some((ep, el, es)) = st.find_uid(entered) else { return };
                    let side_ok = match side.unwrap_or(Side::Any) {
                        Side::Ally => ep == p,
                        Side::Enemy => ep != p,
                        Side::Any => true,
                    };
                    let scope_ok = match scope.unwrap_or(Scope::Everywhere) {
                        Scope::Here => el == l,
                        Scope::OtherLocations => el != l,
                        Scope::Everywhere => true,
                    };
                    let unit = st.board[ep][el][es].as_ref().unwrap();
                    if side_ok && scope_ok && matches_filter(db, unit, filter.as_ref(), Some(uid)) {
                        let mut ctx = unit_ctx(st, p, l, s, uid);
                        ctx.subject = Some(entered);
                        run(db, st, effects, &mut ctx);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- effects

fn players_for(p: usize, side: Option<Side>) -> Vec<usize> {
    match side.unwrap_or(Side::Any) {
        Side::Ally => vec![p],
        Side::Enemy => vec![1 - p],
        Side::Any => vec![p, 1 - p],
    }
}

fn locs_for(scope: Option<Scope>, here: Option<usize>) -> Vec<usize> {
    match (scope.unwrap_or(Scope::Everywhere), here) {
        (Scope::Here, Some(l)) => vec![l],
        (Scope::OtherLocations, Some(l)) => (0..LOCATIONS).filter(|&x| x != l).collect(),
        _ => (0..LOCATIONS).collect(),
    }
}

fn bound_loc(st: &State, ctx: &Ctx, name: &str) -> Option<(usize, usize)> {
    match ctx.bindings.get(name)? {
        Bound::Unit(uid) => st.find_uid(*uid).map(|(_, l, s)| (l, s)),
        Bound::Hand(..) => None,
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
    match sel.pick {
        Pick::This => ctx.self_uid.and_then(|u| st.find_uid(u)).map(|(a, b, c)| vec![Ref::Unit(a, b, c)]).unwrap_or_default(),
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
                    let (q, l, s) = (q as usize, l as usize, s as usize);
                    let side_ok = players_for(p, sel.side).contains(&q);
                    match &st.board[q][l][s] {
                        Some(u) if side_ok && matches_filter(db, u, sel.filter.as_ref(), ctx.self_uid) => vec![Ref::Unit(q, l, s)],
                        _ => Vec::new(), // target gone: fizzle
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
        Pick::Bound => match sel.reference.as_ref().and_then(|r| ctx.bindings.get(r)) {
            Some(Bound::Unit(uid)) => st.find_uid(*uid).map(|(a, b, c)| vec![Ref::Unit(a, b, c)]).unwrap_or_default(),
            Some(Bound::Hand(q, uid)) => {
                if st.players[*q].hand.iter().any(|h| h.uid == *uid) {
                    vec![Ref::Hand(*q, *uid)]
                } else {
                    Vec::new()
                }
            }
            None => Vec::new(),
        },
        Pick::EventSubject => ctx.subject.and_then(|u| st.find_uid(u)).map(|(a, b, c)| vec![Ref::Unit(a, b, c)]).unwrap_or_default(),
        Pick::All | Pick::Random | Pick::Lowest | Pick::Highest => {
            let mut v = Vec::new();
            for q in players_for(p, sel.side) {
                for l in locs_for(sel.scope, here_l) {
                    if matches!(of, Of::Character | Of::CharacterOrBarrier) {
                        for s in 0..SPACES {
                            if let Some(u) = &st.board[q][l][s] {
                                if matches_filter(db, u, sel.filter.as_ref(), ctx.self_uid) {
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
                Pick::All => v,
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
                    let power = |r: &Ref| match r {
                        Ref::Unit(q, l, s) => st.board[*q][*l][*s].as_ref().map_or(0, |u| u.power),
                        _ => 0,
                    };
                    let best = if sel.pick == Pick::Lowest { v.iter().map(power).min() } else { v.iter().map(power).max() };
                    let Some(best) = best else { return Vec::new() };
                    let ties: Vec<Ref> = v.iter().copied().filter(|r| power(r) == best).collect();
                    let i = st.rng.below(ties.len());
                    vec![ties[i]]
                }
            }
        }
        _ => Vec::new(),
    }
}

fn eval(db: &CardDb, st: &mut State, a: &Amount, ctx: &mut Ctx) -> i32 {
    match a {
        Amount::Fixed(n) => *n,
        Amount::Stat { stat, of } => {
            let refs = select(db, st, of, ctx);
            match refs.first() {
                Some(Ref::Unit(q, l, s)) => {
                    let u = st.board[*q][*l][*s].as_ref().unwrap();
                    match stat.as_str() {
                        "power" => u.power,
                        "health" => u.remaining(),
                        "damage" => u.damage,
                        _ => db.card(u.card).cost,
                    }
                }
                Some(Ref::Hand(q, uid)) => st.players[*q].hand.iter().find(|h| h.uid == *uid).map_or(0, |h| db.card(h.card).cost),
                _ => 0,
            }
        }
        Amount::Count { count, times } => select(db, st, count, ctx).len() as i32 * times.unwrap_or(1),
        Amount::Counter { counter, times } => {
            let n = match counter.as_str() {
                "alliesMovedThisGame" => st.moves_this_game[ctx.player] as i32,
                _ => 0,
            };
            n * times.unwrap_or(1)
        }
        Amount::Event { .. } => 0,
    }
}

fn run(db: &CardDb, st: &mut State, effects: &[Effect], ctx: &mut Ctx) {
    for e in effects {
        if st.is_over() {
            return;
        }
        apply(db, st, e, ctx);
    }
}

fn apply(db: &CardDb, st: &mut State, e: &Effect, ctx: &mut Ctx) {
    let p = ctx.player;
    match e {
        Effect::Damage { target, amount, source, bind } => {
            // Select first: a chosen target is consumed before the amount reads stats.
            let refs = select(db, st, target, ctx);
            let n = eval(db, st, amount, ctx);
            let src_uid = match source {
                Some(sel) => match select(db, st, sel, ctx).first() {
                    Some(Ref::Unit(q, l, s)) => st.board[*q][*l][*s].as_ref().map(|u| u.uid),
                    _ => None,
                },
                None => ctx.self_uid,
            };
            let deathtouch = src_uid.and_then(|u| st.find_uid(u)).and_then(|(q, l, s)| st.board[q][l][s].as_ref()).is_some_and(|u| u.traits.deathtouch);
            let src = DamageSrc { player: Some(p), uid: src_uid, kind: DamageKind::SpellOrAbility, deathtouch };
            for r in refs {
                match r {
                    Ref::Unit(q, l, s) => {
                        let uid = st.board[q][l][s].as_ref().map(|u| u.uid);
                        damage_unit(db, st, q, l, s, n, src, ctx.depth);
                        if let (Some(b), Some(uid)) = (bind, uid) {
                            ctx.bindings.insert(b.clone(), Bound::Unit(uid));
                        }
                    }
                    Ref::Barrier(q, l) => damage_barrier(db, st, q, l, n, src),
                    Ref::Hand(..) => {}
                }
            }
            check_outcome(st);
        }
        Effect::Destroy { target, .. } => {
            for r in select(db, st, target, ctx) {
                if let Ref::Unit(q, l, s) = r {
                    if let Some(u) = st.board[q][l][s].as_mut() {
                        u.doomed = true;
                    }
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
                        if let Some(u) = st.board[q][l][s].as_mut() {
                            u.damage = (u.damage - n).max(0);
                        }
                    }
                    Ref::Barrier(q, l) => {
                        let b = &mut st.players[q].barriers[l];
                        b.hp = (b.hp.saturating_add(n)).min(b.max); // A4
                    }
                    Ref::Hand(..) => {}
                }
            }
        }
        Effect::Buff { target, power, health, power_amount, health_amount, multiply_power, .. } => {
            let refs = select(db, st, target, ctx);
            let dp = power.unwrap_or(0) + power_amount.as_ref().map_or(0, |a| eval(db, st, a, ctx));
            let dh = health.unwrap_or(0) + health_amount.as_ref().map_or(0, |a| eval(db, st, a, ctx));
            for r in refs {
                if let Ref::Unit(q, l, s) = r {
                    if let Some(u) = st.board[q][l][s].as_mut() {
                        if let Some(m) = multiply_power {
                            u.power *= m;
                        }
                        u.power = (u.power + dp).max(0);
                        u.health += dh;
                    }
                }
            }
        }
        Effect::Grant { target, traits, .. } => {
            for r in select(db, st, target, ctx) {
                if let Ref::Unit(q, l, s) = r {
                    if let Some(u) = st.board[q][l][s].as_mut() {
                        u.traits.merge(traits);
                    }
                }
            }
        }
        Effect::Summon { card, place, count } => {
            let Some(name) = card else { return };
            let Ok(cid) = db.id(name) else { return };
            for _ in 0..count.unwrap_or(1) {
                summon(db, st, ctx, cid, place);
            }
        }
        Effect::AddToHand { card, random, count, cost_delta, traits, bind } => {
            for _ in 0..count.unwrap_or(1) {
                let cid = match (card, random) {
                    (Some(n), _) => db.id(n).ok(),
                    (None, Some(_)) => {
                        let pool = &db.random_spells;
                        st.rng.pick(pool)
                    }
                    _ => None,
                };
                let Some(cid) = cid else { continue };
                let temp = traits.as_ref().is_some_and(|t| t.temporary);
                if let Some(uid) = add_to_hand(db, st, p, cid, cost_delta.unwrap_or(0), temp) {
                    if let Some(b) = bind {
                        ctx.bindings.insert(b.clone(), Bound::Hand(p, uid));
                    }
                }
            }
        }
        Effect::Draw { count } => {
            for _ in 0..count.unwrap_or(1) {
                draw(db, st, p);
            }
        }
        Effect::Discard { target } => {
            for r in select(db, st, target, ctx) {
                if let Ref::Hand(q, uid) = r {
                    if let Some(i) = st.players[q].hand.iter().position(|h| h.uid == uid) {
                        let h = st.players[q].hand.remove(i);
                        st.players[q].graveyard.push(h.card);
                    }
                }
            }
        }
        Effect::Move { target, to, bind } => {
            let mut refs = select(db, st, target, ctx);
            if to == "right" {
                refs.reverse(); // the rightmost moves first, making room
            }
            let dest = if to == "chosenSpace" {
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
                let to_pos = match to.as_str() {
                    "left" => (s > 0).then(|| (l, s - 1)),
                    "right" => (s + 1 < SPACES).then(|| (l, s + 1)),
                    "chosenSpace" => dest,
                    "randomSpaceHere" => {
                        let here = ctx.loc.unwrap_or(l);
                        let empty = st.empty_spaces(q, here);
                        st.rng.pick(&empty).map(|e| (here, e))
                    }
                    "anotherLocation" => {
                        let opts: Vec<(usize, usize)> = (0..LOCATIONS).filter(|&x| x != l).flat_map(|x| st.empty_spaces(q, x).into_iter().map(move |e| (x, e))).collect();
                        st.rng.pick(&opts)
                    }
                    _ => None,
                };
                if let Some(t) = to_pos {
                    move_unit(st, q, (l, s), t);
                }
                if let Some(b) = bind {
                    ctx.bindings.insert(b.clone(), Bound::Unit(uid));
                }
            }
        }
        Effect::ReturnToHand { target } => {
            for r in select(db, st, target, ctx) {
                if let Ref::Unit(q, l, s) = r {
                    let u = st.board[q][l][s].take().unwrap();
                    if !db.card(u.card).token {
                        add_to_hand(db, st, q, u.card, 0, false);
                    }
                }
            }
        }
        Effect::Mana { amount, when } => {
            let pl = &mut st.players[p];
            match when.as_str() {
                "now" => pl.mana += amount,
                "nextRound" => pl.bonus_next_round += amount,
                _ => pl.max_mana = (pl.max_mana + amount).min(MANA_CAP),
            }
        }
        Effect::Choose { options } => {
            let i = if ctx.choices.is_empty() { 0 } else { ctx.choices.remove(0) as usize };
            if let Some(opt) = options.get(i.min(options.len() - 1)) {
                run(db, st, opt, ctx);
            }
        }
        Effect::If { cond, then, otherwise } => {
            let ok = match cond {
                Condition::OnMiddleSpace => ctx.space == Some(1),
                _ => false,
            };
            if ok {
                run(db, st, then, ctx);
            } else if let Some(o) = otherwise {
                run(db, st, o, ctx);
            }
        }
        Effect::Delayed { at, effects } => {
            // The one pattern in the pool: discard a bound hand card before combat next round.
            if at == "beforeCombatNextRound" {
                for e in effects {
                    if let Effect::Discard { target } = e {
                        if let Some(Bound::Hand(q, uid)) = target.reference.as_ref().and_then(|r| ctx.bindings.get(r)).copied() {
                            let round = st.round + 1;
                            if let Some(h) = st.players[q].hand.iter_mut().find(|h| h.uid == uid) {
                                h.discard_before_combat = Some(round);
                            }
                        }
                    }
                }
            }
        }
        Effect::Emblem { until, .. } => {
            st.players[p].emblems.push(Emblem { card: ctx.card, until_end_of_round: until == "endOfRound" });
        }
        Effect::Unknown => {}
    }
}

fn summon(db: &CardDb, st: &mut State, ctx: &Ctx, card: CardId, w: &Where) {
    let p = match w.side {
        Some(Side::Enemy) => 1 - ctx.player,
        _ => ctx.player,
    };
    let locs: Vec<usize> = match w.location.as_deref().unwrap_or("here") {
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
    };
    for l in locs {
        let spaces: Vec<usize> = match w.space.as_str() {
            "this" => ctx.space.filter(|&s| st.board[p][l][s].is_none()).into_iter().collect(),
            "random" => st.rng.pick(&st.empty_spaces(p, l)).into_iter().collect(),
            "each" | "fill" => st.empty_spaces(p, l),
            _ => Vec::new(),
        };
        for s in spaces {
            let uid = place_unit(db, st, p, l, s, card);
            fire_enters_play(db, st, uid);
        }
    }
}

// ---------------------------------------------------------------- damage

fn multiplier(db: &CardDb, st: &State, l: usize) -> i32 {
    let loc = &st.locations[l];
    if !loc.revealed {
        return 1;
    }
    let mut m = 1;
    for a in db.location_abilities(loc.id) {
        if let Ability::Static { modifier: Modifier::DamageMultiplier { factor, .. }, .. } = a {
            m *= factor;
        }
    }
    m
}

/// Deal damage to a character. Returns (dealt, excess beyond its remaining health).
fn damage_unit(db: &CardDb, st: &mut State, q: usize, l: usize, s: usize, amount: i32, src: DamageSrc, depth: u32) -> (i32, i32) {
    let amount = amount * multiplier(db, st, l);
    let Some(u) = st.board[q][l][s].as_mut() else { return (0, 0) };
    if amount <= 0 {
        return (0, 0);
    }
    if u.traits.shield {
        u.traits.shield = false; // A10: one whole damage event
        return (0, 0);
    }
    let before = u.remaining().max(0);
    u.damage += amount;
    if src.deathtouch {
        u.doomed = true;
    }
    let excess = (amount - before).max(0);
    let survived = u.remaining() > 0 && !u.doomed;
    let uid = u.uid;
    if survived {
        fire_own(db, st, uid, |t| matches!(t, Trigger::SurvivedDamage), depth);
    }
    (amount, excess)
}

fn redirects(db: &CardDb, st: &State, p: usize) -> bool {
    units_of(st, p).iter().any(|&(_, l, s)| {
        let c = st.board[p][l][s].as_ref().unwrap().card;
        db.card(c).abilities.iter().any(|a| matches!(a, Ability::Static { modifier: Modifier::RedirectBarrierDamage, .. }))
    })
}

/// 3.2–3.4: damage a barrier; a destroyed barrier respawns at once and excess is lost.
fn damage_barrier(db: &CardDb, st: &mut State, mut q: usize, l: usize, amount: i32, src: DamageSrc) {
    let amount = amount * multiplier(db, st, l);
    if amount <= 0 {
        return;
    }
    if src.kind == DamageKind::SpellOrAbility && redirects(db, st, q) && !redirects(db, st, 1 - q) {
        q = 1 - q; // Boitata
    }
    let b = &mut st.players[q].barriers[l];
    b.hp -= amount;
    if b.hp <= 0 {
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
        *b = Barrier { hp: max, max, respawned: true };
        st.players[q].destroyed += 1;
    }
    if let (Some(uid), Some(sp)) = (src.uid, src.player) {
        if sp != q {
            fire_own(db, st, uid, |t| matches!(t, Trigger::DamagesBarrier), 0);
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
        let mut dead = Vec::new();
        for p in order {
            for l in 0..LOCATIONS {
                for s in 0..SPACES {
                    if let Some(u) = &st.board[p][l][s] {
                        if u.remaining() <= 0 || u.doomed {
                            dead.push((p, l, s));
                        }
                    }
                }
            }
        }
        if dead.is_empty() {
            break;
        }
        for (p, l, s) in dead {
            let Some(u) = st.board[p][l][s].take() else { continue };
            let c = db.card(u.card);
            if !c.token {
                st.players[p].graveyard.push(u.card);
            }
            for ab in &c.abilities {
                if let Ability::Triggered { on: Trigger::Death, effects, .. } = ab {
                    let mut ctx = Ctx::new(p, u.card);
                    ctx.loc = Some(l);
                    ctx.space = Some(s);
                    run(db, st, effects, &mut ctx);
                }
            }
            if u.traits.rebirth && st.board[p][l][s].is_none() {
                let uid = place_unit(db, st, p, l, s, u.card);
                let r = st.board[p][l][s].as_mut().unwrap();
                r.power = u.power;
                r.health = 1;
                r.traits.rebirth = false;
                let _ = uid;
                if !c.token {
                    st.players[p].graveyard.pop();
                }
            }
        }
        check_outcome(st);
    }
}

// ---------------------------------------------------------------- combat

/// Whom the unit at (p, l, s) hits: a Defender, the character across, or the barrier.
fn attack_target(st: &State, p: usize, l: usize, s: usize) -> Option<(usize, usize)> {
    let e = 1 - p;
    let guards = |u: &Unit| u.traits.defender && !u.traits.stun && u.remaining() > 0 && !u.doomed;
    // A14: a Defender across takes its own hit; otherwise the leftmost
    // non-stunned Defender of the enemy at this location takes it.
    if st.board[e][l][s].as_ref().is_some_and(guards) {
        return Some((l, s));
    }
    let defender = (0..SPACES).find(|&x| st.board[e][l][x].as_ref().is_some_and(|u| u.traits.defender && !u.traits.stun && u.remaining() > 0 && !u.doomed));
    if let Some(d) = defender {
        return Some((l, d));
    }
    st.board[e][l][s].as_ref().filter(|u| u.remaining() > 0 && !u.doomed).map(|_| (l, s))
}

/// One attack: Snipe hit, then the Power hit (blocked, trampling, or into the barrier).
fn strike(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, target: Option<(usize, usize)>) {
    let Some(u) = st.board[p][l][s].as_ref() else { return };
    let (uid, power, snipe, trample, dt) = (u.uid, u.power, u.traits.snipe, u.traits.trample, u.traits.deathtouch);
    let src = DamageSrc { player: Some(p), uid: Some(uid), kind: DamageKind::Combat, deathtouch: dt };
    if let Some(n) = snipe {
        damage_barrier(db, st, 1 - p, l, n as i32, src);
    }
    match target {
        Some((tl, ts)) if st.board[1 - p][tl][ts].is_some() => {
            let (_, excess) = damage_unit(db, st, 1 - p, tl, ts, power, src, 0);
            if trample && excess > 0 {
                damage_barrier(db, st, 1 - p, l, excess, src);
            }
        }
        _ => damage_barrier(db, st, 1 - p, l, power, src),
    }
    // The outcome is checked when the wave settles, so strikes in one wave
    // that destroy both players' second barriers make a draw (A3, A12).
}

fn can_attack(st: &State, p: usize, l: usize, s: usize) -> bool {
    st.board[p][l][s].as_ref().is_some_and(|u| u.remaining() > 0 && !u.doomed)
}

/// 7: location by location, space by space; at each space both sides attack.
fn combat(db: &CardDb, st: &mut State) {
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if st.is_over() {
                return;
            }
            // A stunned character neither attacks nor defends this combat.
            let mut attackers = Vec::new();
            for p in [st.priority as usize, 1 - st.priority as usize] {
                if let Some(u) = st.board[p][l][s].as_ref() {
                    if !u.traits.stun && u.remaining() > 0 && !u.doomed {
                        attackers.push(p);
                    }
                }
            }
            for &p in &attackers {
                let uid = st.board[p][l][s].as_ref().unwrap().uid;
                fire_own(db, st, uid, |t| matches!(t, Trigger::Attack), 0);
            }
            let fs = |st: &State, p: usize| st.board[p][l][s].as_ref().is_some_and(|u| u.traits.first_strike);
            let mut waves: Vec<Vec<usize>> = Vec::new();
            match attackers.as_slice() {
                [a, b] if fs(st, *a) != fs(st, *b) => {
                    let (first, second) = if fs(st, *a) { (*a, *b) } else { (*b, *a) };
                    waves.push(vec![first]);
                    waves.push(vec![second]);
                }
                _ => waves.push(attackers.clone()),
            }
            for wave in waves {
                // A12: attackers in one wave pick targets, then all hit, then deaths settle.
                let plan: Vec<(usize, Option<(usize, usize)>)> =
                    wave.iter().filter(|&&p| can_attack(st, p, l, s)).map(|&p| (p, attack_target(st, p, l, s))).collect();
                for (p, t) in &plan {
                    strike(db, st, *p, l, s, *t);
                }
                settle(db, st);
                if st.is_over() {
                    return;
                }
            }
            // Double Attack: a second attack right after (A13).
            for p in attackers {
                if can_attack(st, p, l, s) && st.board[p][l][s].as_ref().is_some_and(|u| u.traits.double_attack) {
                    let t = attack_target(st, p, l, s);
                    strike(db, st, p, l, s, t);
                    settle(db, st);
                    if st.is_over() {
                        return;
                    }
                }
            }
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
        if !st.locations[l].revealed {
            continue;
        }
        let id = st.locations[l].id;
        for ab in db.location_abilities(id) {
            if let Ability::Triggered { on: Trigger::AfterCombat, effects, .. } = ab {
                let mut ctx = Ctx::new(order[0], 0);
                ctx.loc = Some(l);
                run(db, st, effects, &mut ctx);
            }
        }
    }
    settle(db, st);
    for p in order {
        for (uid, _, _) in units_of(st, p) {
            fire_own(db, st, uid, |t| matches!(t, Trigger::AfterCombat), 0);
        }
    }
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
