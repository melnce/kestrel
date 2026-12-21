//! Christmas Clash grand final game 2 (2026-12-20) engine divergences.
//!
//! Bug 1: character targets bind from each player's planning view (own Moves
//! applied, opponent's not). Live: Stroke of Midnight still hits a Gargoyle
//! that planned a Move off the targeted space.
//! Bug 2: Double Attack fires attack triggers before each attack. Live:
//! Grendel's "When I attack" pings barriers twice.

mod common;

use common::*;
use kestrel_engine::game;
use kestrel_engine::plan::{self, Play, Target};
use kestrel_engine::state::*;

fn ps(hand: Uid, t: Vec<Target>) -> Play {
    Play::Spell {
        hand,
        targets: t,
        choices: vec![],
    }
}

fn hand_has(st: &State, p: usize, card: kestrel_engine::db::CardId) -> bool {
    st.players[p].hand.iter().any(|h| h.card == card)
}

/// VOD G2: A Gargoyle at engine L1 S2 (broadcast L2 S3) plans Move → L0 S0
/// (broadcast L1 S1) then Poison Apple on it there. B Stroke of Midnight on
/// Gargoyle at the old space; Sherlock sits across the destination.
fn vod_g2_stroke_setup(
    db: &kestrel_engine::db::CardDb,
    priority: u8,
) -> (State, Vec<Play>, Vec<Play>) {
    let mut st = board(db);
    st.priority = priority;
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let garg = put_named(db, &mut st, 0, 1, 2, "gargoyle");
    put_named(db, &mut st, 1, 0, 0, "sherlock");
    let apple = into_hand(&mut st, 0, db.id("poison-apple").unwrap());
    let stroke = into_hand(&mut st, 1, db.id("stroke-of-midnight").unwrap());
    let a = vec![
        Play::Move {
            unit: garg,
            l: 0,
            s: 0,
        },
        ps(apple, vec![Target::Char { p: 0, l: 0, s: 0 }]),
    ];
    let b = vec![ps(stroke, vec![Target::Char { p: 0, l: 1, s: 2 }])];
    assert_eq!(plan::validate(&st, db, 0, &a), Ok(()));
    assert_eq!(plan::validate(&st, db, 1, &b), Ok(()));
    (st, a, b)
}

fn assert_stroke_hit_moved_gargoyle(
    db: &kestrel_engine::db::CardDb,
    st: &State,
    accepted: [usize; 2],
    priority: u8,
) {
    assert_eq!(accepted, [2, 1], "priority {priority}: both plans accepted");
    let garg_id = db.id("gargoyle").unwrap();
    let sherlock_id = db.id("sherlock").unwrap();
    assert!(
        st.board[0][1][2].is_none(),
        "priority {priority}: Gargoyle left L1 S2"
    );
    assert!(
        st.board[0][0][0].as_ref().is_none_or(|u| u.card != garg_id),
        "priority {priority}: Gargoyle must not stay to fight Sherlock"
    );
    assert!(
        hand_has(st, 0, garg_id),
        "priority {priority}: Stroke returns Gargoyle to A's hand"
    );
    let sherlock = st.board[1][0][0]
        .as_ref()
        .expect("priority {priority}: Sherlock survives");
    assert_eq!(
        sherlock.card, sherlock_id,
        "priority {priority}: Sherlock still on the board"
    );
}

#[test]
fn stroke_tracks_enemy_gargoyle_that_planned_a_move_priority_a() {
    let db = load_sets();
    let (mut st, a, b) = vod_g2_stroke_setup(&db, 0);
    let accepted = game::resolve_round(&db, &mut st, [&a, &b]);
    assert_stroke_hit_moved_gargoyle(&db, &st, accepted, 0);
}

#[test]
fn stroke_tracks_enemy_gargoyle_that_planned_a_move_priority_b() {
    let db = load_sets();
    let (mut st, a, b) = vod_g2_stroke_setup(&db, 1);
    let accepted = game::resolve_round(&db, &mut st, [&a, &b]);
    assert_stroke_hit_moved_gargoyle(&db, &st, accepted, 1);
}

/// Own-side of 5.3/5.4: a spell planned at the destination of that player's
/// own Move still hits the moved unit. (`plan_instant_moves` covers Axe Throw;
/// this pins Poison Apple from the VOD line.)
#[test]
fn poison_apple_hits_own_gargoyle_at_move_destination() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let garg = put_named(&db, &mut st, 0, 1, 2, "gargoyle");
    let apple = into_hand(&mut st, 0, db.id("poison-apple").unwrap());
    stun_blockers(&db, &mut st);
    let a = vec![
        Play::Move {
            unit: garg,
            l: 0,
            s: 0,
        },
        ps(apple, vec![Target::Char { p: 0, l: 0, s: 0 }]),
    ];
    assert_eq!(plan::validate(&st, &db, 0, &a), Ok(()));
    let accepted = game::resolve_round(&db, &mut st, [&a, &vec![]]);
    assert_eq!(accepted, [2, 0]);
    let u = unit(&st, 0, 0, 0);
    assert_eq!(u.card, db.id("gargoyle").unwrap());
    assert!(
        u.traits.deathtouch,
        "Poison Apple must grant Deathtouch at the new space"
    );
}

fn grendel_double_attack_board(db: &kestrel_engine::db::CardDb, boitata: bool) -> State {
    let mut st = board(db);
    put_named(db, &mut st, 0, 0, 0, "grendel");
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.traits.double_attack = true;
    }
    if boitata {
        put_named(db, &mut st, 1, 1, 0, "boitata");
        if let Some(u) = st.board[1][1][0].as_mut() {
            u.traits.stun = true;
        }
    }
    st
}

#[test]
fn grendel_double_attack_pings_barriers_twice() {
    let db = load_sets();
    let mut st = grendel_double_attack_board(&db, false);
    fight(&db, &mut st);
    assert_eq!(
        hp(&st, 0, 0),
        BARRIER_START - 2,
        "own barrier takes 1 per attack"
    );
    assert_eq!(
        hp(&st, 1, 0),
        BARRIER_START - 12,
        "enemy barrier takes 1+5 per attack"
    );
}

#[test]
fn grendel_double_attack_with_enemy_boitata_redirects_each_ping() {
    let db = load_sets();
    let mut st = grendel_double_attack_board(&db, true);
    fight(&db, &mut st);
    assert_eq!(
        hp(&st, 0, 0),
        BARRIER_START - 4,
        "own ping + Boitata redirect, twice"
    );
    assert_eq!(
        hp(&st, 1, 0),
        BARRIER_START - 10,
        "only the two Power hits reach the enemy barrier"
    );
}
