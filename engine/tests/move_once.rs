//! Keyword Move is once per unit (owner ruling 2026-12-18). Dorothy: once per round.

mod common;

use common::*;
use kestrel_engine::plan::{self, PlanState, Play, Target};
use kestrel_engine::state::*;
use kestrel_engine::view;

fn offers_move(db: &kestrel_engine::db::CardDb, st: &State, p: usize, uid: Uid) -> bool {
    let ps = PlanState::new(st, p);
    plan::legal_plays(st, db, p, &ps)
        .iter()
        .any(|play| matches!(play, Play::Move { unit, .. } if *unit == uid))
}

fn empty_space(st: &State, p: usize, except: (usize, usize)) -> (u8, u8) {
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if (l, s) != except && st.board[p][l][s].is_none() {
                return (l as u8, s as u8);
            }
        }
    }
    panic!("no empty space");
}

fn play_round(db: &kestrel_engine::db::CardDb, st: &mut State, p0: &[Play]) {
    stun_blockers(db, st);
    resolve(db, st, p0, &[]);
}

fn view_move_used(db: &kestrel_engine::db::CardDb, st: &State, p: usize, l: usize, s: usize) -> bool {
    view::board_unit(db, st, p, l, s, "")["moveUsed"]
        .as_bool()
        .expect("moveUsed")
}

#[test]
fn movable_unit_moves_once_per_game() {
    let db = load_sets();
    let mut st = board(&db);
    let roo = put_named(&db, &mut st, 0, 0, 0, "roo");
    assert!(offers_move(&db, &st, 0, roo));
    assert!(!view_move_used(&db, &st, 0, 0, 0));

    play_round(
        &db,
        &mut st,
        &[Play::Move {
            unit: roo,
            l: 0,
            s: 1,
        }],
    );
    assert_eq!(st.find_uid(roo), Some((0, 0, 1)));
    assert!(unit(&st, 0, 0, 1).move_used);
    assert!(!offers_move(&db, &st, 0, roo), "round 2: no keyword Move");
    assert!(view_move_used(&db, &st, 0, 0, 1));

    let (p, l, s) = st.find_uid(roo).unwrap();
    let dest = empty_space(&st, p, (l, s));
    play_round(
        &db,
        &mut st,
        &[Play::Move {
            unit: roo,
            l: dest.0,
            s: dest.1,
        }],
    );
    assert_eq!(
        st.find_uid(roo),
        Some((p, l, s)),
        "forced Play::Move after the keyword is spent does nothing"
    );
}

#[test]
fn dorothy_can_move_each_round() {
    let db = load_sets();
    let mut st = board(&db);
    let d = put_named(&db, &mut st, 0, 0, 0, "dorothy");
    assert!(db.card(unit(&st, 0, 0, 0).card).move_each_round);
    assert!(!view_move_used(&db, &st, 0, 0, 0));
    assert!(offers_move(&db, &st, 0, d));

    stun_blockers(&db, &mut st);
    let p0 = vec![Play::Move {
        unit: d,
        l: 0,
        s: 1,
    }];
    let p1: Vec<Play> = vec![];
    let (_, steps) = kestrel_engine::game::resolve_round_steps(&db, &mut st, [&p0, &p1]);
    let after_move = steps
        .iter()
        .find(|s| s.label.contains("moves Dorothy"))
        .expect("move step");
    let (p, l, s) = after_move.state.find_uid(d).expect("Dorothy after move");
    assert!(view_move_used(&db, &after_move.state, p, l, s));

    assert_eq!(st.find_uid(d), Some((0, 0, 1)));
    assert!(offers_move(&db, &st, 0, d), "round 2: Dorothy can Move again");
    assert!(
        !view_move_used(&db, &st, 0, 0, 1),
        "Dorothy's boot comes back next round"
    );

    play_round(
        &db,
        &mut st,
        &[Play::Move {
            unit: d,
            l: 0,
            s: 2,
        }],
    );
    assert_eq!(st.find_uid(d), Some((0, 0, 2)));
}

#[test]
fn effect_move_does_not_spend_keyword_move() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let roo = put_named(&db, &mut st, 0, 0, 0, "roo");
    let toss = into_hand(&mut st, 0, db.id("twister-toss").unwrap());
    play_round(
        &db,
        &mut st,
        &[Play::Spell {
            hand: toss,
            targets: vec![
                Target::Char { p: 0, l: 0, s: 0 },
                Target::Space { l: 0, s: 1 },
            ],
            choices: vec![],
        }],
    );
    assert_eq!(st.find_uid(roo), Some((0, 0, 1)));
    assert!(!unit(&st, 0, 0, 1).move_used);
    assert!(
        offers_move(&db, &st, 0, roo),
        "Twister Toss does not spend keyword Move"
    );
    assert!(!view_move_used(&db, &st, 0, 0, 1));

    play_round(
        &db,
        &mut st,
        &[Play::Move {
            unit: roo,
            l: 0,
            s: 2,
        }],
    );
    assert_eq!(st.find_uid(roo), Some((0, 0, 2)));
    assert!(unit(&st, 0, 0, 2).move_used);
}

#[test]
fn replayed_unit_can_move_again() {
    let db = load_sets();
    let mut st = board(&db);
    let roo = put_named(&db, &mut st, 0, 0, 0, "roo");
    play_round(
        &db,
        &mut st,
        &[Play::Move {
            unit: roo,
            l: 0,
            s: 1,
        }],
    );
    assert!(unit(&st, 0, 0, 1).move_used);
    assert!(!offers_move(&db, &st, 0, roo));

    let card = st.board[0][0][1].take().unwrap().card;
    st.players[0].mana = 10;
    let hand = into_hand(&mut st, 0, card);
    play_round(
        &db,
        &mut st,
        &[Play::Unit {
            hand,
            l: 0,
            s: 0,
            targets: vec![],
            choices: vec![],
        }],
    );
    let fresh = unit(&st, 0, 0, 0);
    assert_ne!(fresh.uid, roo);
    assert!(!fresh.move_used);
    assert!(offers_move(&db, &st, 0, fresh.uid));
    assert!(!view_move_used(&db, &st, 0, 0, 0));
}
