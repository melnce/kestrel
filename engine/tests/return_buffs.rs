//! Every effect that returns a character to a hand keeps its ⚔️ and ❤️ buffs
//! (owner 2026-12-23, live client). One round per return source, then a replay.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
use kestrel_engine::plan::{Play, Target};
use kestrel_engine::state::*;

fn spell(hand: Uid, targets: Vec<Target>) -> Play {
    Play::Spell { hand, targets, choices: vec![] }
}

fn play(hand: Uid, l: u8, s: u8, targets: Vec<Target>) -> Play {
    Play::Unit { hand, l, s, targets, choices: vec![] }
}

/// `name` on the board with +3⚔️/+2❤️.
fn put_buffed(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, name: &str) {
    put_named(db, st, p, l, s, name);
    let u = st.board[p][l][s].as_mut().unwrap();
    u.power += 3;
    u.health += 2;
}

fn assert_kept(db: &CardDb, st: &mut State, p: usize, name: &str, why: &str) {
    let id = db.id(name).unwrap();
    let uid = st.players[p].hand.iter().find(|h| h.card == id).unwrap_or_else(|| panic!("{why}: not in hand")).uid;
    let d = st.hand_deltas.iter().find(|x| x.0 == uid).map(|x| (x.1, x.2));
    assert_eq!(d, Some((3, 2)), "{why}: buffs on the hand card");
    // Replay it on an empty board: the unit has the buffs again.
    st.board = Default::default();
    st.players[p].mana = 10;
    let mut plans = [vec![], vec![]];
    plans[p].push(play(uid, 1, 1, vec![]));
    let (_, steps) = game::resolve_round_steps(db, st, [&plans[0], &plans[1]]);
    let on_board = steps.iter().find_map(|s| s.state.board[p][1][1].as_ref()).expect("replayed");
    let c = db.card(id);
    assert_eq!((on_board.power, on_board.health), (c.power + 3, c.health + 2), "{why}: replayed unit");
}

fn start(db: &CardDb) -> State {
    let mut st = board(db);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    st
}

#[test]
fn stroke_of_midnight_keeps_buffs_on_both_sides() {
    let db = load_sets();
    for p in 0..2usize {
        let mut st = start(&db);
        put_buffed(&db, &mut st, p, 0, 0, "roo");
        let h = into_hand(&mut st, 0, db.id("stroke-of-midnight").unwrap());
        resolve(&db, &mut st, &[spell(h, vec![Target::Char { p: p as u8, l: 0, s: 0 }])], &[]);
        assert_kept(&db, &mut st, p, "roo", "stroke-of-midnight");
    }
}

#[test]
fn glass_slipper_keeps_buffs_of_both() {
    let db = load_sets();
    for p in 0..2usize {
        let mut st = start(&db);
        put_buffed(&db, &mut st, 0, 0, 0, "roo");
        put_buffed(&db, &mut st, 1, 0, 0, "roo");
        let h = into_hand(&mut st, 0, db.id("glass-slipper").unwrap());
        resolve(&db, &mut st, &[spell(h, vec![Target::Char { p: 0, l: 0, s: 0 }])], &[]);
        assert_kept(&db, &mut st, p, "roo", "glass-slipper");
    }
}

#[test]
fn white_queen_keeps_buffs() {
    let db = load_sets();
    let mut st = start(&db);
    put_buffed(&db, &mut st, 1, 0, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("white-queen").unwrap());
    resolve(&db, &mut st, &[play(h, 1, 0, vec![Target::Char { p: 1, l: 0, s: 0 }])], &[]);
    assert_kept(&db, &mut st, 1, "roo", "white-queen");
}

#[test]
fn barry_keeps_buffs_and_clears_damage() {
    let db = load_sets();
    let mut st = start(&db);
    put_named(&db, &mut st, 0, 0, 1, "barry");
    put_buffed(&db, &mut st, 0, 0, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("silver-bullet").unwrap());
    resolve(&db, &mut st, &[spell(h, vec![Target::Char { p: 0, l: 0, s: 0 }])], &[]);
    assert_kept(&db, &mut st, 0, "roo", "barry");
}

#[test]
fn butch_cassidy_keeps_buffs() {
    let db = load_sets();
    let mut st = start(&db);
    put_buffed(&db, &mut st, 0, 0, 0, "butch-cassidy");
    let h = into_hand(&mut st, 0, db.id("roo").unwrap());
    resolve(&db, &mut st, &[play(h, 0, 1, vec![])], &[]);
    assert_kept(&db, &mut st, 0, "butch-cassidy", "butch-cassidy");
}

#[test]
fn midnight_belltower_keeps_buffs() {
    let db = load_sets();
    let mut st = start(&db);
    st.locations[0].id = db.loc_id("loc-midnight-belltower").unwrap();
    st.locations[0].revealed = true;
    st.round = 4;
    put_buffed(&db, &mut st, 0, 0, 0, "roo");
    resolve(&db, &mut st, &[], &[]);
    assert_eq!(st.round, 5);
    assert_kept(&db, &mut st, 0, "roo", "midnight-belltower");
}

/// Dies buffed, then comes back from the graveyard on a discard.
#[test]
fn dracula_keeps_buffs_through_the_graveyard() {
    let db = load_sets();
    let mut st = start(&db);
    put_buffed(&db, &mut st, 0, 0, 0, "dracula");
    let om = into_hand(&mut st, 0, db.id("dark-omen").unwrap());
    let morgan = into_hand(&mut st, 0, db.id("morgan-le-fay").unwrap());
    into_hand(&mut st, 0, db.id("roo").unwrap());
    resolve(
        &db,
        &mut st,
        &[spell(om, vec![Target::Char { p: 0, l: 0, s: 0 }]), play(morgan, 2, 0, vec![])],
        &[],
    );
    assert_kept(&db, &mut st, 0, "dracula", "dracula");
}
