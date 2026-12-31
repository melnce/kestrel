//! Card and location rules matched to game data 0.9.1 (batch B).
//! One commit per item; tests in this file accrue.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::plan::{Play, Target};
use kestrel_engine::state::*;

fn assert_supported(db: &CardDb, id: &str) {
    let cid = db.id(id).expect(id);
    assert!(
        db.unsupported.get(&cid).is_none(),
        "{id} unsupported: {:?}",
        db.unsupported.get(&cid)
    );
}

fn play_unit(hand: Uid, l: u8, s: u8) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets: vec![],
        choices: vec![],
    }
}

fn play_unit_t(hand: Uid, l: u8, s: u8, targets: Vec<Target>) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets,
        choices: vec![],
    }
}

fn play_spell(hand: Uid, targets: Vec<Target>) -> Play {
    Play::Spell {
        hand,
        targets,
        choices: vec![],
    }
}

fn cid(db: &CardDb, name: &str) -> kestrel_engine::db::CardId {
    db.id(name).expect(name)
}

fn set_cost_delta(st: &mut State, p: usize, uid: Uid, delta: i32) {
    let h = st.players[p]
        .hand
        .iter_mut()
        .find(|h| h.uid == uid)
        .expect("hand card");
    h.cost_delta = delta;
}

/// Item 1: Ahab deals the discarded card's current cost, not printed.
#[test]
fn ahab_deals_current_cost_not_printed() {
    let db = load_sets();
    assert_supported(&db, "captain-ahab");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    let ellen = into_hand(&mut st, 0, cid(&db, "ellen-trechend")); // printed 8
    set_cost_delta(&mut st, 0, ellen, -3); // current 5
    let ahab = into_hand(&mut st, 0, cid(&db, "captain-ahab"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            ahab,
            0,
            0,
            vec![Target::Char { p: 1, l: 1, s: 0 }],
        )],
        &[],
    );
    assert_eq!(
        unit(&st, 1, 1, 0).damage,
        5,
        "Ahab deals Ellen's current cost 5, not printed 8"
    );
}

/// Item 1: a vanished token still deals the current cost it had in hand.
#[test]
fn ahab_vanished_token_deals_current_hand_cost() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    let billy = into_hand(&mut st, 0, cid(&db, "big-billy-goat-gruff")); // printed 7
    set_cost_delta(&mut st, 0, billy, -2); // current 5
    let ahab = into_hand(&mut st, 0, cid(&db, "captain-ahab"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            ahab,
            0,
            0,
            vec![Target::Char { p: 1, l: 1, s: 0 }],
        )],
        &[],
    );
    assert_eq!(
        unit(&st, 1, 1, 0).damage,
        5,
        "vanished token deals the cost it had in hand"
    );
    assert!(
        st.players[0]
            .graveyard
            .iter()
            .all(|&c| c != cid(&db, "big-billy-goat-gruff")),
        "token vanished"
    );
}

/// Item 1: Quasimodo discards the lowest current cost, not printed.
#[test]
fn quasimodo_discards_lowest_current_cost() {
    let db = load_sets();
    assert_supported(&db, "quasimodo");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let mouse = into_hand(&mut st, 0, cid(&db, "mouse")); // printed 1
    set_cost_delta(&mut st, 0, mouse, 5); // current 6
    let musk = into_hand(&mut st, 0, cid(&db, "musketeer")); // printed 3, current 3
    let q = into_hand(&mut st, 0, cid(&db, "quasimodo"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(q, 0, 0)], &[]);
    assert!(
        st.players[0]
            .hand
            .iter()
            .any(|h| h.uid == mouse),
        "Mouse current 6 stays"
    );
    assert!(
        !st.players[0].hand.iter().any(|h| h.uid == musk),
        "Musketeer current 3 is discarded"
    );
}

/// Item 1: Asanbosam even-cost uses current cost.
#[test]
fn asanbosam_even_cost_is_current() {
    let db = load_sets();
    assert_supported(&db, "asanbosam");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let mouse = into_hand(&mut st, 0, cid(&db, "mouse")); // printed 1, odd
    set_cost_delta(&mut st, 0, mouse, 1); // current 2, even
    let asa = into_hand(&mut st, 0, cid(&db, "asanbosam"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(asa, 0, 0)], &[]);
    assert!(
        !st.players[0].hand.iter().any(|h| h.uid == mouse),
        "Mouse current 2 is even, so Asanbosam discards him"
    );
}
