//! Captain Ahab deals a discarded card's printed cost even when that card is a
//! token that vanishes (no graveyard card). Combat is kept off Ahab's lane.

mod common;

use common::*;
use kestrel_engine::plan::{Play, Target};

fn play_unit_t(hand: kestrel_engine::state::Uid, l: u8, s: u8, targets: Vec<Target>) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets,
        choices: vec![],
    }
}

fn gy_has(db: &kestrel_engine::db::CardDb, st: &kestrel_engine::state::State, p: usize, id: &str) -> bool {
    let cid = db.id(id).expect(id);
    st.players[p].graveyard.iter().any(|&c| c == cid)
}

fn hand_has(db: &kestrel_engine::db::CardDb, st: &kestrel_engine::state::State, p: usize, id: &str) -> bool {
    let cid = db.id(id).expect(id);
    st.players[p].hand.iter().any(|h| h.card == cid)
}

fn ahab_at_l0_vs_l1(ahab: kestrel_engine::state::Uid) -> Play {
    play_unit_t(ahab, 0, 0, vec![Target::Char { p: 1, l: 1, s: 0 }])
}

/// Discarded Big Billy (7-cost token) deals 7; he leaves the hand and is not
/// in the graveyard. Combat is off Ahab's lane so the 7 is ability damage only.
#[test]
fn ahab_discarded_token_deals_printed_cost() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    let _ = into_hand(&mut st, 0, db.id("big-billy-goat-gruff").unwrap());
    let _ = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    let ahab = into_hand(&mut st, 0, db.id("captain-ahab").unwrap());
    resolve(&db, &mut st, &[ahab_at_l0_vs_l1(ahab)], &[]);
    assert_eq!(
        unit(&st, 1, 1, 0).damage,
        7,
        "Ahab deals Big Billy's printed cost 7; today this is 0 because the token vanished"
    );
    assert!(
        !hand_has(&db, &st, 0, "big-billy-goat-gruff"),
        "Big Billy left the hand"
    );
    assert!(
        !gy_has(&db, &st, 0, "big-billy-goat-gruff"),
        "tokens do not go to the graveyard"
    );
    assert!(
        hand_has(&db, &st, 0, "musketeer"),
        "cheaper card stays in hand"
    );
}

/// Same token discard, enemy already on 3 health: it dies.
#[test]
fn ahab_discarded_token_kills_enemy_on_three() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "boogeyman");
    st.board[1][1][0].as_mut().unwrap().damage = 4; // 7 − 4 = 3 remaining
    let _ = into_hand(&mut st, 0, db.id("big-billy-goat-gruff").unwrap());
    let _ = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    let ahab = into_hand(&mut st, 0, db.id("captain-ahab").unwrap());
    resolve(&db, &mut st, &[ahab_at_l0_vs_l1(ahab)], &[]);
    assert!(
        st.board[1][1][0].is_none(),
        "7 damage from the vanished token kills Boogeyman on 3 health"
    );
    assert!(!hand_has(&db, &st, 0, "big-billy-goat-gruff"));
    assert!(!gy_has(&db, &st, 0, "big-billy-goat-gruff"));
}

/// Non-token highest card still deals printed cost (Ellen Trechend, 8).
#[test]
fn ahab_discarded_non_token_still_deals_printed_cost() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    let _ = into_hand(&mut st, 0, db.id("ellen-trechend").unwrap());
    let ahab = into_hand(&mut st, 0, db.id("captain-ahab").unwrap());
    resolve(&db, &mut st, &[ahab_at_l0_vs_l1(ahab)], &[]);
    assert_eq!(unit(&st, 1, 1, 0).damage, 8);
    assert!(!hand_has(&db, &st, 0, "ellen-trechend"));
    assert!(
        gy_has(&db, &st, 0, "ellen-trechend"),
        "non-token discard still goes to the graveyard"
    );
}

/// Nothing else in hand: 0 damage, no panic.
#[test]
fn ahab_no_other_card_deals_zero() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    let ahab = into_hand(&mut st, 0, db.id("captain-ahab").unwrap());
    resolve(&db, &mut st, &[ahab_at_l0_vs_l1(ahab)], &[]);
    assert_eq!(unit(&st, 1, 1, 0).damage, 0);
    assert!(st.board[0][0][0].is_some(), "Ahab still entered");
}
