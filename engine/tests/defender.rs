//! Defender targeting (A14): leftmost tanks every attack at the location.

mod common;

use common::*;

#[test]
fn bridge_troll_tanks_attack_with_no_character_across() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    let troll = put_named(&db, &mut st, 1, 0, 2, "bridge-troll");
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 20, "barrier untouched");
    assert_eq!(unit(&st, 1, 0, 2).uid, troll);
    assert_eq!(unit(&st, 1, 0, 2).damage, db.card(db.id("musketeer").unwrap()).power);
}

#[test]
fn leftmost_defender_tanks_even_when_another_is_across() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 2, "musketeer");
    let left = put_named(&db, &mut st, 1, 0, 0, "bridge-troll");
    put_named(&db, &mut st, 1, 0, 2, "bridge-troll");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 1, 0, 0).uid, left);
    assert!(unit(&st, 1, 0, 0).damage > 0);
    assert_eq!(unit(&st, 1, 0, 2).damage, 0);
}