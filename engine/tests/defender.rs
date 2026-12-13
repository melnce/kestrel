//! Defender targeting (A14): intercepts only attacks that would hit the barrier.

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
fn across_defender_takes_the_hit_not_the_leftmost() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 2, "musketeer");
    put_named(&db, &mut st, 1, 0, 0, "bridge-troll");
    let across = put_named(&db, &mut st, 1, 0, 2, "bridge-troll");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 1, 0, 2).uid, across);
    assert_eq!(unit(&st, 1, 0, 2).damage, 2, "across Defender takes the 2-power hit");
    assert_eq!(unit(&st, 1, 0, 0).damage, 0, "leftmost Defender is not intercepting");
    assert_eq!(hp(&st, 1, 0), 20);
}

#[test]
fn cowardly_lion_across_takes_trample_pig_not_leftmost_lion() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 1, 0, 2, "not-so-little-pig"); // 3 power, Trample
    put_named(&db, &mut st, 0, 0, 0, "cowardly-lion"); // 2/5 Defender
    put_named(&db, &mut st, 0, 0, 2, "cowardly-lion");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 2).damage, 3, "across Lion takes the pig's 3");
    assert_eq!(unit(&st, 0, 0, 0).damage, 0, "space-0 Lion untouched");
    assert_eq!(hp(&st, 0, 0), 20, "3 < 5, no trample excess");
}

#[test]
fn non_defender_across_takes_hit_while_defender_sits_elsewhere() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "musketeer"); // 2 power
    put_named(&db, &mut st, 1, 0, 0, "roo"); // 2/4, not Defender
    put_named(&db, &mut st, 1, 0, 2, "bridge-troll");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 1, 0, 0).damage, 2, "Roo across takes the hit");
    assert_eq!(unit(&st, 1, 0, 2).damage, 0, "Defender elsewhere does not intercept");
    assert_eq!(hp(&st, 1, 0), 20);
}
