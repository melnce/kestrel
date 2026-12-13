//! Defender targeting (A14): intercepts only attacks that would hit the barrier.
//! A Defender that tanks an attack deals damage back like a normal blocker.

mod common;

use common::*;
use kestrel_engine::state::*;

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

fn loc(db: &kestrel_engine::db::CardDb, st: &mut State, l: usize, name: &str) {
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    st.locations[l].ruined = false;
}

/// Playtest: A's 2-power vanilla on space 0, nothing across; B's Cowardly Lion
/// (Defender) on space 2 tanks the attack and deals its power back.
#[test]
fn cowardly_lion_strikes_back_at_attacker_with_nothing_across() {
    let db = load_sets();
    let mut st = board(&db);
    // little-pig is 1/1; Thumbelina is the 2-power vanilla so the Lion takes 2.
    put_named(&db, &mut st, 0, 0, 0, "thumbelina");
    let lion = put_named(&db, &mut st, 1, 0, 2, "cowardly-lion");
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 20, "barrier untouched");
    assert_eq!(unit(&st, 1, 0, 2).uid, lion);
    assert_eq!(unit(&st, 1, 0, 2).damage, 2, "Lion tanks Thumbelina's 2");
    assert!(
        st.board[0][0][0].is_none(),
        "Lion's 2 power is lethal to Thumbelina"
    );
}

#[test]
fn first_strike_attacker_that_kills_defender_takes_no_counter() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "paul-bunyan"); // 10/10
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.traits.first_strike = true;
    }
    put_named(&db, &mut st, 1, 0, 2, "cowardly-lion"); // 2/5 Defender
    fight(&db, &mut st);
    assert!(st.board[1][0][2].is_none(), "10-power First Strike kills the Lion");
    assert_eq!(unit(&st, 0, 0, 0).damage, 0, "dead Defender does not strike back");
}

#[test]
fn defender_first_strike_kills_one_health_attacker_before_it_hits() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "little-pig"); // 1/1
    put_named(&db, &mut st, 1, 0, 2, "cowardly-lion");
    if let Some(u) = st.board[1][0][2].as_mut() {
        u.traits.first_strike = true;
    }
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none(), "Lion First Strike is lethal to Little Pig");
    assert_eq!(unit(&st, 1, 0, 2).damage, 0, "Pig dies before it hits");
}

#[test]
fn lion_at_berserkers_ring_counters_with_pre_trigger_power() {
    let db = load_sets();
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-berserkers-ring");
    // Roo 2/4: lives through 2, dies to 4. Simultaneous strikes snapshot power
    // before survivedDamage, so the counter is 2 (printed) not 4 (after the ring).
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 0, 2, "cowardly-lion");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 1, 0, 2).damage, 2, "Lion tanks Roo's 2");
    assert_eq!(
        unit(&st, 1, 0, 2).power,
        4,
        "survived the tank: Berserker's Ring +2"
    );
    assert_eq!(
        unit(&st, 0, 0, 0).damage,
        2,
        "counter uses pre-trigger power (2), not the post-ring 4"
    );
    assert_eq!(power(&db, &st, 1, 0, 2), 4, "buff is permanent");
}

/// Owner playtest board. Without the counter, the Lion dies and both Little Pig
/// and Bagheera live. With it:
///
/// - Space 0: Lion tanks Little Pig (1/1). Simultaneous: Pig deals 1, Lion deals 2.
///   Pig dies. Lion survives (1 damage) and Berserker's Ring gives +2 (now 4 power).
/// - Space 1: Lion tanks Bagheera (4/3). Simultaneous with the Lion's *current*
///   power: Bagheera deals 4, Lion deals 4. Lion (4 remaining) dies; Bagheera
///   (3 health) dies. B's barrier is still 20 — the Lion lived through spaces 0–1.
/// - Space 2: Piglet (2/1) has nothing across (Lion already dead) and hits B's
///   barrier for 2. A's barrier is untouched.
#[test]
fn owner_playtest_ring_lion_tanks_pig_then_bagheera() {
    let db = load_sets();
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-berserkers-ring");
    put_named(&db, &mut st, 0, 0, 0, "little-pig");
    put_named(&db, &mut st, 0, 0, 1, "bagheera");
    if let Some(u) = st.board[0][0][1].as_mut() {
        u.power = 4;
        u.health = 3;
    }
    put_named(&db, &mut st, 0, 0, 2, "piglet");
    put_named(&db, &mut st, 1, 0, 2, "cowardly-lion");
    fight(&db, &mut st);

    assert!(
        st.board[0][0][0].is_none(),
        "space 0: Little Pig dies to the Lion's counter"
    );
    assert!(
        st.board[0][0][1].is_none(),
        "space 1: Bagheera dies to the Lion's current (post-Ring) 4, not printed 2"
    );
    assert!(
        st.board[1][0][2].is_none(),
        "space 1: Lion dies to Bagheera's 4 after the Pig's 1"
    );
    let piglet = unit(&st, 0, 0, 2);
    assert_eq!(piglet.card, db.id("piglet").unwrap());
    assert_eq!(piglet.damage, 0, "space 2: Lion was already dead, Piglet unblocked");
    assert_eq!(hp(&st, 1, 0), 18, "Piglet's 2 hits B's barrier at space 2 only");
    assert_eq!(hp(&st, 0, 0), 20, "A's barrier untouched");
}

#[test]
fn double_attack_redirected_twice_is_struck_back_twice() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "mulan"); // 2/4 Double Attack
    put_named(&db, &mut st, 1, 0, 2, "cowardly-lion"); // 2/5
    fight(&db, &mut st);
    assert_eq!(unit(&st, 1, 0, 2).damage, 4, "Lion tanks both Double Attack hits");
    assert!(
        st.board[0][0][0].is_none(),
        "Lion strikes back twice: 2+2 is lethal to Mulan"
    );
}
