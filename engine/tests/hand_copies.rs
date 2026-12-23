//! Each hand instance is its own play. Copies are not interchangeable:
//! Ashen Grove discards the rightmost remaining card (oldest; index 0), so
//! which copy you play changes what is left.

mod common;

use common::*;
use kestrel_engine::plan::{self, PlanState, Play};
use kestrel_engine::state::*;

fn unit_play(hand: Uid, l: u8, s: u8) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets: vec![],
        choices: vec![],
    }
}

fn hand_uids_in_legal(plays: &[Play]) -> Vec<Uid> {
    let mut uids = Vec::new();
    for p in plays {
        let uid = match p {
            Play::Unit { hand, .. } | Play::Spell { hand, .. } => *hand,
            Play::Move { .. } => continue,
        };
        if !uids.contains(&uid) {
            uids.push(uid);
        }
    }
    uids
}

#[test]
fn legal_plays_lists_both_identical_copies() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 2;
    let musk = db.id("musketeer").unwrap();
    let a = into_hand(&mut st, 0, musk);
    let b = into_hand(&mut st, 0, musk);
    let legal = plan::legal_plays(&st, &db, 0, &PlanState::new(&st, 0));
    let uids = hand_uids_in_legal(&legal);
    assert!(
        uids.contains(&a),
        "first copy uid {a} missing from {uids:?}"
    );
    assert!(
        uids.contains(&b),
        "second copy uid {b} missing from {uids:?}"
    );
    assert!(
        legal
            .iter()
            .any(|p| matches!(p, Play::Unit { hand, .. } if *hand == a)),
        "no unit play for first copy"
    );
    assert!(
        legal
            .iter()
            .any(|p| matches!(p, Play::Unit { hand, .. } if *hand == b)),
        "no unit play for second copy"
    );
}

#[test]
fn legal_plays_lists_copies_that_differ_only_in_discard_before_combat() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 2;
    let musk = db.id("musketeer").unwrap();
    let a = st.alloc_uid();
    st.players[0].hand.push(HandCard {
        uid: a,
        card: musk,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    let b = st.alloc_uid();
    st.players[0].hand.push(HandCard {
        uid: b,
        card: musk,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: Some(1),
        muted: false,
        paid_cost: 0,
    });
    let legal = plan::legal_plays(&st, &db, 0, &PlanState::new(&st, 0));
    let uids = hand_uids_in_legal(&legal);
    assert!(
        uids.contains(&a),
        "normal copy uid {a} missing from {uids:?}"
    );
    assert!(
        uids.contains(&b),
        "doomed copy uid {b} missing from {uids:?}"
    );
}

#[test]
fn validate_accepts_the_second_copy_and_resolves_that_instance() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 2;
    let musk = db.id("musketeer").unwrap();
    let first = into_hand(&mut st, 0, musk);
    let second = into_hand(&mut st, 0, musk);
    stun_blockers(&db, &mut st);
    let plan = vec![unit_play(second, 0, 0)];
    assert_eq!(
        plan::validate(&st, &db, 0, &plan),
        Ok(()),
        "second copy must be a legal plan"
    );
    resolve(&db, &mut st, &plan, &[]);
    assert_eq!(
        unit(&st, 0, 0, 0).card,
        musk,
        "the played musketeer is on the board"
    );
    assert!(
        st.players[0].hand.iter().any(|h| h.uid == first),
        "first copy remains in hand, order {:?}",
        st.players[0].hand.iter().map(|h| h.uid).collect::<Vec<_>>()
    );
    assert!(
        !st.players[0].hand.iter().any(|h| h.uid == second),
        "second copy left the hand"
    );
    assert_eq!(
        st.players[0].hand[0].uid, first,
        "remaining hand keeps the unplayed copy in its original position"
    );
}

#[test]
fn ashen_grove_newest_copy_discards_oldest_oldest_copy_discards_y() {
    let db = load_sets();
    let musk = db.id("musketeer").unwrap();
    let axe = db.id("axe-throw").unwrap();
    let ashen = db.loc_id("loc-ashen-grove").unwrap();

    let setup = |st: &mut State| {
        st.locations[0].id = ashen;
        st.locations[0].revealed = true;
        st.players[0].mana = 10;
        // Storage: index 0 = oldest = rightmost on screen; last = newest = left.
        let oldest_x = into_hand(st, 0, musk);
        let y = into_hand(st, 0, axe);
        let newest_x = into_hand(st, 0, musk);
        stun_blockers(&db, st);
        (oldest_x, y, newest_x)
    };

    let mut st = board(&db);
    let (oldest_x, y, newest_x) = setup(&mut st);
    let legal = plan::legal_plays(&st, &db, 0, &PlanState::new(&st, 0));
    assert!(
        legal
            .iter()
            .any(|p| matches!(p, Play::Unit { hand, l: 0, .. } if *hand == newest_x)),
        "legal_plays must include the newest copy at Ashen Grove"
    );
    resolve(&db, &mut st, &[unit_play(newest_x, 0, 0)], &[]);
    assert!(
        !st.players[0].hand.iter().any(|h| h.uid == oldest_x),
        "playing the newest X leaves [oldest X, Y]; oldest X is rightmost and discarded"
    );
    assert!(
        st.players[0].graveyard.contains(&musk),
        "the oldest X went to the graveyard"
    );
    assert!(st.players[0].hand.iter().any(|h| h.uid == y), "Y remains");

    let mut st = board(&db);
    let (oldest_x, y, newest_x) = setup(&mut st);
    let legal = plan::legal_plays(&st, &db, 0, &PlanState::new(&st, 0));
    assert!(
        legal
            .iter()
            .any(|p| matches!(p, Play::Unit { hand, l: 0, .. } if *hand == oldest_x)),
        "legal_plays must include the oldest copy at Ashen Grove"
    );
    resolve(&db, &mut st, &[unit_play(oldest_x, 0, 0)], &[]);
    assert!(
        !st.players[0].hand.iter().any(|h| h.uid == y),
        "playing the oldest X leaves [Y, newest X]; Y is now oldest / rightmost and discarded"
    );
    assert!(
        st.players[0].graveyard.contains(&axe),
        "Y (axe-throw) went to the graveyard"
    );
    assert!(
        st.players[0].hand.iter().any(|h| h.uid == newest_x),
        "the newest X remains"
    );
}
