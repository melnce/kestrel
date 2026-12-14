//! Planned Move actions are instant and must come before any card play.
//! Owner ruling 2026-12-14.

mod common;

use common::*;
use kestrel_engine::plan::{self, PlanState, Play, Target};

#[test]
fn move_then_place_unit_on_vacated_space() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let roo = put_named(&db, &mut st, 0, 0, 0, "roo");
    let musk = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    let mv = Play::Move {
        unit: roo,
        l: 0,
        s: 1,
    };
    let place = Play::Unit {
        hand: musk,
        l: 0,
        s: 0,
        targets: vec![],
        choices: vec![],
    };

    let mut ps = PlanState::new(&st, 0);
    assert!(
        plan::legal_plays(&st, &db, 0, &ps).iter().any(|p| p == &mv),
        "moving Roo from (0,0) to (0,1) is legal"
    );
    ps.apply(&st, &db, 0, &mv);
    assert!(
        plan::legal_plays(&st, &db, 0, &ps)
            .iter()
            .any(|p| p == &place),
        "after the move, a unit from hand is legal on the vacated space"
    );
    assert_eq!(
        plan::validate(&st, &db, 0, &vec![mv.clone(), place.clone()]),
        Ok(())
    );

    resolve(&db, &mut st, &[mv, place], &[]);
    assert_eq!(
        st.find_uid(roo),
        Some((0, 0, 1)),
        "Roo ended at the move destination"
    );
    assert_eq!(unit(&st, 0, 0, 0).card, db.id("musketeer").unwrap());
    assert_eq!(unit(&st, 0, 0, 1).card, db.id("roo").unwrap());
}

#[test]
fn second_movable_unit_can_move_into_vacated_space() {
    let db = load_sets();
    let mut st = board(&db);
    let a = put_named(&db, &mut st, 0, 0, 0, "roo");
    let b = put_named(&db, &mut st, 0, 0, 2, "roo");
    let first = Play::Move {
        unit: a,
        l: 0,
        s: 1,
    };
    let second = Play::Move {
        unit: b,
        l: 0,
        s: 0,
    };

    let mut ps = PlanState::new(&st, 0);
    ps.apply(&st, &db, 0, &first);
    assert!(
        plan::legal_plays(&st, &db, 0, &ps)
            .iter()
            .any(|p| p == &second),
        "second Roo can move into the space the first Roo vacated"
    );
    assert_eq!(
        plan::validate(&st, &db, 0, &vec![first.clone(), second.clone()]),
        Ok(())
    );

    resolve(&db, &mut st, &[first, second], &[]);
    assert_eq!(st.find_uid(a), Some((0, 0, 1)));
    assert_eq!(st.find_uid(b), Some((0, 0, 0)));
}

#[test]
fn no_move_after_a_card_play() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let roo = put_named(&db, &mut st, 0, 0, 0, "roo");
    let musk = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    let place = Play::Unit {
        hand: musk,
        l: 0,
        s: 1,
        targets: vec![],
        choices: vec![],
    };
    let mv = Play::Move {
        unit: roo,
        l: 0,
        s: 2,
    };

    let mut ps = PlanState::new(&st, 0);
    ps.apply(&st, &db, 0, &place);
    assert!(
        plan::legal_plays(&st, &db, 0, &ps)
            .iter()
            .all(|p| !matches!(p, Play::Move { .. })),
        "legal_plays offers no Move once a card is already planned"
    );
    assert_eq!(
        plan::validate(&st, &db, 0, &vec![place, mv]),
        Err(1),
        "validate rejects a Move after a card play"
    );
}

#[test]
fn spell_after_move_targets_unit_at_new_position() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let roo = put_named(&db, &mut st, 0, 0, 0, "roo");
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.traits.stun = true;
    }
    stun_blockers(&db, &mut st);
    let axe = into_hand(&mut st, 0, db.id("axe-throw").unwrap());
    let mv = Play::Move {
        unit: roo,
        l: 0,
        s: 1,
    };
    let spell = Play::Spell {
        hand: axe,
        targets: vec![Target::Char { p: 0, l: 0, s: 1 }],
        choices: vec![],
    };

    let mut ps = PlanState::new(&st, 0);
    ps.apply(&st, &db, 0, &mv);
    assert!(
        plan::legal_plays(&st, &db, 0, &ps)
            .iter()
            .any(|p| p == &spell),
        "Axe Throw can target Roo at the new space"
    );
    assert!(
        plan::legal_plays(&st, &db, 0, &ps).iter().all(|p| {
            !matches!(p, Play::Spell { targets, .. } if targets.iter().any(|t| {
                matches!(t, Target::Char { p: 0, l: 0, s: 0 })
            }))
        }),
        "old space is empty; spells do not target Roo there"
    );

    resolve(&db, &mut st, &[mv, spell], &[]);
    assert!(st.board[0][0][0].is_none(), "vacated space stays empty");
    assert!(
        st.find_uid(roo).is_none(),
        "Axe Throw (4) killed Roo (2/4) at the new space"
    );
}
