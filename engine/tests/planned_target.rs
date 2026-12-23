//! Character targets on an own space reserved by a unit planned earlier in the
//! same plan (rulebook 5.4b / A39).
//!
//! b2 (tracks by uid after a planned Move between the unit and the spell) is
//! omitted: `legal_plays` only offers Move for units already on the board at
//! plan time, so a unit planned in this plan has no board uid to Move.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
use kestrel_engine::plan::{self, PlanState, Play, Target};
use kestrel_engine::state::*;

fn owner_board(db: &CardDb) -> State {
    let mut st = board(db);
    st.locations[0].id = db.loc_id("loc-echo-cavern").expect("loc-echo-cavern");
    st.locations[0].revealed = true;
    st.locations[1].id = db.loc_id("loc-lake-sanctuary").expect("loc-lake-sanctuary");
    st.locations[1].revealed = true;
    put_named(db, &mut st, 1, 0, 0, "little-pig");
    put_named(db, &mut st, 1, 0, 1, "big-bad-wolf");
    put_named(db, &mut st, 0, 1, 1, "musketeer");
    put_named(db, &mut st, 0, 1, 2, "lancelot");
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    st
}

fn pu(hand: Uid, l: u8, s: u8) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets: vec![],
        choices: vec![],
    }
}

fn ps(hand: Uid, t: Vec<Target>) -> Play {
    Play::Spell {
        hand,
        targets: t,
        choices: vec![],
    }
}

fn card_id(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> String {
    st.board[p][l][s]
        .as_ref()
        .map(|u| db.card(u.card).id.clone())
        .unwrap_or_else(|| "-".into())
}

fn any_shield(st: &State) -> Option<(usize, usize, usize, String)> {
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if let Some(u) = &st.board[p][l][s] {
                    if u.traits.shield {
                        return Some((p, l, s, format!("uid {}", u.uid)));
                    }
                }
            }
        }
    }
    None
}

/// (a) Owner's playtest board: Lancelot planned, then Defense Matrix on that space.
#[test]
fn planned_unit_is_a_legal_shield_target() {
    let db = load_sets();
    let mut st = owner_board(&db);
    let lan = into_hand(&mut st, 0, db.id("lancelot").unwrap());
    let dm = into_hand(&mut st, 0, db.id("defense-matrix").unwrap());
    let a = vec![
        pu(lan, 0, 1),
        ps(dm, vec![Target::Char { p: 0, l: 0, s: 1 }]),
    ];
    let b: Vec<Play> = vec![];
    assert_eq!(plan::validate(&st, &db, 0, &a), Ok(()));
    let (accepted, steps) = game::resolve_round_steps(&db, &mut st, [&a, &b]);
    assert_eq!(accepted, [2, 0], "validate must accept both plays");

    let last_play = steps
        .iter()
        .rposition(|s| {
            s.label.contains("plays") || s.label.contains("casts") || s.label.contains("moves")
        })
        .expect("a play step before combat");
    let before = &steps[last_play].state;
    assert_eq!(card_id(&db, before, 0, 0, 1), "lancelot");
    let u = before.board[0][0][1].as_ref().unwrap();
    assert!(
        u.traits.shield,
        "Defense Matrix must Shield the planned Lancelot"
    );

    assert_eq!(card_id(&db, &st, 0, 0, 1), "lancelot");
    let u = st.board[0][0][1].as_ref().unwrap();
    assert_eq!(u.damage, 0, "Shield absorbs the Wolf's hit");
    assert!(!u.traits.shield, "Shield is gone after absorbing combat");
}

/// (b) Defense Matrix planned before any unit is reserved cannot target the empty space.
#[test]
fn empty_space_is_not_a_target_until_reserved() {
    let db = load_sets();
    let mut st = owner_board(&db);
    let dm = into_hand(&mut st, 0, db.id("defense-matrix").unwrap());
    let _lan = into_hand(&mut st, 0, db.id("lancelot").unwrap());
    let legal = plan::legal_plays(&st, &db, 0, &PlanState::new(&st, 0));
    let offered = legal.iter().any(|p| match p {
        Play::Spell { hand, targets, .. } if *hand == dm => targets
            .iter()
            .any(|t| *t == Target::Char { p: 0, l: 0, s: 1 }),
        _ => false,
    });
    assert!(
        !offered,
        "legal_plays must not offer Target::Char{{p:0,l:0,s:1}} before that space is reserved"
    );
}

/// (c) If the planned unit never enters, the later spell fizzles and nobody else is Shielded.
///
/// Planned cards leave the hand at reveal start (A70), so Asanbosam can no
/// longer discard a planned Lancelot. Reveal no longer re-prices, so El Charro
/// On Death −2 mana cannot bounce Lancelot. A8 (location full) is the fizzle
/// that returns the unit; Defense Matrix still spends.
fn occupy_loc0_s1_from_s0(st: &mut kestrel_engine::state::State) {
    let mut u = st.board[0][0][0].clone().expect("s0 filler for A8");
    u.uid = st.alloc_uid();
    st.board[0][0][1] = Some(u);
}

#[test]
fn planned_unit_fizzle_leaves_spell_with_no_target() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 5;
    st.players[1].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    put_named(&db, &mut st, 0, 0, 2, "roo");
    let lan = into_hand(&mut st, 0, db.id("lancelot").unwrap());
    let dm = into_hand(&mut st, 0, db.id("defense-matrix").unwrap());
    let a = vec![
        pu(lan, 0, 1),
        ps(dm, vec![Target::Char { p: 0, l: 0, s: 1 }]),
    ];
    let b: Vec<Play> = vec![];
    assert_eq!(plan::validate(&st, &db, 0, &a), Ok(()));
    let accepted = game::with_after_set_aside(occupy_loc0_s1_from_s0, || {
        game::resolve_round(&db, &mut st, [&a, &b])
    });
    assert_eq!(accepted, [2, 0], "both plans stay accepted");
    assert_eq!(
        card_id(&db, &st, 0, 0, 1),
        "musketeer",
        "Lancelot never entered"
    );
    assert!(
        st.players[0].hand.iter().any(|h| h.uid == lan),
        "A8-fizzled Lancelot returned to hand (not discarded, not entersHand)"
    );
    let dm_id = db.id("defense-matrix").unwrap();
    assert!(
        st.players[0].graveyard.iter().any(|&c| c == dm_id),
        "Defense Matrix still resolves (mana spent, card to GY)"
    );
    assert!(
        any_shield(&st).is_none(),
        "no other character got Shield: {:?}",
        any_shield(&st)
    );
}

/// Document why b2 (Move the new unit, then Shield) is not a legal plan.
#[test]
fn planned_unit_cannot_be_moved_in_the_same_plan() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let roo = into_hand(&mut st, 0, db.id("roo").unwrap());
    let mut ps = PlanState::new(&st, 0);
    ps.apply(&st, &db, 0, &pu(roo, 0, 0));
    let legal = plan::legal_plays(&st, &db, 0, &ps);
    assert!(
        !legal.iter().any(|p| matches!(p, Play::Move { .. })),
        "Move is only offered for units on the board at plan time"
    );
}
