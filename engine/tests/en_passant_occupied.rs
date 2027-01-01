//! En Passant may be planned onto an occupied own space. If dest is still
//! taken when it resolves, the ally does not move but still deals Power from
//! where it stands (owner 2026-12-31 / game data 0.9.1).

mod common;

use common::*;
use kestrel_engine::game;
use kestrel_engine::plan::{self, PlanState, Play, Target};

fn stun(st: &mut kestrel_engine::state::State, p: usize, l: usize, s: usize) {
    if let Some(u) = st.board[p][l][s].as_mut() {
        u.traits.stun = true;
    }
}

fn ep_pigs_onto_occupied() -> (
    kestrel_engine::db::CardDb,
    kestrel_engine::state::State,
    Play,
) {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 1, 0, 1, "three-not-so-little-pigs");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    st.players[1].mana = 10;
    let ep = into_hand(&mut st, 1, db.id("en-passant").unwrap());
    let spell = Play::Spell {
        hand: ep,
        targets: vec![
            Target::Char { p: 1, l: 0, s: 1 },
            Target::Space { l: 0, s: 0 },
        ],
        choices: vec![],
    };
    (db, st, spell)
}

#[test]
fn planning_en_passant_onto_occupied_own_space_is_legal() {
    let (db, st, spell) = ep_pigs_onto_occupied();
    let ps = PlanState::new(&st, 1);
    assert!(
        plan::legal_plays(&st, &db, 1, &ps)
            .iter()
            .any(|p| p == &spell),
        "En Passant moving Pigs to occupied (0,0) must be in legal_plays"
    );
}

#[test]
fn occupied_dest_at_resolution_no_move_but_damages_from_standing() {
    let (db, mut st, spell) = ep_pigs_onto_occupied();
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    put_named(&db, &mut st, 0, 0, 1, "musketeer");
    stun(&mut st, 1, 0, 1);
    stun(&mut st, 1, 0, 0);
    stun(&mut st, 0, 0, 0);
    stun(&mut st, 0, 0, 1);
    st.priority = 1;
    let ep_card = db.id("en-passant").unwrap();
    let mana_before = st.players[1].mana;

    let (accepted, steps) = game::resolve_round_steps(&db, &mut st, [&vec![], &vec![spell]]);
    let after = &steps
        .iter()
        .find(|s| s.label.contains("En Passant"))
        .expect("En Passant step")
        .state;
    assert_eq!(
        accepted[1], 1,
        "occupied dest is a legal plan; spell is accepted"
    );
    assert_eq!(
        after.board[1][0][1].as_ref().map(|u| u.card),
        Some(db.id("three-not-so-little-pigs").unwrap()),
        "Pigs stayed at s1; dest was occupied"
    );
    assert_eq!(
        after.board[1][0][0].as_ref().map(|u| u.card),
        Some(db.id("musketeer").unwrap()),
        "occupant unharmed"
    );
    assert_eq!(
        after.board[1][0][0].as_ref().map(|u| u.damage),
        Some(0),
        "occupant took no damage"
    );
    assert!(
        after.board[0][0][0].is_some(),
        "enemy across dest (not standing) took no spell damage"
    );
    assert!(
        after.board[0][0][1].is_none(),
        "enemy across from standing Pigs died to their Power"
    );
    assert!(
        after.players[1].hand.iter().all(|h| h.card != ep_card),
        "spell left hand"
    );
    assert!(
        after.players[1].graveyard.contains(&ep_card),
        "spell spent to graveyard"
    );
    assert_eq!(
        after.players[1].mana,
        mana_before - 3,
        "mana paid for En Passant"
    );
}

#[test]
fn dest_freed_before_en_passant_moves_pigs_and_damages_across() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 1, 0, 1, "three-not-so-little-pigs");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    stun(&mut st, 1, 0, 1);
    stun(&mut st, 1, 0, 0);
    stun(&mut st, 0, 0, 0);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    st.priority = 0;
    let axe = into_hand(&mut st, 0, db.id("axe-throw").unwrap());
    let ep = into_hand(&mut st, 1, db.id("en-passant").unwrap());
    let kill = Play::Spell {
        hand: axe,
        targets: vec![Target::Char { p: 1, l: 0, s: 0 }],
        choices: vec![],
    };
    let spell = Play::Spell {
        hand: ep,
        targets: vec![
            Target::Char { p: 1, l: 0, s: 1 },
            Target::Space { l: 0, s: 0 },
        ],
        choices: vec![],
    };
    assert_eq!(
        plan::validate(&st, &db, 1, &vec![spell.clone()]),
        Ok(()),
        "occupied dest is legal at plan time"
    );

    let (accepted, steps) = game::resolve_round_steps(&db, &mut st, [&vec![kill], &vec![spell]]);
    assert_eq!(accepted[0], 1, "Axe Throw accepted");
    assert_eq!(accepted[1], 1, "En Passant accepted");
    let after = &steps
        .iter()
        .find(|s| s.label.contains("En Passant"))
        .expect("En Passant step")
        .state;
    assert_eq!(
        after.board[1][0][0].as_ref().map(|u| u.card),
        Some(db.id("three-not-so-little-pigs").unwrap()),
        "Pigs moved to the freed space"
    );
    assert!(after.board[1][0][1].is_none(), "Pigs left s1");
    assert!(
        after.board[0][0][0].is_none(),
        "Musketeer across died to Pigs' 3 spell damage"
    );
}
