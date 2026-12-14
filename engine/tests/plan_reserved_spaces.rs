//! Spell / On-Reveal chosen spaces must be reserved so a later play in the
//! same plan cannot claim them (En Passant into empty S, then a unit onto S).

mod common;

use common::*;
use kestrel_engine::game;
use kestrel_engine::plan::{self, PlanState, Play, Target};

fn space_claimed(plays: &[Play], l: u8, s: u8) -> bool {
    plays.iter().any(|p| match p {
        Play::Unit { l: pl, s: ps, .. } if *pl == l && *ps == s => true,
        Play::Move { l: pl, s: ps, .. } if *pl == l && *ps == s => true,
        Play::Unit { targets, .. } | Play::Spell { targets, .. } => targets
            .iter()
            .any(|t| matches!(t, Target::Space { l: tl, s: ts } if *tl == l && *ts == s)),
        Play::Move { .. } => false,
    })
}

#[test]
fn en_passant_chosen_space_is_not_legal_for_later_plays() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 1, 0, 1, "three-not-so-little-pigs");
    put_named(&db, &mut st, 0, 0, 1, "musketeer");
    st.players[1].mana = 10;
    let ep = into_hand(&mut st, 1, db.id("en-passant").unwrap());
    let piglet = into_hand(&mut st, 1, db.id("piglet").unwrap());
    let spell = Play::Spell {
        hand: ep,
        targets: vec![
            Target::Char { p: 1, l: 0, s: 1 },
            Target::Space { l: 0, s: 0 },
        ],
        choices: vec![],
    };

    let mut ps = PlanState::new(&st, 1);
    assert!(
        plan::legal_plays(&st, &db, 1, &ps)
            .iter()
            .any(|p| p == &spell),
        "En Passant moving Pigs to (0,0) is legal"
    );
    ps.apply(&st, &db, 1, &spell);

    let legal = plan::legal_plays(&st, &db, 1, &ps);
    assert!(
        !legal
            .iter()
            .any(|p| matches!(p, Play::Unit { hand, l: 0, s: 0, .. } if *hand == piglet)),
        "piglet onto the En Passant destination must not be legal"
    );
    assert!(
        !space_claimed(&legal, 0, 0),
        "no later play may claim the reserved space (0,0)"
    );
}

#[test]
fn en_passant_alone_moves_pigs_and_damages_across() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 1, 0, 1, "three-not-so-little-pigs");
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    if let Some(u) = st.board[1][0][1].as_mut() {
        u.traits.stun = true;
    }
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.traits.stun = true;
    }
    st.players[1].mana = 10;
    st.priority = 1;
    let ep = into_hand(&mut st, 1, db.id("en-passant").unwrap());
    let spell = Play::Spell {
        hand: ep,
        targets: vec![
            Target::Char { p: 1, l: 0, s: 1 },
            Target::Space { l: 0, s: 0 },
        ],
        choices: vec![],
    };

    let (_, steps) = game::resolve_round_steps(&db, &mut st, [&vec![], &vec![spell]]);
    let after = &steps
        .iter()
        .find(|s| s.label.contains("En Passant"))
        .expect("En Passant step")
        .state;
    assert_eq!(
        after.board[1][0][0].as_ref().map(|u| u.card),
        Some(db.id("three-not-so-little-pigs").unwrap()),
        "Pigs moved to (0,0)"
    );
    assert!(
        after.board[0][0][0].is_none(),
        "Musketeer (2/1) died to Pigs' 3 damage before combat"
    );
}
