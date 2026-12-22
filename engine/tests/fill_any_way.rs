//! "First player to fill this location" fires on any occupation that fills
//! a side (plays, summons, planned Moves, effect moves), counts face-down
//! planned characters, and fires for both players when they fill at the same
//! check-point. Owner ruling 2026-12-21 from the live client (Christmas Clash SF G1).

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
use kestrel_engine::plan::Play;
use kestrel_engine::state::*;

fn circuit(db: &CardDb) -> State {
    let mut st = board(db);
    st.locations[0].id = db.loc_id("loc-overloaded-circuit").expect("circuit");
    st.locations[0].revealed = true;
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    st.priority = 0;
    st
}

fn vault(db: &CardDb) -> State {
    let mut st = board(db);
    st.locations[0].id = db.loc_id("loc-knowledge-vault").expect("vault");
    st.locations[0].revealed = true;
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    st.priority = 0;
    st
}

fn h(db: &CardDb, st: &mut State, p: usize, name: &str) -> Uid {
    into_hand(st, p, db.id(name).expect(name))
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

fn step_named<'a>(steps: &'a [game::Step], needle: &str) -> &'a game::Step {
    steps
        .iter()
        .find(|s| s.label.contains(needle))
        .unwrap_or_else(|| {
            panic!(
                "missing step containing {needle:?}; have {:?}",
                steps.iter().map(|s| s.label.as_str()).collect::<Vec<_>>()
            )
        })
}

/// Move fill: A occupies L0 S0 face-up, plans a unit at S2 (still face-down
/// when the Move resolves), and Moves a Roo from L1 into S1. Circuit fires
/// for A as soon as the Move completes the fill.
#[test]
fn move_fill_fires_with_other_unit_still_face_down() {
    let db = load_sets();
    let mut st = circuit(&db);
    put_named(&db, &mut st, 0, 0, 0, "mouse");
    let roo = put_named(&db, &mut st, 0, 1, 0, "roo");
    let planned = h(&db, &mut st, 0, "mouse");
    let mv = Play::Move {
        unit: roo,
        l: 0,
        s: 1,
    };
    let (acc, steps) =
        game::resolve_round_steps(&db, &mut st, [&vec![mv, pu(planned, 0, 2)], &vec![]]);
    assert_eq!(acc, [2, 0], "plans rejected");
    let after_move = step_named(&steps, "moves Roo to L0 S1");
    assert_eq!(
        after_move.state.players[1].barriers[0].hp, 15,
        "circuit deals 5 to B when the Move fills A"
    );
    assert_eq!(
        after_move.state.players[0].barriers[0].hp, 20,
        "A's barrier is not hit by the circuit"
    );
    assert!(
        after_move.state.face_down[0][0][2],
        "A's planned unit at S2 is still face-down when the Move fills"
    );
    assert!(
        after_move.state.board[0][0][2].is_none(),
        "the face-down planned unit has not entered yet"
    );
}

/// Effect move fill: B's Jabberwock pulls A's unit played this round into
/// A's last free space at the circuit. The circuit fires for A (the side
/// that became filled), damaging B.
#[test]
fn effect_move_fill_fires_for_the_side_that_became_filled() {
    let db = load_sets();
    let mut st = circuit(&db);
    put_named(&db, &mut st, 0, 0, 1, "mouse");
    put_named(&db, &mut st, 0, 0, 2, "mouse");
    let away = h(&db, &mut st, 0, "mouse");
    let jab = h(&db, &mut st, 1, "jabberwock");
    let (acc, steps) =
        game::resolve_round_steps(&db, &mut st, [&vec![pu(away, 1, 0)], &vec![pu(jab, 0, 0)]]);
    assert_eq!(acc, [1, 1], "plans rejected");
    let after_jab = step_named(&steps, "plays Jabberwock");
    assert_eq!(
        after_jab.state.players[1].barriers[0].hp, 15,
        "circuit fires for A after Jabberwock completes A's fill"
    );
    assert_eq!(
        after_jab.state.players[0].barriers[0].hp, 20,
        "B did not fill, so A's barrier is untouched"
    );
    assert!(
        after_jab.state.board[0][0].iter().all(|u| u.is_some()),
        "A's circuit side is occupied after the pull"
    );
}

/// Simultaneous: both players fill the circuit at reveal start with
/// face-down planned units. Both barriers take 5, and it never fires again.
#[test]
fn simultaneous_face_down_fill_fires_for_both_then_never_again() {
    let db = load_sets();
    let mut st = circuit(&db);
    let a: Vec<_> = (0..3).map(|_| h(&db, &mut st, 0, "mouse")).collect();
    let b: Vec<_> = (0..3).map(|_| h(&db, &mut st, 1, "mouse")).collect();
    let pa: Vec<_> = (0..3).map(|i| pu(a[i], 0, i as u8)).collect();
    let pb: Vec<_> = (0..3).map(|i| pu(b[i], 0, i as u8)).collect();
    game::resolve_round(&db, &mut st, [&pa, &pb]);
    assert_eq!(hp(&st, 0, 0), 15, "A's barrier takes 5 in the tie");
    assert_eq!(hp(&st, 1, 0), 15, "B's barrier takes 5 in the tie");
    assert_eq!(st.loc_first_only[0], 0x80, "global firstOnly spent");

    // Both sides fill again next round; the circuit must stay spent.
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let a2: Vec<_> = (0..3).map(|_| h(&db, &mut st, 0, "mouse")).collect();
    let b2: Vec<_> = (0..3).map(|_| h(&db, &mut st, 1, "mouse")).collect();
    let pa2: Vec<_> = (0..3).map(|i| pu(a2[i], 0, i as u8)).collect();
    let pb2: Vec<_> = (0..3).map(|i| pu(b2[i], 0, i as u8)).collect();
    game::resolve_round(&db, &mut st, [&pa2, &pb2]);
    assert_eq!(hp(&st, 0, 0), 15, "circuit does not fire a second time");
    assert_eq!(hp(&st, 1, 0), 15, "circuit does not fire a second time");
}

/// Sequential: A fills first (face-down 3rd unit), B later the same round
/// (planned Move into the last space). Only B's barrier takes 5.
#[test]
fn sequential_fill_only_first_player_gets_the_effect() {
    let db = load_sets();
    let mut st = circuit(&db);
    put_named(&db, &mut st, 0, 0, 0, "mouse");
    put_named(&db, &mut st, 0, 0, 1, "mouse");
    put_named(&db, &mut st, 1, 0, 0, "mouse");
    put_named(&db, &mut st, 1, 0, 1, "mouse");
    let roo = put_named(&db, &mut st, 1, 1, 0, "roo");
    let third = h(&db, &mut st, 0, "mouse");
    let mv = Play::Move {
        unit: roo,
        l: 0,
        s: 2,
    };
    game::resolve_round(&db, &mut st, [&vec![pu(third, 0, 2)], &vec![mv]]);
    assert_eq!(hp(&st, 1, 0), 15, "A filled first: B's barrier -5");
    assert_eq!(hp(&st, 0, 0), 20, "B filled later the same round: no fire");
}

/// Knowledge Vault: both draw 1 when they fill at the same time.
#[test]
fn knowledge_vault_simultaneous_both_draw() {
    let db = load_sets();
    let mut st = vault(&db);
    let a: Vec<_> = (0..3).map(|_| h(&db, &mut st, 0, "mouse")).collect();
    let b: Vec<_> = (0..3).map(|_| h(&db, &mut st, 1, "mouse")).collect();
    let hand0 = st.players[0].hand.len();
    let hand1 = st.players[1].hand.len();
    let pa: Vec<_> = (0..3).map(|i| pu(a[i], 0, i as u8)).collect();
    let pb: Vec<_> = (0..3).map(|i| pu(b[i], 0, i as u8)).collect();
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&pa, &pb]);
    assert_eq!(acc, [3, 3]);
    // After the last planned play of the first player, both face-down fills
    // have already fired (start-of-reveal check). Each has spent 3 and drawn 1.
    // Use the state after A's last mouse: B's plays may not have entered yet,
    // but the vault draw already happened for both.
    let after_a_last = &steps[2].state;
    assert_eq!(
        after_a_last.players[0].hand.len(),
        hand0 - 3 + 1,
        "A drew from the vault"
    );
    assert_eq!(
        after_a_last.players[1].hand.len(),
        hand1 - 3 + 1,
        "B drew from the vault at the same check; B's three planned mice already left the hand"
    );
}

/// Knowledge Vault: Move fill draws for the filler.
#[test]
fn knowledge_vault_move_fill_draws() {
    let db = load_sets();
    let mut st = vault(&db);
    put_named(&db, &mut st, 0, 0, 0, "mouse");
    let roo = put_named(&db, &mut st, 0, 1, 0, "roo");
    let planned = h(&db, &mut st, 0, "mouse");
    let before = st.players[0].hand.len();
    let mv = Play::Move {
        unit: roo,
        l: 0,
        s: 1,
    };
    let (acc, steps) =
        game::resolve_round_steps(&db, &mut st, [&vec![mv, pu(planned, 0, 2)], &vec![]]);
    assert_eq!(acc, [2, 0]);
    let after_move = step_named(&steps, "moves Roo to L0 S1");
    assert_eq!(
        after_move.state.players[0].hand.len(),
        before,
        "filler draws 1 from the vault when the Move fills (one planned card out, one drawn)"
    );
}

/// Existing behaviour: a plain play that fills still fires once.
#[test]
fn plain_play_fill_still_fires_once() {
    let db = load_sets();
    let mut st = circuit(&db);
    let a: Vec<_> = (0..3).map(|_| h(&db, &mut st, 0, "mouse")).collect();
    let pa: Vec<_> = (0..3).map(|i| pu(a[i], 0, i as u8)).collect();
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&pa, &vec![]]);
    assert_eq!(acc, [3, 0]);
    let after_third = step_named(&steps, "plays Mouse at L0 S2");
    assert_eq!(
        after_third.state.players[1].barriers[0].hp, 15,
        "plain play fill still deals 5 (checked before combat)"
    );
    assert_eq!(after_third.state.players[0].barriers[0].hp, 20);
    assert_eq!(after_third.state.loc_first_only[0], 0x80);

    // Combat may have dinged B's barrier after the fill. Clearing the lane
    // lets A fill again; the circuit must not deal another 5.
    let hp_after_first = hp(&st, 1, 0);
    for s in 0..SPACES {
        st.board[0][0][s] = None;
    }
    st.players[0].mana = 10;
    let a2: Vec<_> = (0..3).map(|_| h(&db, &mut st, 0, "mouse")).collect();
    let pa2: Vec<_> = (0..3).map(|i| pu(a2[i], 0, i as u8)).collect();
    let (acc2, steps2) = game::resolve_round_steps(&db, &mut st, [&pa2, &vec![]]);
    assert_eq!(acc2, [3, 0]);
    let after_again = step_named(&steps2, "plays Mouse at L0 S2");
    assert_eq!(
        after_again.state.players[1].barriers[0].hp, hp_after_first,
        "plain play fill is once per game"
    );
}
