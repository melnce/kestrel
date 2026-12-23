//! Face-down planned characters occupy their spaces during reveal and count
//! for "cards here", but cannot be affected until they flip.

mod common;

use common::*;
use kestrel_engine::card::Selector;
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
use kestrel_engine::plan::Play;
use kestrel_engine::snapshot;
use kestrel_engine::state::*;

fn assert_supported(db: &CardDb, id: &str) {
    if let Ok(cid) = db.id(id) {
        assert!(db.unsupported.get(&cid).is_none(), "{id} unsupported: {:?}", db.unsupported.get(&cid));
    } else {
        let loc = db.loc_id(id).expect(id);
        assert!(db.location(loc).unsupported().is_none(), "{id} unsupported: {:?}", db.location(loc).unsupported());
    }
}

fn play_unit(hand: Uid, l: u8, s: u8) -> Play {
    Play::Unit { hand, l, s, targets: vec![], choices: vec![] }
}

/// Chris's playtest board: Arthur already at the location, Ali Baba and
/// Lancelot planned there, Ellen revealing onto the other side.
fn chris_ellen_board(db: &CardDb) -> (State, Uid, Uid, Uid) {
    let mut st = board(db);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    put_named(db, &mut st, 1, 0, 0, "king-arthur");
    let ellen = into_hand(&mut st, 0, db.id("ellen-trechend").unwrap());
    let ali = into_hand(&mut st, 1, db.id("ali-baba").unwrap());
    let lance = into_hand(&mut st, 1, db.id("lancelot").unwrap());
    (st, ellen, ali, lance)
}

#[test]
fn ellen_trechend_counts_face_down_plans_when_she_reveals_first() {
    let db = load_sets();
    assert_supported(&db, "ellen-trechend");
    let (mut st, ellen, ali, lance) = chris_ellen_board(&db);
    st.priority = 0;
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![play_unit(ellen, 0, 0)], &vec![play_unit(ali, 0, 1), play_unit(lance, 0, 2)]],
    );
    let after = &steps.iter().find(|s| s.label.contains("Ellen Trechend")).expect("ellen step").state;
    let e = after.board[0][0][0].as_ref().expect("Ellen on the board after her reveal");
    assert_eq!(e.card, db.id("ellen-trechend").unwrap());
    assert_eq!(
        (e.power, e.health),
        (12, 12),
        "Ellen 12/12: King Arthur + Ali Baba + Lancelot (face-down at reveal)"
    );
}

#[test]
fn ellen_trechend_is_also_12_12_if_the_plans_reveal_first() {
    let db = load_sets();
    assert_supported(&db, "ellen-trechend");
    let (mut st, ellen, ali, lance) = chris_ellen_board(&db);
    st.priority = 1;
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![play_unit(ellen, 0, 0)], &vec![play_unit(ali, 0, 1), play_unit(lance, 0, 2)]],
    );
    let after = &steps.iter().find(|s| s.label.contains("Ellen Trechend")).expect("ellen step").state;
    let e = after.board[0][0][0].as_ref().expect("Ellen on the board after her reveal");
    assert_eq!(
        (e.power, e.health),
        (12, 12),
        "Ellen 12/12 after Ali Baba and Lancelot have already flipped"
    );
}

#[test]
fn damage_all_enemies_reveal_skips_face_down() {
    let db = load_sets();
    assert_supported(&db, "robin-hood");
    let mut st = board(&db);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "cowardly-lion");
    let robin = into_hand(&mut st, 0, db.id("robin-hood").unwrap());
    let ali = into_hand(&mut st, 1, db.id("ali-baba").unwrap());
    st.priority = 0;
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![play_unit(robin, 0, 1)], &vec![play_unit(ali, 0, 1)]],
    );
    let after_robin = steps.iter().find(|s| s.label.contains("Robin Hood")).expect("robin step");
    assert_eq!(after_robin.state.board[1][0][0].as_ref().unwrap().damage, 2, "revealed Lion is hit");
    assert!(after_robin.state.board[1][0][1].is_none(), "Ali Baba still face-down, not on the board");
    assert!(after_robin.state.face_down[1][0][1], "Ali Baba occupies the space face-down");
    let after_ali = steps.iter().find(|s| s.label.contains("Ali Baba")).expect("ali step");
    let ali_u = after_ali.state.board[1][0][1].as_ref().expect("Ali Baba entered after Robin Hood");
    assert_eq!(ali_u.card, db.id("ali-baba").unwrap());
    assert_eq!(ali_u.damage, 0, "face-down Ali Baba was not damaged, then revealed clean");
}

#[test]
fn random_summon_does_not_use_a_face_down_space() {
    let db = load_sets();
    assert_supported(&db, "three-not-so-little-pigs");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 1, 0, "musketeer");
    put_named(&db, &mut st, 0, 1, 1, "musketeer");
    let pigs = into_hand(&mut st, 0, db.id("three-not-so-little-pigs").unwrap());
    let later = into_hand(&mut st, 0, db.id("roo").unwrap());
    st.priority = 0;
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![play_unit(pigs, 0, 0), play_unit(later, 1, 2)], &vec![]],
    );
    let after_pigs = steps.iter().find(|s| s.label.contains("Three Not So Little Pigs")).expect("pigs step");
    assert!(
        after_pigs.state.face_down[0][1][2],
        "Roo still face-down at L1 S2 while pigs summon"
    );
    let pig = db.id("not-so-little-pig").unwrap();
    assert!(
        after_pigs.state.board[0][1].iter().all(|u| u.as_ref().is_none_or(|u| u.card != pig)),
        "pigs did not summon onto the face-down space at L1"
    );
    assert!(
        after_pigs.state.board[0][2].iter().any(|u| u.as_ref().is_some_and(|u| u.card == pig)),
        "pigs still summoned at the empty other location"
    );
}

#[test]
fn filtered_count_ignores_face_down_cards() {
    let db = load_sets();
    assert_supported(&db, "ellen-trechend");
    let mut st = board(&db);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "rumple");
    let ellen = into_hand(&mut st, 0, db.id("ellen-trechend").unwrap());
    let ali = into_hand(&mut st, 1, db.id("ali-baba").unwrap());
    let lance = into_hand(&mut st, 1, db.id("lancelot").unwrap());
    st.priority = 0;
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![play_unit(ellen, 0, 0)], &vec![play_unit(ali, 0, 1), play_unit(lance, 0, 2)]],
    );
    let after = steps.iter().find(|s| s.label.contains("Ellen Trechend")).expect("ellen step");
    let unfiltered: Selector = serde_json::from_value(serde_json::json!({
        "pick": "all", "side": "enemy", "of": "character", "scope": "here"
    }))
    .unwrap();
    let evil: Selector = serde_json::from_value(serde_json::json!({
        "pick": "all", "side": "enemy", "of": "character", "scope": "here",
        "filter": {"alignment": "evil"}
    }))
    .unwrap();
    let mut snap = after.state.clone();
    assert_eq!(
        game::count_characters(&db, &mut snap, 0, Some(0), &unfiltered),
        3,
        "unfiltered count includes Rumple + two face-down Good plans"
    );
    assert_eq!(
        game::count_characters(&db, &mut snap, 0, Some(0), &evil),
        1,
        "Evil filter matches only revealed Rumple; face-down cards have no alignment"
    );
}

fn snapshot_has_face_down_field(db: &kestrel_engine::db::CardDb, st: &State) {
    let text = snapshot::save(db, st);
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert!(
        v["state"]["face_down"].is_array(),
        "snapshots always include face_down (UI card backs): {}",
        v["state"].as_object().map(|o| o.keys().cloned().collect::<Vec<_>>().join(",")).unwrap_or_default()
    );
}

#[test]
fn face_down_marks_round_trip_in_a_mid_reveal_snapshot() {
    let db = load_sets();
    let (mut st, ellen, ali, lance) = chris_ellen_board(&db);
    st.priority = 0;
    snapshot_has_face_down_field(&db, &st);
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![play_unit(ellen, 0, 0)], &vec![play_unit(ali, 0, 1), play_unit(lance, 0, 2)]],
    );
    let after = &steps.iter().find(|s| s.label.contains("Ellen Trechend")).expect("ellen step").state;
    assert!(after.face_down[1][0][1]);
    assert!(after.face_down[1][0][2]);
    assert!(!after.face_down[0][0][0], "Ellen's own mark lifted when she entered");
    assert!(after.board[1][0][1].is_none(), "face-down space has no Unit (no id leak)");
    assert!(after.board[1][0][2].is_none());
    snapshot_has_face_down_field(&db, after);
    let back = snapshot::load(&db, &snapshot::save(&db, after)).unwrap();
    assert_eq!(back.face_down, after.face_down);
    assert_eq!(
        back.face_down_hand,
        [[[0; SPACES]; LOCATIONS]; 2],
        "snapshot serde skips face_down_hand so hidden uids do not leak"
    );
    assert_eq!(
        back.face_down_seq,
        [[[0; SPACES]; LOCATIONS]; 2],
        "snapshot serde skips face_down_seq so hidden order does not leak"
    );
    // known_hand / known_deck are bot bookkeeping and are omitted from snapshots.
    // face_down_hand / face_down_seq are skipped so hidden uids stay off disk.
    let mut round_tripped = back;
    round_tripped.known_hand = after.known_hand.clone();
    round_tripped.known_deck = after.known_deck.clone();
    round_tripped.planned_aside = after.planned_aside.clone();
    round_tripped.face_down_hand = after.face_down_hand;
    round_tripped.face_down_seq = after.face_down_seq;
    assert_eq!(round_tripped, *after);

    let ellen_i = steps.iter().position(|s| s.label.contains("Ellen Trechend")).unwrap();
    let ali_i = steps.iter().position(|s| s.label.contains("Ali Baba")).unwrap();
    let lance_i = steps.iter().position(|s| s.label.contains("Lancelot")).unwrap();
    assert!(steps[ellen_i].state.face_down[1][0][1] && steps[ellen_i].state.face_down[1][0][2]);
    assert!(!steps[ali_i].state.face_down[1][0][1] && steps[ali_i].state.face_down[1][0][2]);
    assert!(!steps[lance_i].state.face_down[1][0][1] && !steps[lance_i].state.face_down[1][0][2]);
    let combat = steps.iter().find(|s| s.label == "combat").expect("combat");
    assert_eq!(combat.state.face_down, [[[false; SPACES]; LOCATIONS]; 2]);
    snapshot_has_face_down_field(&db, &combat.state);
}
