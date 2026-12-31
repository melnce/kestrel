//! Card and location rules matched to game data 0.9.1 (batch A).
//! One commit per item; tests in this file accrue.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::plan::Play;
use kestrel_engine::snapshot;
use kestrel_engine::state::*;

fn assert_supported(db: &CardDb, id: &str) {
    let cid = db.id(id).expect(id);
    assert!(
        db.unsupported.get(&cid).is_none(),
        "{id} unsupported: {:?}",
        db.unsupported.get(&cid)
    );
}

fn play_unit(hand: Uid, l: u8, s: u8) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets: vec![],
        choices: vec![],
    }
}

fn cid(db: &CardDb, name: &str) -> kestrel_engine::db::CardId {
    db.id(name).expect(name)
}

fn hand_len(st: &State, p: usize) -> usize {
    st.players[p].hand.len()
}

/// Item 1: Little John's "enemy was played here this round" is true while that
/// enemy is still face-down (accepted plan, not yet revealed).
#[test]
fn little_john_counts_face_down_planned_enemy() {
    let db = load_sets();
    assert_supported(&db, "little-john");
    let mut st = board(&db);
    st.priority = 0;
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let john = into_hand(&mut st, 0, cid(&db, "little-john"));
    let enemy = into_hand(&mut st, 1, cid(&db, "musketeer"));
    resolve(
        &db,
        &mut st,
        &[play_unit(john, 0, 0)],
        &[play_unit(enemy, 0, 1)],
    );
    assert_eq!(
        unit(&st, 0, 0, 0).power,
        6,
        "face-down planned enemy still counts as played here"
    );
    assert_eq!(unit(&st, 0, 0, 0).health, 6);
}

/// Item 1: Sherlock draws even if the enemy who was planned here has left
/// the board (Boogeyman destroys himself on reveal).
#[test]
fn sherlock_draws_after_planned_enemy_has_left() {
    let db = load_sets();
    assert_supported(&db, "sherlock");
    assert_supported(&db, "boogeyman");
    let mut st = board(&db);
    st.priority = 1;
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let sh = into_hand(&mut st, 0, cid(&db, "sherlock"));
    let enemy = into_hand(&mut st, 1, cid(&db, "boogeyman"));
    let hand0 = hand_len(&st, 0);
    resolve(
        &db,
        &mut st,
        &[play_unit(sh, 0, 0)],
        &[play_unit(enemy, 0, 1)],
    );
    assert!(
        st.board[1][0][1].is_none(),
        "Boogeyman destroyed himself"
    );
    // Play Sherlock (−1), On Reveal draw 2, round-2 draw +1.
    assert_eq!(
        hand_len(&st, 0),
        hand0 - 1 + 2 + 1,
        "Sherlock still draws 2 after the planned enemy left"
    );
}

/// Item 1: Watson does not draw if an enemy was planned here, even if
/// Jabberwock pulled that face-down card to another location before it revealed.
#[test]
fn watson_no_draw_when_planned_enemy_pulled_away() {
    let db = load_sets();
    assert_supported(&db, "watson");
    assert_supported(&db, "jabberwock");
    let mut st = board(&db);
    st.priority = 0;
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "watson");
    let jab = into_hand(&mut st, 0, cid(&db, "jabberwock"));
    let enemy = into_hand(&mut st, 1, cid(&db, "musketeer"));
    let hand0 = hand_len(&st, 0);
    resolve(
        &db,
        &mut st,
        &[play_unit(jab, 1, 2)],
        &[play_unit(enemy, 0, 1)],
    );
    // Watson after-combat draw would make hand0-1 (Jabberwock left) +1.
    // Round-2 draw always adds 1 more. If Watson incorrectly draws, that is +1 extra.
    // After the round: Jabberwock spent, round-2 draw, Watson should NOT add a card.
    assert_eq!(
        hand_len(&st, 0),
        hand0 - 1 + 1,
        "Watson must not draw: enemy was planned here (pulled to Jabberwock)"
    );
}

/// Item 1: DidNotPlayHereThisRound (A52 / Jabberwock-adjacent) is unchanged —
/// a play that has not revealed yet is still "did not play" for that condition.
/// Toto moves when an enemy is *played* (revealed), not merely planned.
#[test]
fn did_not_play_here_still_waits_for_reveal() {
    let db = load_sets();
    assert_supported(&db, "toto");
    let mut st = board(&db);
    st.priority = 0;
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    put_named(&db, &mut st, 1, 0, 1, "toto");
    let ally = into_hand(&mut st, 0, cid(&db, "musketeer"));
    // Priority player reveals first: Toto's enemy (P0) has not revealed yet
    // while P0's unit is entering — Toto should still move once the enemy play
    // actually happens. This test only checks the round still ends with Toto gone
    // after a real play, i.e. DidNotPlayHere is not the snapshot.
    resolve(&db, &mut st, &[play_unit(ally, 0, 0)], &[]);
    assert!(
        st.board[1][0][1].is_none(),
        "Toto still reacts to a revealed enemy play"
    );
}

/// Item 1: a snapshot saved before `planned_here` existed still loads.
#[test]
fn old_snapshot_without_planned_here_loads() {
    let db = load_sets();
    let st = board(&db);
    let mut text = snapshot::save(&db, &st);
    if let Ok(serde_json::Value::Object(mut root)) = serde_json::from_str::<serde_json::Value>(&text)
    {
        if let Some(serde_json::Value::Object(state)) = root.get_mut("state") {
            state.remove("planned_here");
        }
        text = serde_json::to_string(&root).unwrap();
    }
    assert!(
        !text.contains("planned_here"),
        "payload must omit the new field"
    );
    let back = snapshot::load(&db, &text).expect("old snapshot without planned_here");
    assert_eq!(back.planned_here, [[false; LOCATIONS]; 2]);
}

/// Item 2: Lady of the Lake does not grant Defender to herself when she is played.
#[test]
fn lady_of_the_lake_does_not_self_grant_defender() {
    let db = load_sets();
    assert_supported(&db, "lady-of-the-lake");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, cid(&db, "lady-of-the-lake"));
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert!(
        !unit(&st, 0, 0, 0).traits.defender,
        "Lady of the Lake does not give herself Defender"
    );
}

/// Item 2: she still grants Defender to another Good character you play.
#[test]
fn lady_of_the_lake_grants_defender_to_other_good() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "lady-of-the-lake");
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, cid(&db, "shield-maiden"));
    resolve(&db, &mut st, &[play_unit(h, 0, 1)], &[]);
    assert!(
        unit(&st, 0, 0, 1).traits.defender,
        "Lady of the Lake grants Defender to another Good character"
    );
}

/// Item 3: On Kill does not fire if the killer is at 0 Health after the
/// simultaneous damage exchange (Huntsman 4/4 vs a 4/3: old code buffed
/// first, so Huntsman lived; both should die).
#[test]
fn huntsman_on_kill_does_not_fire_when_both_die() {
    let db = load_sets();
    assert_supported(&db, "huntsman");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "huntsman");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    {
        let e = st.board[1][0][0].as_mut().unwrap();
        e.power = 4;
        e.health = 3;
        e.traits.first_strike = false;
    }
    fight(&db, &mut st);
    assert!(
        st.board[0][0][0].is_none(),
        "Huntsman dies in the trade; On Kill must not save him"
    );
    assert!(st.board[1][0][0].is_none(), "4/3 blocker also dies");
}

/// Item 3: On Kill still fires when the killer survives the exchange.
#[test]
fn huntsman_on_kill_fires_when_killer_lives() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "huntsman");
    put_named(&db, &mut st, 1, 0, 0, "musketeer"); // 2/1
    fight(&db, &mut st);
    let h = unit(&st, 0, 0, 0);
    assert_eq!(h.power, 5);
    assert_eq!(h.health, 5);
}
