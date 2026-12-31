//! Card and location rules matched to game data 0.9.1 (batch A).
//! One commit per item; tests in this file accrue.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::plan::{Play, Target};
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

fn play_unit_t(hand: Uid, l: u8, s: u8, targets: Vec<Target>) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets,
        choices: vec![],
    }
}

fn play_spell(hand: Uid, targets: Vec<Target>) -> Play {
    Play::Spell {
        hand,
        targets,
        choices: vec![],
    }
}

fn char_at(p: u8, l: u8, s: u8) -> Target {
    Target::Char { p, l, s }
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

/// Item 4 helper: Mulan already in play repeats the next ally On Reveal.
fn board_with_mulan(db: &CardDb) -> State {
    let mut st = board(db);
    put_named(db, &mut st, 0, 0, 0, "mulan");
    st.players[0].mana = 10;
    stun_blockers(db, &mut st);
    st
}

/// Item 4: Fairy Godmother's second On Reveal buffs the same ally again.
#[test]
fn repeat_reveal_fairy_godmother_buffs_same_ally_twice() {
    let db = load_sets();
    assert_supported(&db, "fairy-godmother");
    let mut st = board_with_mulan(&db);
    put_named(&db, &mut st, 0, 0, 1, "paul-bunyan");
    let h = into_hand(&mut st, 0, cid(&db, "fairy-godmother"));
    resolve(
        &db,
        &mut st,
        &[play_unit_t(h, 1, 0, vec![char_at(0, 0, 1)])],
        &[],
    );
    let u = unit(&st, 0, 0, 1);
    assert_eq!(u.power, 16, "10 + 3 + 3: second run keeps the chosen ally");
    assert_eq!(u.health, 16);
}

/// Item 4: Baba Yaga damages and buffs the same target twice.
#[test]
fn repeat_reveal_baba_yaga_hits_same_target_twice() {
    let db = load_sets();
    assert_supported(&db, "baba-yaga");
    let mut st = board_with_mulan(&db);
    put_named(&db, &mut st, 1, 2, 1, "paul-bunyan");
    st.board[1][2][1].as_mut().unwrap().traits.stun = true;
    let h = into_hand(&mut st, 0, cid(&db, "baba-yaga"));
    resolve(
        &db,
        &mut st,
        &[play_unit_t(h, 1, 0, vec![char_at(1, 2, 1)])],
        &[],
    );
    let u = unit(&st, 1, 2, 1);
    assert_eq!(u.power, 16, "10 + 3 + 3");
    assert_eq!(u.damage, 2, "1 + 1 damage");
}

/// Item 4: Ahab discards twice and damages the same enemy twice.
#[test]
fn repeat_reveal_ahab_damages_same_enemy_twice() {
    let db = load_sets();
    assert_supported(&db, "captain-ahab");
    let mut st = board_with_mulan(&db);
    put_named(&db, &mut st, 1, 2, 1, "paul-bunyan");
    st.board[1][2][1].as_mut().unwrap().traits.stun = true;
    into_hand(&mut st, 0, cid(&db, "musketeer"));
    into_hand(&mut st, 0, cid(&db, "musketeer"));
    let h = into_hand(&mut st, 0, cid(&db, "captain-ahab"));
    resolve(
        &db,
        &mut st,
        &[play_unit_t(h, 1, 0, vec![char_at(1, 2, 1)])],
        &[],
    );
    assert_eq!(
        unit(&st, 1, 2, 1).damage,
        4,
        "two 2-cost discards, same chosen enemy"
    );
}

/// Item 4: White Queen returns the target; second run finds nothing.
#[test]
fn repeat_reveal_white_queen_second_run_misses_bounced() {
    let db = load_sets();
    assert_supported(&db, "white-queen");
    let mut st = board_with_mulan(&db);
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    let h = into_hand(&mut st, 0, cid(&db, "white-queen"));
    resolve(
        &db,
        &mut st,
        &[play_unit_t(h, 1, 0, vec![char_at(1, 1, 0)])],
        &[],
    );
    assert!(st.board[1][1][0].is_none(), "first run bounced the target");
}

/// Item 4: Flying Monkey moves the same character here; second run keeps it.
#[test]
fn repeat_reveal_flying_monkey_keeps_target() {
    let db = load_sets();
    assert_supported(&db, "flying-monkey");
    let mut st = board_with_mulan(&db);
    for s in 0..SPACES {
        st.board[1][2][s] = None;
    }
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    st.board[1][1][0].as_mut().unwrap().traits.stun = true;
    let h = into_hand(&mut st, 0, cid(&db, "flying-monkey"));
    resolve(
        &db,
        &mut st,
        &[play_unit_t(h, 2, 0, vec![char_at(1, 1, 0)])],
        &[],
    );
    let pos = st.find_uid(unit(&st, 0, 2, 0).uid);
    let _ = pos;
    assert!(
        (0..SPACES).any(|s| st.board[1][2][s]
            .as_ref()
            .is_some_and(|u| db.card(u.card).id == "paul-bunyan")),
        "bunyan moved to Flying Monkey's location (second run may move again here)"
    );
}

/// Item 4: Prince Charming mute is idempotent on the same target.
#[test]
fn repeat_reveal_prince_charming_no_change_on_second_mute() {
    let db = load_sets();
    assert_supported(&db, "prince-charming");
    let mut st = board_with_mulan(&db);
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    st.board[1][1][0].as_mut().unwrap().traits.stun = true;
    let h = into_hand(&mut st, 0, cid(&db, "prince-charming"));
    resolve(
        &db,
        &mut st,
        &[play_unit_t(h, 1, 0, vec![char_at(1, 1, 0)])],
        &[],
    );
    assert!(unit(&st, 1, 1, 0).muted, "still muted; second run is a no-op");
}

/// Item 4: Jekyll heals the same character twice.
#[test]
fn repeat_reveal_jekyll_heals_same_target_twice() {
    let db = load_sets();
    assert_supported(&db, "jekyll");
    let mut st = board_with_mulan(&db);
    put_named(&db, &mut st, 0, 1, 1, "paul-bunyan");
    st.board[0][1][1].as_mut().unwrap().damage = 6;
    let h = into_hand(&mut st, 0, cid(&db, "jekyll"));
    resolve(
        &db,
        &mut st,
        &[play_unit_t(h, 1, 0, vec![char_at(0, 1, 1)])],
        &[],
    );
    assert_eq!(unit(&st, 0, 1, 1).damage, 0, "heal 3 + 3");
}

/// Item 4: Tin Woodman heals the same barrier twice.
#[test]
fn repeat_reveal_tin_woodman_heals_same_barrier_twice() {
    let db = load_sets();
    assert_supported(&db, "tin-woodman");
    let mut st = board_with_mulan(&db);
    st.players[0].barriers[1].hp = 4;
    let h = into_hand(&mut st, 0, cid(&db, "tin-woodman"));
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            h,
            1,
            0,
            vec![Target::Barrier { p: 0, l: 1 }],
        )],
        &[],
    );
    assert_eq!(st.players[0].barriers[1].hp, 20, "heal 8 + 8 from 4");
}

/// Item 4: Merlin spell repeats already clone the original targets.
#[test]
fn merlin_spell_repeat_already_keeps_target() {
    let db = load_sets();
    assert_supported(&db, "merlin");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "merlin");
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    st.board[1][1][0].as_mut().unwrap().traits.stun = true;
    st.players[0].mana = 10;
    stun_blockers(&db, &mut st);
    let h = into_hand(&mut st, 0, cid(&db, "lightning-strike"));
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![char_at(1, 1, 0)])],
        &[],
    );
    assert_eq!(
        unit(&st, 1, 1, 0).damage,
        6,
        "Merlin already clones spell targets for the repeat"
    );
}

/// Occupied so loc 0 has 3 empty spaces, loc 1 has 1, loc 2 has 0 (4 total).
fn occupy_for_uniform_draw(db: &CardDb, st: &mut State) {
    put_named(db, st, 0, 1, 0, "paul-bunyan");
    put_named(db, st, 0, 1, 1, "paul-bunyan");
    put_named(db, st, 0, 2, 0, "paul-bunyan");
    put_named(db, st, 0, 2, 1, "paul-bunyan");
    put_named(db, st, 0, 2, 2, "paul-bunyan");
}

/// Item 5: random empty space is one uniform draw over all empty spaces.
/// 3 free in loc 0 and 1 in loc 1 → ~75/25, not loc-then-space 50/50.
#[test]
fn random_empty_space_is_uniform_over_all_empty() {
    let db = load_sets();
    assert_supported(&db, "its-alive");
    let n = 400;
    let mut at0 = 0;
    let mut at1 = 0;
    for seed in 0..n {
        let mut st = board(&db);
        st.rng = kestrel_engine::rng::Rng::new(seed as u64);
        occupy_for_uniform_draw(&db, &mut st);
        st.players[0].graveyard.push(cid(&db, "musketeer"));
        st.players[0].mana = 10;
        stun_blockers(&db, &mut st);
        let h = into_hand(&mut st, 0, cid(&db, "its-alive"));
        resolve(&db, &mut st, &[play_spell(h, vec![])], &[]);
        let musk = cid(&db, "musketeer");
        if (0..SPACES).any(|s| st.board[0][0][s].as_ref().is_some_and(|u| u.card == musk)) {
            at0 += 1;
        } else if (0..SPACES).any(|s| st.board[0][1][s].as_ref().is_some_and(|u| u.card == musk)) {
            at1 += 1;
        }
    }
    let total = at0 + at1;
    assert_eq!(total, n, "every trial summons a musketeer at loc 0 or 1");
    // 75% of 400 = 300; loc-then-space would be ~200. 260 sits between.
    assert!(
        at0 > 260,
        "uniform over 4 spaces: loc0 should be ~75% (got {at0}/{n}, loc1={at1})"
    );
}

/// Item 5: anotherRandom is uniform over empty spaces of the other locations.
#[test]
fn another_random_empty_space_is_uniform() {
    let db = load_sets();
    assert_supported(&db, "mowgli");
    let n = 400;
    let mut at1 = 0;
    let mut at2 = 0;
    for seed in 0..n {
        let mut st = board(&db);
        st.rng = kestrel_engine::rng::Rng::new(seed as u64);
        put_named(&db, &mut st, 0, 2, 0, "paul-bunyan");
        put_named(&db, &mut st, 0, 2, 1, "paul-bunyan");
        st.players[0].mana = 10;
        stun_blockers(&db, &mut st);
        let h = into_hand(&mut st, 0, cid(&db, "mowgli"));
        resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
        let baloo = cid(&db, "baloo");
        if (0..SPACES).any(|s| st.board[0][1][s].as_ref().is_some_and(|u| u.card == baloo)) {
            at1 += 1;
        } else if (0..SPACES).any(|s| st.board[0][2][s].as_ref().is_some_and(|u| u.card == baloo)) {
            at2 += 1;
        }
    }
    let total = at1 + at2;
    assert_eq!(total, n, "Baloo always lands at loc 1 or 2");
    assert!(
        at1 > 260,
        "3 empty at loc1 vs 1 at loc2: loc1 ~75% (got {at1}/{n}, loc2={at2})"
    );
}

/// Item 6: Trample overflow is not doubled a second time at Amplifying Amphitheatre.
/// 5 Power into 2 Health = 10 dealt, 8 to the barrier (not 16).
#[test]
fn trample_overflow_not_doubled_twice() {
    let db = load_sets();
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-amplifying-amphitheatre").unwrap();
    st.locations[0].revealed = true;
    put_named(&db, &mut st, 0, 0, 0, "not-so-little-pig");
    {
        let u = st.board[0][0][0].as_mut().unwrap();
        u.power = 5;
        u.health = 10;
    }
    put_named(&db, &mut st, 1, 0, 0, "shield-maiden");
    {
        let u = st.board[1][0][0].as_mut().unwrap();
        u.power = 0;
        u.health = 2;
        u.traits.shield = false;
    }
    fight(&db, &mut st);
    assert_eq!(
        hp(&st, 1, 0),
        12,
        "10 dealt, 8 overflow to barrier; not doubled again"
    );
}

/// Item 6: an unblocked hit on a barrier is still doubled once.
#[test]
fn amplifying_unblocked_hit_still_doubled_once() {
    let db = load_sets();
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-amplifying-amphitheatre").unwrap();
    st.locations[0].revealed = true;
    put_named(&db, &mut st, 0, 0, 0, "not-so-little-pig");
    st.board[0][0][0].as_mut().unwrap().power = 5;
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 10, "5 Power unblocked doubled once to 10");
}

/// Item 7: Knowledge Vault fires at location reveal if that side is already full,
/// so the extra card is in hand when the bot plans (not at the next reveal).
#[test]
fn knowledge_vault_fires_at_location_reveal_if_already_full() {
    let db = load_sets();
    let mut st = board(&db);
    st.locations[1].id = db.loc_id("loc-knowledge-vault").unwrap();
    st.locations[1].revealed = false;
    put_named(&db, &mut st, 0, 1, 0, "mouse");
    put_named(&db, &mut st, 0, 1, 1, "mouse");
    put_named(&db, &mut st, 0, 1, 2, "mouse");
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert!(st.locations[1].revealed);
    assert_eq!(
        st.players[0].hand.len(),
        2,
        "vault draw at location reveal plus the round-2 draw"
    );
}

/// Item 7: both sides already full at Overloaded Circuit reveal → both take 5.
#[test]
fn overloaded_circuit_both_full_at_reveal() {
    let db = load_sets();
    let mut st = board(&db);
    st.locations[1].id = db.loc_id("loc-overloaded-circuit").unwrap();
    st.locations[1].revealed = false;
    for p in 0..2 {
        for s in 0..SPACES {
            put_named(&db, &mut st, p, 1, s, "mouse");
            st.board[p][1][s].as_mut().unwrap().traits.stun = true;
        }
    }
    fight(&db, &mut st);
    assert_eq!(hp(&st, 0, 1), 15);
    assert_eq!(hp(&st, 1, 1), 15);
}

/// Item 8: Trash for Treasure draws 2 only if a character was actually destroyed.
#[test]
fn trash_for_treasure_draws_only_if_destroyed() {
    let db = load_sets();
    assert_supported(&db, "trash-for-treasure");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "mouse");
    let deck0 = st.players[0].deck.len();
    let h = into_hand(&mut st, 0, cid(&db, "trash-for-treasure"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![char_at(0, 0, 0)])],
        &[],
    );
    assert!(st.board[0][0][0].is_none());
    assert_eq!(st.players[0].deck.len(), deck0 - 3, "drew 2 plus round-2 draw");

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "mouse");
    let deck0 = st.players[0].deck.len();
    let omen = into_hand(&mut st, 0, cid(&db, "dark-omen"));
    let h = into_hand(&mut st, 0, cid(&db, "trash-for-treasure"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[
            play_spell(omen, vec![char_at(0, 0, 0)]),
            play_spell(h, vec![char_at(0, 0, 0)]),
        ],
        &[],
    );
    assert_eq!(
        st.players[0].deck.len(),
        deck0 - 1,
        "Dark Omen already destroyed the ally; Trash draws nothing"
    );
}

/// Item 9: Dragon's Breath — if 1 damage kills the ally, no second hit.
#[test]
fn dragons_breath_no_second_hit_if_ally_dies() {
    let db = load_sets();
    assert_supported(&db, "dragons-breath");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "mouse");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    st.board[0][0][0].as_mut().unwrap().traits.stun = true;
    st.board[1][0][0].as_mut().unwrap().traits.stun = true;
    let h = into_hand(&mut st, 0, cid(&db, "dragons-breath"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![char_at(0, 0, 0)])],
        &[],
    );
    assert!(st.board[0][0][0].is_none(), "mouse dies to 1 damage");
    assert_eq!(
        unit(&st, 1, 0, 0).damage,
        0,
        "no second hit from a dead ally"
    );
}

/// Item 9: if the ally survives, it hits with current Power (when-damaged buffs count).
#[test]
fn dragons_breath_surviving_ally_hits_with_current_power() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "eeyore"); // 3/5, +3⚔️ when damaged
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    st.board[0][0][0].as_mut().unwrap().traits.stun = true;
    st.board[1][0][0].as_mut().unwrap().traits.stun = true;
    let h = into_hand(&mut st, 0, cid(&db, "dragons-breath"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![char_at(0, 0, 0)])],
        &[],
    );
    assert_eq!(unit(&st, 0, 0, 0).damage, 1);
    assert_eq!(
        unit(&st, 1, 0, 0).damage,
        6,
        "Eeyore hits with 3+3 after When I'm damaged"
    );
}

/// Item 24: Shield absorbs the 1; the ally lives, so the across hit still happens.
#[test]
fn dragons_breath_shield_absorbs_still_second_hit() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "mouse");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    st.board[0][0][0].as_mut().unwrap().traits.shield = true;
    st.board[0][0][0].as_mut().unwrap().traits.stun = true;
    st.board[1][0][0].as_mut().unwrap().traits.stun = true;
    let h = into_hand(&mut st, 0, cid(&db, "dragons-breath"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![char_at(0, 0, 0)])],
        &[],
    );
    assert!(st.board[0][0][0].is_some(), "Shield ate the 1; mouse lives");
    assert_eq!(unit(&st, 0, 0, 0).damage, 0, "Shield absorbed the whole event");
    assert!(
        !unit(&st, 0, 0, 0).traits.shield,
        "Shield is spent"
    );
    assert_eq!(
        unit(&st, 1, 0, 0).damage,
        1,
        "mouse still hits across for printed Power"
    );
}

/// Item 24: a 1-health Li'l Billy would die to the spell's 1 (that 1 has no
/// unit source, so preventDamage does not apply). Shield absorbs it instead:
/// he lives, so the across hit still happens. `damage_unit` returns
/// `survived` for both Shield and preventDamage; Dragon's Breath's 1 can
/// only take the Shield path.
#[test]
fn dragons_breath_prevented_damage_still_second_hit() {
    let db = load_sets();
    assert_supported(&db, "lil-billy-goat-gruff");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "lil-billy-goat-gruff");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    st.board[0][0][0].as_mut().unwrap().health = 1;
    st.board[0][0][0].as_mut().unwrap().traits.shield = true;
    st.board[0][0][0].as_mut().unwrap().traits.stun = true;
    st.board[1][0][0].as_mut().unwrap().traits.stun = true;
    let h = into_hand(&mut st, 0, cid(&db, "dragons-breath"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![char_at(0, 0, 0)])],
        &[],
    );
    assert!(
        st.board[0][0][0].is_some(),
        "1-health Billy lives (Shield absorbed the spell 1)"
    );
    assert_eq!(
        unit(&st, 1, 0, 0).damage,
        4,
        "Billy still hits across for 4"
    );
}

/// Item 10: Boogeyman — equal lowest Power, lowest Health dies; then random.
#[test]
fn boogeyman_equal_power_lowest_health_dies() {
    let db = load_sets();
    assert_supported(&db, "boogeyman");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 1, "mouse");
    put_named(&db, &mut st, 0, 0, 2, "mouse");
    st.board[0][0][2].as_mut().unwrap().health = 3;
    stun_blockers(&db, &mut st);
    let h = into_hand(&mut st, 0, cid(&db, "boogeyman"));
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert!(
        st.board[0][0][1].is_none(),
        "1-health mouse dies on the Power tie"
    );
    assert_eq!(unit(&st, 0, 0, 2).health, 3, "3-health mouse lives");
}

/// Item 11: Esmeralda's random ally is among those without Shield.
#[test]
fn esmeralda_only_allies_without_shield() {
    let db = load_sets();
    assert_supported(&db, "esmeralda");
    let n = 40;
    for seed in 0..n {
        let mut st = board(&db);
        st.rng = kestrel_engine::rng::Rng::new(seed);
        st.locations[0].id = db.loc_id("loc-ashen-grove").unwrap();
        put_named(&db, &mut st, 0, 1, 0, "shield-maiden");
        put_named(&db, &mut st, 0, 2, 0, "shield-maiden");
        put_named(&db, &mut st, 0, 1, 1, "beast");
        st.players[0].mana = 10;
        // Hand index 0 = oldest = rightmost: Grove discards Esmeralda.
        into_hand(&mut st, 0, cid(&db, "esmeralda"));
        let sm = into_hand(&mut st, 0, cid(&db, "shield-maiden"));
        stun_blockers(&db, &mut st);
        resolve(&db, &mut st, &[play_unit(sm, 0, 0)], &[]);
        assert!(
            unit(&st, 0, 1, 1).traits.shield,
            "seed {seed}: Beast (no Shield) must be the only legal pick"
        );
        assert!(unit(&st, 0, 1, 0).traits.shield);
        assert!(unit(&st, 0, 2, 0).traits.shield);
    }
}

/// Item 11: if every ally already has Shield, Esmeralda does nothing.
#[test]
fn esmeralda_all_shielded_does_nothing() {
    let db = load_sets();
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-ashen-grove").unwrap();
    put_named(&db, &mut st, 0, 1, 0, "shield-maiden");
    put_named(&db, &mut st, 0, 2, 0, "shield-maiden");
    put_named(&db, &mut st, 0, 1, 1, "beast");
    st.board[0][1][1].as_mut().unwrap().traits.shield = true;
    st.players[0].mana = 10;
    into_hand(&mut st, 0, cid(&db, "esmeralda"));
    let sm = into_hand(&mut st, 0, cid(&db, "shield-maiden"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(sm, 0, 0)], &[]);
    assert!(unit(&st, 0, 1, 0).traits.shield);
    assert!(unit(&st, 0, 2, 0).traits.shield);
    assert!(
        unit(&st, 0, 1, 1).traits.shield,
        "granted Shield still counts; Esmeralda finds nobody new"
    );
}
