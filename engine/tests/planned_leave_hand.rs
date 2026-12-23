//! Planned Unit and Spell cards leave the hand at the start of reveal (A70).
//! They do not count toward the hand limit and cannot be discarded as hand cards.

mod common;

use common::*;
use kestrel_engine::card::Kind;
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
use kestrel_engine::plan::{Play, Target};
use kestrel_engine::snapshot;
use kestrel_engine::state::*;

fn loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    st.locations[l].ruined = false;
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

fn hand_ids(db: &CardDb, st: &State, p: usize) -> Vec<String> {
    st.players[p]
        .hand
        .iter()
        .map(|h| db.card(h.card).id.clone())
        .collect()
}

fn count_id(db: &CardDb, st: &State, p: usize, id: &str) -> usize {
    let cid = db.id(id).expect(id);
    st.players[p].hand.iter().filter(|h| h.card == cid).count()
}

fn spell_count(db: &CardDb, st: &State, p: usize) -> usize {
    st.players[p]
        .hand
        .iter()
        .filter(|h| db.card(h.card).kind == Kind::Spell)
        .count()
}

/// 1. Mary at Mirror Dimension, hand [mary, 3 musketeer], Sherlock already on
/// the board: after Mary's step hand = 3 musketeer + 2 little-lamb = 5,
/// Sherlock +2/+2.
#[test]
fn mary_at_mirror_hand_excludes_mary_sherlock_plus_two() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    loc(&db, &mut st, 0, "loc-mirror-dimension");
    put_named(&db, &mut st, 0, 1, 0, "sherlock");
    let roo = put_named(&db, &mut st, 0, 2, 0, "roo");
    let mary = into_hand(&mut st, 0, db.id("mary").unwrap());
    for _ in 0..3 {
        into_hand(&mut st, 0, db.id("musketeer").unwrap());
    }
    assert_eq!(st.players[0].hand.len(), 4);
    let mv = Play::Move {
        unit: roo,
        l: 2,
        s: 1,
    };
    let (acc, steps) =
        game::resolve_round_steps(&db, &mut st, [&vec![mv, play_unit(mary, 0, 0)], &vec![]]);
    assert_eq!(acc, [2, 0], "plans rejected");
    let after_move = &step_named(&steps, "moves Roo").state;
    assert_eq!(
        after_move.players[0].hand.len(),
        3,
        "Mary already left the hand at reveal start, before the first Move"
    );
    assert_eq!(count_id(&db, after_move, 0, "mary"), 0);
    let after = &step_named(&steps, "plays Mary").state;
    assert_eq!(
        after.players[0].hand.len(),
        5,
        "3 musketeer + 2 little-lamb; Mary already left the hand at reveal start"
    );
    assert_eq!(count_id(&db, after, 0, "musketeer"), 3);
    assert_eq!(count_id(&db, after, 0, "little-lamb"), 2);
    assert_eq!(count_id(&db, after, 0, "mary"), 0);
    assert_eq!(power(&db, after, 0, 1, 0), 4, "Sherlock +1/+1 per lamb");
    assert_eq!(health(&db, after, 0, 1, 0), 4);
    assert!(
        step_named(&steps, "plays Mary").label.contains("Mary"),
        "play_label must find the set-aside card, not print '?'"
    );
}

/// 2. Hand limit 10 = mary + 2 mouse + 7 musketeer, plan all three: after
/// Mary's step hand = 9 with 2 little-lamb.
#[test]
fn hand_limit_two_lambs_fit_once_plans_leave() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    loc(&db, &mut st, 0, "loc-mirror-dimension");
    let mary = into_hand(&mut st, 0, db.id("mary").unwrap());
    let m1 = into_hand(&mut st, 0, db.id("mouse").unwrap());
    let m2 = into_hand(&mut st, 0, db.id("mouse").unwrap());
    for _ in 0..7 {
        into_hand(&mut st, 0, db.id("musketeer").unwrap());
    }
    assert_eq!(st.players[0].hand.len(), 10);
    let plan = vec![
        play_unit(mary, 0, 0),
        play_unit(m1, 1, 0),
        play_unit(m2, 1, 1),
    ];
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&plan, &vec![]]);
    assert_eq!(acc, [3, 0], "plans rejected");
    let after = &step_named(&steps, "plays Mary").state;
    assert_eq!(
        after.players[0].hand.len(),
        9,
        "7 musketeer + 2 little-lamb; two planned mice are set aside, not occupying the limit"
    );
    assert_eq!(count_id(&db, after, 0, "little-lamb"), 2);
    assert_eq!(count_id(&db, after, 0, "musketeer"), 7);
}

/// 3. Genie then Musketeer planned, extra Mouse in hand: only Mouse is
/// discarded, Musketeer is on the board, hand = 3 spells.
#[test]
fn genie_does_not_discard_planned_musketeer() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let genie = into_hand(&mut st, 0, db.id("genie").unwrap());
    let musk = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    into_hand(&mut st, 0, db.id("mouse").unwrap());
    let plan = vec![play_unit(genie, 0, 0), play_unit(musk, 0, 1)];
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&plan, &vec![]]);
    assert_eq!(acc, [2, 0], "plans rejected");
    let after_musk = &step_named(&steps, "plays Musketeer").state;
    assert_eq!(
        after_musk.board[0][0][1].as_ref().unwrap().card,
        db.id("musketeer").unwrap()
    );
    assert_eq!(
        count_id(&db, after_musk, 0, "mouse"),
        0,
        "only the unplanned Mouse is discarded"
    );
    assert_eq!(
        spell_count(&db, after_musk, 0),
        3,
        "Genie added 3 spells; Musketeer was not discarded"
    );
    assert_eq!(after_musk.players[0].hand.len(), 3);
}

/// 4. Captain Ahab with a planned higher-cost card and an unplanned cheaper
/// one: the unplanned one is discarded, the planned one enters play.
#[test]
fn ahab_discards_unplanned_not_planned_higher_cost() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    let ahab = into_hand(&mut st, 0, db.id("captain-ahab").unwrap());
    let sherlock = into_hand(&mut st, 0, db.id("sherlock").unwrap());
    into_hand(&mut st, 0, db.id("musketeer").unwrap());
    let plan = vec![
        play_unit_t(ahab, 0, 0, vec![Target::Char { p: 1, l: 1, s: 0 }]),
        play_unit(sherlock, 0, 1),
    ];
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&plan, &vec![]]);
    assert_eq!(acc, [2, 0], "plans rejected");
    let after_ahab = &step_named(&steps, "plays Captain Ahab").state;
    assert_eq!(
        count_id(&db, after_ahab, 0, "musketeer"),
        0,
        "unplanned cheaper card discarded"
    );
    assert_eq!(
        count_id(&db, after_ahab, 0, "sherlock"),
        0,
        "planned Sherlock is set aside, not discarded"
    );
    let after_sh = &step_named(&steps, "plays Sherlock").state;
    assert_eq!(
        after_sh.board[0][0][1].as_ref().unwrap().card,
        db.id("sherlock").unwrap(),
        "planned Sherlock still enters"
    );
}

/// 5. Planned spell is also safe from Genie and still resolves.
#[test]
fn genie_does_not_discard_planned_spell() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let genie = into_hand(&mut st, 0, db.id("genie").unwrap());
    let prop = into_hand(&mut st, 0, db.id("merlins-prophecy").unwrap());
    into_hand(&mut st, 0, db.id("mouse").unwrap());
    let plan = vec![play_unit(genie, 0, 0), play_spell(prop, vec![])];
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&plan, &vec![]]);
    assert_eq!(acc, [2, 0], "plans rejected");
    let after = &step_named(&steps, "casts Merlin's Prophecy").state;
    assert!(
        after.players[0]
            .graveyard
            .iter()
            .any(|&c| c == db.id("merlins-prophecy").unwrap()),
        "planned spell still resolved"
    );
    assert_eq!(spell_count(&db, after, 0), 3);
    assert_eq!(count_id(&db, after, 0, "mouse"), 0);
    assert_eq!(
        after.repeat_next_spell[0], 1,
        "Merlin's Prophecy set the flag"
    );
}

/// 6. A play that cannot resolve puts its card back in hand, with no Sherlock
/// buff. A8 (location full) is the remaining fizzle that returns a card;
/// reveal no longer re-prices, so Bass Reeves cannot bounce a planned spell.
fn occupy_loc0_s0_from_s1(st: &mut State) {
    let mut u = st.board[0][0][1].clone().expect("s1 filler for A8");
    u.uid = st.alloc_uid();
    st.board[0][0][0] = Some(u);
}

#[test]
fn fizzle_returns_card_to_hand_without_enters_hand() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 4;
    st.players[1].mana = 10;
    st.priority = 1;
    put_named(&db, &mut st, 0, 1, 0, "sherlock");
    put_named(&db, &mut st, 0, 0, 1, "musketeer");
    put_named(&db, &mut st, 0, 0, 2, "roo");
    into_hand(&mut st, 0, db.id("musketeer").unwrap());
    let toto = into_hand(&mut st, 0, db.id("toto").unwrap());
    let bass = into_hand(&mut st, 1, db.id("bass-reeves").unwrap());
    let (acc, steps) = game::with_after_set_aside(occupy_loc0_s0_from_s1, || {
        game::resolve_round_steps(
            &db,
            &mut st,
            [&vec![play_unit(toto, 0, 0)], &vec![play_unit(bass, 0, 0)]],
        )
    });
    assert_eq!(acc, [1, 1], "plans rejected");
    let after_bass = &step_named(&steps, "plays Bass Reeves").state;
    assert_eq!(
        count_id(&db, after_bass, 0, "toto"),
        0,
        "planned unit has already left the hand when Bass Reeves reveals"
    );
    let after_toto = step_named(&steps, "plays Toto");
    assert!(
        after_toto.label.contains("Toto"),
        "play_label must find the set-aside unit, got {:?}",
        after_toto.label
    );
    let ids = hand_ids(&db, &after_toto.state, 0);
    assert_eq!(
        ids.last().map(String::as_str),
        Some("toto"),
        "A8-fizzled unit returns to the end of the hand, not as a new draw: {ids:?}"
    );
    assert_eq!(count_id(&db, &after_toto.state, 0, "toto"), 1);
    assert_eq!(
        power(&db, &after_toto.state, 0, 1, 0),
        2,
        "return is not entersHand"
    );
    assert_eq!(health(&db, &after_toto.state, 0, 1, 0), 2);
}

/// 7. A hand buff received in an earlier round still applies to a planned
/// unit when it enters (hand_deltas keyed by uid, not pruned on set-aside).
#[test]
fn earlier_hand_buff_still_applies_when_planned_unit_enters() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let musk = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    st.hand_deltas.push((musk, 2, 2));
    let (acc, steps) =
        game::resolve_round_steps(&db, &mut st, [&vec![play_unit(musk, 0, 0)], &vec![]]);
    assert_eq!(acc, [1, 0], "plans rejected");
    let after = &step_named(&steps, "plays Musketeer").state;
    let u = after.board[0][0][0].as_ref().expect("Musketeer entered");
    assert_eq!(u.power, 4, "printed 2 + hand_delta 2");
    assert_eq!(u.health, 3, "printed 1 + hand_delta 2");
}

#[test]
fn planned_aside_empty_at_rest_and_omitted_from_snapshots() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let mary = into_hand(&mut st, 0, db.id("mary").unwrap());
    game::resolve_round(&db, &mut st, [&vec![play_unit(mary, 0, 0)], &vec![]]);
    assert!(
        st.planned_aside[0].is_empty() && st.planned_aside[1].is_empty(),
        "set-aside list must be empty at rest"
    );
    let text = snapshot::save(&db, &st);
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert!(
        v["state"].get("planned_aside").is_none() && v["state"].get("plannedAside").is_none(),
        "set-aside list must not appear in snapshots: {}",
        v["state"]
            .as_object()
            .map(|o| o.keys().cloned().collect::<Vec<_>>().join(","))
            .unwrap_or_default()
    );
}
