//! A planned card's price is fixed when the plan is accepted (live client
//! 0.9.1, 2026-12-23). Mana is deducted at set-aside; reveal does not re-price.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
use kestrel_engine::plan::{Play, Target};
use kestrel_engine::state::*;

fn play_unit(hand: Uid, l: u8, s: u8) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets: vec![],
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

fn loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    st.locations[l].ruined = false;
}

fn hand_has(st: &State, p: usize, card: kestrel_engine::db::CardId) -> bool {
    st.players[p].hand.iter().any(|h| h.card == card)
}

fn name_at(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> String {
    st.board[p][l][s]
        .as_ref()
        .map(|u| db.card(u.card).id.clone())
        .unwrap_or_else(|| "-".into())
}

fn stun(st: &mut State, p: usize, l: usize, s: usize) {
    if let Some(u) = st.board[p][l][s].as_mut() {
        u.traits.stun = true;
    }
}

/// Copy P0 loc 0 s1 onto s0 so the location is full of real units. Face-down
/// Toto still sits on s0; A8 then has no empty space after the mark lifts.
fn occupy_loc0_s0_from_s1(st: &mut State) {
    let mut u = st.board[0][0][1].clone().expect("s1 filler for A8");
    u.uid = st.alloc_uid();
    st.board[0][0][0] = Some(u);
}

/// Live clip: round-3 mana 4, priority Bass Reeves, opponent Toto (1) + En
/// Passant (3). Bass Reeves is already in play when those resolve; both still
/// pay the planned prices, nothing returns to hand.
#[test]
fn bass_reeves_does_not_raise_already_planned_spell() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 4;
    st.players[1].mana = 4;
    st.priority = 1;
    let ally = put_named(&db, &mut st, 0, 1, 0, "musketeer");
    stun(&mut st, 0, 1, 0);
    stun_blockers(&db, &mut st);
    st.board[1][2][0] = None;
    let toto = into_hand(&mut st, 0, db.id("toto").unwrap());
    let ep = into_hand(&mut st, 0, db.id("en-passant").unwrap());
    let bass = into_hand(&mut st, 1, db.id("bass-reeves").unwrap());
    let p0 = vec![
        play_unit(toto, 0, 0),
        play_spell(
            ep,
            vec![
                Target::Char { p: 0, l: 1, s: 0 },
                Target::Space { l: 1, s: 1 },
            ],
        ),
    ];
    let p1 = vec![play_unit(bass, 2, 0)];
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&p0, &p1]);
    assert_eq!(acc, [2, 1], "plans rejected");
    let after_bass = steps
        .iter()
        .find(|s| s.label.contains("Bass Reeves"))
        .expect("Bass Reeves step");
    assert_eq!(
        after_bass.state.players[0].mana, 0,
        "Toto (1) and En Passant (3) are prepaid at planned prices when Bass Reeves reveals"
    );
    let after_ep = steps
        .iter()
        .find(|s| s.label.contains("En Passant"))
        .expect("En Passant step");
    assert_eq!(
        name_at(&db, &after_ep.state, 0, 0, 0),
        "toto",
        "Toto entered at planned cost 1"
    );
    let ep_id = db.id("en-passant").unwrap();
    assert!(
        after_ep.state.players[0]
            .graveyard
            .iter()
            .any(|&c| c == ep_id),
        "En Passant resolved at planned cost 3"
    );
    assert!(
        !hand_has(&after_ep.state, 0, db.id("toto").unwrap()),
        "Toto did not return to hand"
    );
    assert!(
        !hand_has(&after_ep.state, 0, ep_id),
        "En Passant did not return to hand"
    );
    assert_eq!(
        after_ep.state.players[0].mana, 0,
        "no leftover after 4 prepaid"
    );
    let _ = ally;
}

/// Own Sandman in play, spell planned at the reduced price; priority enemy
/// destroys Sandman first. The spell still resolves.
#[test]
fn destroying_sandman_does_not_unafford_planned_spell() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 2;
    st.players[1].mana = 10;
    st.priority = 1;
    put_named(&db, &mut st, 0, 0, 0, "sandman");
    stun_blockers(&db, &mut st);
    let mp = into_hand(&mut st, 0, db.id("mind-palace").unwrap());
    let axe = into_hand(&mut st, 1, db.id("axe-throw").unwrap());
    let p0 = vec![play_spell(mp, vec![])];
    let p1 = vec![play_spell(axe, vec![Target::Char { p: 0, l: 0, s: 0 }])];
    let acc = game::resolve_round(&db, &mut st, [&p0, &p1]);
    assert_eq!(acc, [1, 1], "plans rejected");
    assert!(
        st.board[0][0][0].is_none(),
        "Sandman died to Axe Throw before the spell"
    );
    let mp_id = db.id("mind-palace").unwrap();
    assert!(
        st.players[0].graveyard.iter().any(|&c| c == mp_id),
        "Mind Palace still resolved at the Sandman-reduced planned price"
    );
    assert!(!hand_has(&st, 0, mp_id), "spell did not bounce for cost");
}

/// Sandman planned first, then a spell: the spell is priced on the planning
/// view, which does not put Sandman into play, so it costs the full printed
/// amount. Mana Battery leftover next round matches that.
#[test]
fn sandman_then_spell_in_same_plan_spell_pays_full_price() {
    let db = load_sets();
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-mana-battery");
    st.players[0].mana = 5;
    st.players[0].max_mana = 2;
    st.players[1].mana = 2;
    st.players[1].max_mana = 2;
    stun_blockers(&db, &mut st);
    let sand = into_hand(&mut st, 0, db.id("sandman").unwrap());
    let mp = into_hand(&mut st, 0, db.id("mind-palace").unwrap());
    let p0 = vec![play_unit(sand, 1, 0), play_spell(mp, vec![])];
    let acc = game::resolve_round(&db, &mut st, [&p0, &vec![]]);
    assert_eq!(acc, [2, 0], "plans rejected");
    assert_eq!(name_at(&db, &st, 0, 1, 0), "sandman");
    let mp_id = db.id("mind-palace").unwrap();
    assert!(
        st.players[0].graveyard.iter().any(|&c| c == mp_id),
        "Mind Palace resolved"
    );
    // Round 2: max_mana 3 + leftover 0 (paid 2+3, not 2+2).
    assert_eq!(
        st.players[0].mana, 3,
        "spell paid full 3; leftover 0 carries into round 2 as max_mana 3"
    );
}

/// A8: prepaid cost is refunded when the location has no empty space.
#[test]
fn a8_no_space_refunds_prepaid_cost() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 4;
    st.players[1].mana = 10;
    st.priority = 1;
    put_named(&db, &mut st, 0, 1, 0, "sherlock");
    put_named(&db, &mut st, 0, 0, 1, "musketeer");
    put_named(&db, &mut st, 0, 0, 2, "roo");
    stun(&mut st, 0, 0, 1);
    stun(&mut st, 0, 0, 2);
    stun_blockers(&db, &mut st);
    st.board[1][1][0] = None;
    let toto = into_hand(&mut st, 0, db.id("toto").unwrap());
    let bass = into_hand(&mut st, 1, db.id("bass-reeves").unwrap());
    let p0 = vec![play_unit(toto, 0, 0)];
    let p1 = vec![play_unit(bass, 1, 0)];
    let (acc, steps) = game::with_after_set_aside(occupy_loc0_s0_from_s1, || {
        game::resolve_round_steps(&db, &mut st, [&p0, &p1])
    });
    assert_eq!(acc, [1, 1], "plans rejected");
    let after_bass = steps
        .iter()
        .find(|s| s.label.contains("Bass Reeves"))
        .expect("Bass Reeves step");
    assert_eq!(
        after_bass.state.players[0].mana, 3,
        "Toto's planned 1 mana is already deducted at set-aside"
    );
    assert_eq!(
        name_at(&db, &st, 0, 0, 0),
        "musketeer",
        "Toto did not enter; s0 still the A8 occupant"
    );
    let after_toto = steps
        .iter()
        .find(|s| s.label.contains("Toto"))
        .expect("Toto step");
    assert!(
        after_toto.state.players[0]
            .hand
            .iter()
            .any(|h| h.uid == toto),
        "A8 returned Toto to hand"
    );
    assert_eq!(
        after_toto.state.players[0].mana, 4,
        "A8 refunds the prepaid price"
    );
    assert_eq!(
        power(&db, &after_toto.state, 0, 1, 0),
        2,
        "A8 return is not entersHand (Sherlock stays 2/2)"
    );
    assert_eq!(health(&db, &after_toto.state, 0, 1, 0), 2);
}
