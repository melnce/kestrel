//! Tokens returned from play go to their owner's hand, same path as non-tokens.
//! Owner report 2026-12-22 on Ballroom: "didnt put it into our hands. it destroyed them".

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self};
use kestrel_engine::plan::{self, Play, Target};
use kestrel_engine::state::*;

fn setup_loc(db: &CardDb, l: usize, name: &str) -> State {
    let mut st = board(db);
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    for p in 0..2 {
        st.players[p].mana = 10;
    }
    st
}

fn play_unit(hand: Uid, l: u8, s: u8) -> Play {
    Play::Unit { hand, l, s, targets: vec![], choices: vec![] }
}

fn play_spell(hand: Uid, targets: Vec<Target>) -> Play {
    Play::Spell { hand, targets, choices: vec![] }
}

fn cid(db: &CardDb, name: &str) -> kestrel_engine::db::CardId {
    db.id(name).expect(name)
}

fn stun(st: &mut State, p: usize, l: usize, s: usize) {
    st.board[p][l][s].as_mut().unwrap().traits.stun = true;
}

fn hand_card<'a>(st: &'a State, p: usize, card: kestrel_engine::db::CardId) -> &'a HandCard {
    st.players[p].hand.iter().find(|h| h.card == card).expect("card in hand")
}

fn hand_delta(st: &State, uid: Uid) -> (i32, i32) {
    st.hand_deltas
        .iter()
        .find(|(u, _, _)| *u == uid)
        .map(|(_, p, h)| (*p, *h))
        .unwrap_or((0, 0))
}

fn known_has(st: &State, p: usize, uid: Uid, card: kestrel_engine::db::CardId) -> bool {
    st.known_hand[p].iter().any(|&(u, c)| u == uid && c == card)
}

/// 1. Ballroom via full `resolve_round`: stunned zombie (P0) and little-pig (P1)
/// both leave the board and enter their owners' hands as `known_hand`.
#[test]
fn ballroom_returns_stunned_tokens_to_owners_hands() {
    let db = load_sets();
    let mut st = setup_loc(&db, 0, "loc-ballroom");
    put_named(&db, &mut st, 0, 0, 0, "zombie");
    put_named(&db, &mut st, 1, 0, 0, "little-pig");
    stun(&mut st, 0, 0, 0);
    stun(&mut st, 1, 0, 0);
    game::resolve_round(&db, &mut st, [&vec![], &vec![]]);

    assert!(st.board[0][0][0].is_none(), "zombie space empty");
    assert!(st.board[1][0][0].is_none(), "little-pig space empty");
    let z = cid(&db, "zombie");
    let pig = cid(&db, "little-pig");
    let zh = hand_card(&st, 0, z);
    let ph = hand_card(&st, 1, pig);
    assert!(known_has(&st, 0, zh.uid, z), "zombie in known_hand 0");
    assert!(known_has(&st, 1, ph.uid, pig), "little-pig in known_hand 1");
}

/// 2. A power/health-buffed token keeps the same hand_deltas a buffed non-token gets.
#[test]
fn buffed_token_keeps_same_hand_deltas_as_nontoken() {
    let db = load_sets();
    let mut st = setup_loc(&db, 0, "loc-ballroom");
    put_named(&db, &mut st, 0, 0, 0, "zombie");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    {
        let u = st.board[0][0][0].as_mut().unwrap();
        u.power = db.card(u.card).power + 3;
        u.health = db.card(u.card).health + 2;
    }
    {
        let u = st.board[1][0][0].as_mut().unwrap();
        u.power = db.card(u.card).power + 3;
        u.health = db.card(u.card).health + 2;
    }
    stun(&mut st, 0, 0, 0);
    stun(&mut st, 1, 0, 0);
    game::resolve_round(&db, &mut st, [&vec![], &vec![]]);

    let z = hand_card(&st, 0, cid(&db, "zombie"));
    let m = hand_card(&st, 1, cid(&db, "musketeer"));
    assert_eq!(hand_delta(&st, z.uid), (3, 2), "token deltas");
    assert_eq!(hand_delta(&st, m.uid), (3, 2), "non-token deltas");
    assert_eq!(
        hand_delta(&st, z.uid),
        hand_delta(&st, m.uid),
        "same path as buffed non-token"
    );
}

/// 3. Next round, the returned zombie can be planned and played for cost 1.
#[test]
fn returned_zombie_replays_for_printed_cost() {
    let db = load_sets();
    let mut st = setup_loc(&db, 0, "loc-ballroom");
    put_named(&db, &mut st, 0, 0, 0, "zombie");
    stun(&mut st, 0, 0, 0);
    game::resolve_round(&db, &mut st, [&vec![], &vec![]]);

    let z = cid(&db, "zombie");
    let zh = hand_card(&st, 0, z).clone();
    assert_eq!(game::card_cost(&st, &db, 0, &zh), 1, "printed cost 1");
    st.players[0].mana = 1;
    let plan = vec![play_unit(zh.uid, 1, 0)];
    assert_eq!(plan::validate(&st, &db, 0, &plan), Ok(()), "legal at mana 1");
    let acc = game::resolve_round(&db, &mut st, [&plan, &vec![]]);
    assert_eq!(acc, [1, 0], "play accepted");
    assert_eq!(unit(&st, 0, 1, 0).card, z, "zombie entered the board");
}

/// 4. Hand of 10: the returned token vanishes; hand stays 10; graveyard unchanged.
#[test]
fn full_hand_returned_token_vanishes_no_gy() {
    let db = load_sets();
    let mut st = setup_loc(&db, 0, "loc-ballroom");
    put_named(&db, &mut st, 0, 0, 0, "zombie");
    stun(&mut st, 0, 0, 0);
    let musk = cid(&db, "musketeer");
    for _ in 0..HAND_LIMIT {
        into_hand(&mut st, 0, musk);
    }
    assert_eq!(st.players[0].hand.len(), HAND_LIMIT);
    let gy0 = st.players[0].graveyard.clone();
    let gy1 = st.players[1].graveyard.clone();
    game::resolve_round(&db, &mut st, [&vec![], &vec![]]);

    assert!(st.board[0][0][0].is_none());
    assert_eq!(st.players[0].hand.len(), HAND_LIMIT, "hand stays 10");
    assert!(
        !st.players[0].hand.iter().any(|h| h.card == cid(&db, "zombie")),
        "returned token vanished into a full hand"
    );
    assert_eq!(st.players[0].graveyard, gy0, "own graveyard unchanged");
    assert_eq!(st.players[1].graveyard, gy1, "opp graveyard unchanged");
}

/// 5. Glass Slipper on an ally little-pig with an enemy zombie across: both in hands.
#[test]
fn glass_slipper_returns_token_pair_to_owners_hands() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "little-pig");
    put_named(&db, &mut st, 1, 0, 0, "zombie");
    let slip = into_hand(&mut st, 0, cid(&db, "glass-slipper"));
    game::resolve_round(
        &db,
        &mut st,
        [&vec![play_spell(slip, vec![Target::Char { p: 0, l: 0, s: 0 }])], &vec![]],
    );
    assert!(st.board[0][0][0].is_none());
    assert!(st.board[1][0][0].is_none());
    assert!(
        st.players[0].hand.iter().any(|h| h.card == cid(&db, "little-pig")),
        "ally little-pig in owner hand"
    );
    assert!(
        st.players[1].hand.iter().any(|h| h.card == cid(&db, "zombie")),
        "enemy zombie in owner hand"
    );
}

/// 6. Sherlock on board gets +1/+1 when a token returns to his owner's hand.
#[test]
fn sherlock_buffs_when_token_returns_to_owners_hand() {
    let db = load_sets();
    let mut st = setup_loc(&db, 0, "loc-ballroom");
    put_named(&db, &mut st, 0, 0, 0, "zombie");
    put_named(&db, &mut st, 0, 1, 0, "sherlock");
    stun(&mut st, 0, 0, 0);
    // Empty deck so the next-round draw is fatigue, not an extra entersHand.
    st.players[0].deck.clear();
    st.deck_delta[0].clear();
    game::resolve_round(&db, &mut st, [&vec![], &vec![]]);

    assert!(st.board[0][0][0].is_none(), "zombie returned");
    assert_eq!(power(&db, &st, 0, 1, 0), 3, "Sherlock +1 power from token entersHand");
    assert_eq!(health(&db, &st, 0, 1, 0), 3, "Sherlock +1 health from token entersHand");
}

/// 7. A returned token that is replayed and then dies is not in the graveyard.
#[test]
fn replayed_token_death_skips_graveyard() {
    let db = load_sets();
    let mut st = setup_loc(&db, 0, "loc-ballroom");
    put_named(&db, &mut st, 0, 0, 0, "zombie");
    stun(&mut st, 0, 0, 0);
    game::resolve_round(&db, &mut st, [&vec![], &vec![]]);

    let z = cid(&db, "zombie");
    let zh = hand_card(&st, 0, z).uid;
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    game::resolve_round(&db, &mut st, [&vec![play_unit(zh, 1, 0)], &vec![]]);

    assert!(st.board[0][1][0].is_none(), "zombie died to Paul Bunyan");
    assert!(
        !st.players[0].graveyard.iter().any(|&c| c == z),
        "dead token is not in owner's graveyard"
    );
    assert!(
        !st.players[1].graveyard.iter().any(|&c| c == z),
        "dead token is not in opponent's graveyard"
    );
}
