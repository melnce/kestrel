//! Combat Attack-trigger timing. Pins the unwrap at `game.rs` combat when an
//! earlier Attack trigger removes (or dooms) the opposite attacker.

mod common;

use common::load_sets;
use kestrel_engine::card::Traits;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::state::*;

const CARDS: &str = r#"[
 {"id":"vanilla","name":"Vanilla","kind":"unit","cost":1,"power":1,"health":1,"alignment":"neutral"},
 {"id":"leg","name":"Leg","kind":"unit","legendary":true,"cost":9,"power":1,"health":1,"alignment":"neutral"},
 {"id":"assassin","name":"Assassin","kind":"unit","cost":1,"power":4,"health":5,"alignment":"neutral",
  "abilities":[{"on":{"event":"attack"},"printed":"When I attack, return the character across to its owner's hand.",
   "do":[{"op":"returnToHand","target":{"pick":"across","side":"enemy","of":"character"}}]}]},
 {"id":"destroyer","name":"Destroyer","kind":"unit","cost":1,"power":4,"health":5,"alignment":"neutral",
  "abilities":[{"on":{"event":"attack"},"printed":"When I attack, destroy the character across.",
   "do":[{"op":"destroy","target":{"pick":"across","side":"enemy","of":"character"}}]}]},
 {"id":"roarer","name":"Roarer","kind":"unit","cost":1,"power":1,"health":10,"alignment":"neutral",
  "abilities":[{"on":{"event":"attack"},"printed":"When I attack, draw a card.",
   "do":[{"op":"draw","count":1}]}]},
 {"id":"plain","name":"Plain","abilities":[]}
]"#;

fn db() -> CardDb {
    let mut db = CardDb::default();
    db.add_json(CARDS).unwrap();
    db.finish();
    db
}

fn board(db: &CardDb) -> State {
    let v = db.id("vanilla").unwrap();
    let leg = db.id("leg").unwrap();
    let deck: Vec<u16> = std::iter::once(leg)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    let plain = db.loc_id("plain").unwrap();
    let mut st = game::new_game(
        db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: vec![plain; 3],
            seed: 7,
        },
    );
    game::mulligan(db, &mut st, 0, 0);
    game::mulligan(db, &mut st, 1, 0);
    for p in 0..2 {
        st.players[p].hand.clear();
    }
    st.priority = 0;
    for l in st.locations.iter_mut() {
        l.id = plain;
        l.revealed = true;
    }
    st
}

fn put_named(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, name: &str) -> Uid {
    let id = db.id(name).expect(name);
    let c = db.card(id);
    let uid = st.alloc_uid();
    st.board[p][l][s] = Some(Unit {
        uid,
        card: id,
        owner: p as u8,
        power: c.power,
        health: c.health,
        damage: 0,
        traits: c.traits.clone(),
        moved_this_round: false,
        move_used: false,
        played_this_round: false,
        doomed: false,
        muted: false,
        eor_power: 0,
        eor_health: 0,
        eor_grant: Traits::default(),
    });
    uid
}

fn fight(db: &CardDb, st: &mut State) {
    game::resolve_round(db, st, [&vec![], &vec![]]);
}

/// Priority attacker's Attack trigger empties the opposite space (`returnToHand`).
/// Before the combat-loop skip, `st.board[p][l][s].as_ref().unwrap()` panics
/// when the second attacker fires. The bounced unit never strikes; the assassin
/// hits the now-empty lane's barrier (rulebook 7.1 / 7.4).
#[test]
fn attack_trigger_removing_opposite_does_not_panic() {
    let db = db();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "assassin");
    put_named(&db, &mut st, 1, 0, 0, "vanilla");
    fight(&db, &mut st);
    assert!(st.board[1][0][0].is_none(), "bounced unit is off the board");
    // `returnToHand` mints a new uid; round-end also draws one.
    assert_eq!(
        st.players[1].hand.len(),
        2,
        "vanilla returned to hand plus draw"
    );
    assert!(
        st.players[1]
            .hand
            .iter()
            .any(|h| h.card == db.id("vanilla").unwrap()),
        "vanilla returned to hand"
    );
    assert!(st.board[0][0][0].is_some(), "assassin still in its space");
    // Unblocked 4-power hit; round-end draw does not change barriers.
    assert_eq!(st.players[1].barriers[0].hp, 16);
    // Assassin took no return strike.
    assert_eq!(st.board[0][0][0].as_ref().unwrap().damage, 0);
}

/// `destroy` only sets `doomed`; the unit stays on the board until settle.
/// The doomed attacker must not fire its Attack trigger (draw) or strike.
#[test]
fn attack_trigger_dooming_opposite_skips_their_attack() {
    let db = db();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "destroyer");
    put_named(&db, &mut st, 1, 0, 0, "roarer");
    let deck_before = st.players[1].deck.len();
    fight(&db, &mut st);
    assert!(
        st.board[1][0][0].is_none(),
        "doomed roarer settled off the board"
    );
    assert!(st.board[0][0][0].is_some());
    // Round-end draws one. Roarer's Attack would draw a second.
    assert_eq!(st.players[1].hand.len(), 1, "roarer Attack must not fire");
    assert_eq!(st.players[1].deck.len(), deck_before - 1);
    assert_eq!(st.players[1].barriers[0].hp, 16);
    assert_eq!(st.board[0][0][0].as_ref().unwrap().damage, 0);
}

fn sets_board(db: &CardDb) -> State {
    let leg = db.id("king-arthur").unwrap();
    let v = db.id("musketeer").unwrap();
    let deck: Vec<u16> = std::iter::once(leg)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    let blank = db.loc_id("loc-the-well").unwrap();
    let mut st = game::new_game(
        db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: vec![blank; 3],
            seed: 7,
        },
    );
    game::mulligan(db, &mut st, 0, 0);
    game::mulligan(db, &mut st, 1, 0);
    for p in 0..2 {
        st.players[p].hand.clear();
    }
    for l in st.locations.iter_mut() {
        l.id = blank;
        l.revealed = true;
    }
    st
}

fn sets_loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
    let id = db.loc_id(name).unwrap();
    st.locations[l].id = id;
    st.locations[l].revealed = true;
}

fn hand_has_card(st: &State, p: usize, card: kestrel_engine::db::CardId) -> bool {
    st.players[p].hand.iter().any(|h| h.card == card)
}

fn assert_witch_piglet_simultaneous(db: &CardDb, priority: u8) {
    let mut st = sets_board(db);
    st.priority = priority;
    put_named(db, &mut st, 0, 1, 1, "piglet");
    put_named(db, &mut st, 1, 1, 1, "wicked-witch-of-the-west");
    let hand_before = st.players[1].hand.len();
    fight(db, &mut st);
    assert!(
        st.board[0][1][1].is_none(),
        "Piglet dies to the Witch's simultaneous hit (priority {priority})"
    );
    let witch = st
        .board[1][1][0]
        .as_ref()
        .expect("Witch moved left after surviving");
    assert_eq!(witch.damage, 2, "Witch took Piglet's 2 damage");
    assert_eq!(
        witch.card,
        db.id("wicked-witch-of-the-west").unwrap()
    );
    assert!(st.board[1][1][1].is_none());
    assert!(
        hand_has_card(&st, 1, db.id("flying-monkey").unwrap()),
        "Witch survivedDamage adds Flying Monkey"
    );
    assert!(
        st.players[1].hand.len() >= hand_before + 1,
        "hand gained Flying Monkey"
    );
}

/// A12: Witch snapshots her hit before Piglet's damage moves her; outcome must not depend on priority.
#[test]
fn wicked_witch_still_hits_when_her_survive_move_fires() {
    let db = load_sets();
    assert_witch_piglet_simultaneous(&db, 0);
    assert_witch_piglet_simultaneous(&db, 1);
}

#[test]
fn wicked_witch_colosseum_still_kills_piglet() {
    let db = load_sets();
    let mut st = sets_board(&db);
    sets_loc(&db, &mut st, 1, "loc-the-colosseum");
    put_named(&db, &mut st, 0, 1, 1, "piglet");
    put_named(&db, &mut st, 1, 1, 1, "wicked-witch-of-the-west");
    fight(&db, &mut st);
    assert!(
        st.board[0][1][1].is_none(),
        "Piglet dies even when Colosseum double-attacks the Witch"
    );
}

/// Double Attack fires Attack triggers before the second attack too. If that
/// trigger kills the attacker, the extra strike does not happen.
#[test]
fn double_attack_second_attack_trigger_can_cancel_the_extra_strike() {
    let cards = r#"[
 {"id":"vanilla","name":"Vanilla","kind":"unit","cost":1,"power":1,"health":1,"alignment":"neutral"},
 {"id":"leg","name":"Leg","kind":"unit","legendary":true,"cost":9,"power":1,"health":1,"alignment":"neutral"},
 {"id":"bomber","name":"Bomber","kind":"unit","cost":1,"power":3,"health":5,"alignment":"neutral",
  "traits":{"doubleAttack":true},
  "abilities":[{"on":{"event":"attack"},"printed":"When I attack, deal 3 damage to myself.",
   "do":[{"op":"damage","target":{"pick":"self"},"amount":3}]}]},
 {"id":"plain","name":"Plain","abilities":[]}
]"#;
    let mut db = CardDb::default();
    db.add_json(cards).unwrap();
    db.finish();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "bomber");
    fight(&db, &mut st);
    assert!(
        st.board[0][0][0].is_none(),
        "second Attack trigger kills the bomber"
    );
    assert_eq!(
        st.players[1].barriers[0].hp, 17,
        "only the first 3-power hit lands; the extra strike is cancelled"
    );
}
