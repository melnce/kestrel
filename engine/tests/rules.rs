//! Rule tests on hand-built boards. Each names the rulebook section it pins.

use kestrel_engine::card::Traits;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::{Play, Target};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::*;

const CARDS: &str = r#"[
 {"id":"vanilla","name":"Vanilla","kind":"unit","cost":1,"power":1,"health":1,"alignment":"neutral"},
 {"id":"leg","name":"Leg","kind":"unit","legendary":true,"cost":9,"power":1,"health":1,"alignment":"neutral"},
 {"id":"bolt","name":"Bolt","kind":"spell","cost":1,"alignment":"neutral",
  "spell":{"printed":"Deal 3 damage to an enemy character.","do":[{"op":"damage","target":{"pick":"chosen","side":"enemy","of":"character"},"amount":3}]}},
 {"id":"broken-gate","name":"Broken Gate","abilities":[{"static":{"mod":"barrierRespawn","health":10},"printed":"x"}]},
 {"id":"mana-battery","name":"Mana Battery","abilities":[{"static":{"mod":"keepMana"},"printed":"x"}]},
 {"id":"plain","name":"Plain","abilities":[]}
]"#;

fn db() -> CardDb {
    let mut db = CardDb::default();
    db.add_json(CARDS).unwrap();
    db.finish();
    db
}

/// Round 1, planning, empty hands and boards, priority to player 0, all
/// locations plain and revealed, 20 cards left in each deck.
fn board(db: &CardDb) -> State {
    let v = db.id("vanilla").unwrap();
    let leg = db.id("leg").unwrap();
    let deck: Vec<u16> = std::iter::once(leg).chain(std::iter::repeat(v).take(24)).collect();
    let plain = db.loc_id("plain").unwrap();
    let mut st = game::new_game(db, &Setup { decks: [deck.clone(), deck], location_pool: vec![plain; 3], seed: 7 });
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

fn put(st: &mut State, p: usize, l: usize, s: usize, power: i32, health: i32, traits: Traits) -> Uid {
    let uid = st.alloc_uid();
    st.board[p][l][s] = Some(Unit {
        uid,
        card: 0,
        owner: p as u8,
        power,
        health,
        damage: 0,
        traits,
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

fn t() -> Traits {
    Traits::default()
}

fn fight(db: &CardDb, st: &mut State) {
    game::resolve_round(db, st, [&vec![], &vec![]]);
}

fn hp(st: &State, p: usize, l: usize) -> i32 {
    st.players[p].barriers[l].hp
}

#[test]
fn unblocked_hits_barrier_and_breaking_hit_overflow_is_lost() {
    // 3.2-3.4: respawn at 40 at once; excess of the breaking hit is lost.
    let db = db();
    let mut st = board(&db);
    put(&mut st, 0, 0, 0, 25, 5, t());
    fight(&db, &mut st);
    assert_eq!(st.players[1].destroyed, 1);
    assert_eq!(hp(&st, 1, 0), 40);
    assert!(st.outcome.is_none());
}

/// 4.2 / A5 (owner 2026-12-20): replacements are drawn before the swapped
/// cards go back, so a mulliganed card can never be redrawn.
#[test]
fn mulligan_never_redraws_swapped_cards() {
    let db = db();
    let v = db.id("vanilla").unwrap();
    let leg = db.id("leg").unwrap();
    let bolt = db.id("bolt").unwrap();
    let deck: Vec<u16> = std::iter::once(leg).chain(std::iter::repeat(v).take(24)).collect();
    let plain = db.loc_id("plain").unwrap();
    for seed in 0..64 {
        let mut st = game::new_game(&db, &Setup { decks: [deck.clone(), deck.clone()], location_pool: vec![plain; 3], seed });
        // Hand: 4 Bolts. Deck: 4 Vanillas. Swap all four.
        for h in st.players[0].hand.iter_mut() {
            h.card = bolt;
        }
        st.players[0].deck = vec![v; 4];
        st.deck_delta[0] = vec![(0, 0); 4];
        st.deck_muted[0] = vec![false; 4];
        game::mulligan(&db, &mut st, 0, 0b1111);
        let hand: Vec<u16> = st.players[0].hand.iter().map(|h| h.card).collect();
        assert_eq!(hand, vec![v; 4], "seed {seed}: a swapped Bolt came back");
        let mut d = st.players[0].deck.clone();
        d.sort();
        assert_eq!(d, vec![bolt; 4], "seed {seed}: swapped cards must be back in the deck");
        assert_eq!(st.deck_delta[0].len(), 4);
        assert_eq!(st.deck_muted[0].len(), 4);
    }
}

#[test]
fn two_barriers_win_and_respawned_barrier_counts() {
    let db = db();
    let mut st = board(&db);
    put(&mut st, 0, 0, 0, 20, 5, t());
    put(&mut st, 0, 1, 0, 20, 5, t());
    fight(&db, &mut st);
    assert_eq!(st.outcome, Some(Outcome::Win(0)));
    assert_eq!(st.phase, Phase::Over);

    // Same lane: 20, then the respawned 40.
    let mut st = board(&db);
    st.players[1].barriers[2] = Barrier { hp: 5, max: 40, respawned: true, shield: false };
    st.players[1].destroyed = 1;
    put(&mut st, 0, 2, 1, 5, 5, t());
    fight(&db, &mut st);
    assert_eq!(st.outcome, Some(Outcome::Win(0)));
}

#[test]
fn losing_barrier_stays_broken_and_does_not_respawn() {
    // 3.4: the destruction that loses the game does not respawn the barrier;
    // it stays at 0 HP (excess lost) and later hits do not touch it.
    let db = db();
    let mut st = board(&db);
    st.players[1].barriers[2] = Barrier { hp: 5, max: 40, respawned: true, shield: false };
    st.players[1].destroyed = 1;
    put(&mut st, 0, 2, 1, 12, 5, t());
    put(&mut st, 0, 2, 2, 9, 5, t());
    fight(&db, &mut st);
    assert_eq!(st.outcome, Some(Outcome::Win(0)));
    assert_eq!(st.players[1].destroyed, 2);
    assert_eq!(st.players[1].barriers[2], Barrier { hp: 0, max: 40, respawned: true, shield: false });

    // Second original barrier in another lane: also no respawn.
    let mut st = board(&db);
    put(&mut st, 0, 0, 0, 20, 5, t());
    put(&mut st, 0, 1, 0, 27, 5, t());
    fight(&db, &mut st);
    assert_eq!(st.outcome, Some(Outcome::Win(0)));
    assert_eq!(st.players[1].destroyed, 2);
    let broken: Vec<_> = (0..2).map(|l| hp(&st, 1, l)).collect();
    assert!(broken.contains(&0) && broken.contains(&40), "{broken:?}");
}

#[test]
fn simultaneous_second_destruction_is_a_draw() {
    // A3
    let db = db();
    let mut st = board(&db);
    for p in 0..2 {
        st.players[p].destroyed = 1;
        st.players[p].barriers[0].hp = 1;
    }
    // Facing tramplers: both excess hits land in the same wave.
    put(&mut st, 0, 0, 0, 3, 1, Traits { trample: true, ..t() });
    put(&mut st, 1, 0, 0, 3, 1, Traits { trample: true, ..t() });
    fight(&db, &mut st);
    assert_eq!(st.outcome, Some(Outcome::Draw));
}

#[test]
fn broken_gate_respawns_at_10() {
    let db = db();
    let mut st = board(&db);
    st.locations[1].id = db.loc_id("broken-gate").unwrap();
    put(&mut st, 0, 1, 0, 30, 5, t());
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 1), 10);
}

#[test]
fn blocker_absorbs_the_whole_hit() {
    let db = db();
    let mut st = board(&db);
    put(&mut st, 0, 0, 0, 10, 10, t());
    put(&mut st, 1, 0, 0, 1, 1, t());
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 20);
    assert!(st.board[1][0][0].is_none());
    assert_eq!(st.board[0][0][0].as_ref().unwrap().damage, 1);
}

#[test]
fn trample_sends_the_excess() {
    let db = db();
    let mut st = board(&db);
    put(&mut st, 0, 0, 0, 5, 10, Traits { trample: true, ..t() });
    put(&mut st, 1, 0, 0, 0, 2, t());
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 17);
}

#[test]
fn snipe_blocked_and_unblocked() {
    // Blocked: N to the barrier, power into the blocker.
    let db = db();
    let mut st = board(&db);
    put(&mut st, 0, 0, 0, 5, 10, Traits { snipe: Some(2), ..t() });
    put(&mut st, 1, 0, 0, 0, 10, t());
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 18);
    assert_eq!(st.board[1][0][0].as_ref().unwrap().damage, 5);

    // Unblocked: snipe hit, then the power hit, as separate hits. The snipe
    // breaks a 1 HP barrier; the power hit lands on the respawned 40.
    let mut st = board(&db);
    st.players[1].barriers[0].hp = 1;
    put(&mut st, 0, 0, 0, 5, 10, Traits { snipe: Some(2), ..t() });
    fight(&db, &mut st);
    assert_eq!(st.players[1].destroyed, 1);
    assert_eq!(hp(&st, 1, 0), 35);
}

#[test]
fn defender_intercepts_and_stunned_defender_does_not() {
    let db = db();
    let mut st = board(&db);
    put(&mut st, 0, 0, 2, 3, 5, t());
    let d = put(&mut st, 1, 0, 0, 0, 10, Traits { defender: true, ..t() });
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 20);
    let (p, l, s) = st.find_uid(d).unwrap();
    assert_eq!(st.board[p][l][s].as_ref().unwrap().damage, 3);

    let mut st = board(&db);
    put(&mut st, 0, 0, 2, 3, 5, t());
    put(&mut st, 1, 0, 0, 0, 10, Traits { defender: true, stun: true, ..t() });
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 17);
}

#[test]
fn first_strike_kills_before_the_return_hit() {
    let db = db();
    let mut st = board(&db);
    put(&mut st, 0, 0, 0, 3, 3, Traits { first_strike: true, ..t() });
    put(&mut st, 1, 0, 0, 3, 3, t());
    fight(&db, &mut st);
    assert_eq!(st.board[0][0][0].as_ref().unwrap().damage, 0);
    assert!(st.board[1][0][0].is_none());

    // Without it both die (A12).
    let mut st = board(&db);
    put(&mut st, 0, 0, 0, 3, 3, t());
    put(&mut st, 1, 0, 0, 3, 3, t());
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none() && st.board[1][0][0].is_none());
}

#[test]
fn shield_and_deathtouch() {
    let db = db();
    let mut st = board(&db);
    put(&mut st, 0, 0, 0, 3, 3, Traits { shield: true, ..t() });
    put(&mut st, 1, 0, 0, 1, 10, Traits { deathtouch: true, ..t() });
    fight(&db, &mut st);
    // Shield ate the deathtouch hit; the 10-health unit took 3.
    let a = st.board[0][0][0].as_ref().unwrap();
    assert!(!a.traits.shield && a.damage == 0);
    assert_eq!(st.board[1][0][0].as_ref().unwrap().damage, 3);
    // Next round deathtouch kills.
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none());
}

#[test]
fn damage_persists_between_rounds() {
    let db = db();
    let mut st = board(&db);
    put(&mut st, 0, 0, 0, 2, 5, t());
    put(&mut st, 1, 0, 0, 2, 5, t());
    fight(&db, &mut st);
    fight(&db, &mut st);
    assert_eq!(st.board[0][0][0].as_ref().unwrap().damage, 4);
}

#[test]
fn fatigue_escalates() {
    let db = db();
    let mut st = board(&db);
    st.players[1].deck.clear();
    fight(&db, &mut st); // draw for round 2: fatigue 1
    assert_eq!([hp(&st, 1, 0), hp(&st, 1, 1), hp(&st, 1, 2)], [19, 19, 19]);
    fight(&db, &mut st); // fatigue 2
    assert_eq!([hp(&st, 1, 0), hp(&st, 1, 1), hp(&st, 1, 2)], [17, 17, 17]);
    assert_eq!(hp(&st, 0, 0), 20);
}

#[test]
fn full_hand_burns_the_draw() {
    let db = db();
    let mut st = board(&db);
    let v = db.id("vanilla").unwrap();
    for _ in 0..HAND_LIMIT {
        let uid = st.alloc_uid();
        st.players[0].hand.push(HandCard { uid, card: v, cost_delta: 0, temporary: false, discard_before_combat: None, muted: false, paid_cost: 0 });
    }
    let deck = st.players[0].deck.len();
    fight(&db, &mut st);
    assert_eq!(st.players[0].hand.len(), HAND_LIMIT);
    assert_eq!(st.players[0].deck.len(), deck - 1);
    assert!(st.players[0].graveyard.is_empty());
}

#[test]
fn mana_curve_and_battery() {
    let db = db();
    let mut st = board(&db);
    assert_eq!(st.players[0].mana, 2);
    fight(&db, &mut st);
    assert_eq!(st.players[0].mana, 3);
    // Unspent mana is lost without the Battery...
    fight(&db, &mut st);
    assert_eq!(st.players[0].mana, 4);
    // ...and kept once it is revealed.
    st.locations[2].id = db.loc_id("mana-battery").unwrap();
    fight(&db, &mut st);
    assert_eq!(st.players[0].mana, 4 + 5);
    st.locations[2].revealed = false;
    st.players[0].max_mana = 9;
    fight(&db, &mut st);
    assert_eq!(st.players[0].mana, 10);
}

#[test]
fn priority_alternates_and_priority_plays_resolve_first() {
    let db = db();
    let mut st = board(&db);
    let bolt = db.id("bolt").unwrap();
    let v = db.id("vanilla").unwrap();
    // Player 0 (priority) bolts space (0,0) of player 1; player 1 plays a unit there.
    // Player 0's bolt resolves first and finds the space empty: it fizzles.
    let b = st.alloc_uid();
    st.players[0].hand.push(HandCard { uid: b, card: bolt, cost_delta: 0, temporary: false, discard_before_combat: None, muted: false, paid_cost: 0 });
    let u = st.alloc_uid();
    st.players[1].hand.push(HandCard { uid: u, card: v, cost_delta: 0, temporary: false, discard_before_combat: None, muted: false, paid_cost: 0 });
    let x = put(&mut st, 1, 2, 2, 0, 5, t());
    // Bolt can only be planned at a character present now: target the one at (2,2).
    let p0 = vec![Play::Spell { hand: b, targets: vec![Target::Char { p: 1, l: 2, s: 2 }], choices: vec![] }];
    let p1 = vec![Play::Unit { hand: u, l: 0, s: 0, targets: vec![], choices: vec![] }];
    let acc = game::resolve_round(&db, &mut st, [&p0, &p1]);
    assert_eq!(acc, [1, 1]);
    let (p, l, s) = st.find_uid(x).unwrap();
    assert_eq!(st.board[p][l][s].as_ref().unwrap().damage, 3);
    assert!(st.board[1][0][0].is_some());
    assert_eq!(st.priority, 1);
    fight(&db, &mut st);
    assert_eq!(st.priority, 0);
}

#[test]
fn illegal_plays_are_cut() {
    let db = db();
    let mut st = board(&db);
    let bolt = db.id("bolt").unwrap();
    let b = st.alloc_uid();
    st.players[0].hand.push(HandCard { uid: b, card: bolt, cost_delta: 0, temporary: false, discard_before_combat: None, muted: false, paid_cost: 0 });
    // No enemy character: the bolt has no target and is illegal.
    let p0 = vec![Play::Spell { hand: b, targets: vec![Target::Char { p: 1, l: 0, s: 0 }], choices: vec![] }];
    let acc = game::resolve_round(&db, &mut st, [&p0, &vec![]]);
    assert_eq!(acc, [0, 0]);
    assert_eq!(st.players[0].hand.len(), 2); // bolt kept, plus the round-2 draw
}

#[test]
fn games_are_deterministic_and_snapshots_round_trip() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
    let db = CardDb::load_dir(&dir).unwrap();
    let deck = |f: &str| {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../decks").join(f);
        db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap()
    };
    let (a, b) = (deck("three-pigs.json"), deck("king-arthur.json"));
    let bad: Vec<_> = a
        .iter()
        .chain(b.iter())
        .filter_map(|id| db.unsupported.get(id).map(|why| (*id, why.clone())))
        .collect();
    assert!(bad.is_empty(), "{:?}", bad);
    let pool = db.supported_locations();
    for seed in 0..200 {
        let (s1, r1) = random_game(&db, [a.clone(), b.clone()], pool.clone(), seed, 200, None);
        let (s2, _) = random_game(&db, [a.clone(), b.clone()], pool.clone(), seed, 200, None);
        assert_eq!(s1, s2);
        assert!(r1.outcome.is_some(), "seed {seed} hit the round cap");
        let mut back = snapshot::load(&db, &snapshot::save(&db, &s1)).unwrap();
        back.known_hand = s1.known_hand.clone();
        back.known_deck = s1.known_deck.clone();
        assert_eq!(back, s1);
    }
}
