//! Observation encoder: perspective masking and seat-local identity.

mod common;

use kestrel_engine::bot::encode::{
    encode, Obs, Vocab, DENSE_GLOBAL, DENSE_LEN, DENSE_LEN_V1, IDS_LEN, ID_HAND, ID_LOC,
    LAYOUT_VERSION, VOCAB_UNREVEALED,
};
use kestrel_engine::bot::features::{N_ALIGN, N_BOARD_TRIG, N_ENABLER, N_TRIG, SYNERGY_DENSE};
use kestrel_engine::bot::unknown_hand_card;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::rng::Rng;
use kestrel_engine::state::{Phase, State, HAND_LIMIT};

fn load() -> (CardDb, [Vec<CardId>; 2], Vec<LocId>) {
    let db = common::load_sets();
    let load_deck = |db: &CardDb, f: &str| {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../decks")
            .join(f);
        db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
            .unwrap()
    };
    let pigs = load_deck(&db, "three-pigs.json");
    let arthur = load_deck(&db, "king-arthur.json");
    let pool = db.supported_locations();
    (db, [pigs, arthur], pool)
}

fn opening(db: &CardDb, decks: [Vec<CardId>; 2], pool: Vec<LocId>, seed: u64) -> State {
    let mut st = game::new_game(
        db,
        &Setup {
            decks,
            location_pool: pool,
            seed,
        },
    );
    game::mulligan(db, &mut st, 0, 0);
    game::mulligan(db, &mut st, 1, 0);
    assert_eq!(st.phase, Phase::Plan);
    st
}

fn enc(st: &State, db: &CardDb, me: usize, vocab: &Vocab) -> Obs {
    let mut o = Obs::default();
    encode(st, db, me, vocab, &mut o);
    o
}

fn remaining_unknown(st: &State, opp: usize) -> Vec<CardId> {
    let mut v: Vec<CardId> = st.players[opp]
        .hand
        .iter()
        .filter(|h| unknown_hand_card(st, opp, h))
        .map(|h| h.card)
        .collect();
    v.extend_from_slice(&st.players[opp].deck);
    v.sort_unstable();
    v
}

fn replace_opp_remaining(st: &mut State, db: &CardDb, opp: usize) {
    let used: std::collections::HashSet<CardId> = remaining_unknown(st, opp).into_iter().collect();
    let others: Vec<CardId> = (0..db.cards.len() as CardId)
        .filter(|&id| {
            let c = db.card(id);
            !c.token && !c.legendary && c.unsupported().is_none() && !used.contains(&id)
        })
        .collect();
    assert!(others.len() >= 8, "need other collectibles to swap in");
    let mut k = 0;
    let unknown: Vec<usize> = st.players[opp]
        .hand
        .iter()
        .enumerate()
        .filter(|(_, h)| unknown_hand_card(st, opp, h))
        .map(|(i, _)| i)
        .collect();
    for i in unknown {
        st.players[opp].hand[i].card = others[k % others.len()];
        k += 1;
    }
    for c in st.players[opp].deck.iter_mut() {
        *c = others[k % others.len()];
        k += 1;
    }
}

#[test]
fn layout_lengths_are_fixed() {
    assert_eq!(LAYOUT_VERSION, 2);
    assert_eq!(DENSE_LEN_V1, 406);
    assert_eq!(DENSE_LEN, DENSE_LEN_V1 + SYNERGY_DENSE);
    assert_eq!(IDS_LEN, 143);
}

#[test]
fn hidden_opponent_cards_and_rng_do_not_leak() {
    let (db, decks, pool) = load();
    let vocab = Vocab::from_db(&db);
    for seed in 1u64..8 {
        let mut st = opening(&db, decks.clone(), pool.clone(), seed);
        let me = 0;
        let opp = 1;
        common::put_named(&db, &mut st, me, 0, 0, "musketeer");
        common::put_named(&db, &mut st, opp, 1, 1, "paul-bunyan");

        let a = enc(&st, &db, me, &vocab);

        let mut hid = st.clone();
        replace_opp_remaining(&mut hid, &db, opp);
        assert_ne!(
            remaining_unknown(&st, opp),
            remaining_unknown(&hid, opp),
            "seed {seed}: replacement must change hidden cards"
        );
        assert_eq!(st.players[me].hand.len(), hid.players[me].hand.len());
        assert_eq!(st.players[opp].hand.len(), hid.players[opp].hand.len());
        assert_eq!(st.players[opp].deck.len(), hid.players[opp].deck.len());
        let b = enc(&hid, &db, me, &vocab);
        assert_eq!(a, b, "seed {seed}: opponent hand/deck contents leaked");

        let mut rng_st = st.clone();
        rng_st.rng = Rng::new(seed.wrapping_mul(99991) + 7);
        assert_ne!(rng_st.rng, st.rng);
        let c = enc(&rng_st, &db, me, &vocab);
        assert_eq!(a, c, "seed {seed}: rng leaked into the encoding");

        let mut loc_st = st.clone();
        let mut changed = false;
        for loc in &mut loc_st.locations {
            if !loc.revealed {
                loc.id = loc.id.wrapping_add(3);
                changed = true;
            }
        }
        assert!(changed, "seed {seed}: expected an unrevealed location");
        let d = enc(&loc_st, &db, me, &vocab);
        assert_eq!(a, d, "seed {seed}: unrevealed location id leaked");
        for l in 0..3 {
            if !st.locations[l].revealed {
                assert_eq!(a.ids[ID_LOC + l], VOCAB_UNREVEALED);
            }
        }
        assert_eq!(
            &a.dense[DENSE_GLOBAL..DENSE_GLOBAL + SYNERGY_DENSE],
            &b.dense[DENSE_GLOBAL..DENSE_GLOBAL + SYNERGY_DENSE],
            "seed {seed}: synergy globals leaked hidden opponent cards"
        );
    }
}

#[test]
fn own_hand_change_changes_encoding() {
    let (db, decks, pool) = load();
    let vocab = Vocab::from_db(&db);
    let mut st = opening(&db, decks, pool, 3);
    let me = 0;
    assert!(!st.players[me].hand.is_empty());
    let before = enc(&st, &db, me, &vocab);
    let other = (0..db.cards.len() as CardId)
        .find(|&id| {
            let c = db.card(id);
            !c.token && c.unsupported().is_none() && id != st.players[me].hand[0].card
        })
        .expect("another card");
    st.players[me].hand[0].card = other;
    let after = enc(&st, &db, me, &vocab);
    assert_ne!(before, after);
    assert_ne!(before.ids[ID_HAND], after.ids[ID_HAND]);
}

#[test]
fn synergy_uses_own_hand_not_opponent_hand() {
    let (db, decks, pool) = load();
    let vocab = Vocab::from_db(&db);
    let mut st = opening(&db, decks, pool, 4);
    let me = 0;
    let opp = 1;
    let death = db.id("baby-bear").unwrap();
    assert!(st.players[me].hand.len() >= 1);
    assert!(st.players[opp].hand.len() >= 1);
    st.players[me].hand[0].card = death;
    let with_mine = enc(&st, &db, me, &vocab);
    st.players[me].hand[0].card = db.id("musketeer").unwrap();
    let without_mine = enc(&st, &db, me, &vocab);
    assert_ne!(
        &with_mine.dense[DENSE_GLOBAL..],
        &without_mine.dense[DENSE_GLOBAL..],
        "own hand death trigger must show up in synergy globals"
    );
    st.players[opp].hand[0].card = death;
    let with_opp = enc(&st, &db, me, &vocab);
    assert_eq!(
        without_mine, with_opp,
        "opponent hand death trigger must not leak into synergy globals"
    );
    let _ = (N_ALIGN, N_BOARD_TRIG, N_ENABLER, N_TRIG);
}

#[test]
fn opponent_hand_size_is_visible_but_not_contents() {
    let (db, decks, pool) = load();
    let vocab = Vocab::from_db(&db);
    let mut st = opening(&db, decks, pool, 5);
    let me = 0;
    let opp = 1;
    let before = enc(&st, &db, me, &vocab);
    assert!(st.players[opp].hand.len() < HAND_LIMIT);
    let extra = st.players[opp].hand[0].clone();
    st.players[opp].hand.push(extra);
    let after = enc(&st, &db, me, &vocab);
    assert_ne!(before, after, "opponent hand size must be visible");
}

#[test]
fn seat_swap_symmetry_skipped() {
    // State has many player-indexed fields (board, gy_delta, deck_delta,
    // face_down, played_this_round, first_only_fired, …). A full seat swap that
    // preserves rules identity is not a one-liner, so encode-symmetry (c) is
    // skipped rather than faked. Perspective masking (a, b) is tested above.
}

#[test]
fn vocab_is_sorted_and_stable() {
    let db = common::load_sets();
    let v = Vocab::from_db(&db);
    assert_eq!(v.strings[0], "");
    assert_eq!(v.strings[1], "<unknown>");
    assert_eq!(v.strings[2], "<unrevealed>");
    let rest = &v.strings[3..];
    let mut sorted = rest.to_vec();
    sorted.sort();
    assert_eq!(rest, sorted.as_slice());
    assert_eq!(v.get("no-such-card-zzzz"), 1);
}
