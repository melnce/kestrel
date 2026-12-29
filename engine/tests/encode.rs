//! Observation encoder: perspective masking and seat-local identity.

mod common;

use kestrel_engine::bot::encode::{
    encode, encode_layout, encode_v1, encode_v2, join_layout4, layout_json_for, set_trunk_in_dim,
    Obs, Vocab, DENSE_GLOBAL, DENSE_GLOBAL_V2, DENSE_GLOBAL_V4, DENSE_HAND, DENSE_LEN,
    DENSE_LEN_V1, DENSE_LEN_V2, DENSE_LEN_V4, DENSE_OPP_HAND, GLOBAL_DENSE_V4, HAND_DENSE,
    HAND_DENSE_V2, HAND_HEALTH_DELTA, HAND_POWER_DELTA, IDS_LEN, IDS_LEN_V2, IDS_LEN_V4, ID_HAND,
    ID_LOC, ID_OPP_DECK, ID_OPP_HAND, LAYOUT_VERSION, LAYOUT_VERSION_V2, LAYOUT_VERSION_V4,
    N_BAGS_V4, N_HAND, N_SLOTS, N_SLOTS_V2, OPP_HAND_DENSE, OPP_HAND_HEALTH_DELTA,
    OPP_HAND_POWER_DELTA, OPP_HAND_PRESENT, PRIVATE_SYNERGY_DENSE, VOCAB_UNREVEALED,
};
use kestrel_engine::bot::features::{N_ALIGN, N_BOARD_TRIG, N_ENABLER, N_TRIG, SYNERGY_DENSE};
use kestrel_engine::bot::{known_hand, unknown_hand_card};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::rng::Rng;
use kestrel_engine::sim::random_plan;
use kestrel_engine::state::{HandCard, Phase, State, HAND_LIMIT};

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
    assert_eq!(LAYOUT_VERSION, 3);
    assert_eq!(LAYOUT_VERSION_V2, 2);
    assert_eq!(HAND_DENSE_V2, 4);
    assert_eq!(HAND_DENSE, 6);
    assert_eq!(DENSE_LEN_V1, 406);
    assert_eq!(DENSE_LEN_V2, 460);
    assert_eq!(DENSE_LEN_V2, DENSE_LEN_V1 + SYNERGY_DENSE);
    assert_eq!(
        DENSE_LEN,
        DENSE_LEN_V2 + N_HAND * (HAND_DENSE - HAND_DENSE_V2) + N_HAND * OPP_HAND_DENSE
    );
    assert_eq!(DENSE_LEN, 510);
    assert_eq!(IDS_LEN_V2, 143);
    assert_eq!(IDS_LEN, 153);
    assert_eq!(N_SLOTS_V2, 31);
    assert_eq!(N_SLOTS, 41);
    assert_eq!(DENSE_GLOBAL_V2, 388);
    assert_eq!(DENSE_GLOBAL, 438);
    assert_eq!(DENSE_OPP_HAND, 408);
    // set trunk: 3*64 loc + 32*2 hand + 32*2 opp-hand + 4*8 bags + 72 globals
    assert_eq!(set_trunk_in_dim(8, 64, 32, LAYOUT_VERSION), 424);
    assert_eq!(LAYOUT_VERSION_V4, 4);
    assert_eq!(DENSE_LEN_V4, 578);
    assert_eq!(IDS_LEN_V4, 183);
    assert_eq!(GLOBAL_DENSE_V4, 110);
    assert_eq!(PRIVATE_SYNERGY_DENSE, 38);
    assert_eq!(DENSE_GLOBAL_V4, 468);
    assert_eq!(ID_OPP_DECK, 71);
    assert_eq!(N_BAGS_V4, 5);
    // set trunk layout 4: 3*64 loc + 32*2 hand + 32*2 opp χ + 5*8 bags + 110 globals
    assert_eq!(set_trunk_in_dim(8, 64, 32, LAYOUT_VERSION_V4), 470);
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
    assert_eq!(
        v.strings.iter().filter(|s| s.starts_with("loc-")).count(),
        71,
        "switched-off locations stay in the vocab; they only leave the draw pool"
    );
    for id in [
        "loc-ashen-grove",
        "loc-bandersnatch-burrow",
        "loc-the-robbers-den",
        "loc-training-dojo",
        "loc-wonderland",
    ] {
        assert_ne!(v.get(id), 1, "{id} must not be <unknown>");
    }
}

fn bits(o: &Obs, n: usize) -> Vec<u32> {
    o.dense[..n].iter().map(|x| x.to_bits()).collect()
}

#[test]
fn v2_encoding_is_byte_identical_to_pre_v3_layout() {
    let (db, decks, pool) = load();
    let vocab = Vocab::from_db(&db);
    let st = opening(&db, decks, pool, 1);
    let mut v1 = Obs::default();
    let mut v2 = Obs::default();
    let mut v2b = Obs::default();
    encode_v1(&st, &db, 0, &vocab, &mut v1);
    encode_v2(&st, &db, 0, &vocab, &mut v2);
    encode_layout(&st, &db, 0, &vocab, &mut v2b, LAYOUT_VERSION_V2);
    assert_eq!(bits(&v2, DENSE_LEN_V2), bits(&v2b, DENSE_LEN_V2));
    assert_eq!(v2.ids, v2b.ids);
    assert_eq!(bits(&v1, DENSE_LEN_V1), bits(&v2, DENSE_LEN_V1));
    assert!(
        v2.dense[DENSE_LEN_V2..].iter().all(|&x| x == 0.0),
        "v2 must not write past DENSE_LEN_V2=460"
    );
    let meta = layout_json_for(LAYOUT_VERSION_V2);
    assert_eq!(meta["layout_version"], 2);
    assert_eq!(meta["dense_len"], 460);
    assert_eq!(meta["ids_len"], 143);
    assert_eq!(meta["hand_dense"], 4);
    assert_eq!(meta["n_opp_hand"], 0);
    assert_eq!(meta["n_slots"], 31);
    assert_eq!(meta["dense_global"], DENSE_GLOBAL_V2);
    // Hand slots are 4-wide: globals start at 388, same as v1.
    assert_eq!(DENSE_GLOBAL_V2, DENSE_HAND + N_HAND * HAND_DENSE_V2);
    let v3_meta = layout_json_for(LAYOUT_VERSION);
    assert_eq!(v3_meta["dense_len"], 510);
    assert_eq!(v3_meta["ids_len"], 153);
    assert_eq!(v3_meta["n_opp_hand"], 10);
    assert_eq!(v3_meta["id_opp_hand"], ID_OPP_HAND);
}

#[test]
fn v3_encodes_hand_power_health_deltas_v2_ignores_them() {
    let db = common::load_sets();
    let vocab = Vocab::from_db(&db);
    let mut st = common::board(&db);
    let uid = common::into_hand(&mut st, 0, db.id("koschei").unwrap());
    st.hand_deltas.push((uid, 2, 2));

    let mut v3 = Obs::default();
    encode(&st, &db, 0, &vocab, &mut v3);
    let d0 = DENSE_HAND;
    assert_eq!(v3.dense[d0], 1.0);
    assert!(
        (v3.dense[d0 + HAND_POWER_DELTA] - 0.2).abs() < 1e-6,
        "power_delta 2/10, got {}",
        v3.dense[d0 + HAND_POWER_DELTA]
    );
    assert!(
        (v3.dense[d0 + HAND_HEALTH_DELTA] - 0.2).abs() < 1e-6,
        "health_delta 2/10, got {}",
        v3.dense[d0 + HAND_HEALTH_DELTA]
    );

    let mut v2 = Obs::default();
    encode_layout(&st, &db, 0, &vocab, &mut v2, LAYOUT_VERSION_V2);
    assert_eq!(v2.dense[DENSE_HAND], 1.0);
    // v2 hand slot is 4-wide; the next 4 values are the empty second slot.
    assert_eq!(v2.dense[DENSE_HAND + HAND_DENSE_V2], 0.0);
    assert_eq!(v2.dense[DENSE_HAND + HAND_POWER_DELTA], 0.0);

    let mut cleared = st.clone();
    cleared.hand_deltas.clear();
    let mut v2_clear = Obs::default();
    encode_layout(&cleared, &db, 0, &vocab, &mut v2_clear, LAYOUT_VERSION_V2);
    assert_eq!(bits(&v2, DENSE_LEN_V2), bits(&v2_clear, DENSE_LEN_V2));
    assert_eq!(v2.ids, v2_clear.ids);

    let mut v3_clear = Obs::default();
    encode(&cleared, &db, 0, &vocab, &mut v3_clear);
    assert_eq!(v3_clear.dense[d0 + HAND_POWER_DELTA], 0.0);
    assert_eq!(v3_clear.dense[d0 + HAND_HEALTH_DELTA], 0.0);
    assert_ne!(bits(&v3, DENSE_LEN), bits(&v3_clear, DENSE_LEN));
}

#[test]
fn v3_unknown_opponent_hand_identity_does_not_leak() {
    let db = common::load_sets();
    let vocab = Vocab::from_db(&db);
    let musk = db.id("musketeer").unwrap();
    let bear = db.id("baby-bear").unwrap();
    let roo = db.id("roo").unwrap();
    let mut a = common::board(&db);
    let mut b = a.clone();
    common::into_hand(&mut a, 1, musk);
    common::into_hand(&mut a, 1, bear);
    common::into_hand(&mut b, 1, bear);
    common::into_hand(&mut b, 1, roo);
    assert_ne!(a.players[1].hand[0].card, b.players[1].hand[0].card);
    let ea = enc(&a, &db, 0, &vocab);
    let eb = enc(&b, &db, 0, &vocab);
    assert_eq!(ea, eb, "unknown opponent hand identity must not leak");
    assert!(
        ea.ids[ID_OPP_HAND..ID_OPP_HAND + N_HAND]
            .iter()
            .all(|&id| id == 0),
        "unknown opp-hand id slots must stay empty"
    );
    assert!(
        ea.dense[DENSE_OPP_HAND..DENSE_OPP_HAND + N_HAND * OPP_HAND_DENSE]
            .iter()
            .all(|&x| x == 0.0),
        "unknown opp-hand dense must stay zero"
    );
}

#[test]
fn v3_does_not_peek_morgan_cost_delta_spell() {
    let db = common::load_sets();
    let vocab = Vocab::from_db(&db);
    let freeze = db.id("freeze").unwrap();
    let rain = db.id("rain-of-arrows").unwrap();
    let mut st = common::board(&db);
    let uid = st.alloc_uid();
    st.players[1].hand = vec![HandCard {
        uid,
        card: freeze,
        cost_delta: -2,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    }];
    st.known_hand[1].clear();
    st.hand_deltas.clear();
    assert!(unknown_hand_card(&st, 1, &st.players[1].hand[0]));
    assert!(known_hand(&st, 0, 1).is_empty());

    let mut alt = st.clone();
    alt.players[1].hand[0].card = rain;
    let a = enc(&st, &db, 0, &vocab);
    let b = enc(&alt, &db, 0, &vocab);
    assert_eq!(
        a, b,
        "Morgan's random discounted spell identity must not leak"
    );
    assert!(a.ids[ID_OPP_HAND..ID_OPP_HAND + N_HAND]
        .iter()
        .all(|&id| id == 0));
    assert!(
        a.dense[DENSE_OPP_HAND..DENSE_OPP_HAND + N_HAND * OPP_HAND_DENSE]
            .iter()
            .all(|&x| x == 0.0)
    );
}

#[test]
fn v3_encodes_known_opponent_hand_card() {
    let db = common::load_sets();
    let vocab = Vocab::from_db(&db);
    let koschei = db.id("koschei").unwrap();
    let musk = db.id("musketeer").unwrap();
    let mut st = common::board(&db);
    let uid = common::into_hand(&mut st, 1, koschei);
    st.known_hand[1].push((uid, koschei));
    st.hand_deltas.push((uid, 2, 2));
    common::into_hand(&mut st, 1, musk);

    let mut v3 = Obs::default();
    encode(&st, &db, 0, &vocab, &mut v3);
    assert_eq!(v3.ids[ID_OPP_HAND], vocab.card(&db, koschei));
    assert_eq!(v3.ids[ID_OPP_HAND + 1], 0);
    let d0 = DENSE_OPP_HAND;
    assert_eq!(v3.dense[d0 + OPP_HAND_PRESENT], 1.0);
    assert!((v3.dense[d0 + OPP_HAND_POWER_DELTA] - 0.2).abs() < 1e-6);
    assert!((v3.dense[d0 + OPP_HAND_HEALTH_DELTA] - 0.2).abs() < 1e-6);
    assert_eq!(v3.dense[d0 + OPP_HAND_DENSE], 0.0);

    let mut other = st.clone();
    other.players[1].hand[0].card = musk;
    let mut leaked = Obs::default();
    encode(&other, &db, 0, &vocab, &mut leaked);
    assert_ne!(
        v3.ids[ID_OPP_HAND], leaked.ids[ID_OPP_HAND],
        "known opponent card identity must be visible"
    );

    let mut v2 = Obs::default();
    encode_layout(&st, &db, 0, &vocab, &mut v2, LAYOUT_VERSION_V2);
    let mut v2_other = Obs::default();
    encode_layout(&other, &db, 0, &vocab, &mut v2_other, LAYOUT_VERSION_V2);
    assert_eq!(bits(&v2, DENSE_LEN_V2), bits(&v2_other, DENSE_LEN_V2));
    assert_eq!(v2.ids, v2_other.ids);
}

#[test]
fn layout4_is_join_of_two_layout3_rows() {
    let (db, decks, pool) = load();
    let vocab = Vocab::from_db(&db);
    let mut n = 0usize;
    let mut game_seed = 1u64;
    while n < 500 {
        let mut st = opening(&db, decks.clone(), pool.clone(), game_seed);
        let mut rng = Rng::new(game_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 11);
        while st.phase == Phase::Plan && st.round <= 200 && n < 500 {
            for me in 0..2 {
                let mut me3 = Obs::default();
                let mut opp3 = Obs::default();
                let mut l4 = Obs::default();
                let mut joined = Obs::default();
                encode_layout(&st, &db, me, &vocab, &mut me3, LAYOUT_VERSION);
                encode_layout(&st, &db, 1 - me, &vocab, &mut opp3, LAYOUT_VERSION);
                encode_layout(&st, &db, me, &vocab, &mut l4, LAYOUT_VERSION_V4);
                join_layout4(&me3, &opp3, &mut joined);
                assert_eq!(
                    l4, joined,
                    "seed {game_seed} round {} seat {me}: layout-4 encode != join of two layout-3 rows",
                    st.round
                );
                n += 1;
                if n >= 500 {
                    break;
                }
            }
            if n >= 500 {
                break;
            }
            let a = random_plan(&st, &db, 0, &mut rng);
            let b = random_plan(&st, &db, 1, &mut rng);
            game::resolve_round(&db, &mut st, [&a, &b]);
        }
        game_seed += 1;
        if game_seed > 10_000 {
            panic!("could not collect 500 Plan states (got {n})");
        }
    }
    assert!(n >= 500, "need 500 states, got {n}");
}

#[test]
fn join_layout4_sabotage_by_one_round_differs() {
    let (db, decks, pool) = load();
    let vocab = Vocab::from_db(&db);
    let mut st = opening(&db, decks, pool, 3);
    let mut rng = Rng::new(99);
    let mut prev: Option<(Obs, Obs)> = None;
    while st.phase == Phase::Plan && st.round <= 20 {
        let mut me = Obs::default();
        let mut opp = Obs::default();
        encode_layout(&st, &db, 0, &vocab, &mut me, LAYOUT_VERSION);
        encode_layout(&st, &db, 1, &vocab, &mut opp, LAYOUT_VERSION);
        if let Some((prev_me, prev_opp)) = prev.as_ref() {
            let mut good = Obs::default();
            let mut sab = Obs::default();
            join_layout4(&me, &opp, &mut good);
            join_layout4(&me, prev_opp, &mut sab);
            assert_ne!(
                good, sab,
                "joining with the other seat of the previous round must not match the true partner"
            );
            let mut good2 = Obs::default();
            join_layout4(prev_me, prev_opp, &mut good2);
            assert_ne!(good, good2);
            break;
        }
        prev = Some((me, opp));
        let a = random_plan(&st, &db, 0, &mut rng);
        let b = random_plan(&st, &db, 1, &mut rng);
        game::resolve_round(&db, &mut st, [&a, &b]);
    }
}

#[test]
fn layout4_fills_unknown_opponent_hand() {
    let db = common::load_sets();
    let vocab = Vocab::from_db(&db);
    let musk = db.id("musketeer").unwrap();
    let bear = db.id("baby-bear").unwrap();
    let mut st = common::board(&db);
    common::into_hand(&mut st, 1, musk);
    common::into_hand(&mut st, 1, bear);
    let mut l3 = Obs::default();
    let mut l4 = Obs::default();
    encode_layout(&st, &db, 0, &vocab, &mut l3, LAYOUT_VERSION);
    encode_layout(&st, &db, 0, &vocab, &mut l4, LAYOUT_VERSION_V4);
    assert!(l3.ids[ID_OPP_HAND..ID_OPP_HAND + N_HAND]
        .iter()
        .all(|&id| id == 0));
    assert_eq!(l4.ids[ID_OPP_HAND], vocab.card(&db, musk));
    assert_eq!(l4.ids[ID_OPP_HAND + 1], vocab.card(&db, bear));
    assert_eq!(l4.dense[DENSE_OPP_HAND], 1.0);
    assert_eq!(l4.dense[DENSE_OPP_HAND + HAND_DENSE], 1.0);
    let meta = layout_json_for(LAYOUT_VERSION_V4);
    assert_eq!(meta["layout_version"], 4);
    assert_eq!(meta["dense_len"], 578);
    assert_eq!(meta["ids_len"], 183);
    assert_eq!(meta["n_bags"], 5);
    assert_eq!(meta["opp_hand_dense"], 6);
    assert_eq!(meta["global_dense"], 110);
    let _ = (IDS_LEN_V4, DENSE_LEN_V4);
}
