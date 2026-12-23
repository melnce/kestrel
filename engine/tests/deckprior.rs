//! Weighted closed-deck prior: formula frequencies, edges, leave-out, no-peek.

use std::collections::HashSet;
use std::sync::Arc;

use kestrel_engine::bot::{
    sample_decklist, sample_hidden_hand, sample_opponent_cards, seen_cards, unknown_hand_card,
    DeckInfo, MatrixPolicy, OppPrior, Policy, WeightedLists, LIST_MISMATCH_DECAY, SLOT_REPLACE_P,
};
use kestrel_engine::db::{CardDb, CardId};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::rng::Rng;
use kestrel_engine::state::{HandCard, State};

fn db() -> CardDb {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
    CardDb::load_dir(&dir).unwrap()
}

fn shipped_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../priors/closed-decks.json")
}

fn load_deck(db: &CardDb, file: &str) -> Vec<CardId> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../decks")
        .join(file);
    db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
        .unwrap()
}

fn opening(db: &CardDb, decks: [Vec<CardId>; 2], seed: u64) -> State {
    let mut st = game::new_game(
        db,
        &Setup {
            decks,
            location_pool: db.supported_locations(),
            seed,
        },
    );
    game::mulligan(db, &mut st, 0, 0);
    game::mulligan(db, &mut st, 1, 0);
    st
}

fn unique_non_leg(deck: &[CardId]) -> Vec<CardId> {
    let mut v = Vec::new();
    for &id in deck.iter().skip(1) {
        if !v.contains(&id) {
            v.push(id);
        }
    }
    v
}

/// Tiny two-list prior for king-arthur. Shared card is bagheera.
///
/// List A (weight 1): bagheera + musketeer + lancelot + 9 more.
/// List B (weight 1): bagheera + aladdin + 10 more not in A.
fn handmade(db: &CardDb) -> WeightedLists {
    const JSON: &str = r#"{
      "format": 1,
      "cards": [
        "bagheera", "musketeer", "lancelot", "rumple", "piggy-bank", "merlins-prophecy",
        "freeze", "rain-of-arrows", "big-bad-wolf", "little-john", "marian", "sherlock",
        "aladdin", "ali-baba", "genie", "magic-lamp", "magic-carpet", "morgiana",
        "sinbad", "shahrazad", "flying-monkey", "glinda", "scarecrow"
      ],
      "lists": {
        "king-arthur": [
          [1, 0,1,2,3,4,5,6,7,8,9,10,11],
          [1, 0,12,13,14,15,16,17,18,19,20,21,22]
        ]
      }
    }"#;
    WeightedLists::from_json(JSON, db).expect("handmade prior")
}

fn prior_with(db: &CardDb, w: WeightedLists) -> OppPrior {
    OppPrior::from_db(db).with_weighted(Arc::new(w))
}

fn rate_has(
    db: &CardDb,
    prior: &OppPrior,
    legendary: CardId,
    seen: &[CardId],
    want: CardId,
    n: u64,
    seed: u64,
) -> f64 {
    let mut hit = 0u64;
    for i in 0..n {
        let mut rng = Rng::new(seed.wrapping_add(i.wrapping_mul(0x9E37_79B9)));
        let deck = sample_decklist(db, legendary, seen, prior, &mut rng);
        if unique_non_leg(&deck).contains(&want) {
            hit += 1;
        }
    }
    hit as f64 / n as f64
}

#[test]
fn shipped_closed_decks_skips_none() {
    let db = db();
    let w = WeightedLists::load(&shipped_path(), &db).unwrap();
    assert_eq!(w.skipped, 0, "skipped {} lists", w.skipped);
    assert_eq!(w.kept, 1646);
    assert!((w.mismatch_decay - LIST_MISMATCH_DECAY).abs() < 1e-12);
    assert!((w.slot_replace_p - SLOT_REPLACE_P).abs() < 1e-12);
}

/// Step 2–4 with S = {musketeer} (in A only).
///
/// P(A) = 1 / (1 + 0.1) = 1/1.1. A unique-to-A card that is not seen is added
/// in step 3 and kept in step 4 with probability 1 − 0.05, so
/// P(lancelot in the 12) = (1/1.1) * 0.95 ≈ 0.863636.
/// P(aladdin in the 12) = (0.1/1.1) * 0.95 ≈ 0.086364.
/// Replacement from the full collectible pool into one specific id is ~0.05/(|pool|−12)
/// per slot and is absorbed by the tolerance.
#[test]
fn weighted_step2_4_frequencies_match_formula() {
    let db = db();
    let arthur = db.id("king-arthur").unwrap();
    let musk = db.id("musketeer").unwrap();
    let lance = db.id("lancelot").unwrap();
    let aladdin = db.id("aladdin").unwrap();
    let prior = prior_with(&db, handmade(&db));
    let n = 20_000u64;
    let p_a = 1.0 / 1.1;
    let expect_lance = p_a * (1.0 - SLOT_REPLACE_P as f64);
    let expect_aladdin = (1.0 - p_a) * (1.0 - SLOT_REPLACE_P as f64);
    let got_lance = rate_has(&db, &prior, arthur, &[musk], lance, n, 1);
    let got_aladdin = rate_has(&db, &prior, arthur, &[musk], aladdin, n, 1);
    assert!(
        (got_lance - expect_lance).abs() < 0.02,
        "lancelot rate {got_lance} want {expect_lance}"
    );
    assert!(
        (got_aladdin - expect_aladdin).abs() < 0.02,
        "aladdin rate {got_aladdin} want {expect_aladdin}"
    );
}

#[test]
fn weighted_step2_sabotage_decay_one_fails_formula() {
    let db = db();
    let arthur = db.id("king-arthur").unwrap();
    let musk = db.id("musketeer").unwrap();
    let lance = db.id("lancelot").unwrap();
    let mut w = handmade(&db);
    w.mismatch_decay = 1.0;
    let prior = prior_with(&db, w);
    let n = 20_000u64;
    let p_a = 1.0 / 1.1;
    let expect_lance = p_a * (1.0 - SLOT_REPLACE_P as f64);
    let got_lance = rate_has(&db, &prior, arthur, &[musk], lance, n, 1);
    assert!(
        (got_lance - expect_lance).abs() >= 0.02,
        "sabotage: decay=1.0 still matched the 0.1 formula ({got_lance} vs {expect_lance})"
    );
}

/// Empty S, equal weights: each unique-to-A card appears with P = 0.5 * 0.95.
#[test]
fn weighted_empty_seen_replace_rate() {
    let db = db();
    let arthur = db.id("king-arthur").unwrap();
    let lance = db.id("lancelot").unwrap();
    let aladdin = db.id("aladdin").unwrap();
    let bag = db.id("bagheera").unwrap();
    let prior = prior_with(&db, handmade(&db));
    let n = 20_000u64;
    let expect_unique = 0.5 * (1.0 - SLOT_REPLACE_P as f64);
    let got_lance = rate_has(&db, &prior, arthur, &[], lance, n, 9);
    let got_aladdin = rate_has(&db, &prior, arthur, &[], aladdin, n, 9);
    let got_bag = rate_has(&db, &prior, arthur, &[], bag, n, 9);
    assert!(
        (got_lance - expect_unique).abs() < 0.02,
        "lancelot {got_lance} want {expect_unique}"
    );
    assert!(
        (got_aladdin - expect_unique).abs() < 0.02,
        "aladdin {got_aladdin} want {expect_unique}"
    );
    // bagheera is in both lists, so it is always added in step 3; P(kept) = 0.95.
    let expect_shared = 1.0 - SLOT_REPLACE_P as f64;
    assert!(
        (got_bag - expect_shared).abs() < 0.02,
        "bagheera {got_bag} want {expect_shared}"
    );
}

#[test]
fn weighted_unseen_card_in_no_list_does_not_break() {
    let db = db();
    let arthur = db.id("king-arthur").unwrap();
    let humpty = db.id("humpty").unwrap();
    let prior = prior_with(&db, handmade(&db));
    for seed in 0..200u64 {
        let mut rng = Rng::new(seed + 77);
        let deck = sample_decklist(&db, arthur, &[humpty], &prior, &mut rng);
        assert!(
            unique_non_leg(&deck).contains(&humpty),
            "seed {seed}: seen card in no list must stay in the 12"
        );
        assert_eq!(unique_non_leg(&deck).len(), 12);
        assert_eq!(deck[0], arthur);
    }
}

#[test]
fn weighted_twelve_or_more_seen_does_not_break() {
    let db = db();
    let arthur = db.id("king-arthur").unwrap();
    let prior = prior_with(&db, handmade(&db));
    let twelve: Vec<CardId> = prior.pool.iter().copied().take(12).collect();
    let more: Vec<CardId> = prior.pool.iter().copied().take(16).collect();
    for seed in 0..80u64 {
        let mut rng = Rng::new(seed + 3);
        let d12 = sample_decklist(&db, arthur, &twelve, &prior, &mut rng);
        let got: HashSet<CardId> = unique_non_leg(&d12).into_iter().collect();
        let want: HashSet<CardId> = twelve.iter().copied().collect();
        assert_eq!(got, want, "seed {seed}: 12 seen must be the 12");
        let mut rng = Rng::new(seed + 3);
        let d16 = sample_decklist(&db, arthur, &more, &prior, &mut rng);
        let got16 = unique_non_leg(&d16);
        assert_eq!(got16.len(), 12, "seed {seed}: 16 seen truncates to 12");
        assert_eq!(&got16[..], &more[..12], "seed {seed}: first 12 distinct");
    }
}

#[test]
fn weighted_none_is_bit_identical_including_rng_draws() {
    let db = db();
    let arthur = load_deck(&db, "king-arthur.json");
    let musk = db.id("musketeer").unwrap();
    let mut a = OppPrior::from_db(&db);
    a.known_decks = vec![arthur.clone()];
    let mut b = a.clone();
    b.weighted = Some(Arc::new(handmade(&db)));
    // Handmade has king-arthur lists, so that would not be identical.
    // Attach a store with lists only for another Legendary:
    let only_cindy = WeightedLists::from_json(
        r#"{
          "cards": ["bagheera","musketeer","lancelot","rumple","piggy-bank","merlins-prophecy",
                    "freeze","rain-of-arrows","big-bad-wolf","little-john","marian","sherlock"],
          "lists": {
            "cinderella": [[1, 0,1,2,3,4,5,6,7,8,9,10,11]]
          }
        }"#,
        &db,
    )
    .unwrap();
    assert!(only_cindy.has_lists(db.id("cinderella").unwrap()));
    assert!(!only_cindy.has_lists(db.id("king-arthur").unwrap()));
    b.weighted = Some(Arc::new(only_cindy));

    let seen = [musk];
    for seed in 0..200u64 {
        let mut ra = Rng::new(seed);
        let mut rb = Rng::new(seed);
        let da = sample_decklist(&db, arthur[0], &seen, &a, &mut ra);
        let db_ = sample_decklist(&db, arthur[0], &seen, &b, &mut rb);
        assert_eq!(da, db_, "seed {seed}: deck");
        assert_eq!(ra.state(), rb.state(), "seed {seed}: rng draws");
    }
}

#[test]
fn open_mode_plan_is_bit_identical_with_weighted_prior() {
    let db = db();
    let pigs = load_deck(&db, "three-pigs.json");
    let arthur = load_deck(&db, "king-arthur.json");
    let pool = db.supported_locations();
    let w = WeightedLists::load(&shipped_path(), &db).unwrap();
    let prior = OppPrior::from_db(&db).with_weighted(Arc::new(w));
    for seed in 1u64..16 {
        let st = opening(&db, [pigs.clone(), arthur.clone()], seed);
        let mut a = MatrixPolicy::new(1000 + seed);
        a.deck_info = DeckInfo::Open;
        a.worlds = 2;
        a.cands = 6;
        a.deterministic = true;
        let mut b = MatrixPolicy::new(1000 + seed);
        b.deck_info = DeckInfo::Open;
        b.worlds = 2;
        b.cands = 6;
        b.deterministic = true;
        b = b.with_prior(prior.clone());
        let pa = a.plan(&st, &db, 0, &pool);
        let pb = b.plan(&st, &db, 0, &pool);
        assert_eq!(pa, pb, "seed {seed}: Open must ignore the weighted prior");
    }
}

#[test]
fn sample_closed_weighted_does_not_peek_morgan_or_shahryar() {
    let db = db();
    let pigs = load_deck(&db, "three-pigs.json");
    let arthur = load_deck(&db, "king-arthur.json");
    let me = 0;
    let opp = 1;
    let mut st = opening(&db, [pigs, arthur], 5);
    let freeze = db.id("freeze").unwrap();
    let rain = db.id("rain-of-arrows").unwrap();
    let musk = db.id("musketeer").unwrap();
    let wolf = db.id("big-bad-wolf").unwrap();
    let uid_m = st.alloc_uid();
    let uid_s = st.alloc_uid();
    st.players[opp].hand = vec![
        HandCard {
            uid: uid_m,
            card: freeze,
            cost_delta: -2,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        },
        HandCard {
            uid: uid_s,
            card: musk,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: Some(2),
            muted: false,
            paid_cost: 0,
        },
    ];
    st.known_hand[opp].clear();
    st.hand_deltas.clear();
    st.players[opp].deck = vec![wolf, musk, wolf];
    st.deck_delta[opp].clear();
    assert!(unknown_hand_card(&st, opp, &st.players[opp].hand[0]));
    assert!(unknown_hand_card(&st, opp, &st.players[opp].hand[1]));

    let mut alt = st.clone();
    alt.players[opp].hand[0].card = rain;
    alt.players[opp].hand[1].card = wolf;

    let w = WeightedLists::load(&shipped_path(), &db).unwrap();
    let prior = OppPrior::from_db(&db).with_weighted(Arc::new(w));
    for seed in 1u64..=80 {
        let mut rng = Rng::new(seed);
        let a = sample_opponent_cards(&st, &db, me, &prior, &mut rng);
        let mut rng = Rng::new(seed);
        let b = sample_opponent_cards(&alt, &db, me, &prior, &mut rng);
        assert_eq!(
            a.players[opp].hand, b.players[opp].hand,
            "seed {seed}: weighted Closed must ignore Morgan/Shahryar ids"
        );
        assert_eq!(
            a.players[opp].deck, b.players[opp].deck,
            "seed {seed}: weighted Closed deck"
        );
        let _ = seen_cards(&st, &db, opp, &prior);
    }
}

#[test]
fn open_resample_ignores_weighted_prior() {
    let db = db();
    let pigs = load_deck(&db, "three-pigs.json");
    let arthur = load_deck(&db, "king-arthur.json");
    let st = opening(&db, [pigs, arthur], 11);
    let w = WeightedLists::load(&shipped_path(), &db).unwrap();
    let prior = OppPrior::from_db(&db).with_weighted(Arc::new(w));
    for seed in 1u64..40 {
        let mut ra = Rng::new(seed);
        let mut rb = Rng::new(seed);
        let a = sample_hidden_hand(&st, &db, 0, &mut ra, DeckInfo::Open, None);
        let b = sample_hidden_hand(&st, &db, 0, &mut rb, DeckInfo::Open, Some(&prior));
        assert_eq!(a.players[1].hand, b.players[1].hand, "seed {seed} hand");
        assert_eq!(a.players[1].deck, b.players[1].deck, "seed {seed} deck");
        assert_eq!(ra.state(), rb.state(), "seed {seed} rng");
    }
}

#[test]
fn leave_out_skips_exact_list_only() {
    let db = db();
    let arthur = load_deck(&db, "king-arthur.json");
    let pigs = load_deck(&db, "three-pigs.json");
    let w = handmade(&db);
    let mut prior = prior_with(&db, w);
    prior.known_decks = vec![arthur.clone(), pigs.clone()];
    let left = prior.with_exclude(&[arthur.clone()]);
    assert!(left.exclude.iter().any(|e| e == &arthur));
    // Sampling with seen = full arthur 12 still works (S caps at 12).
    let seen = unique_non_leg(&arthur);
    let mut rng = Rng::new(1);
    let deck = sample_decklist(&db, arthur[0], &seen, &left, &mut rng);
    assert_eq!(deck.len() % 2, 1);
}
