//! Bot tests. Each pins a piece of `engine/src/bot/`.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use kestrel_engine::bot::{
    candidates, determinize, evaluate, evaluate_weighted, greedy_plan, known_deck,
    known_deck_present, known_hand, mulligan_cost_over, pad_from_decklist, play_game, prune_plan,
    regret_matching, resample_chance, sample_hidden_hand, sample_opponent_cards, seen_cards,
    unique_mulligan_masks, unknown_hand_card, CandSource, DeckInfo, EvalWeights, GreedyPolicy,
    MatrixOptions, MatrixPolicy, OppPrior, Policy, RandomPolicy, Solve, ValueNet,
    SAMPLE_OPPONENT_CALLS, SAMPLE_OPPONENT_PAD_EVENTS,
};
use kestrel_engine::card::{Effect, Kind, Of, Pick, Side};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::{self, Play, Target};
use kestrel_engine::rng::Rng;
use kestrel_engine::state::*;

fn load() -> (CardDb, [Vec<CardId>; 2], Vec<LocId>) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
    let db = CardDb::load_dir(&dir).unwrap();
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
    st
}

fn test_matrix(seed: u64) -> MatrixPolicy {
    let mut m = MatrixPolicy::new(seed);
    m.worlds = 3;
    m.cands = 6;
    m.iters = 400;
    m.deterministic = true;
    m
}

#[test]
fn regret_matching_rps_is_uniform() {
    // Payoffs 1 / 0.5 / 0: win / draw / loss.
    let a = vec![
        vec![0.5, 0.0, 1.0],
        vec![1.0, 0.5, 0.0],
        vec![0.0, 1.0, 0.5],
    ];
    let (row, col) = regret_matching(&a, 5000);
    for p in row.iter().chain(col.iter()) {
        assert!(
            (p - 1.0 / 3.0).abs() < 0.03,
            "p={p} row={row:?} col={col:?}"
        );
    }
}

#[test]
fn regret_matching_picks_a_dominant_row() {
    let a = vec![
        vec![0.9, 0.8, 1.0],
        vec![0.1, 0.4, 0.2],
        vec![0.0, 0.3, 0.1],
    ];
    let (row, _) = regret_matching(&a, 2000);
    assert!(row[0] > 0.95, "dominant row mass {row:?}");
}

#[test]
fn determinize_preserves_visible_fields() {
    let (db, decks, pool) = load();
    let st = opening(&db, decks, pool.clone(), 11);
    let me = 0;
    let opp = 1;
    let mut rng = Rng::new(99);
    let det = determinize(&st, &db, me, &pool, &mut rng, DeckInfo::Closed, None);

    assert_eq!(det.round, st.round);
    assert_eq!(det.priority, st.priority);
    assert_eq!(det.phase, st.phase);
    assert_eq!(det.outcome, st.outcome);
    assert_eq!(det.board, st.board);
    assert_eq!(det.moves_this_game, st.moves_this_game);
    assert_eq!(det.players[me], st.players[me]);

    let (a, b) = (&st.players[opp], &det.players[opp]);
    assert_eq!(b.hand.len(), a.hand.len());
    assert_eq!(b.hand.len() + b.deck.len(), a.hand.len() + a.deck.len());
    assert_eq!(b.barriers, a.barriers);
    assert_eq!(b.destroyed, a.destroyed);
    assert_eq!(b.mana, a.mana);
    assert_eq!(b.max_mana, a.max_mana);
    assert_eq!(b.bonus_next_round, a.bonus_next_round);
    assert_eq!(b.graveyard, a.graveyard);
    assert_eq!(b.fatigue, a.fatigue);
    assert_eq!(b.legendary, a.legendary);
    assert_eq!(b.emblems, a.emblems);
    assert_eq!(b.mulliganed, a.mulliganed);
    for (h0, h1) in a.hand.iter().zip(b.hand.iter()) {
        assert_eq!(h0.uid, h1.uid);
        if !unknown_hand_card(&st, opp, h0) {
            assert_eq!(h0, h1);
        }
    }
    for l in 0..LOCATIONS {
        if st.locations[l].revealed {
            assert_eq!(det.locations[l], st.locations[l]);
        } else {
            assert!(!det.locations[l].revealed);
        }
    }
}

#[test]
fn determinize_equals_hand_then_chance() {
    let (db, decks, pool) = load();
    for seed in 1u64..21 {
        let st = opening(&db, decks.clone(), pool.clone(), seed);
        for info in [DeckInfo::Closed, DeckInfo::Open] {
            let mut a = Rng::new(seed.wrapping_mul(17) + 3);
            let mut b = Rng::new(seed.wrapping_mul(17) + 3);
            let det = determinize(&st, &db, 0, &pool, &mut a, info, None);
            let hand = sample_hidden_hand(&st, &db, 0, &mut b, info, None);
            let chance = resample_chance(&hand, &db, &pool, &mut b);
            assert_eq!(det, chance, "seed {seed} {info:?}");
        }
    }
}

/// Two states that differ only in the opponent's hidden remaining cards (same
/// public zones, Legendaries, and hand/deck sizes) must yield the same Closed
/// matrix plan. Today the bot pools the true remaining decklist, so this fails.
#[test]
fn matrix_does_not_know_opponent_decklist() {
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    for seed in 1u64..21 {
        let st = opening(&db, decks.clone(), pool.clone(), seed);
        let mut alt = st.clone();
        replace_opp_remaining_with_other_collectibles(&mut alt, &db, opp);
        assert_ne!(
            remaining_unknown(&st, opp),
            remaining_unknown(&alt, opp),
            "seed {seed}: replacement should change the hidden remaining multiset"
        );
        assert_eq!(st.players[me], alt.players[me]);
        assert_eq!(st.players[opp].hand.len(), alt.players[opp].hand.len());
        assert_eq!(st.players[opp].deck.len(), alt.players[opp].deck.len());
        assert_eq!(st.players[opp].legendary, alt.players[opp].legendary);
        assert_eq!(st.board, alt.board);
        assert_eq!(st.players[opp].graveyard, alt.players[opp].graveyard);

        let prior = OppPrior::from_db(&db);
        let mut a = test_matrix(1000 + seed).with_prior(prior.clone());
        let mut b = test_matrix(1000 + seed).with_prior(prior);
        let pa = a.plan(&st, &db, me, &pool);
        let pb = b.plan(&alt, &db, me, &pool);
        assert_eq!(
            pa, pb,
            "seed {seed}: Closed plan must ignore the true opponent decklist; {pa:?} vs {pb:?}"
        );
    }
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

fn replace_opp_remaining_with_other_collectibles(st: &mut State, db: &CardDb, opp: usize) {
    let used: std::collections::HashSet<CardId> = remaining_unknown(st, opp).into_iter().collect();
    let others: Vec<CardId> = (0..db.cards.len() as CardId)
        .filter(|&id| {
            let c = db.card(id);
            !c.token && !c.legendary && !used.contains(&id)
        })
        .collect();
    assert!(
        !others.is_empty(),
        "need collectible cards outside the opponent remaining set"
    );
    let mut k = 0usize;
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
    let reserved = known_deck_present(st, opp);
    let mut skip = reserved.clone();
    let mut new_deck = Vec::new();
    for &c in &st.players[opp].deck {
        if let Some(i) = skip.iter().position(|&id| id == c) {
            skip.swap_remove(i);
            new_deck.push(c);
        } else {
            new_deck.push(others[k % others.len()]);
            k += 1;
        }
    }
    st.players[opp].deck = new_deck;
    st.deck_delta[opp].clear();
}

/// Hidden opponent info, unrevealed locations and `st.rng` must not change the
/// committed plan when `MatrixPolicy` is deterministic.
#[test]
fn matrix_does_not_peek() {
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    for seed in 1u64..21 {
        let st = opening(&db, decks.clone(), pool.clone(), seed);
        let mut hidden = st.clone();
        scramble_hidden(&mut hidden, opp, &pool, seed.wrapping_mul(17) + 3);
        assert_ne!(
            hidden.players[opp].hand, st.players[opp].hand,
            "seed {seed}: scramble should change the hidden hand"
        );
        assert_ne!(hidden.rng, st.rng);

        let mut a = test_matrix(1000 + seed);
        a.deck_info = DeckInfo::Open;
        let mut b = test_matrix(1000 + seed);
        b.deck_info = DeckInfo::Open;
        let pa = a.plan(&st, &db, me, &pool);
        let pb = b.plan(&hidden, &db, me, &pool);
        assert_eq!(pa, pb, "seed {seed}: peeked? {pa:?} vs {pb:?}");
    }
}

/// `oppm` must not peek at the opponent's real hidden cards either.
#[test]
fn matrix_oppm_does_not_peek() {
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    for extra in ["", ",omown=1", ",omown=1,top2=5,top2w=2,top2sw=1,lean=1"] {
        for oppm in [60u32, 100] {
            if extra.contains("omown") && oppm != 100 {
                continue;
            }
            for seed in 1u64..11 {
                let st = opening(&db, decks.clone(), pool.clone(), seed);
                let mut hidden = st.clone();
                scramble_hidden(&mut hidden, opp, &pool, seed.wrapping_mul(17) + 3);
                let opts =
                    MatrixOptions::parse(&format!("oppm={oppm},oppw=1,oppc=4{extra}")).unwrap();
                let mut a = test_matrix(1000 + seed);
                a.deck_info = DeckInfo::Closed;
                a.apply_options(&opts);
                let mut b = test_matrix(1000 + seed);
                b.deck_info = DeckInfo::Closed;
                b.apply_options(&opts);
                let pa = a.plan(&st, &db, me, &pool);
                let mix_a = a.last_mix();
                let pb = b.plan(&hidden, &db, me, &pool);
                let mix_b = b.last_mix();
                assert_eq!(pa, pb, "oppm={oppm}{extra} seed {seed}: plan peeked?");
                assert_eq!(mix_a, mix_b, "oppm={oppm}{extra} seed {seed}: mix peeked?");
            }
        }
    }
}

/// Live strongest options (`docs/bot.md` STRONGEST_OPTS_TOP2) must not peek
/// on a board that includes Little John / Sherlock / Watson (batch A item 1)
/// and a Davy Crockett known-first-character mark (A12 / batch B item 23).
#[test]
fn live_opts_no_peek_little_john_sherlock_watson_davy() {
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    let mut st = opening(&db, decks, pool.clone(), 11);
    put_named(&db, &mut st, me, 0, 0, "little-john");
    put_named(&db, &mut st, me, 1, 0, "sherlock");
    put_named(&db, &mut st, me, 2, 0, "watson");
    put_named(&db, &mut st, me, 0, 1, "davy-crockett");
    let chars: Vec<usize> = st.players[me]
        .deck
        .iter()
        .enumerate()
        .filter(|(_, &c)| db.card(c).kind == Kind::Unit)
        .map(|(i, _)| i)
        .collect();
    assert!(!chars.is_empty(), "need a character in the deck to mark");
    let mark = chars[0];
    st.known_first_char[me] = Some(mark as u16);
    if mark >= st.deck_delta[me].len() {
        st.deck_delta[me].resize(st.players[me].deck.len(), (0, 0));
    }
    st.deck_delta[me][mark] = (2, 2);
    let mut hidden = st.clone();
    scramble_hidden(&mut hidden, opp, &pool, 11 * 17 + 3);
    let live = "oracle=2,worlds=128,cands=32,anchors=16,mutate=8,mull=256,top2=6,top2w=128,top2sw=1,oppm=100,omown=1,lean=1";
    let opts = MatrixOptions::parse(live).unwrap();
    let mut a = MatrixPolicy::new(42_001);
    a.deterministic = true;
    a.deck_info = DeckInfo::Closed;
    a.apply_options(&opts);
    let mut b = MatrixPolicy::new(42_001);
    b.deterministic = true;
    b.deck_info = DeckInfo::Closed;
    b.apply_options(&opts);
    let t0 = std::time::Instant::now();
    let pa = a.plan(&st, &db, me, &pool);
    let native_ms = t0.elapsed().as_millis();
    eprintln!("live strongest native ms/move (A1/A12 board)={native_ms}");
    let pb = b.plan(&hidden, &db, me, &pool);
    assert_eq!(pa, pb, "live opts peeked? {pa:?} vs {pb:?}");
    assert_eq!(a.last_mix(), b.last_mix(), "live opts mix peeked");
    let va = a.last_value().expect("value");
    let vb = b.last_value().expect("value");
    assert_eq!(
        va.to_bits(),
        vb.to_bits(),
        "live opts value peeked {va} vs {vb}"
    );
}

/// Permute unknown cards in `p`'s hand only. The seen set, deck, locations, and rng stay put.
fn scramble_secret_hand(st: &mut State, p: usize, seed: u64) -> bool {
    let unknown: Vec<usize> = st.players[p]
        .hand
        .iter()
        .enumerate()
        .filter(|(_, h)| unknown_hand_card(st, p, h))
        .map(|(i, _)| i)
        .collect();
    if unknown.len() < 2 {
        return false;
    }
    let rot = (seed as usize % (unknown.len() - 1)) + 1;
    let cards: Vec<CardId> = unknown
        .iter()
        .map(|&i| st.players[p].hand[i].card)
        .collect();
    if cards.iter().all(|&c| c == cards[0]) {
        return false;
    }
    for (k, &idx) in unknown.iter().enumerate() {
        st.players[p].hand[idx].card = cards[(k + rot) % cards.len()];
    }
    true
}

/// Predicted mixes may use only the sampled world: our real secret cards
/// (unknown to the opponent) must not change them.
#[test]
fn oppm_prediction_ignores_our_secret_hand() {
    use kestrel_engine::bot::{determinize, predict_one, OppModelCtx, OppModelJob};
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    let prior = OppPrior::from_db(&db);
    let weights = EvalWeights::v2();
    let mut n = 0u32;
    for seed in 1u64..21 {
        let st = opening(&db, decks.clone(), pool.clone(), seed);
        let mut rng = Rng::new(9_000 + seed);
        let world = determinize(
            &st,
            &db,
            me,
            &pool,
            &mut rng,
            DeckInfo::Closed,
            Some(&prior),
        );
        let mut secret = world.clone();
        if !scramble_secret_hand(&mut secret, me, seed.wrapping_mul(31) + 7) {
            continue;
        }
        n += 1;
        assert_ne!(
            secret.players[me].hand, world.players[me].hand,
            "seed {seed}: scramble should change our hidden hand"
        );
        assert_eq!(secret.players[opp].hand, world.players[opp].hand);
        assert_eq!(secret.rng, world.rng);
        assert_eq!(secret.locations, world.locations);
        let job = OppModelJob {
            world: 0,
            seed: 11_000 + seed,
        };
        let worlds_a = [world];
        let worlds_b = [secret];
        let ctx_a = OppModelCtx {
            worlds: &worlds_a,
            db: &db,
            opp,
            loc_pool: &pool,
            weights: &weights,
            net: None,
            deck_info: DeckInfo::Closed,
            prior: Some(&prior),
            oppw: 1,
            oppc: 4,
        };
        let ctx_b = OppModelCtx {
            worlds: &worlds_b,
            db: &db,
            opp,
            loc_pool: &pool,
            weights: &weights,
            net: None,
            deck_info: DeckInfo::Closed,
            prior: Some(&prior),
            oppw: 1,
            oppc: 4,
        };
        let a = predict_one(&ctx_a, &job);
        let b = predict_one(&ctx_b, &job);
        assert_eq!(a.plans, b.plans, "seed {seed}: predicted plans leaked");
        assert_eq!(
            a.probs.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.probs.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "seed {seed}: predicted mix leaked"
        );
    }
    assert!(n >= 5, "need several secret-hand scrambles, got {n}");
}

/// Default `MatrixPolicy` (pooled, no oracle) must keep the plans recorded
/// on `origin/main` for these opening states.
/// Uniform-draw proof (local `UNIFORM_LOCATION_DRAW = true`, not committed):
/// this table **matched origin/main** (pigs vs Arthur; those lists have no
/// Gargoyle / Phantom / Blue Knight). Committed values are A76 remaps of the
/// same openings.
#[test]
fn default_matrix_plans_match_main() {
    let (db, decks, pool) = load();
    let unit = |hand, l, s| Play::Unit {
        hand,
        l,
        s,
        targets: vec![],
        choices: vec![],
    };
    let spell_char = |hand, p, l, s| Play::Spell {
        hand,
        targets: vec![Target::Char { p, l, s }],
        choices: vec![],
    };
    let expected: &[(u64, usize, plan::Plan)] = &[
        (1, 0, vec![unit(3, 1, 2)]),
        (1, 1, vec![unit(5, 0, 1)]),
        (2, 0, vec![unit(4, 0, 1)]),
        (2, 1, vec![unit(7, 0, 2), spell_char(12, 1, 0, 2)]),
        (3, 0, vec![unit(3, 2, 1)]),
        (3, 1, vec![]),
        (7, 0, vec![unit(4, 0, 2)]),
        (7, 1, vec![unit(5, 0, 1)]),
        (11, 0, vec![unit(2, 1, 1)]),
        (11, 1, vec![unit(14, 2, 1)]),
        (42, 0, vec![unit(3, 1, 2)]),
        (42, 1, vec![unit(13, 1, 0)]),
    ];
    for &(seed, me, ref want) in expected {
        let st = opening(&db, decks.clone(), pool.clone(), seed);
        let mut m = MatrixPolicy::new(1000 + seed + me as u64);
        m.deterministic = true;
        let got = m.plan(&st, &db, me, &pool);
        assert_eq!(got, *want, "seed={seed} me={me}");
        let v = m.last_value().expect("matrix stores last_value");
        assert!(
            v.is_finite() && (0.0..=1.0).contains(&v),
            "seed={seed} me={me} last_value {v}"
        );
        assert!(m.cstats().is_none(), "cstats off must do no work");
    }
}

/// Mix mass across sources sums to 1.0 per decision (± 1e-3) on seeded openings.
#[test]
fn cstats_mix_mass_sums_to_one_per_decision() {
    let (db, decks, pool) = load();
    for seed in [1u64, 7, 11, 42] {
        let st = opening(&db, decks.clone(), pool.clone(), seed);
        let mut m = test_matrix(1000 + seed);
        m.cands = 12;
        m.anchors = 4;
        m.vsreply = 2;
        m.holds = 1;
        m.lanes = true;
        m.cstats = true;
        let _ = m.plan(&st, &db, 0, &pool);
        let s = m.cstats().expect("cstats=1 stores stats");
        assert_eq!(s.decisions, 1, "seed={seed}");
        let mass = s.mix_mass();
        assert!(
            (mass - 1.0).abs() < 1e-3,
            "seed={seed} mix mass {mass} table=\n{}",
            s.format_table()
        );
        let rows: u64 = s.rows.iter().sum();
        assert_eq!(
            rows,
            m.last_mix().unwrap().0.len() as u64,
            "seed={seed} row count vs last_mix"
        );
    }
}

/// With one chance sample per hand, `solve=hand` is the same game as `solve=world`.
#[test]
fn solve_hand_chance_one_matches_solve_world() {
    let (db, decks, pool) = load();
    let me = 0;
    for seed in 1u64..9 {
        let st = opening(&db, decks.clone(), pool.clone(), seed);
        let mut world = test_matrix(1000 + seed);
        world.solve = Solve::PerWorld;
        let mut hand = test_matrix(1000 + seed);
        hand.solve = Solve::PerHand;
        hand.hands = world.worlds;
        hand.chance = 1;
        let pa = world.plan(&st, &db, me, &pool);
        let pb = hand.plan(&st, &db, me, &pool);
        assert_eq!(
            pa, pb,
            "seed {seed}: C=1 hand must match world; {pa:?} vs {pb:?}"
        );
    }
}

#[test]
fn open_determinize_keeps_true_remaining_multiset() {
    let (db, decks, pool) = load();
    for seed in 1u64..21 {
        let st = opening(&db, decks.clone(), pool.clone(), seed);
        let mut rng = Rng::new(seed.wrapping_mul(13) + 7);
        let det = determinize(&st, &db, 0, &pool, &mut rng, DeckInfo::Open, None);
        assert_eq!(
            remaining_unknown(&det, 1),
            remaining_unknown(&st, 1),
            "seed {seed}: Open remaining multiset must equal the true one"
        );
    }
}

fn scramble_hidden(st: &mut State, opp: usize, loc_pool: &[LocId], seed: u64) {
    let mut rng = Rng::new(seed);
    let n_unknown = st.players[opp]
        .hand
        .iter()
        .filter(|h| unknown_hand_card(st, opp, h))
        .count();
    let reserved = known_deck_present(st, opp);
    let mut pool: Vec<CardId> = st.players[opp]
        .hand
        .iter()
        .filter(|h| unknown_hand_card(st, opp, h))
        .map(|h| h.card)
        .collect();
    let mut skip = reserved.clone();
    for &c in &st.players[opp].deck {
        if let Some(i) = skip.iter().position(|&id| id == c) {
            skip.swap_remove(i);
        } else {
            pool.push(c);
        }
    }
    if pool.len() > 1 {
        let rot = n_unknown.min(pool.len() - 1).max(1);
        pool.rotate_left(rot);
    }
    let mut i = 0;
    let unknown: Vec<usize> = st.players[opp]
        .hand
        .iter()
        .enumerate()
        .filter(|(_, h)| unknown_hand_card(st, opp, h))
        .map(|(i, _)| i)
        .collect();
    for idx in unknown {
        st.players[opp].hand[idx].card = pool[i];
        i += 1;
    }
    let mut deck = pool[n_unknown..].to_vec();
    deck.extend_from_slice(&reserved);
    st.players[opp].deck = deck;
    let revealed: Vec<LocId> = st
        .locations
        .iter()
        .filter(|l| l.revealed)
        .map(|l| l.id)
        .collect();
    let mut unused: Vec<LocId> = loc_pool
        .iter()
        .copied()
        .filter(|id| !revealed.contains(id))
        .collect();
    unused.sort_unstable();
    unused.dedup();
    for loc in st.locations.iter_mut() {
        if loc.revealed {
            continue;
        }
        if let Some(pos) = unused.iter().position(|&id| id != loc.id) {
            loc.id = unused.remove(pos);
        }
    }
    st.rng = Rng::new(rng.next_u64() ^ 0xDEAD_BEEF_CAFE);
}

#[test]
fn matrix_and_greedy_plans_validate() {
    let (db, decks, pool) = load();
    struct Checking<'a> {
        inner: &'a mut dyn Policy,
        failures: &'a mut Vec<String>,
    }
    impl Policy for Checking<'_> {
        fn name(&self) -> String {
            self.inner.name()
        }
        fn mulligan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> u8 {
            self.inner.mulligan(st, db, me, loc_pool)
        }
        fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> plan::Plan {
            let p = self.inner.plan(st, db, me, loc_pool);
            if let Err(i) = plan::validate(st, db, me, &p) {
                self.failures.push(format!(
                    "{} seat {me} round {} play {i} illegal: {p:?}",
                    self.inner.name(),
                    st.round
                ));
            }
            p
        }
    }

    let mut failures = Vec::new();
    for g in 0..50u64 {
        let mut matrix = test_matrix(50 + g);
        let mut rand = RandomPolicy::new(90 + g);
        let mut wrap = Checking {
            inner: &mut matrix,
            failures: &mut failures,
        };
        let _ = play_game(
            &db,
            decks.clone(),
            &pool,
            200 + g,
            200,
            [&mut wrap, &mut rand],
        );
    }
    for g in 0..50u64 {
        let mut greedy = GreedyPolicy::new(70 + g);
        let mut rand = RandomPolicy::new(110 + g);
        let mut wrap = Checking {
            inner: &mut greedy,
            failures: &mut failures,
        };
        let _ = play_game(
            &db,
            decks.clone(),
            &pool,
            300 + g,
            200,
            [&mut wrap, &mut rand],
        );
    }
    assert!(
        failures.is_empty(),
        "illegal plans:\n{}",
        failures.join("\n")
    );
}

#[test]
fn same_seed_same_state_same_plan() {
    let (db, decks, pool) = load();
    let st = opening(&db, decks, pool.clone(), 3);
    for seed in [1u64, 7, 42] {
        let mut m1 = test_matrix(seed);
        let mut m2 = test_matrix(seed);
        assert_eq!(
            m1.plan(&st, &db, 0, &pool),
            m2.plan(&st, &db, 0, &pool),
            "matrix seed {seed}"
        );
        let mut g1 = GreedyPolicy::new(seed);
        let mut g2 = GreedyPolicy::new(seed);
        assert_eq!(
            g1.plan(&st, &db, 1, &pool),
            g2.plan(&st, &db, 1, &pool),
            "greedy seed {seed}"
        );
        let mut r1 = RandomPolicy::new(seed);
        let mut r2 = RandomPolicy::new(seed);
        assert_eq!(
            r1.plan(&st, &db, 0, &pool),
            r2.plan(&st, &db, 0, &pool),
            "random seed {seed}"
        );
    }
}

#[test]
fn eval_counts_vacant_armory_static_power() {
    let db = load().0;
    let blank = db.loc_id("loc-the-well").unwrap();
    let armory = db.loc_id("loc-vacant-armory").unwrap();
    let leg = db.id("king-arthur").unwrap();
    let musk = db.id("musketeer").unwrap();
    let deck: Vec<CardId> = std::iter::once(leg)
        .chain(std::iter::repeat(musk).take(24))
        .collect();

    let mut st = game::new_game(
        &db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: vec![blank; 3],
            seed: 99,
        },
    );
    game::mulligan(&db, &mut st, 0, 0);
    game::mulligan(&db, &mut st, 1, 0);
    for p in 0..2 {
        st.players[p].hand.clear();
    }
    st.phase = Phase::Plan;
    st.locations[0].id = armory;
    st.locations[0].revealed = false;
    let c = db.card(musk);
    st.board[0][0][0] = Some(Unit {
        uid: st.alloc_uid(),
        card: musk,
        owner: 0,
        power: c.power,
        health: c.health,
        damage: 0,
        traits: c.traits,
        moved_this_round: false,
        move_used: false,
        played_this_round: false,
        doomed: false,
        muted: false,
        eor_power: 0,
        eor_health: 0,
        eor_grant: Default::default(),
    });
    let hidden = evaluate(&st, &db, 0);
    st.locations[0].revealed = true;
    let revealed = evaluate(&st, &db, 0);
    assert!(
        revealed > hidden,
        "armory +1 power should raise eval: hidden={hidden} revealed={revealed}"
    );
}

#[test]
fn sample_opponent_cards_keeps_sizes_and_obeys_deck_rules() {
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    let st = opening(&db, decks, pool, 5);
    let me_before = st.players[me].clone();
    let hand_len = st.players[opp].hand.len();
    let total = st.players[opp].hand.len() + st.players[opp].deck.len();
    let prior = OppPrior::from_db(&db);
    let mut rng = Rng::new(77);
    let out = sample_opponent_cards(&st, &db, me, &prior, &mut rng);

    assert_eq!(out.players[opp].hand.len(), hand_len);
    assert_eq!(
        out.players[opp].hand.len() + out.players[opp].deck.len(),
        total
    );
    assert_eq!(out.players[me], me_before);
    assert_eq!(out.board, st.board);
    assert_eq!(out.locations, st.locations);
    assert_eq!(out.rng, st.rng);
    assert!(out.deck_delta[opp].is_empty());

    let seen = seen_cards(&st, &db, opp, &prior);
    let mut all = seen;
    all.extend(remaining_unknown(&out, opp));
    assert_legal_sampled_multiset(&db, st.players[opp].legendary, &all);
}

fn assert_kept_public_hand_delta(st: &State, uid: Uid, card: CardId, opp: usize) {
    let h = st.players[opp]
        .hand
        .iter()
        .find(|h| h.uid == uid)
        .expect("public hand uid");
    assert_eq!(h.card, card, "public hand card id must stay");
    assert_eq!(
        st.hand_deltas,
        vec![(uid, 2, 2)],
        "delta must stay on that uid only"
    );
}

/// A non-zero `hand_deltas` entry is public (Koschei returned to hand). The
/// sampler must keep that card and drop any delta on a resampled uid.
#[test]
fn sample_keeps_public_hand_delta_card() {
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    let mut st = opening(&db, decks, pool, 5);
    let koschei = db.id("koschei").unwrap();
    let musk = db.id("musketeer").unwrap();
    let wolf = db.id("big-bad-wolf").unwrap();
    let uid_k = st.alloc_uid();
    let uid_a = st.alloc_uid();
    let uid_b = st.alloc_uid();
    st.players[opp].hand = vec![
        HandCard {
            uid: uid_k,
            card: koschei,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        },
        HandCard {
            uid: uid_a,
            card: musk,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        },
        HandCard {
            uid: uid_b,
            card: wolf,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        },
    ];
    st.hand_deltas = vec![(uid_k, 2, 2)];
    st.known_hand[opp] = vec![(uid_k, koschei)];
    // Deck of other cards so a leaked Koschei would usually be overwritten.
    st.players[opp].deck = vec![musk, wolf, musk, wolf, musk];
    st.deck_delta[opp].clear();
    let prior = OppPrior::from_db(&db);

    for seed in 1u64..=80 {
        let mut rng = Rng::new(seed);
        let closed = sample_opponent_cards(&st, &db, me, &prior, &mut rng);
        assert_kept_public_hand_delta(&closed, uid_k, koschei, opp);
        let unknown_ids: Vec<Uid> = closed.players[opp]
            .hand
            .iter()
            .filter(|h| h.uid != uid_k)
            .map(|h| h.uid)
            .collect();
        assert_eq!(unknown_ids, vec![uid_a, uid_b], "seed {seed}");
        assert!(
            closed
                .hand_deltas
                .iter()
                .all(|&(u, _, _)| u == uid_k && !unknown_ids.contains(&u)),
            "seed {seed}: resampled uids must not keep a delta"
        );

        let mut rng = Rng::new(seed);
        let open = sample_hidden_hand(&st, &db, me, &mut rng, DeckInfo::Open, None);
        assert_kept_public_hand_delta(&open, uid_k, koschei, opp);
        assert!(
            !remaining_unknown(&open, opp).contains(&koschei)
                || st.players[opp].deck.contains(&koschei),
            "seed {seed}: known Koschei must not be double-counted into the unknown pool"
        );
        let open_unknown: Vec<CardId> = remaining_unknown(&open, opp);
        let mut expected_unknown = remaining_unknown(&st, opp);
        expected_unknown.sort_unstable();
        let mut got = open_unknown;
        got.sort_unstable();
        assert_eq!(
            got, expected_unknown,
            "seed {seed}: Open remaining unknown multiset"
        );
        assert_eq!(
            known_hand(&closed, me, opp),
            vec![(uid_k, koschei)],
            "seed {seed}: accessor"
        );
    }
}

/// Public-knowledge deck copies (Pumpkins) stay in the sampled deck; bounced
/// and named addToHand tokens stay at their uids.
#[test]
fn sample_pins_known_hand_and_deck() {
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    let mut st = opening(&db, decks, pool, 5);
    let musk = db.id("musketeer").unwrap();
    let wolf = db.id("big-bad-wolf").unwrap();
    let zombie = db.id("zombie").unwrap();
    let pumpkin = db.id("pumpkin").unwrap();
    let uid_b = st.alloc_uid();
    let uid_z = st.alloc_uid();
    let uid_u = st.alloc_uid();
    st.players[opp].hand = vec![
        HandCard {
            uid: uid_b,
            card: musk,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        },
        HandCard {
            uid: uid_z,
            card: zombie,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        },
        HandCard {
            uid: uid_u,
            card: wolf,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        },
    ];
    st.known_hand[opp] = vec![(uid_b, musk), (uid_z, zombie)];
    st.players[opp].deck = vec![musk, wolf, pumpkin, pumpkin, pumpkin, musk];
    st.known_deck[opp] = vec![pumpkin, pumpkin, pumpkin];
    st.deck_delta[opp].clear();
    let prior = OppPrior::from_db(&db);

    for seed in 1u64..=80 {
        for info in [DeckInfo::Closed, DeckInfo::Open] {
            let mut rng = Rng::new(seed);
            let out = sample_hidden_hand(&st, &db, me, &mut rng, info, Some(&prior));
            let bounced = out.players[opp]
                .hand
                .iter()
                .find(|h| h.uid == uid_b)
                .unwrap();
            assert_eq!(bounced.card, musk, "{info:?} seed {seed}: bounced id");
            let tok = out.players[opp]
                .hand
                .iter()
                .find(|h| h.uid == uid_z)
                .unwrap();
            assert_eq!(tok.card, zombie, "{info:?} seed {seed}: zombie id");
            let n_pump = out.players[opp]
                .deck
                .iter()
                .filter(|&&c| c == pumpkin)
                .count();
            assert_eq!(n_pump, 3, "{info:?} seed {seed}: three known Pumpkins");
            assert_eq!(
                known_deck(&out, me, opp)
                    .iter()
                    .filter(|&&c| c == pumpkin)
                    .count(),
                3,
                "{info:?} seed {seed}: accessor"
            );
        }
    }
}

/// Unknown opponent cards must be resampled. Pinning uid_u would keep wolf
/// on that slot every seed and this test would fail.
#[test]
fn sample_does_not_pin_unknown_hand_cards() {
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    let mut st = opening(&db, decks, pool, 5);
    let musk = db.id("musketeer").unwrap();
    let wolf = db.id("big-bad-wolf").unwrap();
    let pig = db.id("little-pig").unwrap();
    let uid_k = st.alloc_uid();
    let uid_u = st.alloc_uid();
    st.players[opp].hand = vec![
        HandCard {
            uid: uid_k,
            card: musk,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        },
        HandCard {
            uid: uid_u,
            card: wolf,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        },
    ];
    st.known_hand[opp] = vec![(uid_k, musk)];
    st.players[opp].deck = vec![pig, pig, pig, pig, pig];
    st.deck_delta[opp].clear();
    let prior = OppPrior::from_db(&db);

    let mut closed_changed = false;
    let mut open_changed = false;
    let mut closed_deck_changed = false;
    for seed in 1u64..=80 {
        let mut rng = Rng::new(seed);
        let closed = sample_opponent_cards(&st, &db, me, &prior, &mut rng);
        assert_eq!(
            closed.players[opp]
                .hand
                .iter()
                .find(|h| h.uid == uid_k)
                .unwrap()
                .card,
            musk
        );
        if closed.players[opp]
            .hand
            .iter()
            .find(|h| h.uid == uid_u)
            .unwrap()
            .card
            != wolf
        {
            closed_changed = true;
        }
        if closed.players[opp].deck != st.players[opp].deck {
            closed_deck_changed = true;
        }
        let mut rng = Rng::new(seed);
        let open = sample_hidden_hand(&st, &db, me, &mut rng, DeckInfo::Open, None);
        if open.players[opp]
            .hand
            .iter()
            .find(|h| h.uid == uid_u)
            .unwrap()
            .card
            != wolf
        {
            open_changed = true;
        }
    }
    assert!(
        closed_changed,
        "Closed must resample the unknown hand card (would fail if it were pinned)"
    );
    assert!(
        closed_deck_changed,
        "Closed must resample the unknown deck (would fail if true deck cards were pinned)"
    );
    assert!(
        open_changed,
        "Open must resample the unknown hand card (would fail if it were pinned)"
    );
}

/// Morgan le Fay's random cost-2-less spell and King Shahryar's extra draw
/// are hidden: Closed masking of two states that differ only in that card id
/// must match. Would fail if `temporary` / `cost_delta` still counted as known.
#[test]
fn sample_closed_does_not_peek_morgan_or_shahryar_cards() {
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    let mut st = opening(&db, decks, pool, 5);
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
    assert!(known_hand(&st, me, opp).is_empty());

    let mut alt = st.clone();
    alt.players[opp].hand[0].card = rain;
    alt.players[opp].hand[1].card = wolf;

    let mut priors = vec![OppPrior::from_db(&db)];
    if let Ok(w) = kestrel_engine::bot::WeightedLists::load(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../priors/closed-decks.json"),
        &db,
    ) {
        priors.push(OppPrior::from_db(&db).with_weighted(std::sync::Arc::new(w)));
    }
    for (pi, prior) in priors.iter().enumerate() {
        for seed in 1u64..=80 {
            let mut rng = Rng::new(seed);
            let a = sample_opponent_cards(&st, &db, me, &prior, &mut rng);
            let mut rng = Rng::new(seed);
            let b = sample_opponent_cards(&alt, &db, me, &prior, &mut rng);
            assert_eq!(
                a.players[opp].hand, b.players[opp].hand,
                "prior {pi} seed {seed}: Morgan/Shahryar ids must not leak into Closed hand"
            );
            assert_eq!(
                a.players[opp].deck, b.players[opp].deck,
                "prior {pi} seed {seed}: Morgan/Shahryar ids must not leak into Closed deck"
            );
            assert_eq!(a.players[opp].hand[0].cost_delta, -2);
            assert_eq!(a.players[opp].hand[1].discard_before_combat, Some(2));
        }
    }
}

#[test]
fn sample_opponent_cards_known_deck_is_submultiset() {
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    let mut st = opening(&db, decks.clone(), pool, 9);
    st.board[opp] = Default::default();
    st.players[opp].graveyard.clear();
    let arthur = &decks[1];
    let musk = db.id("musketeer").unwrap();
    let c = db.card(musk);
    let uid_musk = st.alloc_uid();
    st.board[opp][0][0] = Some(Unit {
        uid: uid_musk,
        card: musk,
        owner: opp as u8,
        power: c.power,
        health: c.health,
        damage: 0,
        traits: c.traits,
        moved_this_round: false,
        move_used: false,
        played_this_round: false,
        doomed: false,
        muted: false,
        eor_power: 0,
        eor_health: 0,
        eor_grant: Default::default(),
    });
    // Remaining = arthur minus one musketeer (now public); sizes match so no pad/drop.
    let mut rest: Vec<CardId> = arthur.clone();
    if let Some(i) = rest.iter().position(|&id| id == musk) {
        rest.remove(i);
    }
    st.players[opp].hand = rest
        .iter()
        .take(4)
        .enumerate()
        .map(|(i, &card)| HandCard {
            uid: 1000 + i as u32,
            card,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        })
        .collect();
    st.players[opp].deck = rest[4..].to_vec();
    st.deck_delta[opp].clear();
    st.players[opp].legendary = arthur[0];

    let mut prior = OppPrior::from_db(&db);
    prior.known_decks = vec![arthur.clone()];
    prior.known_deck_weight = 1.0;
    let mut rng = Rng::new(3);
    let out = sample_opponent_cards(&st, &db, me, &prior, &mut rng);
    let seen = seen_cards(&st, &db, opp, &prior);
    let mut have: std::collections::HashMap<CardId, usize> = std::collections::HashMap::new();
    for &id in arthur {
        *have.entry(id).or_insert(0) += 1;
    }
    for &id in &seen {
        if let Some(n) = have.get_mut(&id) {
            *n = n.saturating_sub(1);
        }
    }
    let sampled = remaining_unknown(&out, opp);
    let mut used: std::collections::HashMap<CardId, usize> = std::collections::HashMap::new();
    for &id in &sampled {
        *used.entry(id).or_insert(0) += 1;
    }
    for (id, n) in used {
        let allow = have.get(&id).copied().unwrap_or(0);
        assert!(
            n <= allow,
            "sampled {n} of {id} but known deck remainder allows {allow}"
        );
    }
}

fn place_unit(st: &mut State, db: &CardDb, p: usize, l: usize, s: usize, card: CardId, owner: u8) {
    let c = db.card(card);
    st.board[p][l][s] = Some(Unit {
        uid: st.alloc_uid(),
        card,
        owner,
        power: c.power,
        health: c.health,
        damage: 0,
        traits: c.traits,
        moved_this_round: false,
        move_used: false,
        played_this_round: false,
        doomed: false,
        muted: false,
        eor_power: 0,
        eor_health: 0,
        eor_grant: Default::default(),
    });
}

fn deck_multiset(deck: &[CardId]) -> HashMap<CardId, usize> {
    let mut m = HashMap::new();
    for &id in deck {
        *m.entry(id).or_insert(0) += 1;
    }
    m
}

fn legendary_public(st: &State, p: usize, legendary: CardId) -> bool {
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if st.board[p][l][s]
                .as_ref()
                .is_some_and(|u| u.card == legendary && u.owner == p as u8)
            {
                return true;
            }
        }
    }
    st.players[p].graveyard.contains(&legendary)
}

/// True deck matches public zones + hidden hand/deck (no tokens or copy drift).
fn assert_consistent_hidden_zones(
    st: &State,
    db: &CardDb,
    opp: usize,
    deck: &[CardId],
    prior: &OppPrior,
) {
    let mut have = deck_multiset(deck);
    for &id in &seen_cards(st, db, opp, prior) {
        let n = have.get_mut(&id).expect("seen card not in deck");
        *n -= 1;
        if *n == 0 {
            have.remove(&id);
        }
    }
    let leg = st.players[opp].legendary;
    if legendary_public(st, opp, leg) {
        let n = have.get_mut(&leg).expect("legendary");
        *n -= 1;
        if *n == 0 {
            have.remove(&leg);
        }
    }
    for &id in &remaining_unknown(st, opp) {
        let n = have.get_mut(&id).expect("hidden card not in deck");
        *n -= 1;
        if *n == 0 {
            have.remove(&id);
        }
    }
    assert!(have.is_empty(), "deck drift: leftover {have:?}");
}

fn assert_exact_closed_sampling(
    db: &CardDb,
    legendary: CardId,
    seen: &[CardId],
    sampled: &[CardId],
    st: &State,
    opp: usize,
) {
    let mut seen_counts: HashMap<CardId, usize> = HashMap::new();
    for &id in seen {
        *seen_counts.entry(id).or_insert(0) += 1;
    }
    let mut all = seen.to_vec();
    all.extend_from_slice(sampled);
    let mut counts: HashMap<CardId, usize> = HashMap::new();
    for &id in &all {
        let c = db.card(id);
        assert!(!c.token, "token {id} in multiset");
        *counts.entry(id).or_insert(0) += 1;
    }
    let mut distinct = 0usize;
    for (&id, &n) in &counts {
        if id == legendary {
            assert_eq!(n, 1, "legendary total count {n}");
            continue;
        }
        assert_eq!(n, 2, "card {id} has {n} copies in seen+sampled");
        distinct += 1;
    }
    assert_eq!(distinct, 12, "distinct non-Legendary ids: {distinct}");

    let leg_in_sampled = sampled.iter().filter(|&&id| id == legendary).count();
    if legendary_public(st, opp, legendary) {
        assert_eq!(
            leg_in_sampled, 0,
            "legendary is public but appears in sampled"
        );
    } else {
        assert_eq!(
            leg_in_sampled, 1,
            "legendary missing from sampled hand/deck"
        );
    }

    for (&id, &n) in &seen_counts {
        let in_sampled = sampled.iter().filter(|&&x| x == id).count();
        if n == 1 {
            assert_eq!(
                in_sampled, 1,
                "id {id} seen once must appear once in sampled; got {in_sampled}"
            );
        } else {
            assert_eq!(
                in_sampled, 0,
                "id {id} seen {n} times must not appear in sampled; got {in_sampled}"
            );
        }
    }
}

fn arthur_state_one_seen(db: &CardDb, arthur: &[CardId], musk: CardId) -> State {
    let mut st = opening(
        db,
        [arthur.to_vec(), arthur.to_vec()],
        db.supported_locations(),
        42,
    );
    let opp = 1;
    st.board[opp] = Default::default();
    st.players[opp].graveyard.clear();
    place_unit(&mut st, &db, opp, 0, 0, musk, opp as u8);
    let mut rest: Vec<CardId> = arthur.to_vec();
    if let Some(i) = rest.iter().position(|&id| id == musk) {
        rest.remove(i);
    }
    st.players[opp].hand = rest
        .iter()
        .take(4)
        .enumerate()
        .map(|(i, &card)| HandCard {
            uid: 2000 + i as u32,
            card,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        })
        .collect();
    st.players[opp].deck = rest[4..].to_vec();
    st.deck_delta[opp].clear();
    st.players[opp].legendary = arthur[0];
    st
}

fn arthur_state_seen_twice(db: &CardDb, arthur: &[CardId], musk: CardId) -> State {
    let mut st = arthur_state_one_seen(db, arthur, musk);
    let opp = 1;
    st.players[opp].graveyard.push(musk);
    let mut rest: Vec<CardId> = arthur.to_vec();
    for _ in 0..2 {
        if let Some(i) = rest.iter().position(|&id| id == musk) {
            rest.remove(i);
        }
    }
    st.players[opp].hand = rest
        .iter()
        .take(4)
        .enumerate()
        .map(|(i, &card)| HandCard {
            uid: 3000 + i as u32,
            card,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        })
        .collect();
    st.players[opp].deck = rest[4..].to_vec();
    st
}

#[test]
fn closed_sampling_keeps_pair_of_seen_cards() {
    let (db, decks, pool) = load();
    let me = 0;
    let opp = 1;
    let arthur = &decks[1];
    let bagheera = db.id("bagheera").unwrap();
    let lancelot = db.id("lancelot").unwrap();

    let scenarios: Vec<(&str, State)> = vec![
        ("one_seen", arthur_state_one_seen(&db, arthur, bagheera)),
        ("seen_twice", arthur_state_seen_twice(&db, arthur, bagheera)),
        ("mixed_seen", {
            let mut st = opening(
                &db,
                [arthur.to_vec(), arthur.to_vec()],
                db.supported_locations(),
                51,
            );
            st.board[opp] = Default::default();
            st.players[opp].graveyard.clear();
            place_unit(&mut st, &db, opp, 0, 0, bagheera, opp as u8);
            place_unit(&mut st, &db, opp, 0, 1, lancelot, opp as u8);
            st.players[opp].graveyard.push(lancelot);
            let mut rest: Vec<CardId> = arthur.to_vec();
            for _ in 0..1 {
                if let Some(i) = rest.iter().position(|&x| x == bagheera) {
                    rest.remove(i);
                }
            }
            for _ in 0..2 {
                if let Some(i) = rest.iter().position(|&x| x == lancelot) {
                    rest.remove(i);
                }
            }
            st.players[opp].hand = rest
                .iter()
                .take(4)
                .enumerate()
                .map(|(i, &card)| HandCard {
                    uid: 4000 + i as u32,
                    card,
                    cost_delta: 0,
                    temporary: false,
                    discard_before_combat: None,
                    muted: false,
                    paid_cost: 0,
                })
                .collect();
            st.players[opp].deck = rest[4..].to_vec();
            st.deck_delta[opp].clear();
            st.players[opp].legendary = arthur[0];
            st
        }),
    ];

    let prior = OppPrior::from_db(&db);
    for (name, st) in &scenarios {
        assert_consistent_hidden_zones(st, &db, opp, arthur, &prior);
        for seed in 0..50u64 {
            let mut rng = Rng::new(seed.wrapping_mul(991));
            let out = sample_opponent_cards(st, &db, me, &prior, &mut rng);
            let seen = seen_cards(st, &db, opp, &prior);
            let sampled = remaining_unknown(&out, opp);
            assert_exact_closed_sampling(&db, st.players[opp].legendary, &seen, &sampled, st, opp);
        }
        let mut prior_known = prior.clone();
        prior_known.known_decks = vec![arthur.clone()];
        prior_known.known_deck_weight = 1.0;
        let mut rng = Rng::new(7);
        let out = sample_opponent_cards(st, &db, me, &prior_known, &mut rng);
        let seen = seen_cards(st, &db, opp, &prior);
        let sampled = remaining_unknown(&out, opp);
        assert_exact_closed_sampling(&db, st.players[opp].legendary, &seen, &sampled, st, opp);
        let _ = (name, pool.clone());
    }
}

#[test]
fn seen_cards_ignores_units_not_owned_by_player() {
    let (db, decks, pool) = load();
    let prior = OppPrior::from_db(&db);
    let opp = 1;
    let me = 0;
    let mut st = opening(&db, decks, pool, 88);
    st.board[opp] = Default::default();
    st.players[opp].graveyard.clear();
    let bagheera = db.id("bagheera").unwrap();
    place_unit(&mut st, &db, opp, 0, 0, bagheera, me as u8);
    assert!(
        seen_cards(&st, &db, opp, &prior).is_empty(),
        "opponent seen_cards must ignore units they do not own"
    );
    st.players[opp].graveyard.push(bagheera);
    assert_eq!(
        seen_cards(&st, &db, opp, &prior),
        vec![bagheera],
        "graveyard counts toward owner's seen cards"
    );
}

#[test]
fn opp_prior_generated_includes_effect_created_collectibles() {
    let (db, _, _) = load();
    let prior = OppPrior::from_db(&db);
    let has = |name: &str| {
        let id = db.id(name).unwrap();
        prior.is_generated(id)
    };
    assert!(has("defense-matrix"), "king-arthur gameStart addToHand");
    assert!(has("musketeer"), "three-musketeers summon");
    assert!(has("merlins-prophecy"), "merlin transform/summon chain");
    assert!(!db.card(db.id("little-pig").unwrap()).token || !has("little-pig"));
    assert!(
        !has("little-pig"),
        "tokens are not collectible generated ids"
    );
}

#[test]
fn seen_cards_skips_generated_collectibles() {
    let (db, decks, pool) = load();
    let prior = OppPrior::from_db(&db);
    let opp = 1;
    let mut st = opening(&db, decks, pool, 91);
    st.board[opp] = Default::default();
    st.players[opp].graveyard.clear();
    let matrix = db.id("defense-matrix").unwrap();
    st.players[opp].graveyard.push(matrix);
    assert!(
        seen_cards(&st, &db, opp, &prior).is_empty(),
        "generated collectible in graveyard must not count as deck evidence"
    );
}

#[test]
fn pad_from_decklist_respects_seen_remainder_and_legendary() {
    let (db, decks, _) = load();
    let arthur = &decks[1];
    let prior = OppPrior::from_db(&db);
    let me = 0;
    let opp = 1;
    let bagheera = db.id("bagheera").unwrap();
    let mut st = arthur_state_one_seen(&db, arthur, bagheera);
    let legendary = st.players[opp].legendary;
    let decklist: Vec<CardId> = arthur.to_vec();
    let seen = seen_cards(&st, &db, opp, &prior);
    assert_eq!(seen.iter().filter(|&&id| id == bagheera).count(), 1);

    let mut remaining: Vec<CardId> = Vec::new();
    let first = pad_from_decklist(&decklist, &remaining, &seen, legendary, &st, opp).unwrap();
    assert!(
        first == bagheera || first == legendary,
        "unexpected first pad id {first}"
    );
    remaining.push(first);
    if first != bagheera {
        assert_eq!(
            pad_from_decklist(&decklist, &remaining, &seen, legendary, &st, opp),
            Some(bagheera),
            "second pad supplies the unseen bagheera copy"
        );
        remaining.push(bagheera);
    }
    assert_ne!(
        pad_from_decklist(&decklist, &remaining, &seen, legendary, &st, opp),
        Some(bagheera),
        "must not pad a third bagheera while one is already seen and one is in remainder"
    );
}

#[test]
fn padding_under_overcounted_board_stays_legal() {
    let (db, decks, _) = load();
    let arthur = &decks[1];
    let prior = OppPrior::from_db(&db);
    let me = 0;
    let opp = 1;
    let bagheera = db.id("bagheera").unwrap();
    let mut st = arthur_state_seen_twice(&db, arthur, bagheera);
    place_unit(&mut st, &db, opp, 1, 0, bagheera, opp as u8);
    for seed in 0..50u64 {
        let mut rng = Rng::new(seed + 9900);
        let out = sample_opponent_cards(&st, &db, me, &prior, &mut rng);
        let seen = seen_cards(&st, &db, opp, &prior);
        let sampled = remaining_unknown(&out, opp);
        assert_no_copy_violation(&db, &seen, &sampled, st.players[opp].legendary, &st, opp);
    }
}

fn assert_no_copy_violation(
    db: &CardDb,
    seen: &[CardId],
    sampled: &[CardId],
    legendary: CardId,
    st: &State,
    opp: usize,
) {
    let mut counts: HashMap<CardId, usize> = HashMap::new();
    for &id in seen.iter().chain(sampled.iter()) {
        let c = db.card(id);
        assert!(!c.token, "token {id}");
        *counts.entry(id).or_insert(0) += 1;
    }
    if legendary_public(st, opp, legendary) {
        *counts.entry(legendary).or_insert(0) += 1;
    }
    for (&id, &n) in &counts {
        let max = if id == legendary { 1 } else { 2 };
        assert!(
            n <= max,
            "id {id} has {n} copies across seen+sampled (+public leg); max {max}"
        );
    }
}

#[test]
fn closed_sampling_padding_rate_report() {
    SAMPLE_OPPONENT_CALLS.store(0, Ordering::Relaxed);
    SAMPLE_OPPONENT_PAD_EVENTS.store(0, Ordering::Relaxed);
    let (db, decks, pool) = load();
    for g in 0..200u64 {
        let mut matrix = test_matrix(1 + g);
        matrix.deck_info = DeckInfo::Closed;
        let mut greedy = GreedyPolicy::new(10_000 + g);
        greedy.deck_info = DeckInfo::Closed;
        let mut rand = RandomPolicy::new(20_000 + g);
        let _ = play_game(
            &db,
            decks.clone(),
            &pool,
            30_000 + g,
            200,
            [&mut matrix, &mut greedy],
        );
        let _ = play_game(
            &db,
            decks.clone(),
            &pool,
            40_000 + g,
            200,
            [&mut greedy, &mut rand],
        );
    }
    let calls = SAMPLE_OPPONENT_CALLS.load(Ordering::Relaxed);
    let pads = SAMPLE_OPPONENT_PAD_EVENTS.load(Ordering::Relaxed);
    assert!(calls > 0, "expected sample_opponent_cards during games");
    let rate = pads as f64 / calls as f64;
    eprintln!("closed_sampling_padding_rate: pads={pads} calls={calls} rate={rate:.6}");
}

fn assert_legal_sampled_multiset(db: &CardDb, legendary: CardId, cards: &[CardId]) {
    let mut counts: std::collections::HashMap<CardId, usize> = std::collections::HashMap::new();
    for &id in cards {
        let c = db.card(id);
        assert!(!c.token, "token {id} in sampled remainder");
        *counts.entry(id).or_insert(0) += 1;
    }
    let mut distinct = 0usize;
    for (&id, &n) in &counts {
        if id == legendary {
            assert!(n <= 1, "legendary appears {n} times");
            continue;
        }
        assert!(n <= 2, "card {id} has {n} copies");
        distinct += 1;
    }
    assert!(
        distinct <= 12,
        "more than 12 distinct non-Legendary ids: {distinct}"
    );
}

/// Mid-game: a 3 HP barrier with `destroyed = 0` must outscore breaking it so it
/// respawns at 40 HP with `destroyed = 1`. A destroyed barrier has to cost more
/// than any HP / near-break / squared-damage swing can give back.
#[test]
fn eval_prefers_intact_low_barrier_over_self_break() {
    let (db, decks, pool) = load();
    let mut st = opening(&db, decks, pool, 42);
    st.round = 6;
    for p in 0..2 {
        st.players[p].mana = 6;
        st.players[p].max_mana = 6;
    }
    let musk = db.id("musketeer").unwrap();
    place_unit(&mut st, &db, 0, 1, 0, musk, 0);
    place_unit(&mut st, &db, 1, 1, 0, musk, 1);

    let mut intact = st.clone();
    intact.players[0].barriers[0].hp = 3;
    intact.players[0].barriers[0].max = BARRIER_START;
    intact.players[0].barriers[0].respawned = false;
    intact.players[0].destroyed = 0;

    let mut broken = intact.clone();
    broken.players[0].barriers[0].hp = BARRIER_RESPAWN;
    broken.players[0].barriers[0].max = BARRIER_RESPAWN;
    broken.players[0].barriers[0].respawned = true;
    broken.players[0].destroyed = 1;

    let ea = evaluate(&intact, &db, 0);
    let eb = evaluate(&broken, &db, 0);
    eprintln!("eval intact-3hp={ea} broken-respawn-40hp-destroyed1={eb}");
    assert!(
        ea > eb,
        "destroyed barrier must cost more than HP respawn: intact={ea} broken={eb}"
    );
}

/// eval_v1 is the frozen pre-mana weights; Default / evaluate is eval_v2.
#[test]
fn eval_v1_ignores_mana_terms() {
    let (db, decks, pool) = load();
    let st = opening(&db, decks, pool, 7);
    let mut more = st.clone();
    more.players[0].max_mana += 1;
    more.players[0].bonus_next_round += 1;
    let v1_0 = evaluate_weighted(&st, &db, 0, &EvalWeights::v1());
    let v1_1 = evaluate_weighted(&more, &db, 0, &EvalWeights::v1());
    assert_eq!(
        v1_0.to_bits(),
        v1_1.to_bits(),
        "eval_v1 must ignore max_mana / bonus_next_round"
    );
    assert_eq!(
        evaluate(&st, &db, 0).to_bits(),
        evaluate_weighted(&st, &db, 0, &EvalWeights::v2()).to_bits(),
        "evaluate() is eval_v2"
    );
    assert!(
        evaluate(&more, &db, 0) > evaluate(&st, &db, 0),
        "eval_v2 must still score the mana terms"
    );
}

/// Two otherwise identical positions: +1 `max_mana` must raise the eval.
#[test]
fn eval_prefers_higher_max_mana() {
    let (db, decks, pool) = load();
    let st = opening(&db, decks, pool, 7);
    let mut more = st.clone();
    more.players[0].max_mana += 1;
    let e0 = evaluate(&st, &db, 0);
    let e1 = evaluate(&more, &db, 0);
    assert!(e1 > e0, "max_mana +1 must raise eval: base={e0} plus={e1}");
}

/// Same idea for `bonus_next_round` (Rumple): the next-round mana bump is not free.
#[test]
fn eval_prefers_bonus_next_round() {
    let (db, decks, pool) = load();
    let st = opening(&db, decks, pool, 7);
    let mut more = st.clone();
    more.players[0].bonus_next_round += 1;
    let e0 = evaluate(&st, &db, 0);
    let e1 = evaluate(&more, &db, 0);
    assert!(
        e1 > e0,
        "bonus_next_round +1 must raise eval: base={e0} plus={e1}"
    );
}

fn own_barrier_lightning(st: &mut State, db: &CardDb) -> plan::Plan {
    st.players[0].hand.clear();
    st.players[0].mana = 10;
    let ls = db.id("lightning-strike").unwrap();
    let uid = st.alloc_uid();
    st.players[0].hand.push(HandCard {
        uid,
        card: ls,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    vec![Play::Spell {
        hand: uid,
        targets: vec![Target::Barrier { p: 0, l: 0 }],
        choices: vec![],
    }]
}

/// Own-barrier lightning does not improve eval vs pass, so prune drops it —
/// because of the score, not because the target is on our side.
#[test]
fn prune_plan_drops_lightning_on_own_barrier() {
    let (db, decks, pool) = load();
    let mut st = opening(&db, decks, pool, 7);
    let plan = own_barrier_lightning(&mut st, &db);
    assert_eq!(plan::validate(&st, &db, 0, &plan), Ok(()));
    let with = score_plan_vs_pass(&st, &db, 0, &plan);
    let empty: plan::Plan = Vec::new();
    let without = score_plan_vs_pass(&st, &db, 0, &empty);
    assert!(
        without + 1e-4 >= with,
        "fixture must not improve vs pass: with={with} without={without}"
    );
    let pruned = prune_plan(&st, &db, 0, plan, true, |pl| {
        score_plan_vs_pass(&st, &db, 0, pl)
    });
    assert!(
        pruned.is_empty(),
        "own-barrier lightning that does not improve should prune: {pruned:?}"
    );
}

/// Same own-barrier lightning is kept when the score *with* it is strictly better.
/// Prune never filters by target side.
#[test]
fn prune_plan_keeps_self_target_when_score_improves() {
    let (db, decks, pool) = load();
    let mut st = opening(&db, decks, pool, 7);
    let plan = own_barrier_lightning(&mut st, &db);
    assert_eq!(plan::validate(&st, &db, 0, &plan), Ok(()));
    let pruned = prune_plan(&st, &db, 0, plan.clone(), true, |pl| {
        if pl.is_empty() {
            0.0
        } else {
            1.0
        }
    });
    assert_eq!(
        pruned, plan,
        "a self-target that scores strictly better must stay: {pruned:?}"
    );
}

/// Defense Matrix on our 1 HP pig facing a 3-power wolf: shield saves the unit,
/// so the own-side target stays.
#[test]
fn prune_plan_keeps_helpful_own_side_spell() {
    let (db, decks, pool) = load();
    let mut st = opening(&db, decks, pool, 7);
    st.players[0].hand.clear();
    st.players[0].mana = 10;
    let pig = db.id("little-pig").unwrap();
    let wolf = db.id("big-bad-wolf").unwrap();
    place_unit(&mut st, &db, 0, 0, 0, pig, 0);
    place_unit(&mut st, &db, 1, 0, 0, wolf, 1);
    let dm = db.id("defense-matrix").unwrap();
    let uid = st.alloc_uid();
    st.players[0].hand.push(HandCard {
        uid,
        card: dm,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    let plan = vec![Play::Spell {
        hand: uid,
        targets: vec![Target::Char { p: 0, l: 0, s: 0 }],
        choices: vec![],
    }];
    assert_eq!(plan::validate(&st, &db, 0, &plan), Ok(()));
    let with = score_plan_vs_pass(&st, &db, 0, &plan);
    let empty: plan::Plan = Vec::new();
    let without = score_plan_vs_pass(&st, &db, 0, &empty);
    assert!(
        with > without + 1e-4,
        "own-side shield must improve vs pass: with={with} without={without}"
    );
    let pruned = prune_plan(&st, &db, 0, plan.clone(), true, |pl| {
        score_plan_vs_pass(&st, &db, 0, pl)
    });
    assert_eq!(pruned, plan, "helpful own-side spell must stay: {pruned:?}");
}

/// Cowardly Lion (5 HP, no Move) dies only if Lightning Strike (3 damage)
/// resolves twice. Climb adds the best singleton first, so Prophecy-then-
/// Lightning is not reachable unless candidate generation injects or reorders
/// that pair.
fn prophecy_then_lightning_kill_fixture(
) -> (kestrel_engine::db::CardDb, State, Vec<LocId>, Uid, Uid) {
    let db = {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
        CardDb::load_dir(&dir).unwrap()
    };
    let leg = db.id("king-arthur").unwrap();
    let v = db.id("musketeer").unwrap();
    let deck: Vec<CardId> = std::iter::once(leg)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    let well = db.loc_id("loc-the-well").unwrap();
    let mut st = game::new_game(
        &db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: vec![well; 3],
            seed: 7,
        },
    );
    game::mulligan(&db, &mut st, 0, 0);
    game::mulligan(&db, &mut st, 1, 0);
    for p in 0..2 {
        st.players[p].hand.clear();
        st.players[p].graveyard.clear();
        st.gy_delta[p].clear();
        st.players[p].mana = 10;
        st.players[p].max_mana = 10;
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                st.board[p][l][s] = None;
            }
        }
    }
    st.priority = 0;
    for loc in st.locations.iter_mut() {
        loc.id = well;
        loc.revealed = true;
    }
    // 5 HP, no Move: 3 damage leaves it alive, 6 (Prophecy + Lightning) kills.
    // A movable unit (Roo) can walk off the target and the matrix correctly
    // refuses the pair vs that mix.
    let lion = db.id("cowardly-lion").unwrap();
    place_unit(&mut st, &db, 1, 0, 0, lion, 1);
    let prop = db.id("merlins-prophecy").unwrap();
    let ls = db.id("lightning-strike").unwrap();
    let prop_uid = st.alloc_uid();
    let ls_uid = st.alloc_uid();
    st.players[0].hand.push(HandCard {
        uid: prop_uid,
        card: prop,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    st.players[0].hand.push(HandCard {
        uid: ls_uid,
        card: ls,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    (db, st, vec![well; 3], prop_uid, ls_uid)
}

fn is_prophecy_then_lightning_on_lion(plan: &plan::Plan, prop_uid: Uid, ls_uid: Uid) -> bool {
    plan.windows(2).any(|w| {
        matches!(
            &w[0],
            Play::Spell {
                hand,
                targets,
                ..
            } if *hand == prop_uid && targets.is_empty()
        ) && matches!(
            &w[1],
            Play::Spell {
                hand,
                targets,
                ..
            } if *hand == ls_uid
                && targets == &vec![Target::Char { p: 1, l: 0, s: 0 }]
        )
    })
}

/// Candidate generation must include Prophecy immediately before Lightning on
/// the 5 HP Lion, and the matrix bot must choose that plan (double resolve kills).
#[test]
fn candidates_and_matrix_play_repeat_enabler_before_spell() {
    let (db, st, pool, prop_uid, ls_uid) = prophecy_then_lightning_kill_fixture();
    let mut rng = Rng::new(1);
    // n=2 is empty + greedy only — no random luck. The pair must still appear.
    let cands = candidates(
        &st,
        &db,
        0,
        2,
        &mut rng,
        &Default::default(),
        None,
        true,
        0,
        None,
        true,
    );
    assert!(
        cands
            .iter()
            .any(|p| is_prophecy_then_lightning_on_lion(p, prop_uid, ls_uid)),
        "candidates must include Prophecy then Lightning on the Lion; greedy={:?} cands={cands:?}",
        greedy_plan(&st, &db, 0, &mut Rng::new(1), &Default::default()),
    );

    let mut bot = MatrixPolicy::new(1);
    bot.worlds = 1;
    bot.cands = 2;
    bot.iters = 400;
    bot.deterministic = true;
    bot.deck_info = DeckInfo::Open;
    let chosen = bot.plan(&st, &db, 0, &pool);
    assert!(
        is_prophecy_then_lightning_on_lion(&chosen, prop_uid, ls_uid),
        "matrix must choose Prophecy then Lightning on the Lion, got {chosen:?}"
    );
}

/// Wrong-order [Lightning, Prophecy] is a wasted pair; prune must not drop the
/// enabler — it should reorder to Prophecy first when that scores better.
#[test]
fn prune_plan_reorders_repeat_enabler_before_spell() {
    let (db, st, _pool, prop_uid, ls_uid) = prophecy_then_lightning_kill_fixture();
    let wrong = vec![
        Play::Spell {
            hand: ls_uid,
            targets: vec![Target::Char { p: 1, l: 0, s: 0 }],
            choices: vec![],
        },
        Play::Spell {
            hand: prop_uid,
            targets: vec![],
            choices: vec![],
        },
    ];
    assert_eq!(plan::validate(&st, &db, 0, &wrong), Ok(()));
    let pruned = prune_plan(&st, &db, 0, wrong, true, |pl| {
        score_plan_vs_pass(&st, &db, 0, pl)
    });
    assert!(
        is_prophecy_then_lightning_on_lion(&pruned, prop_uid, ls_uid),
        "prune must keep Prophecy immediately before Lightning, got {pruned:?}"
    );
}

/// 60 matrix-vs-greedy games. A damaging/destroying spell on the bot's own
/// character, barrier, or empty space is logged. The test fails only when the
/// plan is not strictly better with that play than without. Improving
/// self-targets stay (logged as allowed).
#[test]
fn matrix_self_damage_only_when_it_improves() {
    let (db, decks, pool) = load();
    let games = 60u64;
    let seed = 1u64;
    let mut wasted = Vec::new();
    let mut allowed = Vec::new();
    for g in 0..games {
        let mut matrix = MatrixPolicy::new(seed.wrapping_mul(0x9E37_79B9) ^ (g.wrapping_mul(2)));
        let mut greedy =
            GreedyPolicy::new(seed.wrapping_mul(0x7F4A_7C15) ^ (g.wrapping_mul(2).wrapping_add(1)));
        let a_is_p0 = g % 2 == 0;
        let mut wrap = SelfTargetProbe {
            inner: &mut matrix,
            wasted: &mut wasted,
            allowed: &mut allowed,
            game: g,
        };
        let game_seed = seed + g;
        if a_is_p0 {
            let _ = play_game(
                &db,
                decks.clone(),
                &pool,
                game_seed,
                200,
                [&mut wrap, &mut greedy],
            );
        } else {
            let _ = play_game(
                &db,
                decks.clone(),
                &pool,
                game_seed,
                200,
                [&mut greedy, &mut wrap],
            );
        }
    }
    eprintln!(
        "self-target probe: wasted={} allowed={} over {games} games",
        wasted.len(),
        allowed.len()
    );
    for line in allowed.iter().chain(wasted.iter()) {
        eprintln!("{line}");
    }
    assert!(
        wasted.is_empty(),
        "matrix self-targeted a damage/destroy spell without a strictly better score ({}):\n{}",
        wasted.len(),
        wasted.join("\n")
    );
}

struct SelfTargetProbe<'a> {
    inner: &'a mut dyn Policy,
    wasted: &'a mut Vec<String>,
    allowed: &'a mut Vec<String>,
    game: u64,
}

impl Policy for SelfTargetProbe<'_> {
    fn name(&self) -> String {
        self.inner.name()
    }
    fn mulligan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> u8 {
        self.inner.mulligan(st, db, me, loc_pool)
    }
    fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> plan::Plan {
        let p = self.inner.plan(st, db, me, loc_pool);
        for (i, play) in p.iter().enumerate() {
            let Some(desc) = self_hostile_target_desc(st, db, me, play) else {
                continue;
            };
            let mut without = p.clone();
            without.remove(i);
            let with_s = score_plan_vs_pass(st, db, me, &p);
            let without_s = score_plan_vs_pass(st, db, me, &without);
            let line = format!(
                "game {} round {} seat {me} {desc} with={with_s:.6} without={without_s:.6} plan={p:?}",
                self.game,
                st.round
            );
            if with_s > without_s + 1e-4 {
                self.allowed.push(line);
            } else if (with_s - without_s).abs() <= 1e-4 && (with_s >= 1.0 - 1e-4 || with_s <= 1e-4)
            {
                // Already a terminal win/loss; a self-target cannot improve the score.
            } else {
                self.wasted.push(line);
            }
        }
        p
    }
}

fn score_plan_vs_pass(st: &State, db: &CardDb, me: usize, plan: &plan::Plan) -> f32 {
    let empty: plan::Plan = Vec::new();
    let mut fork = st.clone();
    if me == 0 {
        game::resolve_round(db, &mut fork, [plan, &empty]);
    } else {
        game::resolve_round(db, &mut fork, [&empty, plan]);
    }
    evaluate(&fork, db, me)
}

fn self_hostile_target_desc(st: &State, db: &CardDb, me: usize, play: &Play) -> Option<String> {
    let Play::Spell { hand, targets, .. } = play else {
        return None;
    };
    let card = st.players[me]
        .hand
        .iter()
        .find(|h| h.uid == *hand)
        .map(|h| h.card)?;
    let mut sels = Vec::new();
    if let Some(b) = &db.card(card).spell {
        collect_chosen_damage_destroy(db, &b.effects, &mut sels);
    }
    if sels.is_empty() {
        return None;
    }
    let mut kinds = Vec::new();
    for t in targets {
        if !sels.iter().any(|sel| chosen_sel_can_hit_own(sel, me, t)) {
            continue;
        }
        match t {
            Target::Char { p, l, s } if *p as usize == me => {
                if st.board[me][*l as usize][*s as usize].is_some() {
                    kinds.push(format!("own-character L{l}s{s}"));
                } else {
                    kinds.push(format!("own-empty L{l}s{s}"));
                }
            }
            Target::Barrier { p, l } if *p as usize == me => {
                kinds.push(format!("own-barrier L{l}"));
            }
            _ => {}
        }
    }
    if kinds.is_empty() {
        return None;
    }
    Some(format!("{} → {}", db.card(card).id, kinds.join(",")))
}

fn chosen_sel_can_hit_own(sel: &kestrel_engine::card::Selector, me: usize, t: &Target) -> bool {
    if sel.pick != Pick::Chosen {
        return false;
    }
    let own_ok = matches!(sel.side.unwrap_or(Side::Any), Side::Ally | Side::Any);
    if !own_ok {
        return false;
    }
    let of = sel.of.unwrap_or(Of::Character);
    match t {
        Target::Char { p, .. } if *p as usize == me => {
            matches!(of, Of::Character | Of::CharacterOrBarrier)
        }
        Target::Barrier { p, .. } if *p as usize == me => {
            matches!(of, Of::Barrier | Of::CharacterOrBarrier)
        }
        _ => false,
    }
}

fn collect_chosen_damage_destroy<'a>(
    db: &'a CardDb,
    effects: &'a [Effect],
    out: &mut Vec<&'a kestrel_engine::card::Selector>,
) {
    for e in effects {
        match e {
            Effect::Damage { target, .. } if target.pick == Pick::Chosen => out.push(target),
            Effect::Destroy { target, .. } if target.pick == Pick::Chosen => out.push(target),
            Effect::Choose { options } => {
                for o in options {
                    collect_chosen_damage_destroy(db, o, out);
                }
            }
            Effect::If {
                then, otherwise, ..
            } => {
                collect_chosen_damage_destroy(db, then, out);
                if let Some(o) = otherwise {
                    collect_chosen_damage_destroy(db, o, out);
                }
            }
            Effect::Chance { effects, .. } | Effect::Delayed { effects, .. } => {
                collect_chosen_damage_destroy(db, effects, out);
            }
            Effect::Cast { card } => {
                if let Ok(id) = db.id(card) {
                    if let Some(b) = &db.card(id).spell {
                        collect_chosen_damage_destroy(db, &b.effects, out);
                    }
                }
            }
            _ => {}
        }
    }
}

fn mix_sum(m: &MatrixPolicy) -> f32 {
    m.last_mix().expect("matrix stores last_mix").1.iter().sum()
}

/// `deep=K` re-solves a valid mixed strategy and actually searches a next round
/// on ordinary openings (`last_deep_max_delta` is the sabotage tripwire).
#[test]
fn deep_resolves_a_normalized_mix_and_changes_nonterminal_leaves() {
    let (db, decks, pool) = load();
    let mut saw_refine = false;
    for seed in [1u64, 7, 11, 42] {
        let st = opening(&db, decks.clone(), pool.clone(), seed);
        let mut m = test_matrix(1000 + seed);
        m.deep = 6;
        m.deep_cands = 4;
        m.deep_iters = 80;
        m.deterministic = true;
        let _ = m.plan(&st, &db, 0, &pool);
        let s = mix_sum(&m);
        assert!(
            (s - 1.0).abs() < 1e-4,
            "seed={seed} mix sum {s} mix={:?}",
            m.last_mix().unwrap().1
        );
        assert!(
            m.last_deep_max_delta().is_some(),
            "seed={seed}: deep should record a delta"
        );
        if m.last_deep_subgames() > 0 {
            saw_refine = true;
        }
        if m.last_deep_max_delta().unwrap() > 1e-4 {
            saw_refine = true;
        }
    }
    assert!(saw_refine, "expected a depth-2 sub-game on an opening");
    // Sabotage tripwire: v₂ = round-1 A leaves max_delta at 0.
    let mut m = test_matrix(1000 + 7);
    m.deep = 6;
    m.deep_cands = 4;
    m.deep_iters = 80;
    m.deterministic = true;
    let st = opening(&db, decks.clone(), pool.clone(), 7);
    let _ = m.plan(&st, &db, 0, &pool);
    let delta = m.last_deep_max_delta().expect("deep records |v2-A|");
    assert!(
        delta > 1e-4,
        "depth-2 value must differ from the round-1 leaf (delta={delta}; sabotage: return A unchanged)"
    );
}

fn put_named(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, name: &str) {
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
        eor_grant: Default::default(),
    });
}

/// Both seats empty-handed, P0 is one unblocked hit from losing: every resolved
/// pair is terminal, so `deep` must keep the exact 0/1 value and skip sub-games.
#[test]
fn deep_keeps_exact_terminal_leaf() {
    let (db, decks, pool) = load();
    let blank = db.loc_id("loc-the-well").unwrap();
    let mut st = game::new_game(
        &db,
        &Setup {
            decks,
            location_pool: vec![blank; 3],
            seed: 3,
        },
    );
    game::mulligan(&db, &mut st, 0, 0);
    game::mulligan(&db, &mut st, 1, 0);
    for p in 0..2 {
        st.players[p].hand.clear();
        st.players[p].graveyard.clear();
        st.gy_delta[p].clear();
        st.gy_muted[p].clear();
    }
    st.priority = 0;
    for loc in st.locations.iter_mut() {
        loc.id = blank;
        loc.revealed = true;
    }
    st.players[0].destroyed = 1;
    for l in 0..LOCATIONS {
        st.players[0].barriers[l].hp = 1;
        put_named(&db, &mut st, 1, l, 0, "paul-bunyan");
    }

    let mut m = test_matrix(9);
    m.worlds = 2;
    m.cands = 4;
    m.deep = 6;
    m.deep_cands = 4;
    m.deep_iters = 50;
    m.deterministic = true;
    m.deck_info = DeckInfo::Open;
    let _ = m.plan(&st, &db, 0, &pool);
    let s = mix_sum(&m);
    assert!((s - 1.0).abs() < 1e-4, "mix sum {s}");
    assert_eq!(
        m.last_deep_subgames(),
        0,
        "terminal leaves must not spawn a depth-2 sub-game"
    );
    let v = m.last_value().expect("value");
    assert!(
        (v - 0.0).abs() < 1e-5,
        "P0 is already one barrier from losing into unblocked 10-power units; value {v}"
    );
    assert!(
        m.last_deep_max_delta().unwrap_or(1.0) < 1e-6,
        "terminal v2 must equal the round-1 exact value, delta={:?}",
        m.last_deep_max_delta()
    );
}

/// Replay the same mid-game recorder that produced
/// `engine/tests/fixtures/matrix_defaults_main.txt`. Regenerated after
/// batches A+B 0.9.1 card rules (all 64 lines remapped).
/// Closed search samples Jabberwock / Morgan from the card prior even when
/// the pigs/arthur lists omit them, so mix
/// bits move in games whose three locations are not Echo Cavern / Ashen
/// Grove. Defaults (`mutate=0`, `mutate_opp` unset, `pruneq=0`) must stay
/// bit-identical: plan, mix, and `last_value` bits. Captured with
/// `oracle=0` and `oracle=2`, ≥30 decisions each, `round >= 3`, seat 0 vs
/// `RandomPolicy`.
#[test]
fn defaults_match_origin_main_midgame() {
    let (db, decks, pool) = load();
    fn collect(
        db: &CardDb,
        decks: [Vec<CardId>; 2],
        pool: &[LocId],
        oracle: usize,
        want: usize,
    ) -> Vec<String> {
        let mut out = Vec::new();
        let mut game = 1u64;
        while out.len() < want {
            struct Rec<'a> {
                inner: &'a mut MatrixPolicy,
                game: u64,
                oracle: usize,
                out: &'a mut Vec<String>,
                want: usize,
            }
            impl Policy for Rec<'_> {
                fn name(&self) -> String {
                    self.inner.name()
                }
                fn mulligan(
                    &mut self,
                    st: &State,
                    db: &CardDb,
                    me: usize,
                    loc_pool: &[LocId],
                ) -> u8 {
                    self.inner.mulligan(st, db, me, loc_pool)
                }
                fn plan(
                    &mut self,
                    st: &State,
                    db: &CardDb,
                    me: usize,
                    loc_pool: &[LocId],
                ) -> plan::Plan {
                    let p = self.inner.plan(st, db, me, loc_pool);
                    if st.round >= 3 && self.out.len() < self.want {
                        let (mix, weights) = self.inner.last_mix().expect("mix");
                        let v = self.inner.last_value().expect("value");
                        let p_bits: Vec<u32> = weights.iter().map(|x| x.to_bits()).collect();
                        self.out.push(format!(
                            "oracle={} game={} round={} me={} plan={:?} mix={:?} p_bits={:?} v={}",
                            self.oracle,
                            self.game,
                            st.round,
                            me,
                            p,
                            mix,
                            p_bits,
                            v.to_bits()
                        ));
                    }
                    p
                }
            }
            let mut m = MatrixPolicy::new(10_000 + game);
            m.deterministic = true;
            m.oracle_iters = oracle;
            let mut rec = Rec {
                inner: &mut m,
                game,
                oracle,
                out: &mut out,
                want,
            };
            let mut rand = RandomPolicy::new(20_000 + game);
            let _ = play_game(
                db,
                decks.clone(),
                pool,
                300 + game,
                12,
                [&mut rec, &mut rand],
            );
            game += 1;
            if game > 80 {
                break;
            }
        }
        out
    }
    let a = collect(&db, decks.clone(), &pool, 0, 32);
    let b = collect(&db, decks, &pool, 2, 32);
    let golden = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/matrix_defaults_main.txt"),
    )
    .expect("golden from origin/main");
    let mut want0 = Vec::new();
    let mut want2 = Vec::new();
    let mut cur = &mut want0;
    for line in golden.lines() {
        if line.starts_with("# oracle=0") {
            cur = &mut want0;
            continue;
        }
        if line.starts_with("# oracle=2") {
            cur = &mut want2;
            continue;
        }
        if !line.is_empty() {
            cur.push(line.to_string());
        }
    }
    assert!(
        a.len() >= 30 && b.len() >= 30,
        "oracle0={} oracle2={}",
        a.len(),
        b.len()
    );
    if a != want0 || b != want2 {
        let mut out = String::from("# oracle=0\n");
        for line in &a {
            out.push_str(line);
            out.push('\n');
        }
        out.push_str("# oracle=2\n");
        for line in &b {
            out.push_str(line);
            out.push('\n');
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/matrix_defaults_main.txt");
        std::fs::write(&path, &out).unwrap();
        panic!(
            "matrix defaults drifted; wrote {} (oracle0 {} vs {}, oracle2 {} vs {})",
            path.display(),
            a.len(),
            want0.len(),
            b.len(),
            want2.len()
        );
    }
}

fn pig_vs_wolf_fixture() -> (CardDb, State, Vec<LocId>, Uid) {
    let db = {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
        CardDb::load_dir(&dir).unwrap()
    };
    let v = db.id("musketeer").unwrap();
    let leg = db.id("king-arthur").unwrap();
    let deck: Vec<CardId> = std::iter::once(leg)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    let well = db.loc_id("loc-the-well").unwrap();
    let mut st = game::new_game(
        &db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: vec![well; 3],
            seed: 3,
        },
    );
    game::mulligan(&db, &mut st, 0, 0);
    game::mulligan(&db, &mut st, 1, 0);
    for p in 0..2 {
        st.players[p].hand.clear();
        st.players[p].graveyard.clear();
        st.gy_delta[p].clear();
        st.players[p].mana = 10;
        st.players[p].max_mana = 10;
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                st.board[p][l][s] = None;
            }
        }
    }
    st.priority = 0;
    for loc in st.locations.iter_mut() {
        loc.id = well;
        loc.revealed = true;
    }
    let pig = db.id("little-pig").unwrap();
    let pig_uid = st.alloc_uid();
    st.players[0].hand.push(HandCard {
        uid: pig_uid,
        card: pig,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    let wolf = db.id("big-bad-wolf").unwrap();
    let wolf_uid = st.alloc_uid();
    st.players[1].hand.push(HandCard {
        uid: wolf_uid,
        card: wolf,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    (db, st, vec![well; 3], pig_uid)
}

fn score_pair(st: &State, db: &CardDb, me: usize, mine: &plan::Plan, theirs: &plan::Plan) -> f32 {
    let mut fork = st.clone();
    if me == 0 {
        game::resolve_round(db, &mut fork, [mine, theirs]);
    } else {
        game::resolve_round(db, &mut fork, [theirs, mine]);
    }
    evaluate(&fork, db, me)
}

/// Greedy vs pass puts our pig on the same slot the opponent's wolf occupies.
/// Moving the pig to another location is a single mutation, missing from
/// `cands=2`, and is clearly better against that mix. `mutate` must add it
/// with mix weight.
#[test]
fn mutate_finds_missing_best_reply_and_puts_mix_on_it() {
    use kestrel_engine::bot::{mutate_neighbours, NeighbourKind};
    let (db, st, pool, pig_uid) = pig_vs_wolf_fixture();
    let greedy = greedy_plan(&st, &db, 0, &mut Rng::new(1), &Default::default());
    let Play::Unit {
        hand, l: gl, s: gs, ..
    } = greedy.first().cloned().expect("greedy plays the pig")
    else {
        panic!("greedy should be a unit, got {greedy:?}");
    };
    assert_eq!(hand, pig_uid);
    let opp = greedy_plan(&st, &db, 1, &mut Rng::new(1), &Default::default());
    assert!(
        matches!(&opp.first(), Some(Play::Unit { l, s, .. }) if *l == gl && *s == gs),
        "fixture needs both greeds on the same slot; ours={greedy:?} opp={opp:?}"
    );
    let greedy_v = score_pair(&st, &db, 0, &greedy, &opp);
    let neigh = mutate_neighbours(&st, &db, 0, &greedy);
    let moved: Vec<plan::Plan> = neigh
        .into_iter()
        .filter(|(pl, k)| {
            *k == NeighbourKind::MoveUnit
                && matches!(
                    pl.first(),
                    Some(Play::Unit { hand, l, s, .. })
                        if *hand == pig_uid && (*l, *s) != (gl, gs)
                )
        })
        .map(|(pl, _)| pl)
        .collect();
    assert!(!moved.is_empty(), "need a MoveUnit neighbour of {greedy:?}");
    let (best_move, best_v) = moved
        .iter()
        .map(|pl| (pl.clone(), score_pair(&st, &db, 0, pl, &opp)))
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();
    assert!(
        best_v > greedy_v + 1e-3,
        "moved plan must beat colliding greedy vs the wolf: moved={best_v} greedy={greedy_v} {best_move:?}"
    );

    let mut rng = Rng::new(1);
    let cands = candidates(
        &st,
        &db,
        0,
        2,
        &mut rng,
        &Default::default(),
        None,
        true,
        0,
        None,
        true,
    );
    assert!(
        !cands.iter().any(|p| p == &best_move),
        "fixture broken: moved plan already a candidate {cands:?}"
    );

    let mut bot = MatrixPolicy::new(1);
    bot.worlds = 1;
    bot.cands = 2;
    bot.iters = 800;
    bot.deterministic = true;
    bot.deck_info = DeckInfo::Open;
    bot.mutate = 8;
    bot.cstats = true;
    let chosen = bot.plan(&st, &db, 0, &pool);
    let (mix, p) = bot.last_mix().expect("mix");
    let mutate_mass: f32 = mix
        .iter()
        .zip(p.iter())
        .filter(|(pl, _)| {
            matches!(
                pl.first(),
                Some(Play::Unit { hand, l, s, .. })
                    if *hand == pig_uid && (*l, *s) != (gl, gs)
            )
        })
        .map(|(_, w)| *w)
        .sum();
    assert!(
        bot.last_mutate_rows() >= 1,
        "expected a mutated row, rows={} cols={} delta={:?} mix={mix:?} chosen={chosen:?}",
        bot.last_mutate_rows(),
        bot.last_mutate_cols(),
        bot.last_mutate_delta()
    );
    assert!(
        mutate_mass > 0.05,
        "moved-pig neighbour must get mix weight; mass={mutate_mass} p={p:?} mix={mix:?} chosen={chosen:?} best={best_move:?}"
    );
    let stats = bot.cstats().expect("cstats");
    assert!(
        stats.rows[CandSource::Mutate.index()] >= 1,
        "Mutate source not recorded\n{}",
        stats.format_table()
    );
}

#[test]
fn matrix_options_mutate_parse_round_trip_from_spec() {
    let spec = kestrel_engine::bot::PolicySpec::parse("matrix@oracle=2,mutate=8,pruneq=1").unwrap();
    assert_eq!(spec.to_string(), "matrix@oracle=2,mutate=8,pruneq=1");
    let opts = spec.matrix_options().unwrap();
    assert_eq!(opts.mutate, 8);
    assert_eq!(opts.mutate_opp, None);
    assert!(opts.pruneq);
    let spec0 = kestrel_engine::bot::PolicySpec::parse("matrix@mutate=8,mutate_opp=0").unwrap();
    assert_eq!(spec0.to_string(), "matrix@mutate=8,mutate_opp=0");
    assert_eq!(spec0.matrix_options().unwrap().mutate_opp, Some(0));
    assert_eq!(MatrixOptions::parse("").unwrap(), MatrixOptions::default());
}

/// `mutate_opp=0` must not add opponent columns (and must skip the opponent
/// neighbour pool). Our-row mutate still runs.
#[test]
fn mutate_opp_zero_adds_no_columns() {
    let (db, st, pool, _pig_uid) = pig_vs_wolf_fixture();
    let mut with_opp = MatrixPolicy::new(1);
    with_opp.worlds = 1;
    with_opp.cands = 2;
    with_opp.iters = 800;
    with_opp.deterministic = true;
    with_opp.deck_info = DeckInfo::Open;
    with_opp.mutate = 8;
    with_opp.cstats = true;
    let _ = with_opp.plan(&st, &db, 0, &pool);
    let cols_default = with_opp.last_mutate_cols();

    let mut no_opp = MatrixPolicy::new(1);
    no_opp.worlds = 1;
    no_opp.cands = 2;
    no_opp.iters = 800;
    no_opp.deterministic = true;
    no_opp.deck_info = DeckInfo::Open;
    no_opp.mutate = 8;
    no_opp.mutate_opp = Some(0);
    no_opp.cstats = true;
    let _ = no_opp.plan(&st, &db, 0, &pool);
    assert_eq!(
        no_opp.last_mutate_cols(),
        0,
        "mutate_opp=0 must add no columns; default cols={cols_default} rows={}",
        no_opp.last_mutate_rows()
    );
    assert_eq!(
        no_opp.last_mutate_rows(),
        with_opp.last_mutate_rows(),
        "skipping opponent mutate must not change our-row adds"
    );
}

fn fill_pat(rows: usize, cols: usize, salt: u32) -> Vec<Vec<f32>> {
    (0..rows)
        .map(|r| {
            (0..cols)
                .map(|c| {
                    let v = r
                        .wrapping_mul(17)
                        .wrapping_add(c.wrapping_mul(13))
                        .wrapping_add(salt as usize);
                    (v % 21) as f32 * 0.03 - 0.3
                })
                .collect()
        })
        .collect()
}

fn fill_vec(n: usize, salt: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = i.wrapping_mul(19).wrapping_add(salt as usize);
            (v % 21) as f32 * 0.03 - 0.3
        })
        .collect()
}

/// Tiny layout-4 set net over the live db vocab so swapped cards are not all `<unknown>`.
fn dummy_layout4_net(db: &CardDb) -> kestrel_engine::bot::net::ValueNet {
    use kestrel_engine::bot::encode::{
        layout_json_for, set_trunk_in_dim, Vocab, HAND_DENSE, LAYOUT_VERSION_V4, LOC_DENSE,
        SLOT_DENSE,
    };
    let vocab = Vocab::from_db(db);
    let vn = vocab.len();
    let e = 4usize;
    let u = 8usize;
    let l = 8usize;
    let h = 8usize;
    let h1 = 16usize;
    let inn = set_trunk_in_dim(e, l, h, LAYOUT_VERSION_V4);
    let z = fill_pat(vn, e, 1);
    let json = serde_json::json!({
        "format_version": 1,
        "encoding": layout_json_for(LAYOUT_VERSION_V4),
        "vocab": vocab.strings,
        "arch": {
            "kind": "set",
            "emb": e,
            "hidden": [h1],
            "set_unit": u,
            "set_loc": l,
            "set_hand": h
        },
        "weights": {
            "emb_board": z.clone(),
            "emb_loc": fill_pat(vn, e, 2),
            "emb_hand": fill_pat(vn, e, 3),
            "emb_deck": fill_pat(vn, e, 4),
            "emb_opp_deck": fill_pat(vn, e, 25),
            "emb_own_gy": fill_pat(vn, e, 5),
            "emb_opp_gy": fill_pat(vn, e, 6),
            "emb_leg": fill_pat(vn, e, 7),
            "phi": [
                { "w": fill_pat(u, e + SLOT_DENSE, 8), "b": fill_vec(u, 9) },
                { "w": fill_pat(u, u, 10), "b": fill_vec(u, 11) },
            ],
            "psi": [{ "w": fill_pat(l, 2 * u + e + LOC_DENSE, 12), "b": fill_vec(l, 13) }],
            "chi": [{ "w": fill_pat(h, e + HAND_DENSE, 14), "b": fill_vec(h, 15) }],
            "layers": [
                { "w": fill_pat(h1, inn, 18), "b": fill_vec(h1, 19) },
                { "w": fill_pat(1, h1, 22), "b": [0.05] },
            ]
        },
        "meta": { "test": true }
    })
    .to_string();
    kestrel_engine::bot::net::ValueNet::from_json_with_db(&json, Some(db)).expect("layout-4 dummy")
}

fn swap_unknown_hand_and_reverse_deck(st: &mut State, opp: usize) -> bool {
    let unknown: Vec<usize> = st.players[opp]
        .hand
        .iter()
        .enumerate()
        .filter(|(_, h)| unknown_hand_card(st, opp, h))
        .map(|(i, _)| i)
        .collect();
    if unknown.is_empty() || st.players[opp].deck.is_empty() {
        return false;
    }
    let hi = unknown[0];
    let old = st.players[opp].hand[hi].card;
    let Some(di) = st.players[opp].deck.iter().position(|&c| c != old) else {
        return false;
    };
    std::mem::swap(
        &mut st.players[opp].hand[hi].card,
        &mut st.players[opp].deck[di],
    );
    st.players[opp].deck.reverse();
    st.players[opp].hand[hi].card != old
}

/// Layout-4 + `value_for_candidates` would score the real root. Refuse it.
#[test]
fn layout4_refuses_value_for_candidates() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::Arc;
    let (db, decks, pool) = load();
    let net = Arc::new(dummy_layout4_net(&db));
    let st = opening(&db, decks, pool.clone(), 1);
    let mut m = test_matrix(1);
    m.value = Some(net.clone());
    m.value_for_candidates = true;
    let err = catch_unwind(AssertUnwindSafe(|| m.plan(&st, &db, 0, &pool)));
    let msg = match err {
        Ok(_) => panic!("expected panic for layout-4 value_for_candidates"),
        Err(p) => p
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_else(|| format!("{p:?}")),
    };
    assert!(
        msg.contains("value_for_candidates") && msg.contains("layout-4"),
        "panic message: {msg}"
    );
    let spec = kestrel_engine::bot::PolicySpec::parse("matrix-net:unused.json").unwrap();
    let built = kestrel_engine::bot::build_policy(
        &spec,
        1,
        DeckInfo::Closed,
        None,
        Some(net.clone()),
        3,
        6,
    );
    // Default value_for_candidates is off, so attaching an L4 net is allowed.
    assert!(built.is_ok(), "{}", built.err().unwrap_or_default());
    let spec_cands =
        kestrel_engine::bot::PolicySpec::parse("matrix-net:unused.json@value_cands=1").unwrap();
    let err =
        kestrel_engine::bot::build_policy(&spec_cands, 1, DeckInfo::Closed, None, Some(net), 3, 6)
            .err()
            .expect("layout-4 + value_cands must fail at build_policy");
    assert!(
        err.contains("value_for_candidates") && err.contains("layout-4"),
        "{err}"
    );
}

/// Layout-4 nets may only see sampled worlds. Changing an unknown opponent
/// hand identity and the order of the remaining deck (keeping the Open pool
/// multiset) must not change the bot's plan, mix, or value.
#[test]
fn layout4_net_does_not_see_real_hidden_cards() {
    use std::sync::Arc;
    let (db, decks, pool) = load();
    let net = Arc::new(dummy_layout4_net(&db));
    assert_eq!(net.layout_version, 4);
    let me = 0;
    let opp = 1;
    let mut n = 0usize;
    for &info in &[DeckInfo::Closed, DeckInfo::Open] {
        for seed in 1u64..80 {
            let st = opening(&db, decks.clone(), pool.clone(), seed);
            let mut alt = st.clone();
            if !swap_unknown_hand_and_reverse_deck(&mut alt, opp) {
                continue;
            }
            let u0 = st.players[opp]
                .hand
                .iter()
                .position(|h| unknown_hand_card(&st, opp, h))
                .expect("unknown hand card");
            assert_ne!(
                st.players[opp].hand[u0].card, alt.players[opp].hand[u0].card,
                "seed {seed}: expected a hand-card identity change"
            );
            assert_ne!(
                st.players[opp].deck, alt.players[opp].deck,
                "seed {seed}: expected a remaining-deck order change"
            );
            let mut a = test_matrix(2000 + seed);
            a.deck_info = info;
            a.value = Some(net.clone());
            let mut b = test_matrix(2000 + seed);
            b.deck_info = info;
            b.value = Some(net.clone());
            let pa = a.plan(&st, &db, me, &pool);
            let pb = b.plan(&alt, &db, me, &pool);
            assert_eq!(pa, pb, "seed {seed} {info:?}: plan leaked hidden cards");
            let va = a.last_value().expect("value");
            let vb = b.last_value().expect("value");
            assert_eq!(
                va.to_bits(),
                vb.to_bits(),
                "seed {seed} {info:?}: value leaked hidden cards {va} vs {vb}"
            );
            let ma = a.last_mix().expect("mix");
            let mb = b.last_mix().expect("mix");
            assert_eq!(ma.0, mb.0, "seed {seed} {info:?}: mix plans leaked");
            assert_eq!(ma.1.len(), mb.1.len());
            for (x, y) in ma.1.iter().zip(mb.1.iter()) {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "seed {seed} {info:?}: mix weights leaked"
                );
            }
            n += 1;
            if n >= 8 {
                break;
            }
        }
        assert!(
            n >= 4,
            "{info:?}: need several states with an unknown opp hand card (got {n})"
        );
        n = 0;
    }
}

fn fixture_tiny_net(db: &CardDb) -> Arc<ValueNet> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../wasm/tests/fixtures/tiny_net.json");
    let bytes = std::fs::read(&p).expect("wasm/tests/fixtures/tiny_net.json");
    Arc::new(ValueNet::from_bytes_with_db(&bytes, Some(db)).expect("fixture net"))
}

fn deal(db: &CardDb, decks: [Vec<CardId>; 2], pool: Vec<LocId>, seed: u64) -> State {
    game::new_game(
        db,
        &Setup {
            decks,
            location_pool: pool,
            seed,
        },
    )
}

fn shuffle_deck(st: &mut State, p: usize, rng: &mut Rng) {
    let n = st.players[p].deck.len();
    for i in (1..n).rev() {
        let j = rng.below(i + 1);
        st.players[p].deck.swap(i, j);
        if i < st.deck_delta[p].len() && j < st.deck_delta[p].len() {
            st.deck_delta[p].swap(i, j);
        }
        if i < st.deck_muted[p].len() && j < st.deck_muted[p].len() {
            st.deck_muted[p].swap(i, j);
        }
        if let Some(m) = st.known_first_char[p] {
            let m = m as usize;
            if m == i {
                st.known_first_char[p] = Some(j as u16);
            } else if m == j {
                st.known_first_char[p] = Some(i as u16);
            }
        }
    }
}

fn shuffle_hand(st: &mut State, p: usize, rng: &mut Rng) {
    let n = st.players[p].hand.len();
    for i in (1..n).rev() {
        let j = rng.below(i + 1);
        st.players[p].hand.swap(i, j);
    }
}

fn net_mull_policy(seed: u64, k: usize, net: Arc<ValueNet>, info: DeckInfo) -> MatrixPolicy {
    let mut m = MatrixPolicy::new(seed);
    m.apply_options(&MatrixOptions::parse(&format!("mull={k}")).unwrap());
    m.value = Some(net);
    m.deck_info = info;
    m
}

#[test]
fn mull_zero_matches_cost_rule_and_draws_no_rng() {
    let (db, decks, pool) = load();
    for seed in [1u64, 2, 5, 11, 42, 99] {
        let st = deal(&db, decks.clone(), pool.clone(), seed);
        let me = 0;
        let cost = mulligan_cost_over(&st, &db, me, 4);
        let mut a = MatrixPolicy::new(seed);
        let mut b = MatrixPolicy::new(seed);
        b.apply_options(&MatrixOptions::parse("mull=0").unwrap());
        let ma = a.mulligan(&st, &db, me, &pool);
        let mb = b.mulligan(&st, &db, me, &pool);
        assert_eq!(ma, cost, "default seed {seed}");
        assert_eq!(mb, cost, "mull=0 seed {seed}");
        assert_eq!(a.rng_state(), b.rng_state(), "rng seed {seed}");
        let c = MatrixPolicy::new(seed);
        assert_eq!(c.rng_state(), a.rng_state());
    }
}

#[test]
fn unique_mulligan_masks_pair_is_twelve_classes() {
    let ids = [3u16, 8, 3, 11];
    let reps = unique_mulligan_masks(&ids, 0);
    assert_eq!(reps.len(), 12, "got {reps:?}");
    assert!(reps.contains(&1) && !reps.contains(&4));
    let cost_is_other_a = unique_mulligan_masks(&ids, 4);
    assert_eq!(cost_is_other_a.len(), 12);
    assert!(cost_is_other_a.contains(&4) && !cost_is_other_a.contains(&1));
}

#[test]
fn mull_without_net_is_cost_rule() {
    let (db, decks, pool) = load();
    for seed in [3u64, 8, 21] {
        let st = deal(&db, decks.clone(), pool.clone(), seed);
        let cost = mulligan_cost_over(&st, &db, 0, 4);
        let mut m = MatrixPolicy::new(seed);
        m.apply_options(&MatrixOptions::parse("mull=32").unwrap());
        assert!(m.value.is_none());
        let before = m.rng_state();
        let mask = m.mulligan(&st, &db, 0, &pool);
        assert_eq!(mask, cost, "seed {seed}");
        assert_eq!(
            m.rng_state(),
            before,
            "no rng draw without a net seed {seed}"
        );
    }
}

#[test]
fn mull_net_is_valid_deterministic_and_no_peek() {
    let (db, decks, pool) = load();
    let net = fixture_tiny_net(&db);
    for info in [DeckInfo::Closed, DeckInfo::Open] {
        let mut saw_non_cost = false;
        for seed in [1u64, 4, 9, 16, 25, 36] {
            let st = deal(&db, decks.clone(), pool.clone(), seed);
            let n = st.players[0].hand.len().min(8);
            let mut a = net_mull_policy(100 + seed, 32, net.clone(), info);
            let mut b = net_mull_policy(100 + seed, 32, net.clone(), info);
            let ma = a.mulligan(&st, &db, 0, &pool);
            let mb = b.mulligan(&st, &db, 0, &pool);
            assert_eq!(ma, mb, "deterministic {info:?} seed {seed}");
            assert!(
                ma < (1 << n),
                "mask {ma} has bits beyond hand len {n} seed {seed}"
            );
            if ma != mulligan_cost_over(&st, &db, 0, 4) {
                saw_non_cost = true;
            }

            let mut shuffled = st.clone();
            let mut rng = Rng::new(seed.wrapping_mul(0x9E37) ^ 0xC0FFEE);
            shuffle_hand(&mut shuffled, 1, &mut rng);
            shuffle_deck(&mut shuffled, 1, &mut rng);
            shuffle_deck(&mut shuffled, 0, &mut rng);
            let mut c = net_mull_policy(100 + seed, 32, net.clone(), info);
            let mc = c.mulligan(&shuffled, &db, 0, &pool);
            assert_eq!(
                ma, mc,
                "{info:?} seed {seed}: mask leaked hidden cards or deck order"
            );
        }
        let _ = saw_non_cost;
    }
}

#[test]
fn mull_net_ok_if_opponent_already_mulliganed() {
    let (db, decks, pool) = load();
    let net = fixture_tiny_net(&db);
    let mut st = deal(&db, decks, pool.clone(), 7);
    let opp_mask = mulligan_cost_over(&st, &db, 0, 4);
    game::mulligan(&db, &mut st, 0, opp_mask);
    assert!(st.players[0].mulliganed);
    assert!(!st.players[1].mulliganed);
    let mut m = net_mull_policy(3, 32, net, DeckInfo::Closed);
    let mask = m.mulligan(&st, &db, 1, &pool);
    let n = st.players[1].hand.len().min(8);
    assert!(mask < (1 << n), "mask {mask} hand {n}");
}

#[test]
fn matrix_options_mull_parse_display() {
    let opts = MatrixOptions::parse("mull=256").unwrap();
    assert_eq!(opts.mull, 256);
    assert_eq!(opts.to_string(), "mull=256");
    assert_eq!(MatrixOptions::parse("").unwrap().mull, 0);
    assert!(MatrixOptions::parse("").unwrap().to_string().is_empty());
    let mixed = MatrixOptions::parse("worlds=4,cands=8,mull=32").unwrap();
    assert_eq!(mixed.to_string(), "worlds=4,cands=8,mull=32");
}
