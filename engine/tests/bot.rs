//! Bot tests. Each pins a piece of `engine/src/bot/`.

use kestrel_engine::bot::{
    determinize, evaluate, play_game, regret_matching, GreedyPolicy, MatrixPolicy, Policy,
    RandomPolicy,
};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan;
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
    let det = determinize(&st, &db, me, &pool, &mut rng);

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
        if h0.temporary || h0.cost_delta != 0 {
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
        let mut b = test_matrix(1000 + seed);
        let pa = a.plan(&st, &db, me, &pool);
        let pb = b.plan(&hidden, &db, me, &pool);
        assert_eq!(pa, pb, "seed {seed}: peeked? {pa:?} vs {pb:?}");
    }
}

fn scramble_hidden(st: &mut State, opp: usize, loc_pool: &[LocId], seed: u64) {
    let mut rng = Rng::new(seed);
    let n_unknown = st.players[opp]
        .hand
        .iter()
        .filter(|h| !h.temporary && h.cost_delta == 0)
        .count();
    let mut pool: Vec<CardId> = st.players[opp]
        .hand
        .iter()
        .filter(|h| !h.temporary && h.cost_delta == 0)
        .map(|h| h.card)
        .collect();
    pool.extend_from_slice(&st.players[opp].deck);
    if pool.len() > 1 {
        let rot = n_unknown.min(pool.len() - 1).max(1);
        pool.rotate_left(rot);
    }
    let mut i = 0;
    for h in st.players[opp].hand.iter_mut() {
        if !h.temporary && h.cost_delta == 0 {
            h.card = pool[i];
            i += 1;
        }
    }
    st.players[opp].deck = pool[n_unknown..].to_vec();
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
        fn mulligan(&mut self, st: &State, db: &CardDb, me: usize) -> u8 {
            self.inner.mulligan(st, db, me)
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
    let deck: Vec<CardId> = std::iter::once(leg).chain(std::iter::repeat(musk).take(24)).collect();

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
