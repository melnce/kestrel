//! Location rarity counts and A76 weighted draw.

mod common;

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use common::*;
use kestrel_engine::bot::{
    decode_om_jobs, encode_om_jobs, resample_chance, DeckInfo, EvalWeights, InlineScorer,
    MatrixOptions, MatrixPolicy, OppModelCtx, OppModelJob, OppPrediction, PairScorer, Policy,
    ScoreCtx, ScoreJob,
};
use kestrel_engine::card::Rarity;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::rng::Rng;
use kestrel_engine::state::LOCATIONS;

fn dummy_decks(db: &CardDb) -> [Vec<u16>; 2] {
    let leg = db.id("king-arthur").unwrap();
    let v = db.id("musketeer").unwrap();
    let deck: Vec<u16> = std::iter::once(leg)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    [deck.clone(), deck]
}

fn open(db: &CardDb, pool: Vec<u16>, seed: u64) -> kestrel_engine::state::State {
    game::new_game(
        db,
        &Setup {
            decks: dummy_decks(db),
            location_pool: pool,
            seed,
        },
    )
}

#[test]
fn location_rarity_counts_match_game_091() {
    let db = load_sets();
    let mut common = 0;
    let mut rare = 0;
    let mut very_rare = 0;
    let mut ultra = 0;
    let mut unknown = 0;
    let mut off = 0;
    for loc in &db.locations {
        assert!(
            loc.unsupported().is_none(),
            "{} unsupported: {:?}",
            loc.id,
            loc.unsupported()
        );
        match loc.rarity {
            Rarity::Common => common += 1,
            Rarity::Rare => rare += 1,
            Rarity::VeryRare => very_rare += 1,
            Rarity::UltraRare => ultra += 1,
            Rarity::Unknown => unknown += 1,
        }
        if !loc.in_ranked_pool {
            off += 1;
            assert_eq!(loc.rarity, Rarity::Unknown, "{} switched off keeps unknown rarity", loc.id);
        }
    }
    assert_eq!(db.locations.len(), 71);
    assert_eq!(common, 31);
    assert_eq!(rare, 22);
    assert_eq!(very_rare, 12);
    assert_eq!(ultra, 1);
    assert_eq!(unknown, 5);
    assert_eq!(off, 5);
    assert_eq!(db.supported_locations().len(), 71);
    assert_eq!(db.default_location_pool().len(), 66);
}

#[test]
fn switched_off_locations_are_omitted_from_the_default_pool_but_still_supported() {
    let db = load_sets();
    let off = [
        "loc-ashen-grove",
        "loc-bandersnatch-burrow",
        "loc-the-robbers-den",
        "loc-training-dojo",
        "loc-wonderland",
    ];
    let ranked: HashSet<_> = db.default_location_pool().into_iter().collect();
    let supported: HashSet<_> = db.supported_locations().into_iter().collect();
    for name in off {
        let id = db.loc_id(name).expect(name);
        assert!(supported.contains(&id), "{name} must still be playable");
        assert!(!ranked.contains(&id), "{name} is switched off in the main pool");
    }
}

#[test]
fn weighted_draw_first_location_shares_and_no_repeats() {
    let db = load_sets();
    let pool = db.default_location_pool();
    let off: HashSet<_> = db
        .locations
        .iter()
        .enumerate()
        .filter(|(_, l)| !l.in_ranked_pool)
        .map(|(i, _)| i as u16)
        .collect();
    const N: usize = 20_000;
    let mut n_common = 0usize;
    let mut n_rare = 0usize;
    let mut n_vr = 0usize;
    let mut n_ur = 0usize;
    for seed in 1u64..=N as u64 {
        let st = open(&db, pool.clone(), seed);
        let ids: Vec<_> = st.locations.iter().map(|l| l.id).collect();
        assert_eq!(ids.len(), LOCATIONS);
        let uniq: HashSet<_> = ids.iter().copied().collect();
        assert_eq!(uniq.len(), LOCATIONS, "seed {seed}: repeats {ids:?}");
        for id in &ids {
            assert!(!off.contains(id), "seed {seed}: switched-off location {id}");
        }
        match db.location(ids[0]).rarity {
            Rarity::Common | Rarity::Unknown => n_common += 1,
            Rarity::Rare => n_rare += 1,
            Rarity::VeryRare => n_vr += 1,
            Rarity::UltraRare => n_ur += 1,
        }
    }
    let pct = |n| 100.0 * n as f64 / N as f64;
    let c = pct(n_common);
    let r = pct(n_rare);
    let v = pct(n_vr);
    let u = pct(n_ur);
    assert!(
        (50.0..=56.0).contains(&c),
        "common first-loc share {c:.2}% (want ~53)"
    );
    assert!(
        (37.0..=43.0).contains(&r),
        "rare first-loc share {r:.2}% (want ~40)"
    );
    assert!(
        (4.0..=8.0).contains(&v),
        "very-rare first-loc share {v:.2}% (want ~6)"
    );
    assert!(
        (0.5..=1.5).contains(&u),
        "ultra-rare first-loc share {u:.2}% (want ~1)"
    );
}

#[test]
fn explicit_multiset_pool_still_works() {
    let db = load_sets();
    // Homogeneous pool (The Well is rare). Unknown-rarity copies are the
    // switched-off locations; both must still deal three of the same id.
    let well = db.loc_id("loc-the-well").unwrap();
    let st = open(&db, vec![well; 3], 7);
    assert!(st.locations.iter().all(|l| l.id == well));
    let wonder = db.loc_id("loc-wonderland").unwrap();
    assert_eq!(db.location(wonder).rarity, Rarity::Unknown);
    let st = open(&db, vec![wonder; 3], 11);
    assert!(st.locations.iter().all(|l| l.id == wonder));
}

#[test]
fn weighted_draw_ns_per_call_vs_uniform_swap_remove() {
    let db = load_sets();
    let pool0 = db.default_location_pool();
    const N: u32 = 20_000;
    let mut rng = kestrel_engine::rng::Rng::new(1);
    let t0 = Instant::now();
    for _ in 0..N {
        let mut pool = pool0.clone();
        let _ = game::draw_location_from_pool(&db, &mut rng, &mut pool);
        let _ = game::draw_location_from_pool(&db, &mut rng, &mut pool);
        let _ = game::draw_location_from_pool(&db, &mut rng, &mut pool);
    }
    let weighted_ns = t0.elapsed().as_nanos() / (N as u128 * 3);

    let mut rng = kestrel_engine::rng::Rng::new(1);
    let t1 = Instant::now();
    for _ in 0..N {
        let mut pool = pool0.clone();
        let _ = pool.swap_remove(rng.below(pool.len()));
        let _ = pool.swap_remove(rng.below(pool.len()));
        let _ = pool.swap_remove(rng.below(pool.len()));
    }
    let uniform_ns = t1.elapsed().as_nanos() / (N as u128 * 3);
    eprintln!(
        "draw ns/call  weighted {weighted_ns}  uniform-swap_remove {uniform_ns}  (clone included, n={})",
        N * 3
    );
    // A few microseconds even with the pool clone; must not be milliseconds.
    assert!(
        weighted_ns < 20_000,
        "weighted draw {weighted_ns} ns/call is too slow for the determinizer"
    );
}

/// Bot world sampling (`resample_chance` / determinizer) uses the same A76
/// draw as `new_game`, on `default_location_pool`: weights, no switched-off
/// location, no repeat of an already-revealed location.
#[test]
fn resample_chance_follows_weights_and_skips_revealed_and_switched_off() {
    let db = load_sets();
    let pool = db.default_location_pool();
    let off: HashSet<_> = db
        .locations
        .iter()
        .enumerate()
        .filter(|(_, l)| !l.in_ranked_pool)
        .map(|(i, _)| i as u16)
        .collect();
    let revealed_id = db.loc_id("loc-open-meadow").unwrap();
    assert!(pool.contains(&revealed_id));
    assert_eq!(db.location(revealed_id).rarity, Rarity::Common);

    let mut st = open(&db, pool.clone(), 1);
    st.locations[0].id = revealed_id;
    st.locations[0].revealed = true;
    st.locations[1].revealed = false;
    st.locations[2].revealed = false;

    const N: usize = 20_000;
    let mut n_common = 0usize;
    let mut n_rare = 0usize;
    let mut n_vr = 0usize;
    let mut n_ur = 0usize;
    for seed in 1u64..=N as u64 {
        let mut rng = Rng::new(seed);
        let out = resample_chance(&st, &db, &pool, &mut rng);
        assert_eq!(out.locations[0].id, revealed_id, "seed {seed}: revealed kept");
        assert!(out.locations[0].revealed);
        let a = out.locations[1].id;
        let b = out.locations[2].id;
        assert_ne!(a, revealed_id, "seed {seed}: redraw repeats revealed");
        assert_ne!(b, revealed_id, "seed {seed}: redraw repeats revealed");
        assert_ne!(a, b, "seed {seed}: two redraws collided");
        assert!(!off.contains(&a), "seed {seed}: switched-off {a}");
        assert!(!off.contains(&b), "seed {seed}: switched-off {b}");
        match db.location(a).rarity {
            Rarity::Common | Rarity::Unknown => n_common += 1,
            Rarity::Rare => n_rare += 1,
            Rarity::VeryRare => n_vr += 1,
            Rarity::UltraRare => n_ur += 1,
        }
    }
    let pct = |n| 100.0 * n as f64 / N as f64;
    let c = pct(n_common);
    let r = pct(n_rare);
    let v = pct(n_vr);
    let u = pct(n_ur);
    assert!((50.0..=56.0).contains(&c), "common first-redraw {c:.2}%");
    assert!((37.0..=43.0).contains(&r), "rare first-redraw {r:.2}%");
    assert!((4.0..=8.0).contains(&v), "very-rare first-redraw {v:.2}%");
    assert!((0.5..=1.5).contains(&u), "ultra-rare first-redraw {u:.2}%");

    st.locations[1].id = db.loc_id("loc-the-well").unwrap();
    st.locations[1].revealed = true;
    let mut rng = Rng::new(99);
    let out = resample_chance(&st, &db, &pool, &mut rng);
    let drawn = out.locations[2].id;
    assert_eq!(out.locations[0].id, revealed_id);
    assert_eq!(out.locations[1].id, st.locations[1].id);
    assert_ne!(drawn, revealed_id);
    assert_ne!(drawn, st.locations[1].id);
    assert!(!off.contains(&drawn));
}

#[test]
fn switched_off_location_works_when_chosen_explicitly() {
    let db = load_sets();
    let wonder = db.loc_id("loc-wonderland").unwrap();
    let st = open(&db, vec![wonder; 3], 11);
    assert!(st.locations.iter().all(|l| l.id == wonder));
}

/// Nested opponent search (`predict_one` / `MatrixPolicy::plan` from the
/// opponent's seat) redraws unrevealed locations through
/// `resample_chance(st, db, loc_pool)` → [`game::draw_location_from_pool`]
/// (A76). The loc_pool is the parent's `t2_pool`, captured from the `plan`
/// argument — the same slice `new_game` and the parent determinizer use
/// (`db.default_location_pool()` in the sandbox / matchup). Helpers receive
/// that pool via `encode_om_jobs`.
#[test]
fn oppm_nested_search_uses_parent_pool_and_a76_weights() {
    struct PoolSpy {
        inner: InlineScorer,
        seen: Mutex<Option<Vec<u16>>>,
    }
    impl PairScorer for PoolSpy {
        fn score_pairs(&self, ctx: &ScoreCtx<'_>, jobs: &[ScoreJob<'_>]) -> Vec<f32> {
            self.inner.score_pairs(ctx, jobs)
        }
        fn predict_opp(&self, ctx: &OppModelCtx<'_>, jobs: &[OppModelJob]) -> Vec<OppPrediction> {
            *self.seen.lock().unwrap() = Some(ctx.loc_pool.to_vec());
            self.inner.predict_opp(ctx, jobs)
        }
    }

    let db = load_sets();
    let pool = db.default_location_pool();
    let off: HashSet<_> = db
        .locations
        .iter()
        .enumerate()
        .filter(|(_, l)| !l.in_ranked_pool)
        .map(|(i, _)| i as u16)
        .collect();
    assert_eq!(pool.len(), 66);
    assert!(pool.iter().all(|id| !off.contains(id)));

    let mut st = open(&db, pool.clone(), 1);
    game::mulligan(&db, &mut st, 0, 0);
    game::mulligan(&db, &mut st, 1, 0);
    let spy = Arc::new(PoolSpy {
        inner: InlineScorer,
        seen: Mutex::new(None),
    });
    let mut m = MatrixPolicy::new(11);
    m.deterministic = true;
    m.apply_options(&MatrixOptions::parse("oppm=100,oppw=2,oppc=4").unwrap());
    m.set_scorer(spy.clone());
    let _ = m.plan(&st, &db, 0, &pool);
    let seen = spy
        .seen
        .lock()
        .unwrap()
        .clone()
        .expect("oppm nested search must call predict_opp");
    assert_eq!(
        seen, pool,
        "nested search loc_pool must be the parent's t2_pool (default_location_pool)"
    );
    assert_ne!(seen, db.supported_locations());

    let weights = EvalWeights::v2();
    {
        let ctx = OppModelCtx {
            worlds: std::slice::from_ref(&st),
            db: &db,
            opp: 1,
            loc_pool: &pool,
            weights: &weights,
            net: None,
            deck_info: DeckInfo::Closed,
            prior: None,
            oppw: 2,
            oppc: 4,
        };
        let bytes = encode_om_jobs(&[OppModelJob { world: 0, seed: 7 }], &ctx, 1);
        let blob = decode_om_jobs(&bytes).expect("om jobs");
        assert_eq!(blob.loc_pool, pool, "helpers must receive the same loc_pool");
    }

    // Nested `plan` redraws through `resample_chance` + A76 on that pool:
    // no switched-off location, rarity shares of the first redraw match
    // `new_game` / the parent determinizer.
    st.locations[0].revealed = true;
    st.locations[1].revealed = false;
    st.locations[2].revealed = false;
    const N: usize = 8_000;
    let mut n_common = 0usize;
    let mut n_rare = 0usize;
    let mut n_vr = 0usize;
    let mut n_ur = 0usize;
    for seed in 1u64..=N as u64 {
        let mut rng = Rng::new(seed);
        let out = resample_chance(&st, &db, &pool, &mut rng);
        let a = out.locations[1].id;
        let b = out.locations[2].id;
        assert!(!off.contains(&a), "seed {seed}: nested redraw switched-off {a}");
        assert!(!off.contains(&b), "seed {seed}: nested redraw switched-off {b}");
        assert_ne!(a, b);
        assert_ne!(a, out.locations[0].id);
        assert_ne!(b, out.locations[0].id);
        match db.location(a).rarity {
            Rarity::Common | Rarity::Unknown => n_common += 1,
            Rarity::Rare => n_rare += 1,
            Rarity::VeryRare => n_vr += 1,
            Rarity::UltraRare => n_ur += 1,
        }
    }
    let pct = |n| 100.0 * n as f64 / N as f64;
    let c = pct(n_common);
    let r = pct(n_rare);
    let v = pct(n_vr);
    let u = pct(n_ur);
    assert!((50.0..=56.0).contains(&c), "nested common {c:.2}%");
    assert!((37.0..=43.0).contains(&r), "nested rare {r:.2}%");
    assert!((4.0..=8.0).contains(&v), "nested very-rare {v:.2}%");
    assert!((0.5..=1.5).contains(&u), "nested ultra-rare {u:.2}%");
}
