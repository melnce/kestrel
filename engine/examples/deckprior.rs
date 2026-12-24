//! Accuracy table and microbenchmarks for the closed-deck prior.
//!
//! cargo run --release -p kestrel-engine --example deckprior -- \
//!     --prior priors/closed-decks.json --pool decks/meta

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use kestrel_engine::bot::decks::{load_deck_pool, resolve_pool_dir};
use kestrel_engine::bot::{
    sample_decklist, sample_opponent_cards, DeckInfo, MatrixPolicy, OppPrior, Policy, PolicySpec,
    WeightedLists,
};
use kestrel_engine::db::{CardDb, CardId};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::rng::Rng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut cards = PathBuf::from("cards/sets");
    let mut prior_path = PathBuf::from("priors/closed-decks.json");
    let mut pool_dir = PathBuf::from("decks/meta");
    let mut samples = 40u64;
    let mut seed = 1u64;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--cards" => cards = PathBuf::from(&v),
            "--prior" => prior_path = PathBuf::from(&v),
            "--pool" => pool_dir = PathBuf::from(&v),
            "--samples" => samples = v.parse()?,
            "--seed" => seed = v.parse()?,
            flag => return Err(format!("unknown argument {flag}").into()),
        }
        i += 2;
    }

    let db = CardDb::load_dir(&cards)?;
    let pool = load_deck_pool(&db, &resolve_pool_dir(&pool_dir))?;
    let w = WeightedLists::load(&prior_path, &db)?;
    println!(
        "weighted prior {}: {} lists kept, {} skipped (unknown/unsupported cards)",
        prior_path.display(),
        w.kept,
        w.skipped
    );
    println!("meta lists {}", pool.len());

    let mut legacy = OppPrior::from_db(&db);
    legacy.known_decks = pool.iter().map(|d| d.cards.clone()).collect();
    let weighted = OppPrior::from_db(&db).with_weighted(Arc::new(w));

    println!();
    println!("share of unseen cards guessed right (list itself left out)");
    println!("k_seen    legacy   weighted");
    for k in [0, 2, 4, 6, 8] {
        let leg = hit_rate(&db, &pool, &legacy, k, samples, seed);
        let wgt = hit_rate(&db, &pool, &weighted, k, samples, seed);
        println!("{k:>6}  {leg:.4}   {wgt:.4}");
    }

    let pigs = load_one(&db, "decks/three-pigs.json")?;
    let arthur = load_one(&db, "decks/king-arthur.json")?;
    let mut st = game::new_game(
        &db,
        &Setup {
            decks: [pigs.clone(), arthur.clone()],
            location_pool: db.supported_locations(),
            seed,
        },
    );
    game::mulligan(&db, &mut st, 0, 0);
    game::mulligan(&db, &mut st, 1, 0);

    let n_micro = 20_000u64;
    println!();
    print_sample_us("legacy", &st, &db, &legacy, n_micro, seed);
    print_sample_us("weighted", &st, &db, &weighted, n_micro, seed);

    let spec = PolicySpec::parse("matrix@oracle=2,worlds=8,cands=32,anchors=16,mutate=8")?;
    let opts = spec.matrix_options().expect("matrix spec");
    println!();
    print_plan_ms("legacy", &st, &db, &legacy, opts, seed);
    print_plan_ms("weighted", &st, &db, &weighted, opts, seed);
    Ok(())
}

fn load_one(db: &CardDb, path: &str) -> Result<Vec<CardId>, Box<dyn std::error::Error>> {
    let d: kestrel_engine::db::Deck = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    Ok(db.deck(&d)?)
}

fn unique12(deck: &[CardId]) -> Vec<CardId> {
    let mut v = Vec::new();
    for &id in deck.iter().skip(1) {
        if !v.contains(&id) {
            v.push(id);
        }
    }
    v
}

fn hit_rate(
    db: &CardDb,
    pool: &[kestrel_engine::bot::NamedDeck],
    prior: &OppPrior,
    k_seen: usize,
    samples: u64,
    seed: u64,
) -> f64 {
    let mut hits = 0u64;
    let mut tot = 0u64;
    for (di, d) in pool.iter().enumerate() {
        let true12 = unique12(&d.cards);
        if true12.len() != 12 {
            continue;
        }
        let legendary = d.cards[0];
        let left = prior.with_exclude(&[d.cards.clone()]);
        for s in 0..samples {
            let mut rng = Rng::new(
                seed.wrapping_add((di as u64).wrapping_mul(0x9E37_79B9))
                    .wrapping_add(s.wrapping_mul(0x7F4A_7C15))
                    .wrapping_add((k_seen as u64) << 32),
            );
            let mut order = true12.clone();
            for i in 0..order.len() {
                let j = i + rng.below(order.len() - i);
                order.swap(i, j);
            }
            let seen = order[..k_seen].to_vec();
            let sampled = unique12(&sample_decklist(db, legendary, &seen, &left, &mut rng));
            for &id in &true12 {
                if seen.contains(&id) {
                    continue;
                }
                tot += 1;
                if sampled.contains(&id) {
                    hits += 1;
                }
            }
        }
    }
    if tot == 0 {
        0.0
    } else {
        hits as f64 / tot as f64
    }
}

fn print_sample_us(
    label: &str,
    st: &kestrel_engine::state::State,
    db: &CardDb,
    prior: &OppPrior,
    n: u64,
    seed: u64,
) {
    let mut rng = Rng::new(seed);
    let t0 = Instant::now();
    for _ in 0..n {
        let _ = sample_opponent_cards(st, db, 0, prior, &mut rng);
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
    println!("sample_opponent_cards {label}: {us:.2} µs/call  ({n} calls)");
}

fn print_plan_ms(
    label: &str,
    st: &kestrel_engine::state::State,
    db: &CardDb,
    prior: &OppPrior,
    opts: &kestrel_engine::bot::MatrixOptions,
    seed: u64,
) {
    let loc_pool = db.supported_locations();
    let n = 8usize;
    let mut ms = Vec::new();
    for i in 0..n {
        let mut pol = MatrixPolicy::new(seed.wrapping_add(i as u64 * 17));
        pol.deck_info = DeckInfo::Closed;
        pol.apply_options(opts);
        pol = pol.with_prior(prior.clone());
        let t0 = Instant::now();
        let _ = pol.plan(st, db, 0, &loc_pool);
        ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mean = ms.iter().sum::<f64>() / n as f64;
    println!(
        "plan ms {label}  oracle=2,worlds=8,cands=32,anchors=16,mutate=8  mean {mean:.1}  n={n}"
    );
}
