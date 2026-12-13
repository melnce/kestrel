//! Head-to-head policies with Wilson intervals and plan-call timings.
//!
//! cargo run --release --bin matchup -- --a matrix --b random --games 400 --seed 1
//!     [--cards DIR] [--decks A.json,B.json]
//!     [--deck-info open|closed] [--known-decks on|off]

use std::path::PathBuf;
use std::time::Instant;

use kestrel_engine::bot::{
    play_game, DeckInfo, GreedyPolicy, MatrixPolicy, OppPrior, Policy, RandomPolicy,
};
use kestrel_engine::db::{CardDb, LocId};
use kestrel_engine::plan::Plan;
use kestrel_engine::state::{Outcome, State};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut games = 400u64;
    let mut seed = 1u64;
    let mut a_name = "matrix".to_string();
    let mut b_name = "random".to_string();
    let mut cards = PathBuf::from("cards/sets");
    let mut decks = vec![
        PathBuf::from("decks/three-pigs.json"),
        PathBuf::from("decks/king-arthur.json"),
    ];
    let mut deck_info = DeckInfo::Closed;
    let mut known_decks = true;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--games" => games = v.parse()?,
            "--seed" => seed = v.parse()?,
            "--a" => a_name = v,
            "--b" => b_name = v,
            "--cards" => cards = v.into(),
            "--decks" => decks = v.split(',').map(PathBuf::from).collect(),
            "--deck-info" => {
                deck_info = match v.as_str() {
                    "open" => DeckInfo::Open,
                    "closed" => DeckInfo::Closed,
                    other => return Err(format!("--deck-info {other}: want open|closed").into()),
                }
            }
            "--known-decks" => {
                known_decks = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--known-decks {other}: want on|off").into()),
                }
            }
            flag => return Err(format!("unknown argument {flag}").into()),
        }
        i += 2;
    }
    let db = CardDb::load_dir(&cards)?;
    if decks.len() < 2 {
        return Err("need two deck files".into());
    }
    let load = |p: &PathBuf| -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        let d: kestrel_engine::db::Deck = serde_json::from_str(&std::fs::read_to_string(p)?)?;
        Ok(db.deck(&d)?)
    };
    let (deck0, deck1) = (load(&decks[0])?, load(&decks[1])?);
    let pool = db.supported_locations();
    let prior = if deck_info == DeckInfo::Closed {
        let mut p = OppPrior::from_db(&db);
        if known_decks {
            p.known_decks = vec![deck0.clone(), deck1.clone()];
        }
        Some(p)
    } else {
        None
    };

    let mut a_wins = 0u64;
    let mut b_wins = 0u64;
    let mut draws = 0u64;
    let mut capped = 0u64;
    let mut times_a: Vec<f64> = Vec::new();
    let mut times_b: Vec<f64> = Vec::new();

    for g in 0..games {
        let mut pa = make_policy(
            &a_name,
            seed.wrapping_mul(0x9E37_79B9) ^ (g.wrapping_mul(2)),
            deck_info,
            prior.as_ref(),
        )?;
        let mut pb = make_policy(
            &b_name,
            seed.wrapping_mul(0x7F4A_7C15) ^ (g.wrapping_mul(2).wrapping_add(1)),
            deck_info,
            prior.as_ref(),
        )?;
        let mut ta = Timed {
            inner: &mut *pa,
            times: &mut times_a,
        };
        let mut tb = Timed {
            inner: &mut *pb,
            times: &mut times_b,
        };
        let a_is_p0 = g % 2 == 0;
        let (_, r) = if a_is_p0 {
            play_game(
                &db,
                [deck0.clone(), deck1.clone()],
                &pool,
                seed + g,
                200,
                [&mut ta, &mut tb],
            )
        } else {
            play_game(
                &db,
                [deck0.clone(), deck1.clone()],
                &pool,
                seed + g,
                200,
                [&mut tb, &mut ta],
            )
        };
        match (r.outcome, a_is_p0) {
            (Some(Outcome::Win(0)), true) | (Some(Outcome::Win(1)), false) => a_wins += 1,
            (Some(Outcome::Win(_)), _) => b_wins += 1,
            (Some(Outcome::Draw), _) => draws += 1,
            (None, _) => capped += 1,
        }
    }

    let n = games.max(1) as f64;
    let p = a_wins as f64 / n;
    let (lo, hi) = wilson(a_wins, games, 1.96);
    println!(
        "{games} games; A ({a_name}) {a_wins}  B ({b_name}) {b_wins}  draws {draws}  capped {capped}"
    );
    println!("A win rate {p:.4}  95% Wilson [{lo:.4}, {hi:.4}]");
    print_times(&a_name, &times_a);
    print_times(&b_name, &times_b);
    Ok(())
}

fn make_policy(
    name: &str,
    seed: u64,
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
) -> Result<Box<dyn Policy>, Box<dyn std::error::Error>> {
    Ok(match name {
        "random" => Box::new(RandomPolicy::new(seed)),
        "greedy" => {
            let mut g = GreedyPolicy::new(seed);
            g.deck_info = deck_info;
            Box::new(g)
        }
        "matrix" => {
            let mut m = MatrixPolicy::new(seed);
            m.deck_info = deck_info;
            if let Some(p) = prior {
                m = m.with_prior(p.clone());
            }
            Box::new(m)
        }
        other => return Err(format!("unknown policy {other} (random|greedy|matrix)").into()),
    })
}

struct Timed<'a> {
    inner: &'a mut dyn Policy,
    times: &'a mut Vec<f64>,
}

impl Policy for Timed<'_> {
    fn name(&self) -> String {
        self.inner.name()
    }

    fn mulligan(&mut self, st: &State, db: &CardDb, me: usize) -> u8 {
        self.inner.mulligan(st, db, me)
    }

    fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> Plan {
        let t = Instant::now();
        let p = self.inner.plan(st, db, me, loc_pool);
        self.times.push(t.elapsed().as_secs_f64() * 1000.0);
        p
    }
}

fn print_times(name: &str, xs: &[f64]) {
    let (mean, med, p95) = summary(xs);
    println!("plan ms  {name}  mean {mean:.2}  median {med:.2}  p95 {p95:.2}");
}

fn summary(xs: &[f64]) -> (f64, f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let med = percentile(&v, 0.5);
    let p95 = percentile(&v, 0.95);
    (mean, med, p95)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

/// 95% Wilson score interval on `k` successes in `n` trials.
fn wilson(k: u64, n: u64, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let n = n as f64;
    let p = k as f64 / n;
    let z2 = z * z;
    let den = 1.0 + z2 / n;
    let centre = p + z2 / (2.0 * n);
    let err = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    ((centre - err) / den, (centre + err) / den)
}
