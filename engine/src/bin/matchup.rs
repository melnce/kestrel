//! Head-to-head policies with Wilson intervals and plan-call timings.
//!
//! cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1
//!     [--cards DIR] [--decks A.json,B.json] [--deck-pool DIR]
//!     [--deck-info open|closed] [--known-decks on|off]
//!     [--threads N] [--a matrix-net:PATH]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use kestrel_engine::bot::decks::{
    load_deck_pool, load_starter_decks, matchup_pool_pair, resolve_pool_dir,
};
use kestrel_engine::bot::{
    build_policy, parallel_map, play_game, DeckInfo, OppPrior, Policy, PolicySpec, ValueNet,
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
    let mut deck_pool: Option<PathBuf> = None;
    let mut deck_info = DeckInfo::Closed;
    let mut known_decks = true;
    let mut threads = default_threads();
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
            "--deck-pool" => deck_pool = Some(PathBuf::from(&v)),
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
            "--threads" => threads = v.parse::<usize>()?.max(1),
            flag => return Err(format!("unknown argument {flag}").into()),
        }
        i += 2;
    }
    let a_spec = PolicySpec::parse(&a_name)?;
    let b_spec = PolicySpec::parse(&b_name)?;
    let db = Arc::new(CardDb::load_dir(&cards)?);
    let loc_pool = Arc::new(db.supported_locations());
    let pool_decks: Option<Arc<Vec<Vec<u16>>>> = if let Some(dir) = deck_pool {
        let dir = resolve_pool_dir(&dir);
        let loaded = load_deck_pool(&db, &dir)?;
        Some(Arc::new(loaded.into_iter().map(|d| d.cards).collect()))
    } else {
        None
    };
    let (deck0, deck1) = if pool_decks.is_some() {
        (Vec::new(), Vec::new())
    } else {
        if decks.len() < 2 {
            return Err("need two deck files".into());
        }
        let load = |p: &PathBuf| -> Result<Vec<u16>, Box<dyn std::error::Error>> {
            let d: kestrel_engine::db::Deck = serde_json::from_str(&std::fs::read_to_string(p)?)?;
            Ok(db.deck(&d)?)
        };
        (load(&decks[0])?, load(&decks[1])?)
    };
    let prior = if deck_info == DeckInfo::Closed {
        let mut p = OppPrior::from_db(&db);
        if known_decks {
            if let Some(pool) = pool_decks.as_ref() {
                p.known_decks = pool.as_ref().clone();
                for s in load_starter_decks(&db)? {
                    if !p.known_decks.iter().any(|d| d == &s.cards) {
                        p.known_decks.push(s.cards);
                    }
                }
            } else {
                p.known_decks = vec![deck0.clone(), deck1.clone()];
            }
        }
        Some(p)
    } else {
        None
    };
    let net_a = load_spec_net(&a_spec, &db)?;
    let net_b = load_spec_net(&b_spec, &db)?;

    let n = games as usize;
    let results = parallel_map(n, threads, {
        let db = db.clone();
        let loc_pool = loc_pool.clone();
        let deck0 = deck0.clone();
        let deck1 = deck1.clone();
        let pool_decks = pool_decks.clone();
        let prior = prior.clone();
        let net_a = net_a.clone();
        let net_b = net_b.clone();
        let a_spec = a_spec.clone();
        let b_spec = b_spec.clone();
        move |g| {
            let g = g as u64;
            let (d0, d1) = if let Some(pool) = pool_decks.as_ref() {
                let (i0, i1) = matchup_pool_pair(seed, g, pool.len());
                (pool[i0].clone(), pool[i1].clone())
            } else {
                (deck0.clone(), deck1.clone())
            };
            run_one(
                g,
                seed,
                &a_spec,
                &b_spec,
                deck_info,
                prior.as_ref(),
                net_a.clone(),
                net_b.clone(),
                &db,
                &d0,
                &d1,
                &loc_pool,
            )
        }
    });

    let mut a_wins = 0u64;
    let mut b_wins = 0u64;
    let mut draws = 0u64;
    let mut capped = 0u64;
    let mut times_a: Vec<f64> = Vec::new();
    let mut times_b: Vec<f64> = Vec::new();
    for r in results {
        match r.kind {
            0 => a_wins += 1,
            1 => b_wins += 1,
            2 => draws += 1,
            _ => capped += 1,
        }
        times_a.extend(r.times_a);
        times_b.extend(r.times_b);
    }

    let nn = games.max(1) as f64;
    let p = a_wins as f64 / nn;
    let (lo, hi) = wilson(a_wins, games, 1.96);
    println!(
        "{games} games; A ({a_name}) {a_wins}  B ({b_name}) {b_wins}  draws {draws}  capped {capped}"
    );
    println!("A win rate {p:.4}  95% Wilson [{lo:.4}, {hi:.4}]");
    print_times(&a_name, &times_a);
    print_times(&b_name, &times_b);
    println!("threads {threads}");
    Ok(())
}

struct GameOut {
    /// 0 A win, 1 B win, 2 draw, 3 capped
    kind: u8,
    times_a: Vec<f64>,
    times_b: Vec<f64>,
}

fn run_one(
    g: u64,
    seed: u64,
    a_spec: &PolicySpec,
    b_spec: &PolicySpec,
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
    net_a: Option<Arc<ValueNet>>,
    net_b: Option<Arc<ValueNet>>,
    db: &CardDb,
    deck0: &[u16],
    deck1: &[u16],
    pool: &[LocId],
) -> GameOut {
    let mut pa = build_policy(
        a_spec,
        seed.wrapping_mul(0x9E37_79B9) ^ (g.wrapping_mul(2)),
        deck_info,
        prior,
        net_a,
        8,
        12,
    )
    .expect("policy A");
    let mut pb = build_policy(
        b_spec,
        seed.wrapping_mul(0x7F4A_7C15) ^ (g.wrapping_mul(2).wrapping_add(1)),
        deck_info,
        prior,
        net_b,
        8,
        12,
    )
    .expect("policy B");
    let mut times_a = Vec::new();
    let mut times_b = Vec::new();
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
            db,
            [deck0.to_vec(), deck1.to_vec()],
            pool,
            seed + g,
            200,
            [&mut ta, &mut tb],
        )
    } else {
        play_game(
            db,
            [deck0.to_vec(), deck1.to_vec()],
            pool,
            seed + g,
            200,
            [&mut tb, &mut ta],
        )
    };
    let kind = match (r.outcome, a_is_p0) {
        (Some(Outcome::Win(0)), true) | (Some(Outcome::Win(1)), false) => 0,
        (Some(Outcome::Win(_)), _) => 1,
        (Some(Outcome::Draw), _) => 2,
        (None, _) => 3,
    };
    GameOut {
        kind,
        times_a,
        times_b,
    }
}

fn load_spec_net(
    spec: &PolicySpec,
    db: &CardDb,
) -> Result<Option<Arc<ValueNet>>, Box<dyn std::error::Error>> {
    match spec {
        PolicySpec::MatrixNet(p, _) => Ok(Some(Arc::new(ValueNet::load_with_db(p, Some(db))?))),
        _ => Ok(None),
    }
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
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
