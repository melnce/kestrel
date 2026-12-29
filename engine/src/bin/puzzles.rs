//! Run a bot on the "win this round" puzzles and report how many it solves.
//!
//! cargo run --release --bin puzzles -- --policy matrix-net:wasm/nets/strongest.json@oracle=2,worlds=8,cands=32,anchors=16,mutate=8
//!     [--file puzzles/puzzles.json] [--cards DIR] [--runs N] [--seed N]
//!     [--group yours|stream|bots] [--deck-info open|closed] [--threads N] [--list on|off]
//!
//! `--prune on` runs no bot: it drops puzzles that a rule or card change has
//! broken and rewrites the file.
//!
//! Compare two nets or option sets by running both with the same `--runs` and
//! `--seed`: every bot gets the same positions and seeds.

use std::path::PathBuf;
use std::sync::Arc;

use kestrel_engine::bot::{
    build_policy, parallel_map, resample_chance, DeckInfo, OppPrior, PolicySpec, ValueNet,
};
use kestrel_engine::db::CardDb;
use kestrel_engine::puzzle::PuzzleSet;
use kestrel_engine::rng::Rng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut policy = "matrix".to_string();
    let mut file = PathBuf::from("puzzles/puzzles.json");
    let mut cards = PathBuf::from("cards/sets");
    let mut runs = 4u64;
    let mut seed = 1u64;
    let mut group: Option<String> = None;
    let mut deck_info = DeckInfo::Open;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut list = false;
    let mut prune = false;
    let args: Vec<String> = std::env::args().skip(1).collect();
    for pair in args.chunks(2) {
        let v = pair
            .get(1)
            .cloned()
            .ok_or_else(|| format!("{} needs a value", pair[0]))?;
        match pair[0].as_str() {
            "--policy" => policy = v,
            "--file" => file = v.into(),
            "--cards" => cards = v.into(),
            "--runs" => runs = v.parse()?,
            "--seed" => seed = v.parse()?,
            "--group" => group = Some(v),
            "--deck-info" => {
                deck_info = match v.as_str() {
                    "open" => DeckInfo::Open,
                    "closed" => DeckInfo::Closed,
                    other => return Err(format!("--deck-info open|closed, got {other}").into()),
                }
            }
            "--threads" => threads = v.parse()?,
            "--list" => list = v == "on",
            "--prune" => prune = v == "on",
            other => return Err(format!("unknown option {other}").into()),
        }
    }

    let db = Arc::new(CardDb::load_dir(&cards)?);
    let mut set = PuzzleSet::parse(&std::fs::read_to_string(&file)?)?;
    if prune {
        let before = set.puzzles.len();
        let checked: Vec<_> = set.puzzles.iter().map(|p| set.verify(&db, p)).collect();
        let mut checked = checked.into_iter();
        set.puzzles
            .retain(|p| match checked.next().expect("one per puzzle") {
                Ok(()) => true,
                Err(e) => {
                    println!("dropped {}: {e}", p.id);
                    false
                }
            });
        std::fs::write(&file, serde_json::to_string(&set)?)?;
        println!("kept {} of {before}", set.puzzles.len());
        return Ok(());
    }
    let set = Arc::new(set);
    let spec = PolicySpec::parse(&policy)?;
    let net = match &spec {
        PolicySpec::MatrixNet(path, _) => Some(Arc::new(ValueNet::load_with_db(path, Some(&db))?)),
        _ => None,
    };
    let prior = OppPrior::from_db(&db);
    let picked: Vec<usize> = (0..set.puzzles.len())
        .filter(|&i| group.as_ref().is_none_or(|g| set.puzzles[i].group == *g))
        .collect();
    if picked.is_empty() || runs == 0 {
        return Err("no puzzles to run".into());
    }

    let jobs = picked.len() * runs as usize;
    let results = {
        let (db, set, picked, spec) = (db.clone(), set.clone(), picked.clone(), spec.clone());
        parallel_map(jobs, threads, move |j| -> Result<(bool, f64), String> {
            let i = picked[j / runs as usize];
            let puzzle = &set.puzzles[i];
            let seat = puzzle.seat as usize;
            let job_seed = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u64) << 16)
                .wrapping_add(j as u64 % runs);
            let st = set.position(&db, puzzle)?;
            let pool = db.supported_locations();
            // The stored RNG state must not tell the bot how random effects turn out.
            let st = resample_chance(&st, &db, &pool, &mut Rng::new(job_seed));
            let mut bot =
                build_policy(&spec, job_seed, deck_info, Some(&prior), net.clone(), 8, 12)?;
            let plan = bot.plan(&st, &db, seat, &pool);
            let wins = set.check(&db, puzzle, &plan)?;
            let share = wins.iter().filter(|w| **w).count() as f64 / wins.len() as f64;
            Ok((puzzle.solved(&wins), share))
        })
    };
    let results: Vec<(bool, f64)> = results.into_iter().collect::<Result<_, _>>()?;

    let mut rows: Vec<(&str, usize, usize)> = Vec::new();
    for (k, &i) in picked.iter().enumerate() {
        let puzzle = &set.puzzles[i];
        let mine = &results[k * runs as usize..(k + 1) * runs as usize];
        let solved = mine.iter().filter(|r| r.0).count();
        if list {
            let share = mine.iter().map(|r| r.1).sum::<f64>() / runs as f64;
            println!(
                "{:<28} {:<7} solved {solved}/{runs}  beats {:.0}% of replies",
                puzzle.id,
                puzzle.group,
                share * 100.0
            );
        }
        match rows.iter_mut().find(|r| r.0 == puzzle.group) {
            Some(r) => {
                r.1 += solved;
                r.2 += runs as usize;
            }
            None => rows.push((&puzzle.group, solved, runs as usize)),
        }
    }
    for (group, solved, n) in &rows {
        println!(
            "{group:<8} {solved}/{n} = {:.1}%",
            100.0 * *solved as f64 / *n as f64
        );
    }
    let solved: usize = rows.iter().map(|r| r.1).sum();
    println!(
        "all      {solved}/{jobs} = {:.1}%  ({} puzzles, {runs} runs each)",
        100.0 * solved as f64 / jobs as f64,
        picked.len()
    );
    Ok(())
}
