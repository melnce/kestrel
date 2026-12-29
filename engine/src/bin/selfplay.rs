//! Random-legal self-play: a smoke test, a benchmark and a trace writer.
//!
//! cargo run --release --bin selfplay -- [--games N] [--seed S] [--trace out.jsonl]
//!     [--snapshot out.json] [--cards DIR] [--decks A.json,B.json]

use std::path::PathBuf;
use std::time::Instant;

use kestrel_engine::db::{CardDb, Deck};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::Outcome;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut games = 1000u64;
    let mut seed = 1u64;
    let mut trace: Option<PathBuf> = None;
    let mut snap: Option<PathBuf> = None;
    let mut cards = PathBuf::from("cards/sets");
    let mut decks = vec![PathBuf::from("decks/three-pigs.json"), PathBuf::from("decks/king-arthur.json")];
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--games" => games = v.parse()?,
            "--seed" => seed = v.parse()?,
            "--trace" => trace = Some(v.into()),
            "--snapshot" => snap = Some(v.into()),
            "--cards" => cards = v.into(),
            "--decks" => decks = v.split(',').map(PathBuf::from).collect(),
            a => return Err(format!("unknown argument {a}").into()),
        }
        i += 2;
    }
    let db = CardDb::load_dir(&cards)?;
    if !db.unsupported.is_empty() {
        eprintln!("{} cards use constructs the engine cannot run yet (they play without them):", db.unsupported.len());
        for (id, why) in &db.unsupported {
            eprintln!("  {}: {why}", db.card(*id).id);
        }
    }
    let load = |p: &PathBuf| -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        let d: Deck = serde_json::from_str(&std::fs::read_to_string(p)?)?;
        Ok(db.deck(&d)?)
    };
    let (a, b) = (load(&decks[0])?, load(&decks[1])?);
    let pool = db.default_location_pool();
    let mut out = match &trace {
        Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
        None => None,
    };
    let (mut wins, mut draws, mut capped, mut rounds) = ([0u64; 2], 0u64, 0u64, 0u64);
    let t = Instant::now();
    let mut last = None;
    for g in 0..games {
        let w = out.as_mut().map(|w| w as &mut dyn std::io::Write);
        let (st, r) = random_game(&db, [a.clone(), b.clone()], pool.clone(), seed + g, 200, w);
        rounds += r.rounds as u64;
        match r.outcome {
            Some(Outcome::Win(p)) => wins[p as usize] += 1,
            Some(Outcome::Draw) => draws += 1,
            None => capped += 1,
        }
        last = Some(st);
    }
    let secs = t.elapsed().as_secs_f64();
    println!(
        "{games} games in {secs:.2}s ({:.0} games/s, {:.0} rounds/s); P0 {} P1 {} draws {draws} capped {capped}; avg {:.1} rounds",
        games as f64 / secs,
        rounds as f64 / secs,
        wins[0],
        wins[1],
        rounds as f64 / games.max(1) as f64
    );
    if let (Some(p), Some(st)) = (snap, last) {
        std::fs::write(p, snapshot::save(&db, &st))?;
    }
    Ok(())
}
