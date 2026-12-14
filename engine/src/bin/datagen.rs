//! Self-play data generation for the value net.
//!
//! cargo run --release --bin datagen -- --games N --threads T --seed S --out DIR
//!    [--a matrix|matrix-net:<path>|greedy] [--b same] [--worlds 8] [--cands 12]
//!    [--decks starter|random|mix] [--deck-info closed|open] [--max-rounds R]
//!    [--only-game I] [--records K]

use std::path::PathBuf;
use std::time::Instant;

use kestrel_engine::bot::datagen::{self, DatagenConfig, DeckMode, GAME_BATCH, SHARD_ROWS};
use kestrel_engine::bot::{DeckInfo, PolicySpec};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut games = 100u64;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut seed = 1u64;
    let mut out = PathBuf::from("data/run");
    let mut a = "matrix".to_string();
    let mut b = "matrix".to_string();
    let mut worlds = 8usize;
    let mut cands = 12usize;
    let mut decks = DeckMode::Mix;
    let mut deck_info = DeckInfo::Closed;
    let mut max_rounds = 200u32;
    let mut cards = PathBuf::from("cards/sets");
    let mut only_game: Option<u64> = None;
    let mut records = 50u64;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--games" => games = v.parse()?,
            "--threads" => threads = v.parse::<usize>()?.max(1),
            "--seed" => seed = v.parse()?,
            "--out" => out = PathBuf::from(&v),
            "--a" => a = v,
            "--b" => b = v,
            "--worlds" => worlds = v.parse()?,
            "--cands" => cands = v.parse()?,
            "--decks" => decks = DeckMode::parse(&v)?,
            "--deck-info" => {
                deck_info = match v.as_str() {
                    "open" => DeckInfo::Open,
                    "closed" => DeckInfo::Closed,
                    other => return Err(format!("--deck-info {other}: want open|closed").into()),
                }
            }
            "--max-rounds" => max_rounds = v.parse()?,
            "--cards" => cards = v.into(),
            "--only-game" => only_game = Some(v.parse()?),
            "--records" => records = v.parse()?,
            flag => return Err(format!("unknown argument {flag}").into()),
        }
        i += 2;
    }
    let cfg = DatagenConfig {
        games,
        threads,
        seed,
        out: out.clone(),
        a: PolicySpec::parse(&a)?,
        b: PolicySpec::parse(&b)?,
        worlds,
        cands,
        decks,
        deck_info,
        max_rounds,
        cards,
        shard_rows: SHARD_ROWS,
        batch_games: GAME_BATCH,
        only_game,
        records,
    };
    match only_game {
        Some(i) => eprintln!(
            "datagen only-game={i} (of --games {games}) threads=1 seed={seed} a={a} b={b} worlds={worlds} cands={cands} decks={} records={records} -> {}",
            cfg.decks.as_str(),
            out.display()
        ),
        None => eprintln!(
            "datagen games={games} threads={threads} seed={seed} a={a} b={b} worlds={worlds} cands={cands} decks={} records={records} -> {}",
            cfg.decks.as_str(),
            out.display()
        ),
    }
    let t = Instant::now();
    let stats = datagen::run(&cfg)?;
    let secs = t.elapsed().as_secs_f64();
    println!(
        "{} games, {} samples, {} truncated, {} shards in {secs:.2}s ({:.2} games/s, {:.1} samples/s)",
        stats.games,
        stats.samples,
        stats.truncated,
        stats.shards,
        stats.games_per_s,
        stats.samples_per_s
    );
    Ok(())
}
