//! Self-play data generation for the value net.
//!
//! cargo run --release --bin datagen -- --games N --threads T --seed S --out DIR
//!    [--a matrix|matrix-net:<path>|greedy] [--b same] [--worlds 8] [--cands 12]
//!    [--decks starter|random|mix] [--deck-mix meta=W,themed=W,random=W[,starter=W]]
//!    [--deck-pool DIR] [--same-category P] [--coverage FILE] [--min-card-count N]
//!    [--deck-info closed|open] [--max-rounds R] [--layout 1|2|3]
//!    [--hand-eval v1|v2] [--only-game I] [--records K] [--print-tags]
//!    [--policy-data] [--explore P] [--prior-file FILE]
//!    [--siblings GxG] [--sib-prob P] [--sib-search worlds=2,cands=8]

use std::path::PathBuf;
use std::time::Instant;

use kestrel_engine::bot::datagen::{self, DatagenConfig, DeckMode, GAME_BATCH, SHARD_ROWS};
use kestrel_engine::bot::decks::{print_tag_table, resolve_pool_dir, DeckMix};
use kestrel_engine::bot::siblings::{default_sib_search, parse_sib_search, parse_siblings_spec};
use kestrel_engine::bot::{DeckInfo, EvalVersion, PolicySpec};
use kestrel_engine::db::CardDb;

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
    let mut deck_mix: Option<DeckMix> = None;
    let mut deck_pool = PathBuf::from("decks/meta");
    let mut same_category = 0.8f32;
    let mut coverage: Option<PathBuf> = None;
    let mut min_card_count = 500u64;
    let mut deck_info = DeckInfo::Closed;
    let mut max_rounds = 200u32;
    let mut cards = PathBuf::from("cards/sets");
    let mut only_game: Option<u64> = None;
    let mut records = 50u64;
    let mut layout = 2u32;
    let mut hand_eval = EvalVersion::V1;
    let mut print_tags = false;
    let mut policy_data = false;
    let mut explore = 0.0f64;
    let mut prior_file: Option<PathBuf> = None;
    let mut siblings: Option<(usize, usize)> = None;
    let mut sib_prob = 1.0f64;
    let mut sib_search = default_sib_search();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--print-tags" => {
                print_tags = true;
                i += 1;
                continue;
            }
            "--policy-data" => {
                policy_data = true;
                i += 1;
                continue;
            }
            flag => {
                let v = args.get(i + 1).cloned().unwrap_or_default();
                match flag {
                    "--games" => games = v.parse()?,
                    "--threads" => threads = v.parse::<usize>()?.max(1),
                    "--seed" => seed = v.parse()?,
                    "--out" => out = PathBuf::from(&v),
                    "--a" => a = v,
                    "--b" => b = v,
                    "--worlds" => worlds = v.parse()?,
                    "--cands" => cands = v.parse()?,
                    "--decks" => decks = DeckMode::parse(&v)?,
                    "--deck-mix" => deck_mix = Some(DeckMix::parse(&v)?),
                    "--deck-pool" => deck_pool = PathBuf::from(&v),
                    "--same-category" => same_category = v.parse()?,
                    "--coverage" => coverage = Some(PathBuf::from(&v)),
                    "--min-card-count" => min_card_count = v.parse()?,
                    "--deck-info" => {
                        deck_info = match v.as_str() {
                            "open" => DeckInfo::Open,
                            "closed" => DeckInfo::Closed,
                            other => {
                                return Err(format!("--deck-info {other}: want open|closed").into())
                            }
                        }
                    }
                    "--max-rounds" => max_rounds = v.parse()?,
                    "--cards" => cards = v.into(),
                    "--only-game" => only_game = Some(v.parse()?),
                    "--records" => records = v.parse()?,
                    "--layout" => {
                        layout = v.parse()?;
                        if layout != 1 && layout != 2 && layout != 3 {
                            return Err(format!("--layout {layout}: want 1|2|3").into());
                        }
                    }
                    "--hand-eval" => hand_eval = EvalVersion::parse_cli(&v)?,
                    "--explore" => {
                        explore = v.parse()?;
                        if !(0.0..=1.0).contains(&explore) {
                            return Err(format!(
                                "--explore {explore}: want a probability in [0, 1]"
                            )
                            .into());
                        }
                    }
                    "--prior-file" => prior_file = Some(PathBuf::from(&v)),
                    "--siblings" => siblings = Some(parse_siblings_spec(&v)?),
                    "--sib-prob" => {
                        sib_prob = v.parse()?;
                        if !(0.0..=1.0).contains(&sib_prob) {
                            return Err(format!(
                                "--sib-prob {sib_prob}: want a probability in [0, 1]"
                            )
                            .into());
                        }
                    }
                    "--sib-search" => sib_search = parse_sib_search(&v)?,
                    other => return Err(format!("unknown argument {other}").into()),
                }
                i += 2;
            }
        }
    }
    if print_tags {
        let db = CardDb::load_dir(&cards)?;
        print_tag_table(&db);
        return Ok(());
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
        deck_mix,
        deck_pool: deck_pool.clone(),
        same_category,
        coverage,
        min_card_count,
        deck_info,
        max_rounds,
        cards,
        shard_rows: SHARD_ROWS,
        batch_games: GAME_BATCH,
        only_game,
        records,
        layout,
        hand_eval,
        policy_data,
        explore,
        prior_file,
        siblings,
        sib_prob,
        sib_search,
    };
    let decks_s = match cfg.deck_mix {
        Some(m) => m.as_arg(),
        None => cfg.decks.as_str().to_string(),
    };
    match only_game {
        Some(i) => eprintln!(
            "datagen only-game={i} (of --games {games}) threads=1 seed={seed} a={a} b={b} worlds={worlds} cands={cands} decks={decks_s} layout={layout} hand_eval={hand_eval} same_category={same_category} pool={} records={records} explore={explore} -> {}",
            resolve_pool_dir(&deck_pool).display(),
            out.display()
        ),
        None => eprintln!(
            "datagen games={games} threads={threads} seed={seed} a={a} b={b} worlds={worlds} cands={cands} decks={decks_s} layout={layout} hand_eval={hand_eval} same_category={same_category} pool={} records={records} explore={explore} -> {}",
            resolve_pool_dir(&deck_pool).display(),
            out.display()
        ),
    }
    if let Some((g0, g1)) = cfg.siblings {
        eprintln!(
            "siblings {g0}x{g1}  sib-prob={sib_prob}  sib-search={}",
            cfg.sib_search
        );
    }
    let t = Instant::now();
    let stats = datagen::run(&cfg)?;
    let secs = t.elapsed().as_secs_f64();
    let sib_suffix = if cfg.siblings.is_some() {
        let share = if secs > 0.0 {
            100.0 * stats.sib_secs / secs
        } else {
            0.0
        };
        let lps = if stats.sib_secs > 0.0 {
            stats.sib_leaves as f64 / stats.sib_secs
        } else {
            0.0
        };
        let split = stats.sib_resolve_secs
            + stats.sib_search_secs
            + stats.sib_encode_secs
            + stats.sib_setup_secs;
        let pct = |x: f64| {
            if split > 0.0 {
                100.0 * x / split
            } else {
                0.0
            }
        };
        format!(
            ", {} sib rows, {} sib leaves, {share:.1}% sib time, {lps:.1} leaves/s \
             (search {s:.1}% resolve {r:.1}% encode {e:.1}% setup {u:.1}%)",
            stats.sib_rows,
            stats.sib_leaves,
            s = pct(stats.sib_search_secs),
            r = pct(stats.sib_resolve_secs),
            e = pct(stats.sib_encode_secs),
            u = pct(stats.sib_setup_secs),
        )
    } else {
        String::new()
    };
    if cfg.policy_data {
        println!(
            "{} games, {} samples, {} truncated, {} budget_hits, max_triggers {} in {} shards, {secs:.2}s ({:.2} games/s, {:.1} samples/s), {} policy rows, {} explored{sib_suffix}",
            stats.games,
            stats.samples,
            stats.truncated,
            stats.budget_hits,
            stats.max_triggers_per_round,
            stats.shards,
            stats.games_per_s,
            stats.samples_per_s,
            stats.policy_rows,
            stats.explored
        );
    } else {
        println!(
            "{} games, {} samples, {} truncated, {} budget_hits, max_triggers {} in {} shards, {secs:.2}s ({:.2} games/s, {:.1} samples/s), {} explored{sib_suffix}",
            stats.games,
            stats.samples,
            stats.truncated,
            stats.budget_hits,
            stats.max_triggers_per_round,
            stats.shards,
            stats.games_per_s,
            stats.samples_per_s,
            stats.explored
        );
    }
    Ok(())
}
