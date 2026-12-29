//! Scheduled deck-vs-deck games for the deckbot search loop.
//!
//! cargo run --release --bin deckduel -- --spec greedy --in sched.txt --out games.txt
//!     [--threads N] [--deck-info open|closed] [--cards DIR]
//!
//! Input line: `id seed deckA deckB` with deck = `legendary:card1,...,card12`.
//! Output line: `id scoreA rounds` with scoreA in {1, 0, 0.5}. Appends and
//! flushes per game. On restart, ids already in `--out` are skipped and a torn
//! last line is ignored. A bad input line is an error with its line number,
//! before any game starts.

use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use kestrel_engine::bot::{
    build_policy, parallel_map, play_game, DeckInfo, OppPrior, PolicySpec, ValueNet,
};
use kestrel_engine::db::{CardDb, Deck};
use kestrel_engine::state::Outcome;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut spec_s: Option<String> = None;
    let mut threads = default_threads();
    let mut deck_info = DeckInfo::Open;
    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut cards = PathBuf::from("cards/sets");
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--spec" => spec_s = Some(v),
            "--threads" => threads = v.parse::<usize>()?.max(1),
            "--deck-info" => {
                deck_info = match v.as_str() {
                    "open" => DeckInfo::Open,
                    "closed" => DeckInfo::Closed,
                    other => return Err(format!("--deck-info {other}: want open|closed").into()),
                }
            }
            "--in" => in_path = Some(PathBuf::from(&v)),
            "--out" => out_path = Some(PathBuf::from(&v)),
            "--cards" => cards = v.into(),
            flag => return Err(format!("unknown argument {flag}").into()),
        }
        i += 2;
    }
    let spec_s = spec_s.ok_or("--spec is required")?;
    let in_path = in_path.ok_or("--in FILE is required")?;
    let out_path = out_path.ok_or("--out FILE is required")?;
    let spec = PolicySpec::parse(&spec_s)?;

    let db = Arc::new(CardDb::load_dir(&cards)?);
    let jobs = parse_jobs(&in_path, &db)?;
    let locs = Arc::new(db.default_location_pool());
    let net = match &spec {
        PolicySpec::MatrixNet(p, _) => Some(Arc::new(ValueNet::load_with_db(p, Some(&db))?)),
        _ => None,
    };
    let prior = Arc::new(OppPrior::from_db(&db));

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let (done, out_file) = open_out(&out_path)?;
    let pending: Vec<Job> = jobs.into_iter().filter(|j| !done.contains(&j.id)).collect();
    let n = pending.len();
    if n == 0 {
        return Ok(());
    }
    let jobs = Arc::new(pending);
    let out = Arc::new(Mutex::new(out_file));
    let spec = Arc::new(spec);
    let results = parallel_map(n, threads, {
        let jobs = jobs.clone();
        let out = out.clone();
        let spec = spec.clone();
        let db = db.clone();
        let locs = locs.clone();
        let net = net.clone();
        let prior = prior.clone();
        move |k| -> Result<(String, f64, u32), String> {
            let job = &jobs[k];
            let mk = |salt: u64| {
                build_policy(
                    spec.as_ref(),
                    job.seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(salt),
                    deck_info,
                    Some(prior.as_ref()),
                    net.clone(),
                    8,
                    12,
                )
                .map_err(|e| e.to_string())
            };
            let mut p0 = mk(1)?;
            let mut p1 = mk(2)?;
            let (_, r) = play_game(
                &db,
                [job.deck_a.clone(), job.deck_b.clone()],
                &locs,
                job.seed,
                200,
                [&mut *p0, &mut *p1],
            );
            let score = match r.outcome {
                Some(Outcome::Win(0)) => 1.0,
                Some(Outcome::Win(_)) => 0.0,
                _ => 0.5,
            };
            {
                let mut f = out.lock().map_err(|e| e.to_string())?;
                writeln!(f, "{} {score} {}", job.id, r.rounds).map_err(|e| e.to_string())?;
                f.flush().map_err(|e| e.to_string())?;
            }
            Ok((job.id.clone(), score, r.rounds))
        }
    });
    for r in results {
        r?;
    }
    Ok(())
}

struct Job {
    id: String,
    seed: u64,
    deck_a: Vec<u16>,
    deck_b: Vec<u16>,
}

fn parse_jobs(path: &Path, db: &CardDb) -> Result<Vec<Job>, Box<dyn std::error::Error>> {
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut jobs = Vec::new();
    for (i, line) in BufReader::new(file).lines().enumerate() {
        let n = i + 1;
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 4 {
            return Err(format!("line {n}: want id seed deckA deckB").into());
        }
        let id = fields[0].to_string();
        let seed: u64 = fields[1]
            .parse()
            .map_err(|_| format!("line {n}: seed: not an integer"))?;
        let deck_a = parse_deck(&db, fields[2]).map_err(|e| format!("line {n}: deck A: {e}"))?;
        let deck_b = parse_deck(&db, fields[3]).map_err(|e| format!("line {n}: deck B: {e}"))?;
        jobs.push(Job {
            id,
            seed,
            deck_a,
            deck_b,
        });
    }
    Ok(jobs)
}

fn parse_deck(db: &CardDb, s: &str) -> Result<Vec<u16>, String> {
    let (legendary, rest) = s
        .split_once(':')
        .ok_or_else(|| format!("{s}: want legendary:card1,...,card12"))?;
    let cards: Vec<&str> = if rest.is_empty() {
        Vec::new()
    } else {
        rest.split(',').collect()
    };
    let v = serde_json::json!({"name": "d", "legendary": legendary, "cards": cards});
    let d: Deck = serde_json::from_value(v).map_err(|e| e.to_string())?;
    db.deck(&d).map_err(|e| e.to_string())
}

/// Open `--out` for append. Truncate a torn last line (no trailing newline)
/// and collect ids from complete lines so a restart skips them.
fn open_out(path: &Path) -> Result<(HashSet<String>, std::fs::File), Box<dyn std::error::Error>> {
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(path)?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)?;
    let keep = if bytes.is_empty() || bytes.ends_with(&[b'\n']) {
        bytes.len()
    } else {
        match bytes.iter().rposition(|&b| b == b'\n') {
            Some(i) => i + 1,
            None => 0,
        }
    };
    if keep < bytes.len() {
        f.set_len(keep as u64)?;
    }
    let mut done = HashSet::new();
    if keep > 0 {
        let text = String::from_utf8_lossy(&bytes[..keep]);
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            if let (Some(id), Some(_score), Some(_rounds)) =
                (parts.next(), parts.next(), parts.next())
            {
                done.insert(id.to_string());
            }
        }
    }
    f.seek(SeekFrom::Start(keep as u64))?;
    Ok((done, f))
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}
