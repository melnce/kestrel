//! Plays scheduled deck-vs-deck games. stdin: `id seed legA:c1,..,c12 legB:c1,..,c12` per line.
//! stdout: `id scoreA rounds` in completion order.
use kestrel_engine::bot::{build_policy, parallel_map, play_game, DeckInfo, OppPrior, PolicySpec, ValueNet};
use kestrel_engine::db::{CardDb, Deck};
use kestrel_engine::state::Outcome;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let spec = PolicySpec::parse(&a[0])?;
    let threads: usize = a.get(1).map_or(4, |s| s.parse().unwrap());
    let info = if a.get(2).is_some_and(|s| s == "closed") { DeckInfo::Closed } else { DeckInfo::Open };
    let db = Arc::new(CardDb::load_dir(&PathBuf::from("cards/sets"))?);
    let locs = Arc::new(db.supported_locations());
    let net = match &spec {
        PolicySpec::MatrixNet(p, _) => Some(Arc::new(ValueNet::load_with_db(p, Some(&db))?)),
        _ => None,
    };
    let prior = Arc::new(OppPrior::from_db(&db));
    let parse = |s: &str| -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        let (l, c) = s.split_once(':').ok_or("deck")?;
        let v = serde_json::json!({"name": "d", "legendary": l, "cards": c.split(',').collect::<Vec<_>>()});
        let d: Deck = serde_json::from_value(v)?;
        Ok(db.deck(&d)?)
    };
    let mut jobs = Vec::new();
    for l in std::io::stdin().lock().lines() {
        let l = l?;
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() < 4 { continue; }
        jobs.push((f[0].to_string(), f[1].parse::<u64>()?, parse(f[2])?, parse(f[3])?));
    }
    let n = jobs.len();
    let jobs = Arc::new(jobs);
    parallel_map(n, threads, move |k| {
        let (id, seed, da, dbk) = &jobs[k];
        let mk = |s: u64| build_policy(&spec, seed.wrapping_mul(6364136223846793005).wrapping_add(s), info, Some(&prior), net.clone(), 8, 12).unwrap();
        let (mut p0, mut p1) = (mk(1), mk(2));
        let (_, r) = play_game(&db, [da.clone(), dbk.clone()], &locs, *seed, 200, [&mut *p0, &mut *p1]);
        let s = match r.outcome { Some(Outcome::Win(0)) => 1.0, Some(Outcome::Win(_)) => 0.0, _ => 0.5 };
        let mut o = std::io::stdout().lock();
        writeln!(o, "{id} {s} {}", r.rounds).unwrap();
        o.flush().unwrap();
    });
    Ok(())
}
