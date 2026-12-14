//! Print Rust value-net predictions for the first rows of a datagen dir.
//!
//! cargo run --release --bin netcheck -- --net X --data DIR --rows 2000 [--bench]

use std::path::{Path, PathBuf};
use std::time::Instant;

use kestrel_engine::bot::encode::{Obs, DENSE_LEN, IDS_LEN};
use kestrel_engine::bot::net::ValueNet;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::npy;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut net_path = PathBuf::from("nets/v1.json");
    let mut data = PathBuf::from("data/smoke");
    let mut rows = 2000usize;
    let mut bench = false;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench" => {
                bench = true;
                i += 1;
                continue;
            }
            flag => {
                let v = args.get(i + 1).cloned().unwrap_or_default();
                match flag {
                    "--net" => net_path = PathBuf::from(&v),
                    "--data" => data = PathBuf::from(&v),
                    "--rows" => rows = v.parse()?,
                    other => return Err(format!("unknown argument {other}").into()),
                }
                i += 2;
            }
        }
    }
    let net = ValueNet::load(&net_path)?;
    let (dense, ids) = load_first_rows(&data, rows)?;
    let n = dense.len() / DENSE_LEN;
    let mut preds = Vec::with_capacity(n);
    for r in 0..n {
        let mut obs = Obs::default();
        obs.dense
            .copy_from_slice(&dense[r * DENSE_LEN..(r + 1) * DENSE_LEN]);
        obs.ids
            .copy_from_slice(&ids[r * IDS_LEN..(r + 1) * IDS_LEN]);
        preds.push(net.forward(&obs));
    }
    for p in &preds {
        println!("{p:.8}");
    }

    if bench {
        if n > 0 {
            let mut obs = Obs::default();
            obs.dense.copy_from_slice(&dense[..DENSE_LEN]);
            obs.ids.copy_from_slice(&ids[..IDS_LEN]);
            for _ in 0..200 {
                let _ = net.forward(&obs);
            }
            let iters = 50_000u32;
            let t = Instant::now();
            let mut acc = 0.0f32;
            for _ in 0..iters {
                acc += net.forward(&obs);
            }
            let ns = t.elapsed().as_nanos() as f64 / iters as f64;
            eprintln!("ValueNet::forward {ns:.1} ns/eval  (folded, checksum {acc})");
        }
        if let Ok(db) = CardDb::load_dir(Path::new("cards/sets")) {
            let load = |f: &str| {
                let p = PathBuf::from("decks").join(f);
                let d: kestrel_engine::db::Deck =
                    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
                db.deck(&d).unwrap()
            };
            let mut st = game::new_game(
                &db,
                &Setup {
                    decks: [load("three-pigs.json"), load("king-arthur.json")],
                    location_pool: db.supported_locations(),
                    seed: 1,
                },
            );
            game::mulligan(&db, &mut st, 0, 0);
            game::mulligan(&db, &mut st, 1, 0);
            for _ in 0..200 {
                let _ = net.value(&st, &db, 0);
            }
            let iters = 5_000u32;
            let t = Instant::now();
            let mut acc = 0.0f32;
            for _ in 0..iters {
                acc += net.value(&st, &db, 0);
            }
            let ns = t.elapsed().as_nanos() as f64 / iters as f64;
            eprintln!("ValueNet::value  {ns:.1} ns/eval  (encode+folded, checksum {acc})");
        }
    }
    Ok(())
}

fn load_first_rows(
    dir: &Path,
    rows: usize,
) -> Result<(Vec<f32>, Vec<u16>), Box<dyn std::error::Error>> {
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(format!("no shards in {}", dir.display()).into());
    }
    let mut dense = Vec::new();
    let mut ids = Vec::new();
    let mut got = 0usize;
    for sh in shards {
        let (nr, nc, d) = npy::read_f32_2d(sh.join("dense.npy"))?;
        if nc != DENSE_LEN {
            return Err(format!("{} dense cols {nc}, expected {DENSE_LEN}", sh.display()).into());
        }
        let (nr2, ni, id) = npy::read_u16_2d(sh.join("ids.npy"))?;
        if nr2 != nr || ni != IDS_LEN {
            return Err(format!("{} ids shape mismatch", sh.display()).into());
        }
        let take = (rows - got).min(nr);
        dense.extend_from_slice(&d[..take * DENSE_LEN]);
        ids.extend_from_slice(&id[..take * IDS_LEN]);
        got += take;
        if got >= rows {
            break;
        }
    }
    Ok((dense, ids))
}
