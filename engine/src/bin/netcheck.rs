//! Print Rust value-net predictions for the first rows of a datagen dir.
//!
//! cargo run --release --bin netcheck -- --net X --data DIR --rows 2000 [--bench]

use std::path::{Path, PathBuf};
use std::time::Instant;

use kestrel_engine::bot::encode::{
    join_layout4, Obs, DENSE_LEN, DENSE_LEN_V4, IDS_LEN, IDS_LEN_V4, LAYOUT_VERSION_V4,
};
use kestrel_engine::bot::net::{logit_prob, sigmoid, ValueNet};
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::npy;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut net_path = PathBuf::from("nets/v1.json");
    let mut data = PathBuf::from("data/smoke");
    let mut cards = PathBuf::from("cards/sets");
    let mut rows = 2000usize;
    let mut bench = false;
    let mut join_shift: i32 = 0;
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
                    "--cards" => cards = PathBuf::from(&v),
                    "--rows" => rows = v.parse()?,
                    "--join-shift" => join_shift = v.parse()?,
                    other => return Err(format!("unknown argument {other}").into()),
                }
                i += 2;
            }
        }
    }
    let db = CardDb::load_dir(&cards).ok();
    let net = ValueNet::load_with_db(&net_path, db.as_ref())?;
    if net.is_ensemble() {
        eprintln!(
            "netcheck: {} is an ensemble of {} members; skipping (check each member separately)",
            net_path.display(),
            net.members.len()
        );
        return Ok(());
    }
    let net_dense = net.dense_len();
    let net_ids = net.ids_len();
    let loaded = load_first_rows(
        &data,
        rows,
        net_dense,
        net_ids,
        net.residual,
        net.layout_version,
        join_shift,
    );
    let (dense, ids, hand, shard_dense) = match loaded {
        Ok(t) => t,
        Err(e) if bench => {
            eprintln!("skipping shard preds ({e}); still running --bench");
            (Vec::new(), Vec::new(), Vec::new(), 0)
        }
        Err(e) => return Err(e),
    };
    let n = if shard_dense == 0 {
        0
    } else {
        dense.len() / shard_dense
    };
    let mut preds = Vec::with_capacity(n);
    for r in 0..n {
        let mut obs = Obs::default();
        let src = &dense[r * shard_dense..(r + 1) * shard_dense];
        let take = src.len().min(obs.dense.len()).min(net_dense);
        obs.dense[..take].copy_from_slice(&src[..take]);
        obs.ids[..net_ids].copy_from_slice(&ids[r * net_ids..(r + 1) * net_ids]);
        if net.residual {
            preds.push(sigmoid(net.logit(&obs) + logit_prob(hand[r])));
        } else {
            preds.push(net.forward(&obs));
        }
    }
    for p in &preds {
        println!("{p:.8}");
    }

    if bench {
        let mut obs = Obs::default();
        if n > 0 {
            let take = shard_dense.min(obs.dense.len()).min(net_dense);
            obs.dense[..take].copy_from_slice(&dense[..take]);
            obs.ids[..net_ids].copy_from_slice(&ids[..net_ids]);
        }
        {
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
            eprintln!(
                "ValueNet::forward {ns:.1} ns/eval  (folded, layout {}, checksum {acc})",
                net.layout_version
            );
            let mut times = Vec::with_capacity(10_000);
            for _ in 0..10_000 {
                let t = Instant::now();
                let _ = net.forward(&obs);
                times.push(t.elapsed().as_nanos() as u64);
            }
            times.sort_unstable();
            let med = times[times.len() / 2];
            eprintln!(
                "ValueNet::forward median {:.1} ns/eval over 10k (layout {})",
                med as f64, net.layout_version
            );
        }
        if let Some(db) = db.as_ref() {
            let load = |f: &str| {
                let p = PathBuf::from("decks").join(f);
                let d: kestrel_engine::db::Deck =
                    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
                db.deck(&d).unwrap()
            };
            let mut st = game::new_game(
                db,
                &Setup {
                    decks: [load("three-pigs.json"), load("king-arthur.json")],
                    location_pool: db.default_location_pool(),
                    seed: 1,
                },
            );
            game::mulligan(db, &mut st, 0, 0);
            game::mulligan(db, &mut st, 1, 0);
            for _ in 0..200 {
                let _ = net.value(&st, db, 0);
            }
            let iters = 5_000u32;
            let t = Instant::now();
            let mut acc = 0.0f32;
            for _ in 0..iters {
                acc += net.value(&st, db, 0);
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
    expect_dense: usize,
    expect_ids: usize,
    want_hand: bool,
    layout: u32,
    join_shift: i32,
) -> Result<(Vec<f32>, Vec<u16>, Vec<f32>, usize), Box<dyn std::error::Error>> {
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
    let mut hand = Vec::new();
    let mut got = 0usize;
    let mut shard_dense = 0usize;
    for sh in shards {
        let (nr, nc, d) = npy::read_f32_2d(sh.join("dense.npy"))?;
        if shard_dense == 0 {
            shard_dense = nc;
        } else if nc != shard_dense {
            return Err(format!("{} dense cols {nc}, previous {shard_dense}", sh.display()).into());
        }
        let (nr2, ni, id) = npy::read_u16_2d(sh.join("ids.npy"))?;
        if nr2 != nr {
            return Err(format!("{} ids rows {nr2} != dense rows {nr}", sh.display()).into());
        }
        let join_l3 = layout >= LAYOUT_VERSION_V4 && nc == DENSE_LEN && ni == IDS_LEN;
        if join_l3 {
            if expect_dense != DENSE_LEN_V4 || expect_ids != IDS_LEN_V4 {
                return Err(format!(
                    "layout-4 net dense/ids {expect_dense}/{expect_ids}, expected {DENSE_LEN_V4}/{IDS_LEN_V4}"
                )
                .into());
            }
            shard_dense = DENSE_LEN_V4;
            let gid = npy::read_u64_1d(sh.join("game_id.npy"))?;
            let rnd = npy::read_u16_1d(sh.join("round.npy"))?;
            let seat = npy::read_u8_1d(sh.join("seat.npy"))?;
            if gid.len() != nr || rnd.len() != nr || seat.len() != nr {
                return Err(format!("{} game_id/round/seat length mismatch", sh.display()).into());
            }
            let mut index = std::collections::HashMap::new();
            for r in 0..nr {
                index.insert((gid[r], rnd[r], seat[r]), r);
            }
            let h = if want_hand {
                let hp = sh.join("hand_eval.npy");
                if !hp.is_file() {
                    return Err(format!(
                        "{} missing hand_eval.npy (needed for residual parity)",
                        sh.display()
                    )
                    .into());
                }
                npy::read_f32_1d(&hp)?
            } else {
                Vec::new()
            };
            for r in 0..nr {
                if got >= rows {
                    break;
                }
                let other = 1u8.wrapping_sub(seat[r]);
                let want_round = rnd[r].wrapping_add(join_shift as u16);
                let Some(&pr) = index.get(&(gid[r], want_round, other)) else {
                    continue;
                };
                let mut me = Obs::default();
                let mut opp = Obs::default();
                let mut joined = Obs::default();
                me.dense[..DENSE_LEN].copy_from_slice(&d[r * nc..(r + 1) * nc]);
                me.ids[..IDS_LEN].copy_from_slice(&id[r * ni..(r + 1) * ni]);
                opp.dense[..DENSE_LEN].copy_from_slice(&d[pr * nc..(pr + 1) * nc]);
                opp.ids[..IDS_LEN].copy_from_slice(&id[pr * ni..(pr + 1) * ni]);
                join_layout4(&me, &opp, &mut joined);
                dense.extend_from_slice(&joined.dense[..DENSE_LEN_V4]);
                ids.extend_from_slice(&joined.ids[..IDS_LEN_V4]);
                if want_hand {
                    hand.push(h[r]);
                }
                got += 1;
            }
        } else {
            if nc != expect_dense {
                return Err(format!(
                    "{} dense cols {nc}, net dense_len {expect_dense} (shard layout must match the net, or layout-3 shards for a layout-4 net)",
                    sh.display()
                )
                .into());
            }
            if ni != expect_ids {
                return Err(format!("{} ids shape mismatch", sh.display()).into());
            }
            let take = (rows - got).min(nr);
            dense.extend_from_slice(&d[..take * nc]);
            ids.extend_from_slice(&id[..take * expect_ids]);
            if want_hand {
                let hp = sh.join("hand_eval.npy");
                if !hp.is_file() {
                    return Err(format!(
                        "{} missing hand_eval.npy (needed for residual parity)",
                        sh.display()
                    )
                    .into());
                }
                let h = npy::read_f32_1d(&hp)?;
                if h.len() != nr {
                    return Err(format!(
                        "{} hand_eval len {} != dense rows {nr}",
                        sh.display(),
                        h.len()
                    )
                    .into());
                }
                hand.extend_from_slice(&h[..take]);
            }
            got += take;
        }
        if got >= rows {
            break;
        }
    }
    Ok((dense, ids, hand, shard_dense))
}
