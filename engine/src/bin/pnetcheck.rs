//! Print Rust policy-net logits for the first policy rows of a datagen dir.
//!
//! cargo run --release --bin pnetcheck -- --net X --data DIR --rows 2000

use std::path::{Path, PathBuf};

use kestrel_engine::bot::pnet::{PolicyNet, POLICY_DENSE_LEN, POLICY_IDS_LEN};
use kestrel_engine::db::CardDb;
use kestrel_engine::npy;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut net_path = PathBuf::from("nets/pgen0.json");
    let mut data = PathBuf::from("data/smoke");
    let mut cards = PathBuf::from("cards/sets");
    let mut rows = 2000usize;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--net" => net_path = PathBuf::from(&v),
            "--data" => data = PathBuf::from(&v),
            "--cards" => cards = PathBuf::from(&v),
            "--rows" => rows = v.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
        i += 2;
    }
    let db = CardDb::load_dir(&cards).ok();
    let net = PolicyNet::load_with_db(&net_path, db.as_ref())?;
    let loaded = load_first_policy_rows(&data, rows, net.dense_len(), net.ids_len())?;
    let (state_dense, state_ids, play_ids, play_dense, n, sd, si) = loaded;
    for r in 0..n {
        let logit = net.logit_row(
            &state_dense[r * sd..(r + 1) * sd],
            &state_ids[r * si..(r + 1) * si],
            &play_ids[r * POLICY_IDS_LEN..(r + 1) * POLICY_IDS_LEN],
            &play_dense[r * POLICY_DENSE_LEN..(r + 1) * POLICY_DENSE_LEN],
        );
        println!("{logit:.8}");
    }
    Ok(())
}

fn load_first_policy_rows(
    dir: &Path,
    rows: usize,
    expect_dense: usize,
    expect_ids: usize,
) -> Result<(Vec<f32>, Vec<u16>, Vec<u16>, Vec<f32>, usize, usize, usize), Box<dyn std::error::Error>>
{
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(format!("no shards in {}", dir.display()).into());
    }
    let mut state_dense = Vec::new();
    let mut state_ids = Vec::new();
    let mut play_ids = Vec::new();
    let mut play_dense = Vec::new();
    let mut got = 0usize;
    let mut shard_dense = 0usize;
    let mut shard_ids = 0usize;
    for sh in shards {
        let prow_path = sh.join("policy_row.npy");
        if !prow_path.is_file() {
            continue;
        }
        let (nr, nc, d) = npy::read_f32_2d(sh.join("dense.npy"))?;
        let (nr2, ni, id) = npy::read_u16_2d(sh.join("ids.npy"))?;
        if nr2 != nr {
            return Err(format!("{} ids/dense row mismatch", sh.display()).into());
        }
        if shard_dense == 0 {
            shard_dense = nc;
            shard_ids = ni;
        }
        if nc != expect_dense || ni != expect_ids {
            return Err(format!(
                "{} dense/ids {nc}/{ni}, net {expect_dense}/{expect_ids}",
                sh.display()
            )
            .into());
        }
        let prow = npy::read_i64_1d(&prow_path)?;
        let (pm, pcols, pids) = npy::read_u16_2d(sh.join("policy_ids.npy"))?;
        let (pm2, pdcols, pdense) = npy::read_f32_2d(sh.join("policy_dense.npy"))?;
        if pm != prow.len() || pm2 != pm || pcols != POLICY_IDS_LEN || pdcols != POLICY_DENSE_LEN {
            return Err(format!("{} policy shape mismatch", sh.display()).into());
        }
        for i in 0..pm {
            if got >= rows {
                break;
            }
            let r = prow[i] as usize;
            if r >= nr {
                return Err(format!("{} policy_row {r} >= {nr}", sh.display()).into());
            }
            state_dense.extend_from_slice(&d[r * nc..(r + 1) * nc]);
            state_ids.extend_from_slice(&id[r * ni..(r + 1) * ni]);
            play_ids.extend_from_slice(&pids[i * POLICY_IDS_LEN..(i + 1) * POLICY_IDS_LEN]);
            play_dense.extend_from_slice(&pdense[i * POLICY_DENSE_LEN..(i + 1) * POLICY_DENSE_LEN]);
            got += 1;
        }
        if got >= rows {
            break;
        }
    }
    if got == 0 {
        return Err(format!("no policy rows in {}", dir.display()).into());
    }
    Ok((
        state_dense,
        state_ids,
        play_ids,
        play_dense,
        got,
        shard_dense,
        shard_ids,
    ))
}
