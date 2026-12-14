//! Hand-rolled value-net inference. No extra crates; wasm-safe except `load`.
//!
//! At load, embeddings are folded into the first layer so `value` is a sum of
//! row lookups plus `dense × W1_dense`, then the remaining MLP.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value as Json;

use crate::bot::encode::{
    encode, in_dim, layout_json, x_col_bag, x_col_for_dense, x_col_slot_emb, Obs, Vocab, DENSE_LEN,
    IDS_LEN, ID_DECK, ID_LEG, ID_OPP_GY, ID_OWN_GY, LAYOUT_VERSION, N_BAGS, N_DECK, N_GY, N_LEG,
    N_SLOTS, VOCAB_EMPTY,
};
use crate::db::CardDb;
use crate::state::State;

const FORMAT_VERSION: u32 = 1;

#[derive(Debug)]
pub struct NetError(pub String);

impl std::fmt::Display for NetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for NetError {}

impl From<String> for NetError {
    fn from(s: String) -> Self {
        NetError(s)
    }
}

impl From<&str> for NetError {
    fn from(s: &str) -> Self {
        NetError(s.to_string())
    }
}

/// P(me wins) in `(0, 1)`. Draw is trained as 0.5.
pub struct ValueNet {
    pub vocab: Vocab,
    pub emb: usize,
    pub hidden: Vec<usize>,
    /// Folded first-layer contribution of each vocab id at each board/loc/hand slot.
    /// Index: `(slot * V + vid) * H1 + h`.
    slot_table: Vec<f32>,
    /// Folded first-layer contribution of each vocab id in each bag zone.
    /// Index: `(zone * V + vid) * H1 + h`. Id 0 is skipped at eval (padding).
    bag_table: Vec<f32>,
    /// `H1 × DENSE_LEN`, row-major.
    dense_w: Vec<f32>,
    b1: Vec<f32>,
    /// Remaining layers after the folded first: each `(w, b)` with `w` as `[out, in]` row-major.
    rest_w: Vec<Vec<f32>>,
    rest_b: Vec<Vec<f32>>,
    rest_out: Vec<usize>,
    pub meta: Json,
    vocab_n: usize,
    h1: usize,
}

impl std::fmt::Debug for ValueNet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValueNet")
            .field("emb", &self.emb)
            .field("hidden", &self.hidden)
            .field("vocab_n", &self.vocab_n)
            .finish()
    }
}

impl ValueNet {
    pub fn from_json(text: &str) -> Result<Self, NetError> {
        let v: Json = serde_json::from_str(text).map_err(|e| format!("net.json: {e}"))?;
        Self::from_value(&v)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, NetError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        Self::from_json(&text)
    }

    pub fn from_arc_load(path: impl AsRef<Path>) -> Result<Arc<Self>, NetError> {
        Ok(Arc::new(Self::load(path)?))
    }

    fn from_value(v: &Json) -> Result<Self, NetError> {
        let format = as_u32(v.get("format_version"), "format_version")?;
        if format != FORMAT_VERSION {
            return Err(format!("net format_version {format}, compiled {FORMAT_VERSION}").into());
        }
        let enc = v
            .get("encoding")
            .ok_or_else(|| NetError("net.json missing encoding".into()))?;
        let layout = as_u32(enc.get("layout_version"), "encoding.layout_version")?;
        if layout != LAYOUT_VERSION {
            return Err(
                format!("net encoding layout_version {layout}, compiled {LAYOUT_VERSION}").into(),
            );
        }
        let dense_len = as_usize(enc.get("dense_len"), "encoding.dense_len")?;
        let ids_len = as_usize(enc.get("ids_len"), "encoding.ids_len")?;
        if dense_len != DENSE_LEN || ids_len != IDS_LEN {
            return Err(format!(
                "net encoding lengths dense={dense_len} ids={ids_len}, compiled dense={DENSE_LEN} ids={IDS_LEN}"
            )
            .into());
        }
        let compiled = layout_json();
        for key in [
            "n_board",
            "n_loc",
            "n_hand",
            "n_deck",
            "n_gy",
            "slot_dense",
            "loc_dense",
            "hand_dense",
            "global_dense",
        ] {
            if let (Some(a), Some(b)) = (enc.get(key), compiled.get(key)) {
                if a != b {
                    return Err(
                        format!("net encoding.{key}={a} does not match compiled {b}").into(),
                    );
                }
            }
        }

        let vocab_arr = v
            .get("vocab")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("net.json missing vocab".into()))?;
        let strings: Vec<String> = vocab_arr
            .iter()
            .map(|x| {
                x.as_str()
                    .map(|s| s.to_string())
                    .ok_or_else(|| NetError("vocab entry is not a string".into()))
            })
            .collect::<Result<_, _>>()?;
        if strings.len() < 3 {
            return Err("vocab must have at least empty/unknown/unrevealed".into());
        }
        let vocab = Vocab::from_strings(strings);
        let vn = vocab.len();

        let arch = v
            .get("arch")
            .ok_or_else(|| NetError("net.json missing arch".into()))?;
        let emb = as_usize(arch.get("emb"), "arch.emb")?;
        if emb == 0 {
            return Err("arch.emb must be > 0".into());
        }
        let hidden: Vec<usize> = arch
            .get("hidden")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("arch.hidden must be an array".into()))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| NetError("arch.hidden entry".into()))
            })
            .collect::<Result<_, _>>()?;
        if hidden.is_empty() {
            return Err("arch.hidden must have at least one layer".into());
        }

        let weights = v
            .get("weights")
            .ok_or_else(|| NetError("net.json missing weights".into()))?;
        let embs = [
            "emb_board",
            "emb_loc",
            "emb_hand",
            "emb_deck",
            "emb_own_gy",
            "emb_opp_gy",
            "emb_leg",
        ];
        let mut emb_tables: Vec<Vec<f32>> = Vec::with_capacity(embs.len());
        for name in embs {
            let t = matrix(weights.get(name), &format!("weights.{name}"), vn, emb)?;
            emb_tables.push(t);
        }

        let layers = weights
            .get("layers")
            .and_then(|x| x.as_array())
            .ok_or_else(|| NetError("weights.layers must be an array".into()))?;
        // hidden.len() hidden layers + 1 output
        if layers.len() != hidden.len() + 1 {
            return Err(format!(
                "weights.layers has {}, expected {} (hidden + output)",
                layers.len(),
                hidden.len() + 1
            )
            .into());
        }

        let inn = in_dim(emb);
        let mut dims = vec![inn];
        dims.extend_from_slice(&hidden);
        dims.push(1);

        let mut parsed_w = Vec::new();
        let mut parsed_b = Vec::new();
        for (i, layer) in layers.iter().enumerate() {
            let w = matrix(
                layer.get("w"),
                &format!("layers[{i}].w"),
                dims[i + 1],
                dims[i],
            )?;
            let b = vector(layer.get("b"), &format!("layers[{i}].b"), dims[i + 1])?;
            parsed_w.push(w);
            parsed_b.push(b);
        }

        let h1 = hidden[0];
        let w1 = &parsed_w[0];
        // Fold embeddings into W1.
        let mut slot_table = vec![0.0f32; N_SLOTS * vn * h1];
        for slot in 0..N_SLOTS {
            let table = slot_emb_table(slot, &emb_tables);
            let col0 = x_col_slot_emb(slot, emb);
            for vid in 0..vn {
                for h in 0..h1 {
                    let mut s = 0.0f32;
                    for e in 0..emb {
                        s += w1[h * inn + col0 + e] * table[vid * emb + e];
                    }
                    slot_table[(slot * vn + vid) * h1 + h] = s;
                }
            }
        }
        let mut bag_table = vec![0.0f32; N_BAGS * vn * h1];
        // bags: 0 deck, 1 own gy, 2 opp gy, 3 legendaries — match emb_tables 3..7
        for z in 0..N_BAGS {
            let table = &emb_tables[3 + z];
            let col0 = x_col_bag(z, emb);
            for vid in 0..vn {
                for h in 0..h1 {
                    let mut s = 0.0f32;
                    for e in 0..emb {
                        s += w1[h * inn + col0 + e] * table[vid * emb + e];
                    }
                    bag_table[(z * vn + vid) * h1 + h] = s;
                }
            }
        }
        // Feature-major: dense_w[j * h1 + h] so a skip-zero dense feature is one SAXPY.
        let mut dense_w = vec![0.0f32; h1 * DENSE_LEN];
        for j in 0..DENSE_LEN {
            let col = x_col_for_dense(j, emb);
            for h in 0..h1 {
                dense_w[j * h1 + h] = w1[h * inn + col];
            }
        }

        Ok(ValueNet {
            vocab,
            emb,
            hidden,
            slot_table,
            bag_table,
            dense_w,
            b1: parsed_b[0].clone(),
            rest_w: parsed_w[1..].to_vec(),
            rest_b: parsed_b[1..].to_vec(),
            rest_out: dims[2..].to_vec(),
            meta: v
                .get("meta")
                .cloned()
                .unwrap_or(Json::Object(Default::default())),
            vocab_n: vn,
            h1,
        })
    }

    /// P(me wins) after a sigmoid. Does not apply the terminal-position shortcut;
    /// callers must score terminals exactly.
    pub fn value(&self, st: &State, db: &CardDb, me: usize) -> f32 {
        let mut obs = Obs::default();
        encode(st, db, me, &self.vocab, &mut obs);
        self.forward(&obs)
    }

    /// Forward on an already-encoded observation. Public for parity tests.
    pub fn forward(&self, obs: &Obs) -> f32 {
        sigmoid(self.logit(obs))
    }

    pub fn logit(&self, obs: &Obs) -> f32 {
        let vn = self.vocab_n;
        let h1 = self.h1;
        let mut acc = self.b1.clone();
        for j in 0..DENSE_LEN {
            let x = obs.dense[j];
            if x == 0.0 {
                continue;
            }
            let base = j * h1;
            for h in 0..h1 {
                acc[h] += self.dense_w[base + h] * x;
            }
        }
        for slot in 0..N_SLOTS {
            let vid = obs.ids[slot] as usize;
            let vid = if vid < vn { vid } else { 1 }; // unknown
            let base = (slot * vn + vid) * h1;
            for h in 0..h1 {
                acc[h] += self.slot_table[base + h];
            }
        }
        add_bag(
            &mut acc,
            &self.bag_table,
            vn,
            h1,
            0,
            &obs.ids[ID_DECK..ID_DECK + N_DECK],
        );
        add_bag(
            &mut acc,
            &self.bag_table,
            vn,
            h1,
            1,
            &obs.ids[ID_OWN_GY..ID_OWN_GY + N_GY],
        );
        add_bag(
            &mut acc,
            &self.bag_table,
            vn,
            h1,
            2,
            &obs.ids[ID_OPP_GY..ID_OPP_GY + N_GY],
        );
        add_bag(
            &mut acc,
            &self.bag_table,
            vn,
            h1,
            3,
            &obs.ids[ID_LEG..ID_LEG + N_LEG],
        );

        relu_inplace(&mut acc);
        let mut cur = acc;
        for i in 0..self.rest_w.len() {
            let out_n = self.rest_out[i];
            let in_n = cur.len();
            let w = &self.rest_w[i];
            let b = &self.rest_b[i];
            let mut nxt = vec![0.0f32; out_n];
            for o in 0..out_n {
                let mut s = b[o];
                let row = o * in_n;
                for j in 0..in_n {
                    s += w[row + j] * cur[j];
                }
                nxt[o] = s;
            }
            if i + 1 < self.rest_w.len() {
                relu_inplace(&mut nxt);
            }
            cur = nxt;
        }
        cur[0]
    }
}

fn slot_emb_table(slot: usize, tables: &[Vec<f32>]) -> &Vec<f32> {
    if slot < crate::bot::encode::N_BOARD {
        &tables[0]
    } else if slot < crate::bot::encode::N_BOARD + crate::bot::encode::N_LOC {
        &tables[1]
    } else {
        &tables[2]
    }
}

fn add_bag(acc: &mut [f32], table: &[f32], vn: usize, h1: usize, z: usize, ids: &[u16]) {
    for &id in ids {
        if id == VOCAB_EMPTY {
            continue;
        }
        let vid = id as usize;
        let vid = if vid < vn { vid } else { 1 };
        let base = (z * vn + vid) * h1;
        for h in 0..h1 {
            acc[h] += table[base + h];
        }
    }
}

fn relu_inplace(x: &mut [f32]) {
    for v in x {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

pub fn sigmoid(x: f32) -> f32 {
    if x > 16.0 {
        1.0
    } else if x < -16.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

fn as_u32(v: Option<&Json>, name: &str) -> Result<u32, NetError> {
    v.and_then(|x| x.as_u64())
        .map(|n| n as u32)
        .ok_or_else(|| NetError(format!("missing/invalid {name}")))
}

fn as_usize(v: Option<&Json>, name: &str) -> Result<usize, NetError> {
    v.and_then(|x| x.as_u64())
        .map(|n| n as usize)
        .ok_or_else(|| NetError(format!("missing/invalid {name}")))
}

fn matrix(v: Option<&Json>, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, NetError> {
    let arr = v
        .and_then(|x| x.as_array())
        .ok_or_else(|| NetError(format!("{name}: expected matrix")))?;
    if arr.len() != rows {
        return Err(format!("{name}: {rows} rows, got {}", arr.len()).into());
    }
    let mut out = Vec::with_capacity(rows * cols);
    for (r, row) in arr.iter().enumerate() {
        let row = row
            .as_array()
            .ok_or_else(|| NetError(format!("{name}[{r}]: expected row")))?;
        if row.len() != cols {
            return Err(format!("{name}[{r}]: {cols} cols, got {}", row.len()).into());
        }
        for x in row {
            out.push(
                x.as_f64()
                    .ok_or_else(|| NetError(format!("{name}: not a number")))?
                    as f32,
            );
        }
    }
    Ok(out)
}

fn vector(v: Option<&Json>, name: &str, n: usize) -> Result<Vec<f32>, NetError> {
    let arr = v
        .and_then(|x| x.as_array())
        .ok_or_else(|| NetError(format!("{name}: expected vector")))?;
    if arr.len() != n {
        return Err(format!("{name}: len {n}, got {}", arr.len()).into());
    }
    arr.iter()
        .map(|x| {
            x.as_f64()
                .map(|f| f as f32)
                .ok_or_else(|| NetError(format!("{name}: not a number")))
        })
        .collect()
}

/// Shared net handle for `MatrixPolicy`.
pub type SharedNet = Arc<ValueNet>;
