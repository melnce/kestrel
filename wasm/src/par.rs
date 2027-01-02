//! Browser pair-scorer: coordinator wasm plus helper workers via JS hooks.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use js_sys::{Float32Array, Function, Uint8Array};
use kestrel_engine::bot::{
    decode_jobs, decode_leaf_jobs, decode_om_jobs, decode_prediction, decode_worlds, encode_jobs,
    encode_leaf_jobs, encode_om_jobs, encode_prediction, encode_worlds, encoded_intern_len,
    leaf_subsearch_value, leaf_value, payoff_me, predict_one, predict_opp_inline,
    resolve_leaf_state, score_jobs_inline, score_leaves_inline, EvalWeights, LeafJobsBlob,
    LeafSearchCtx, LeafSearchJob, OppJobsBlob, OppModelCtx, OppModelJob, OppPrediction, PairScorer,
    ScoreCtx, ScoreJob, WorldsBlob,
};
use kestrel_engine::plan::Plan;
use kestrel_engine::state::{Phase, State};
use serde::Serialize;
use wasm_bindgen::prelude::*;

use crate::{db, strongest_net};

/// Batches this small skip the SAB round-trip (measured: 16–32 band).
const SMALL_BATCH: usize = 24;
/// Must match `CHUNK` in `ui/src/par.ts`.
const STEAL_CHUNK: u32 = 8;

thread_local! {
    static HELPERS: Cell<u32> = const { Cell::new(0) };
    static LARGE: Cell<bool> = const { Cell::new(false) };
    static TOP2: Cell<bool> = const { Cell::new(false) };
    static SKIP_TOP2: Cell<bool> = const { Cell::new(false) };
    static OPPM: Cell<i32> = const { Cell::new(-1) };
    static OMOWN: Cell<i32> = const { Cell::new(-1) };
    static LEAN: Cell<i32> = const { Cell::new(-1) };
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static BEGIN: RefCell<Option<Function>> = const { RefCell::new(None) };
    static START: RefCell<Option<Function>> = const { RefCell::new(None) };
    static WAIT: RefCell<Option<Function>> = const { RefCell::new(None) };
    static STEAL: RefCell<Option<Function>> = const { RefCell::new(None) };
    static WRITE: RefCell<Option<Function>> = const { RefCell::new(None) };
    static OM_XFER: RefCell<Option<Function>> = const { RefCell::new(None) };
    static WORLDS: RefCell<Vec<State>> = const { RefCell::new(Vec::new()) };
    static ME: Cell<usize> = const { Cell::new(0) };
    static WEIGHTS: RefCell<EvalWeights> = RefCell::new(EvalWeights::v2());
    static USE_NET: Cell<bool> = const { Cell::new(false) };
    static DECISION: Cell<u32> = const { Cell::new(0) };
    static PLAN_TABLE: RefCell<Vec<Plan>> = const { RefCell::new(Vec::new()) };
    static JOBS: RefCell<Option<Vec<(usize, usize, usize)>>> = const { RefCell::new(None) };
    static LEAF_BLOB: RefCell<Option<LeafJobsBlob>> = const { RefCell::new(None) };
    static OM_BLOB: RefCell<Option<OppJobsBlob>> = const { RefCell::new(None) };
    static STAT_SIZES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    static STAT_LEAF: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    static STAT_OM: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    static STAT_OM_MS: Cell<f64> = const { Cell::new(0.0) };
    static PEAK_JOBS: Cell<u32> = const { Cell::new(0) };
    static PEAK_INTERN: Cell<u32> = const { Cell::new(0) };
    static PEAK_JOBS_BYTES: Cell<u32> = const { Cell::new(0) };
    static PEAK_WORLDS_BYTES: Cell<u32> = const { Cell::new(0) };
    static PEAK_LEAF_JOBS: Cell<u32> = const { Cell::new(0) };
    static PEAK_LEAF_BYTES: Cell<u32> = const { Cell::new(0) };
    static PEAK_OM_JOBS: Cell<u32> = const { Cell::new(0) };
    static PEAK_OM_BYTES: Cell<u32> = const { Cell::new(0) };
    static PEAK_OM_SLOT: Cell<u32> = const { Cell::new(0) };
}

pub fn helpers() -> u32 {
    HELPERS.with(|c| c.get())
}

pub fn large_requested() -> bool {
    LARGE.with(|c| c.get())
}

pub fn top2_requested() -> bool {
    TOP2.with(|c| c.get())
}

pub fn skip_top2() -> bool {
    SKIP_TOP2.with(|c| c.get())
}

/// `Some(0..=100)` when `?oppm=` was set; `None` leaves strongest opts unchanged.
pub fn oppm_requested() -> Option<u32> {
    let v = OPPM.with(|c| c.get());
    if (0..=100).contains(&v) {
        Some(v as u32)
    } else {
        None
    }
}

/// `Some(0|1)` when `?omown=` was set; `None` leaves strongest opts unchanged.
pub fn omown_requested() -> Option<u32> {
    let v = OMOWN.with(|c| c.get());
    if v == 0 || v == 1 {
        Some(v as u32)
    } else {
        None
    }
}

/// `Some(0|1)` when `?lean=` was set; `None` leaves strongest opts unchanged.
pub fn lean_requested() -> Option<u32> {
    let v = LEAN.with(|c| c.get());
    if v == 0 || v == 1 {
        Some(v as u32)
    } else {
        None
    }
}

pub fn par_active() -> bool {
    ENABLED.with(|c| c.get()) && helpers() > 0
}

pub fn disable_par() {
    ENABLED.with(|c| c.set(false));
}

/// Install helper count / large-opts flag. `enabled` is false on fallback.
#[wasm_bindgen(js_name = setSearchPar)]
pub fn set_search_par(helpers: u32, large: bool, enabled: bool) {
    HELPERS.with(|c| c.set(helpers));
    LARGE.with(|c| c.set(large));
    ENABLED.with(|c| c.set(enabled && helpers > 0));
}

#[wasm_bindgen(js_name = setSearchTop2)]
pub fn set_search_top2(top2: bool) {
    TOP2.with(|c| c.set(top2));
}

/// Skip top2 even when `PAR_USES_TOP2` would turn it on (`?top2=0`).
/// `?top2=1` still wins in `choose_strongest_opts`.
#[wasm_bindgen(js_name = setSearchSkipTop2)]
pub fn set_search_skip_top2(skip: bool) {
    SKIP_TOP2.with(|c| c.set(skip));
}

/// `-1` clears the overlay; `0..=100` replaces `oppm=` in strongest opts
/// (`0` strips it).
#[wasm_bindgen(js_name = setSearchOppm)]
pub fn set_search_oppm(percent: i32) {
    OPPM.with(|c| c.set(percent));
}

/// `-1` clears the overlay; `0` strips `omown=`; `1` sets `omown=1`.
#[wasm_bindgen(js_name = setSearchOmown)]
pub fn set_search_omown(on: i32) {
    OMOWN.with(|c| c.set(on));
}

/// `-1` clears the overlay; `0` strips `lean=`; `1` sets `lean=1`.
#[wasm_bindgen(js_name = setSearchLean)]
pub fn set_search_lean(on: i32) {
    LEAN.with(|c| c.set(on));
}

/// JS hooks: begin(worldsU8) -> bool, start(jobsU8, nJobs) -> bool,
/// wait() -> Float32Array | null, stealNext() -> i32, write(i, v),
/// omXfer(i, bytes?) -> Uint8Array | null.
#[wasm_bindgen(js_name = setParHooks)]
pub fn set_par_hooks(
    begin: &Function,
    start: &Function,
    wait: &Function,
    steal: &Function,
    write: &Function,
    om_xfer: &Function,
) {
    BEGIN.with(|c| *c.borrow_mut() = Some(begin.clone()));
    START.with(|c| *c.borrow_mut() = Some(start.clone()));
    WAIT.with(|c| *c.borrow_mut() = Some(wait.clone()));
    STEAL.with(|c| *c.borrow_mut() = Some(steal.clone()));
    WRITE.with(|c| *c.borrow_mut() = Some(write.clone()));
    OM_XFER.with(|c| *c.borrow_mut() = Some(om_xfer.clone()));
}

#[wasm_bindgen(js_name = parSetWorlds)]
pub fn par_set_worlds(bytes: &[u8]) -> Result<(), JsValue> {
    let blob = decode_worlds(bytes).map_err(|e| JsValue::from_str(&e))?;
    apply_worlds(blob);
    PLAN_TABLE.with(|t| t.borrow_mut().clear());
    JOBS.with(|c| *c.borrow_mut() = None);
    LEAF_BLOB.with(|c| *c.borrow_mut() = None);
    OM_BLOB.with(|c| *c.borrow_mut() = None);
    Ok(())
}

fn apply_worlds(blob: WorldsBlob) {
    DECISION.with(|c| c.set(blob.decision_id));
    ME.with(|c| c.set(blob.me));
    USE_NET.with(|c| c.set(blob.use_net));
    WEIGHTS.with(|c| *c.borrow_mut() = blob.weights);
    WORLDS.with(|c| *c.borrow_mut() = blob.worlds);
}

#[wasm_bindgen(js_name = parLoadJobs)]
pub fn par_load_jobs(bytes: &[u8]) -> Result<u32, JsValue> {
    let blob = decode_jobs(bytes).map_err(|e| JsValue::from_str(&e))?;
    let want = DECISION.with(|c| c.get());
    if blob.decision_id != want {
        return Err(JsValue::from_str("par: decision id"));
    }
    PLAN_TABLE.with(|t| {
        *t.borrow_mut() = blob.plans;
    });
    let nplans = PLAN_TABLE.with(|t| t.borrow().len());
    for &(_, a, b) in &blob.jobs {
        if a >= nplans || b >= nplans {
            return Err(JsValue::from_str("par: plan index"));
        }
    }
    let n = blob.jobs.len() as u32;
    JOBS.with(|c| *c.borrow_mut() = Some(blob.jobs));
    Ok(n)
}

#[wasm_bindgen(js_name = parLoadLeafJobs)]
pub fn par_load_leaf_jobs(bytes: &[u8]) -> Result<u32, JsValue> {
    let blob = decode_leaf_jobs(bytes).map_err(|e| JsValue::from_str(&e))?;
    let want = DECISION.with(|c| c.get());
    if blob.decision_id != want {
        return Err(JsValue::from_str("par: decision id"));
    }
    let nplans = blob.plans.len();
    for leaf in &blob.leaves {
        if leaf.mine >= nplans || leaf.theirs >= nplans {
            return Err(JsValue::from_str("par: plan index"));
        }
    }
    let n = blob.leaves.len() as u32;
    LEAF_BLOB.with(|c| *c.borrow_mut() = Some(blob));
    Ok(n)
}

#[wasm_bindgen(js_name = parLoadOppJobs)]
pub fn par_load_opp_jobs(bytes: &[u8]) -> Result<u32, JsValue> {
    let blob = decode_om_jobs(bytes).map_err(|e| JsValue::from_str(&e))?;
    let want = DECISION.with(|c| c.get());
    if blob.decision_id != want {
        return Err(JsValue::from_str("par: decision id"));
    }
    let nworlds = WORLDS.with(|w| w.borrow().len());
    for &(world, _) in &blob.jobs {
        if world >= nworlds {
            return Err(JsValue::from_str("par: om world"));
        }
    }
    let n = blob.jobs.len() as u32;
    OM_BLOB.with(|c| *c.borrow_mut() = Some(blob));
    Ok(n)
}

/// Encoded [`OppPrediction`] for job `i`.
#[wasm_bindgen(js_name = parScoreOneOpp)]
pub fn par_score_one_opp(i: u32) -> Result<Vec<u8>, JsValue> {
    OM_BLOB.with(|slot| {
        let borrow = slot.borrow();
        let blob = borrow
            .as_ref()
            .ok_or_else(|| JsValue::from_str("par: no om jobs"))?;
        let i = i as usize;
        if i >= blob.jobs.len() {
            return Err(JsValue::from_str("par: om index"));
        }
        score_encoded_om(blob, i)
    })
}

fn score_encoded_om(blob: &OppJobsBlob, i: usize) -> Result<Vec<u8>, JsValue> {
    WORLDS.with(|ws| {
        let worlds = ws.borrow();
        let use_net = USE_NET.with(|c| c.get());
        let net = if use_net { strongest_net() } else { None };
        WEIGHTS.with(|w| {
            let weights = w.borrow();
            let (world, seed) = blob.jobs[i];
            if world >= worlds.len() {
                return Err(JsValue::from_str("par: om world"));
            }
            let ctx = OppModelCtx {
                worlds: &worlds,
                db: db(),
                opp: blob.opp,
                loc_pool: &blob.loc_pool,
                weights: &weights,
                net,
                deck_info: blob.deck_info,
                prior: blob.prior.as_ref(),
                oppw: blob.oppw,
                oppc: blob.oppc,
            };
            let pred = predict_one(&ctx, &OppModelJob { world, seed });
            let bytes = encode_prediction(&pred);
            bump_peak(&PEAK_OM_SLOT, bytes.len() as u32);
            Ok(bytes)
        })
    })
}

/// Packed `[nSeats, out0, v0, out1, v1, …]` for unique leaf `i`.
#[wasm_bindgen(js_name = parScoreOneLeaf)]
pub fn par_score_one_leaf(i: u32) -> Result<Vec<f32>, JsValue> {
    LEAF_BLOB.with(|slot| {
        let borrow = slot.borrow();
        let blob = borrow
            .as_ref()
            .ok_or_else(|| JsValue::from_str("par: no leaf jobs"))?;
        let i = i as usize;
        if i >= blob.leaves.len() {
            return Err(JsValue::from_str("par: leaf index"));
        }
        score_encoded_leaf(blob, i)
    })
}

fn score_encoded_leaf(blob: &LeafJobsBlob, i: usize) -> Result<Vec<f32>, JsValue> {
    WORLDS.with(|ws| {
        let worlds = ws.borrow();
        let me = ME.with(|c| c.get());
        let use_net = USE_NET.with(|c| c.get());
        let net = if use_net { strongest_net() } else { None };
        WEIGHTS.with(|w| {
            let weights = w.borrow();
            let leaf = &blob.leaves[i];
            if leaf.world >= worlds.len()
                || leaf.mine >= blob.plans.len()
                || leaf.theirs >= blob.plans.len()
            {
                return Err(JsValue::from_str("par: leaf index"));
            }
            let resolved = resolve_leaf_state(
                &worlds[leaf.world],
                db(),
                me,
                &blob.plans[leaf.mine],
                &blob.plans[leaf.theirs],
            );
            let terminal = resolved.phase != Phase::Plan;
            let n = leaf.seats.len();
            let mut out = Vec::with_capacity(1 + 2 * n);
            out.push(n as f32);
            for s in &leaf.seats {
                let v = if terminal {
                    leaf_value(&resolved, db(), s.seat, &weights, net.as_deref())
                } else {
                    leaf_subsearch_value(
                        &resolved,
                        db(),
                        s.seat,
                        &blob.loc_pool,
                        s.seed,
                        blob.deck_info,
                        blob.prior.as_ref(),
                        net.clone(),
                        blob.sub_worlds,
                        blob.sub_cands,
                    )
                };
                out.push(s.out_index as f32);
                out.push(v);
            }
            Ok(out)
        })
    })
}

#[wasm_bindgen(js_name = parScoreRange)]
pub fn par_score_range(start: u32, end: u32) -> Result<Vec<f32>, JsValue> {
    JOBS.with(|slot| {
        let borrow = slot.borrow();
        let jobs = borrow
            .as_ref()
            .ok_or_else(|| JsValue::from_str("par: no jobs loaded"))?;
        let start = start as usize;
        let end = (end as usize).min(jobs.len());
        if start >= end {
            return Ok(Vec::new());
        }
        PLAN_TABLE.with(|pt| {
            let plans = pt.borrow();
            WORLDS.with(|ws| {
                let worlds = ws.borrow();
                let me = ME.with(|c| c.get());
                let use_net = USE_NET.with(|c| c.get());
                let net = if use_net { strongest_net() } else { None };
                WEIGHTS.with(|w| {
                    let weights = w.borrow();
                    let mut out = Vec::with_capacity(end - start);
                    for i in start..end {
                        let (world, a, b) = jobs[i];
                        if world >= worlds.len() || a >= plans.len() || b >= plans.len() {
                            return Err(JsValue::from_str("par: job index"));
                        }
                        out.push(payoff_me(
                            &worlds[world],
                            db(),
                            me,
                            &plans[a],
                            &plans[b],
                            &weights,
                            net.as_deref(),
                        ));
                    }
                    Ok(out)
                })
            })
        })
    })
}

#[derive(Serialize)]
struct BatchStats {
    batches: usize,
    jobs: u32,
    median: u32,
    sizes: Vec<u32>,
    #[serde(rename = "leafBatches")]
    leaf_batches: usize,
    #[serde(rename = "leafJobs")]
    leaf_jobs: u32,
    #[serde(rename = "leafMedian")]
    leaf_median: u32,
    #[serde(rename = "leafSizes")]
    leaf_sizes: Vec<u32>,
    #[serde(rename = "omBatches")]
    om_batches: usize,
    #[serde(rename = "omJobs")]
    om_jobs: u32,
    #[serde(rename = "omMs")]
    om_ms: f64,
    #[serde(rename = "maxJobs")]
    max_jobs: u32,
    #[serde(rename = "maxIntern")]
    max_intern: u32,
    #[serde(rename = "maxJobsBytes")]
    max_jobs_bytes: u32,
    #[serde(rename = "maxWorldsBytes")]
    max_worlds_bytes: u32,
    #[serde(rename = "maxLeafJobs")]
    max_leaf_jobs: u32,
    #[serde(rename = "maxLeafBytes")]
    max_leaf_bytes: u32,
    #[serde(rename = "maxOmJobs")]
    max_om_jobs: u32,
    #[serde(rename = "maxOmBytes")]
    max_om_bytes: u32,
    #[serde(rename = "maxOmSlot")]
    max_om_slot: u32,
}

#[wasm_bindgen(js_name = parTakeBatchStats)]
pub fn par_take_batch_stats() -> String {
    STAT_SIZES.with(|s| {
        let sizes = s.borrow().clone();
        let jobs: u32 = sizes.iter().sum();
        let median = median_u32(&sizes);
        let leaf = STAT_LEAF.with(|s| s.borrow().clone());
        let leaf_jobs: u32 = leaf.iter().sum();
        let om = STAT_OM.with(|s| s.borrow().clone());
        let om_jobs: u32 = om.iter().sum();
        let om_ms = STAT_OM_MS.with(|c| c.get());
        serde_json::to_string(&BatchStats {
            batches: sizes.len(),
            jobs,
            median,
            sizes,
            leaf_batches: leaf.len(),
            leaf_jobs,
            leaf_median: median_u32(&leaf),
            leaf_sizes: leaf,
            om_batches: om.len(),
            om_jobs,
            om_ms,
            max_jobs: PEAK_JOBS.with(|c| c.get()),
            max_intern: PEAK_INTERN.with(|c| c.get()),
            max_jobs_bytes: PEAK_JOBS_BYTES.with(|c| c.get()),
            max_worlds_bytes: PEAK_WORLDS_BYTES.with(|c| c.get()),
            max_leaf_jobs: PEAK_LEAF_JOBS.with(|c| c.get()),
            max_leaf_bytes: PEAK_LEAF_BYTES.with(|c| c.get()),
            max_om_jobs: PEAK_OM_JOBS.with(|c| c.get()),
            max_om_bytes: PEAK_OM_BYTES.with(|c| c.get()),
            max_om_slot: PEAK_OM_SLOT.with(|c| c.get()),
        })
        .unwrap_or_else(|_| {
            "{\"batches\":0,\"jobs\":0,\"median\":0,\"sizes\":[],\"leafBatches\":0,\"leafJobs\":0,\"leafMedian\":0,\"leafSizes\":[],\"omBatches\":0,\"omJobs\":0,\"omMs\":0}".into()
        })
    })
}

fn median_u32(xs: &[u32]) -> u32 {
    if xs.is_empty() {
        return 0;
    }
    let mut v = xs.to_vec();
    v.sort_unstable();
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2
    }
}

fn record_batch(n: usize) {
    STAT_SIZES.with(|s| s.borrow_mut().push(n as u32));
}

fn bump_peak(slot: &'static std::thread::LocalKey<Cell<u32>>, v: u32) {
    slot.with(|c| {
        if v > c.get() {
            c.set(v);
        }
    });
}

fn reset_decision() {
    STAT_SIZES.with(|s| s.borrow_mut().clear());
    STAT_LEAF.with(|s| s.borrow_mut().clear());
    STAT_OM.with(|s| s.borrow_mut().clear());
    STAT_OM_MS.with(|c| c.set(0.0));
    PEAK_JOBS.with(|c| c.set(0));
    PEAK_INTERN.with(|c| c.set(0));
    PEAK_JOBS_BYTES.with(|c| c.set(0));
    PEAK_WORLDS_BYTES.with(|c| c.set(0));
    PEAK_LEAF_JOBS.with(|c| c.set(0));
    PEAK_LEAF_BYTES.with(|c| c.set(0));
    PEAK_OM_JOBS.with(|c| c.set(0));
    PEAK_OM_BYTES.with(|c| c.set(0));
    PEAK_OM_SLOT.with(|c| c.set(0));
    PLAN_TABLE.with(|t| t.borrow_mut().clear());
    JOBS.with(|c| *c.borrow_mut() = None);
    LEAF_BLOB.with(|c| *c.borrow_mut() = None);
    OM_BLOB.with(|c| *c.borrow_mut() = None);
}

fn js_truthy(v: Result<JsValue, JsValue>) -> bool {
    match v {
        Ok(x) => x.as_bool().unwrap_or(true),
        Err(_) => false,
    }
}

pub fn wasm_scorer() -> Arc<dyn PairScorer> {
    Arc::new(WasmPairScorer)
}

struct WasmPairScorer;

fn steal_next() -> i32 {
    STEAL.with(|c| {
        let b = c.borrow();
        let Some(f) = b.as_ref() else {
            return -1;
        };
        f.call0(&JsValue::UNDEFINED)
            .ok()
            .and_then(|v| v.as_f64())
            .map(|x| x as i32)
            .unwrap_or(-1)
    })
}

fn write_result(i: u32, v: f32) {
    WRITE.with(|c| {
        let b = c.borrow();
        if let Some(f) = b.as_ref() {
            let _ = f.call2(&JsValue::UNDEFINED, &JsValue::from(i), &JsValue::from(v));
        }
    });
}

fn om_write(i: u32, bytes: &[u8]) {
    OM_XFER.with(|c| {
        let b = c.borrow();
        if let Some(f) = b.as_ref() {
            let arr = Uint8Array::from(bytes);
            let _ = f.call2(&JsValue::UNDEFINED, &JsValue::from(i), &arr);
        }
    });
}

fn om_read(i: u32) -> Option<Vec<u8>> {
    OM_XFER.with(|c| {
        let b = c.borrow();
        let f = b.as_ref()?;
        let v = f.call1(&JsValue::UNDEFINED, &JsValue::from(i)).ok()?;
        if v.is_null() || v.is_undefined() {
            return None;
        }
        let bytes = Uint8Array::from(v).to_vec();
        bump_peak(&PEAK_OM_SLOT, bytes.len() as u32);
        Some(bytes)
    })
}

impl PairScorer for WasmPairScorer {
    fn begin(&self, ctx: &ScoreCtx<'_>) {
        reset_decision();
        let id = DECISION.with(|c| {
            let n = c.get().wrapping_add(1);
            c.set(n);
            n
        });
        if !par_active() {
            return;
        }
        let bytes = encode_worlds(ctx.worlds, ctx.me, ctx.weights, ctx.net.is_some(), id);
        bump_peak(&PEAK_WORLDS_BYTES, bytes.len() as u32);
        let ok = BEGIN.with(|c| {
            let b = c.borrow();
            let Some(f) = b.as_ref() else {
                return false;
            };
            let arr = Uint8Array::from(bytes.as_slice());
            js_truthy(f.call1(&JsValue::UNDEFINED, &arr))
        });
        if !ok {
            disable_par();
        }
    }

    fn score_pairs(&self, ctx: &ScoreCtx<'_>, jobs: &[ScoreJob<'_>]) -> Vec<f32> {
        record_batch(jobs.len());
        bump_peak(&PEAK_JOBS, jobs.len() as u32);
        if !par_active() || jobs.is_empty() || jobs.len() <= SMALL_BATCH {
            return score_jobs_inline(ctx, jobs);
        }
        let n = jobs.len();
        let id = DECISION.with(|c| c.get());
        let bytes = encode_jobs(jobs, id);
        bump_peak(&PEAK_JOBS_BYTES, bytes.len() as u32);
        bump_peak(&PEAK_INTERN, encoded_intern_len(&bytes));
        let started = START.with(|c| {
            let b = c.borrow();
            let Some(f) = b.as_ref() else {
                return false;
            };
            let arr = Uint8Array::from(bytes.as_slice());
            js_truthy(f.call2(&JsValue::UNDEFINED, &arr, &JsValue::from(n as u32)))
        });
        if !started {
            disable_par();
            return score_jobs_inline(ctx, jobs);
        }
        let mut out = vec![0.0f32; n];
        let mut mine = vec![false; n];
        loop {
            let i = steal_next();
            if i < 0 {
                break;
            }
            let start = i as usize;
            if start >= n {
                break;
            }
            let end = (start + STEAL_CHUNK as usize).min(n);
            for (j, job) in jobs.iter().enumerate().take(end).skip(start) {
                let v = payoff_me(
                    &ctx.worlds[job.world],
                    ctx.db,
                    ctx.me,
                    job.mine,
                    job.theirs,
                    ctx.weights,
                    ctx.net,
                );
                out[j] = v;
                mine[j] = true;
                write_result(j as u32, v);
            }
        }
        let rest = WAIT.with(|c| {
            let b = c.borrow();
            let f = b.as_ref()?;
            let v = f.call0(&JsValue::UNDEFINED).ok()?;
            if v.is_null() || v.is_undefined() {
                return None;
            }
            Some(Float32Array::from(v))
        });
        match rest {
            Some(arr) if arr.length() as usize == n => {
                for i in 0..n {
                    if !mine[i] {
                        out[i] = arr.get_index(i as u32);
                    }
                }
                out
            }
            _ => {
                disable_par();
                score_jobs_inline(ctx, jobs)
            }
        }
    }

    fn score_leaves(&self, ctx: &LeafSearchCtx<'_>, jobs: &[LeafSearchJob<'_>]) -> Vec<f32> {
        record_batch(jobs.len());
        STAT_LEAF.with(|s| s.borrow_mut().push(jobs.len() as u32));
        bump_peak(&PEAK_LEAF_JOBS, jobs.len() as u32);
        if !par_active() || jobs.is_empty() {
            return score_leaves_inline(ctx, jobs);
        }
        let n = jobs.len();
        let groups = kestrel_engine::bot::group_leaf_jobs(jobs);
        let n_unique = groups.len();
        let id = DECISION.with(|c| c.get());
        let bytes = encode_leaf_jobs(jobs, ctx, id);
        bump_peak(&PEAK_LEAF_BYTES, bytes.len() as u32);
        bump_peak(&PEAK_INTERN, encoded_intern_len(&bytes));
        // Hang limit is owned by `HANG_MS` in `ui/src/par.ts` (awake time, not
        // a per-kind timeout).
        let spec = format!("{{\"kind\":\"leaf\",\"n\":{n},\"steal\":{n_unique},\"chunk\":1}}");
        let started = START.with(|c| {
            let b = c.borrow();
            let Some(f) = b.as_ref() else {
                return false;
            };
            let arr = Uint8Array::from(bytes.as_slice());
            js_truthy(f.call3(
                &JsValue::UNDEFINED,
                &arr,
                &JsValue::from(n as u32),
                &JsValue::from_str(&spec),
            ))
        });
        if !started {
            disable_par();
            return score_leaves_inline(ctx, jobs);
        }
        let mut out = vec![0.0f32; n];
        let mut mine = vec![false; n];
        loop {
            let i = steal_next();
            if i < 0 {
                break;
            }
            let u = i as usize;
            if u >= n_unique {
                break;
            }
            let packed = match score_leaf_group_local(ctx, &groups[u]) {
                Some(v) => v,
                None => {
                    disable_par();
                    return score_leaves_inline(ctx, jobs);
                }
            };
            let nseats = packed[0] as usize;
            for k in 0..nseats {
                let idx = packed[1 + 2 * k] as usize;
                let v = packed[2 + 2 * k];
                if idx < n {
                    out[idx] = v;
                    mine[idx] = true;
                    write_result(idx as u32, v);
                }
            }
        }
        let rest = WAIT.with(|c| {
            let b = c.borrow();
            let f = b.as_ref()?;
            let v = f.call0(&JsValue::UNDEFINED).ok()?;
            if v.is_null() || v.is_undefined() {
                return None;
            }
            Some(Float32Array::from(v))
        });
        match rest {
            Some(arr) if arr.length() as usize == n => {
                for i in 0..n {
                    if !mine[i] {
                        out[i] = arr.get_index(i as u32);
                    }
                }
                out
            }
            _ => {
                disable_par();
                score_leaves_inline(ctx, jobs)
            }
        }
    }

    fn predict_opp(&self, ctx: &OppModelCtx<'_>, jobs: &[OppModelJob]) -> Vec<OppPrediction> {
        STAT_OM.with(|s| s.borrow_mut().push(jobs.len() as u32));
        bump_peak(&PEAK_OM_JOBS, jobs.len() as u32);
        #[cfg(target_arch = "wasm32")]
        let t0 = js_sys::Date::now();
        let out = predict_opp_par(ctx, jobs);
        #[cfg(target_arch = "wasm32")]
        {
            let ms = js_sys::Date::now() - t0;
            STAT_OM_MS.with(|c| c.set(c.get() + ms));
            kestrel_engine::bot::set_last_predict_ms(ms);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            STAT_OM_MS.with(|c| c.set(c.get() + kestrel_engine::bot::last_predict_ms()));
        }
        out
    }

    fn end(&self) {}
}

fn predict_opp_par(ctx: &OppModelCtx<'_>, jobs: &[OppModelJob]) -> Vec<OppPrediction> {
    if !par_active() || jobs.is_empty() {
        return predict_opp_inline(ctx, jobs);
    }
    let n = jobs.len();
    let id = DECISION.with(|c| c.get());
    let bytes = encode_om_jobs(jobs, ctx, id);
    bump_peak(&PEAK_OM_BYTES, bytes.len() as u32);
    let spec = format!("{{\"kind\":\"om\",\"n\":{n},\"steal\":{n},\"chunk\":1}}");
    let started = START.with(|c| {
        let b = c.borrow();
        let Some(f) = b.as_ref() else {
            return false;
        };
        let arr = Uint8Array::from(bytes.as_slice());
        js_truthy(f.call3(
            &JsValue::UNDEFINED,
            &arr,
            &JsValue::from(n as u32),
            &JsValue::from_str(&spec),
        ))
    });
    if !started {
        disable_par();
        return predict_opp_inline(ctx, jobs);
    }
    let mut out: Vec<Option<OppPrediction>> = (0..n).map(|_| None).collect();
    loop {
        let i = steal_next();
        if i < 0 {
            break;
        }
        let u = i as usize;
        if u >= n {
            break;
        }
        let pred = predict_one(ctx, &jobs[u]);
        let blob = encode_prediction(&pred);
        bump_peak(&PEAK_OM_SLOT, blob.len() as u32);
        om_write(u as u32, &blob);
        write_result(u as u32, 1.0);
        out[u] = Some(pred);
    }
    let rest = WAIT.with(|c| {
        let b = c.borrow();
        let f = b.as_ref()?;
        let v = f.call0(&JsValue::UNDEFINED).ok()?;
        if v.is_null() || v.is_undefined() {
            return None;
        }
        Some(Float32Array::from(v))
    });
    match rest {
        Some(arr) if arr.length() as usize == n => {
            for i in 0..n {
                if out[i].is_none() {
                    match om_read(i as u32).and_then(|b| decode_prediction(&b).ok()) {
                        Some(p) => out[i] = Some(p),
                        None => {
                            disable_par();
                            return predict_opp_inline(ctx, jobs);
                        }
                    }
                }
            }
            let _ = arr;
            out.into_iter().map(|p| p.expect("om slot")).collect()
        }
        _ => {
            disable_par();
            predict_opp_inline(ctx, jobs)
        }
    }
}

fn score_leaf_group_local(
    ctx: &LeafSearchCtx<'_>,
    g: &kestrel_engine::bot::score::LeafGroup<'_>,
) -> Option<Vec<f32>> {
    let mut tmp = vec![0.0f32; g.seats.iter().map(|s| s.job).max().unwrap_or(0) + 1];
    kestrel_engine::bot::score::score_leaf_group(ctx, g, &mut tmp);
    let mut packed = Vec::with_capacity(1 + 2 * g.seats.len());
    packed.push(g.seats.len() as f32);
    for s in &g.seats {
        packed.push(s.job as f32);
        packed.push(tmp[s.job]);
    }
    Some(packed)
}
