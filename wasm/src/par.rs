//! Browser pair-scorer: coordinator wasm plus helper workers via JS hooks.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use js_sys::{Float32Array, Function, Uint8Array};
use kestrel_engine::bot::{
    decode_jobs, decode_worlds, encode_jobs_delta, encode_worlds, payoff_me, score_jobs_inline,
    EvalWeights, PairScorer, PlanIntern, ScoreCtx, ScoreJob, WorldsBlob,
};
use kestrel_engine::plan::Plan;
use kestrel_engine::state::State;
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
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static BEGIN: RefCell<Option<Function>> = const { RefCell::new(None) };
    static START: RefCell<Option<Function>> = const { RefCell::new(None) };
    static WAIT: RefCell<Option<Function>> = const { RefCell::new(None) };
    static STEAL: RefCell<Option<Function>> = const { RefCell::new(None) };
    static WRITE: RefCell<Option<Function>> = const { RefCell::new(None) };
    static WORLDS: RefCell<Vec<State>> = const { RefCell::new(Vec::new()) };
    static ME: Cell<usize> = const { Cell::new(0) };
    static WEIGHTS: RefCell<EvalWeights> = RefCell::new(EvalWeights::v2());
    static USE_NET: Cell<bool> = const { Cell::new(false) };
    static DECISION: Cell<u32> = const { Cell::new(0) };
    static INTERN: RefCell<PlanIntern> = RefCell::new(PlanIntern::new());
    static PLAN_TABLE: RefCell<Vec<Plan>> = const { RefCell::new(Vec::new()) };
    static JOBS: RefCell<Option<Vec<(usize, usize, usize)>>> = const { RefCell::new(None) };
    static STAT_SIZES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

pub fn helpers() -> u32 {
    HELPERS.with(|c| c.get())
}

pub fn large_requested() -> bool {
    LARGE.with(|c| c.get())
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

/// JS hooks: begin(worldsU8) -> bool, start(jobsU8, n) -> bool,
/// wait() -> Float32Array | null, stealNext() -> i32, write(i, v).
#[wasm_bindgen(js_name = setParHooks)]
pub fn set_par_hooks(
    begin: &Function,
    start: &Function,
    wait: &Function,
    steal: &Function,
    write: &Function,
) {
    BEGIN.with(|c| *c.borrow_mut() = Some(begin.clone()));
    START.with(|c| *c.borrow_mut() = Some(start.clone()));
    WAIT.with(|c| *c.borrow_mut() = Some(wait.clone()));
    STEAL.with(|c| *c.borrow_mut() = Some(steal.clone()));
    WRITE.with(|c| *c.borrow_mut() = Some(write.clone()));
}

#[wasm_bindgen(js_name = parSetWorlds)]
pub fn par_set_worlds(bytes: &[u8]) -> Result<(), JsValue> {
    let blob = decode_worlds(bytes).map_err(|e| JsValue::from_str(&e))?;
    apply_worlds(blob);
    PLAN_TABLE.with(|t| t.borrow_mut().clear());
    JOBS.with(|c| *c.borrow_mut() = None);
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
        *t.borrow_mut() = blob.new_plans;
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
}

#[wasm_bindgen(js_name = parTakeBatchStats)]
pub fn par_take_batch_stats() -> String {
    STAT_SIZES.with(|s| {
        let sizes = s.borrow().clone();
        let jobs: u32 = sizes.iter().sum();
        let median = median_u32(&sizes);
        serde_json::to_string(&BatchStats {
            batches: sizes.len(),
            jobs,
            median,
            sizes,
        })
        .unwrap_or_else(|_| "{\"batches\":0,\"jobs\":0,\"median\":0,\"sizes\":[]}".into())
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

fn reset_decision() {
    STAT_SIZES.with(|s| s.borrow_mut().clear());
    INTERN.with(|i| *i.borrow_mut() = PlanIntern::new());
    PLAN_TABLE.with(|t| t.borrow_mut().clear());
    JOBS.with(|c| *c.borrow_mut() = None);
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
        if !par_active() || jobs.is_empty() || jobs.len() <= SMALL_BATCH {
            return score_jobs_inline(ctx, jobs);
        }
        let n = jobs.len();
        let bytes = INTERN.with(|slot| {
            let mut intern = slot.borrow_mut();
            let id = DECISION.with(|c| c.get());
            encode_jobs_delta(&mut intern, id, jobs)
        });
        let h = helpers() as usize;
        let coord_n = ((n + h) / (h + 1)).clamp(1, n);
        let started = START.with(|c| {
            let b = c.borrow();
            let Some(f) = b.as_ref() else {
                return false;
            };
            let arr = Uint8Array::from(bytes.as_slice());
            js_truthy(f.call3(
                &JsValue::UNDEFINED,
                &arr,
                &JsValue::from(coord_n as u32),
                &JsValue::from(n as u32),
            ))
        });
        if !started {
            disable_par();
            return score_jobs_inline(ctx, jobs);
        }
        let mut out = vec![0.0f32; n];
        let mut mine = vec![false; n];
        for (i, job) in jobs.iter().enumerate().take(coord_n) {
            let v = payoff_me(
                &ctx.worlds[job.world],
                ctx.db,
                ctx.me,
                job.mine,
                job.theirs,
                ctx.weights,
                ctx.net,
            );
            out[i] = v;
            mine[i] = true;
            write_result(i as u32, v);
        }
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

    fn end(&self) {}
}
