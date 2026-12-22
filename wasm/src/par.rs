//! Browser pair-scorer: coordinator wasm plus helper workers via JS hooks.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use js_sys::{Float32Array, Function, Uint8Array};
use kestrel_engine::bot::{
    decode_jobs, decode_worlds, encode_jobs, encode_worlds, payoff_me, score_jobs_inline,
    EvalWeights, PairScorer, ScoreCtx, ScoreJob, WorldsBlob,
};
use kestrel_engine::plan::Plan;
use kestrel_engine::state::State;
use wasm_bindgen::prelude::*;

use crate::{db, strongest_net};

thread_local! {
    static HELPERS: Cell<u32> = const { Cell::new(0) };
    static LARGE: Cell<bool> = const { Cell::new(false) };
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static BEGIN: RefCell<Option<Function>> = const { RefCell::new(None) };
    static START: RefCell<Option<Function>> = const { RefCell::new(None) };
    static WAIT: RefCell<Option<Function>> = const { RefCell::new(None) };
    static WORLDS: RefCell<Vec<State>> = const { RefCell::new(Vec::new()) };
    static ME: Cell<usize> = const { Cell::new(0) };
    static WEIGHTS: RefCell<EvalWeights> = RefCell::new(EvalWeights::v2());
    static USE_NET: Cell<bool> = const { Cell::new(false) };
    static JOBS: RefCell<Option<(Vec<Plan>, Vec<(usize, usize, usize)>)>> =
        const { RefCell::new(None) };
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

/// JS hooks: begin(worldsU8), start(jobsU8, coordN, n), wait() -> Float32Array | null.
#[wasm_bindgen(js_name = setParHooks)]
pub fn set_par_hooks(begin: &Function, start: &Function, wait: &Function) {
    BEGIN.with(|c| *c.borrow_mut() = Some(begin.clone()));
    START.with(|c| *c.borrow_mut() = Some(start.clone()));
    WAIT.with(|c| *c.borrow_mut() = Some(wait.clone()));
}

#[wasm_bindgen(js_name = parSetWorlds)]
pub fn par_set_worlds(bytes: &[u8]) -> Result<(), JsValue> {
    let blob = decode_worlds(bytes).map_err(|e| JsValue::from_str(&e))?;
    apply_worlds(blob);
    Ok(())
}

fn apply_worlds(blob: WorldsBlob) {
    ME.with(|c| c.set(blob.me));
    USE_NET.with(|c| c.set(blob.use_net));
    WEIGHTS.with(|c| *c.borrow_mut() = blob.weights);
    WORLDS.with(|c| *c.borrow_mut() = blob.worlds);
}

#[wasm_bindgen(js_name = parLoadJobs)]
pub fn par_load_jobs(bytes: &[u8]) -> Result<u32, JsValue> {
    let blob = decode_jobs(bytes).map_err(|e| JsValue::from_str(&e))?;
    let n = blob.jobs.len() as u32;
    JOBS.with(|c| *c.borrow_mut() = Some((blob.plans, blob.jobs)));
    Ok(n)
}

#[wasm_bindgen(js_name = parScoreRange)]
pub fn par_score_range(start: u32, end: u32) -> Result<Vec<f32>, JsValue> {
    JOBS.with(|slot| {
        let borrow = slot.borrow();
        let (plans, jobs) = borrow
            .as_ref()
            .ok_or_else(|| JsValue::from_str("par: no jobs loaded"))?;
        let start = start as usize;
        let end = (end as usize).min(jobs.len());
        if start >= end {
            return Ok(Vec::new());
        }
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
}

pub fn wasm_scorer() -> Arc<dyn PairScorer> {
    Arc::new(WasmPairScorer)
}

struct WasmPairScorer;

impl PairScorer for WasmPairScorer {
    fn begin(&self, ctx: &ScoreCtx<'_>) {
        if !par_active() {
            return;
        }
        let bytes = encode_worlds(ctx.worlds, ctx.me, ctx.weights, ctx.net.is_some());
        let ok = BEGIN.with(|c| {
            let b = c.borrow();
            let Some(f) = b.as_ref() else {
                return false;
            };
            let arr = Uint8Array::from(bytes.as_slice());
            f.call1(&JsValue::UNDEFINED, &arr).is_ok()
        });
        if !ok {
            disable_par();
        }
    }

    fn score_pairs(&self, ctx: &ScoreCtx<'_>, jobs: &[ScoreJob<'_>]) -> Vec<f32> {
        if !par_active() || jobs.is_empty() {
            return score_jobs_inline(ctx, jobs);
        }
        let n = jobs.len();
        let h = helpers() as usize;
        if h == 0 {
            return score_jobs_inline(ctx, jobs);
        }
        let coord_n = ((n + h) / (h + 1)).clamp(1, n);
        let bytes = encode_jobs(jobs);
        let started = START.with(|c| {
            let b = c.borrow();
            let Some(f) = b.as_ref() else {
                return false;
            };
            let arr = Uint8Array::from(bytes.as_slice());
            f.call3(
                &JsValue::UNDEFINED,
                &arr,
                &JsValue::from(coord_n as u32),
                &JsValue::from(n as u32),
            )
            .is_ok()
        });
        if !started {
            disable_par();
            return score_jobs_inline(ctx, jobs);
        }
        let mut out = vec![0.0f32; n];
        for (i, j) in jobs.iter().enumerate().take(coord_n) {
            out[i] = payoff_me(
                &ctx.worlds[j.world],
                ctx.db,
                ctx.me,
                j.mine,
                j.theirs,
                ctx.weights,
                ctx.net,
            );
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
            Some(arr) if arr.length() as usize == n.saturating_sub(coord_n) => {
                for i in coord_n..n {
                    out[i] = arr.get_index((i - coord_n) as u32);
                }
            }
            _ => {
                for (i, j) in jobs.iter().enumerate().skip(coord_n) {
                    out[i] = payoff_me(
                        &ctx.worlds[j.world],
                        ctx.db,
                        ctx.me,
                        j.mine,
                        j.theirs,
                        ctx.weights,
                        ctx.net,
                    );
                }
                disable_par();
            }
        }
        out
    }

    fn end(&self) {}
}
