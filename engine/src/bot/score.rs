//! Batched (world, my plan, their plan) scoring, plus next-round leaf searches.
//!
//! Search stays synchronous and single-threaded in structure. A [`PairScorer`]
//! scores a list of independent plan-pairs; the caller assembles sums in today's
//! nested-loop order so results are bit-identical to the historical inline path.
//! Native tests / `matchup --search-threads` use [`ThreadScorer`] (`std::thread::scope`).
//! The browser coordinator supplies a scorer that blocks on helpers.
//!
//! Leaf jobs `(world, mine, theirs, seat, seed)` run a small next-round search
//! at the resolved position. Each job is independent: a fresh policy per job,
//! so execution order cannot change a result. Unique `(world, mine, theirs)`
//! leaves are resolved once and then searched from both seats.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::OnceLock;

use crate::bot::eval::EvalWeights;
use crate::bot::hidden::{DeckInfo, OppPrior};
use crate::bot::matrix::{bump_resolve, leaf_roll_value, leaf_subsearch_value};
use crate::bot::net::ValueNet;
use crate::bot::{leaf_value, score_leaf, Policy};
use crate::db::{CardDb, LocId};
use crate::plan::Plan;
use crate::state::{Phase, State};

thread_local! {
    static LAST_PREDICT_MS: Cell<f64> = const { Cell::new(0.0) };
}

/// Wall milliseconds of the last [`PairScorer::predict_opp`] batch.
pub fn last_predict_ms() -> f64 {
    LAST_PREDICT_MS.with(|c| c.get())
}

pub fn set_last_predict_ms(ms: f64) {
    LAST_PREDICT_MS.with(|c| c.set(ms));
}

/// One pair to score: world index plus the two plans.
pub struct ScoreJob<'a> {
    pub world: usize,
    pub mine: &'a Plan,
    pub theirs: &'a Plan,
}

/// Context shared by every job in a batch. Worlds are the determinized states
/// of the current decision, referred to by [`ScoreJob::world`].
pub struct ScoreCtx<'a> {
    pub worlds: &'a [State],
    pub db: &'a CardDb,
    pub me: usize,
    pub weights: &'a EvalWeights,
    pub net: Option<&'a ValueNet>,
}

/// One next-round sub-search: resolve `(mine, theirs)` on `world` from `me`'s
/// view, then search from `seat` with `seed`.
pub struct LeafSearchJob<'a> {
    pub world: usize,
    pub mine: &'a Plan,
    pub theirs: &'a Plan,
    pub seat: usize,
    pub seed: u64,
}

/// Context for a batch of [`LeafSearchJob`]s. Sub-search policies copy
/// `deck_info`, `prior`, and `net` (the prototype does not copy eval weights).
pub struct LeafSearchCtx<'a> {
    pub worlds: &'a [State],
    pub db: &'a CardDb,
    pub me: usize,
    pub loc_pool: &'a [LocId],
    pub weights: &'a EvalWeights,
    pub net: Option<Arc<ValueNet>>,
    pub deck_info: DeckInfo,
    pub prior: Option<&'a OppPrior>,
    pub roll: usize,
    pub rollm: usize,
    pub subo: usize,
    pub sub_worlds: usize,
    pub sub_cands: usize,
}

/// One opponent-view nested search: world index plus the nested policy seed.
#[derive(Clone, Debug)]
pub struct OppModelJob {
    pub world: usize,
    pub seed: u64,
}

/// Shared context for a batch of [`OppModelJob`]s. Nested policies copy
/// `deck_info`, `prior`, eval weights, and `net` the way the prototype did.
pub struct OppModelCtx<'a> {
    pub worlds: &'a [State],
    pub db: &'a CardDb,
    pub opp: usize,
    pub loc_pool: &'a [LocId],
    pub weights: &'a EvalWeights,
    pub net: Option<Arc<ValueNet>>,
    pub deck_info: DeckInfo,
    pub prior: Option<&'a OppPrior>,
    pub oppw: usize,
    pub oppc: usize,
}

/// Predicted plans and renormalised mix of one world (plans under 3 % dropped).
#[derive(Clone, Debug, PartialEq)]
pub struct OppPrediction {
    pub plans: Vec<Plan>,
    pub probs: Vec<f32>,
}

/// Score independent plan-pairs. Implementations must return `jobs.len()`
/// floats in job order. They must not draw from the policy RNG.
pub trait PairScorer: Send + Sync {
    /// Called once per decision after worlds are built, before any batch.
    fn begin(&self, _ctx: &ScoreCtx<'_>) {}

    /// Score `jobs` in a fixed order. Sums over results happen in the caller.
    fn score_pairs(&self, ctx: &ScoreCtx<'_>, jobs: &[ScoreJob<'_>]) -> Vec<f32>;

    /// Next-round sub-search at each leaf. Default: inline, one unique leaf
    /// resolved once for both seats. Return `jobs.len()` floats in job order.
    fn score_leaves(&self, ctx: &LeafSearchCtx<'_>, jobs: &[LeafSearchJob<'_>]) -> Vec<f32> {
        score_leaves_inline(ctx, jobs)
    }

    /// Nested search from the opponent's seat on each sampled world.
    /// Default: inline, one world at a time. Return `jobs.len()` predictions
    /// in job order. Must not draw from the parent policy RNG.
    fn predict_opp(&self, ctx: &OppModelCtx<'_>, jobs: &[OppModelJob]) -> Vec<OppPrediction> {
        predict_opp_inline(ctx, jobs)
    }

    /// Called once per decision after the last batch.
    fn end(&self) {}
}

/// Historical path: score each pair inline on this thread.
pub struct InlineScorer;

impl PairScorer for InlineScorer {
    fn score_pairs(&self, ctx: &ScoreCtx<'_>, jobs: &[ScoreJob<'_>]) -> Vec<f32> {
        score_jobs_inline(ctx, jobs)
    }
}

/// Shared inline scorer (cheap to clone).
pub fn inline_scorer() -> Arc<dyn PairScorer> {
    static INLINE: OnceLock<Arc<dyn PairScorer>> = OnceLock::new();
    INLINE
        .get_or_init(|| Arc::new(InlineScorer) as Arc<dyn PairScorer>)
        .clone()
}

/// Native work-stealing scorer. Sequential when `threads <= 1` or `jobs.len() <= 1`.
#[derive(Clone, Debug)]
pub struct ThreadScorer {
    pub threads: usize,
}

impl ThreadScorer {
    pub fn new(threads: usize) -> Self {
        ThreadScorer {
            threads: threads.max(1),
        }
    }
}

impl PairScorer for ThreadScorer {
    fn score_pairs(&self, ctx: &ScoreCtx<'_>, jobs: &[ScoreJob<'_>]) -> Vec<f32> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = self;
            return score_jobs_inline(ctx, jobs);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            score_jobs_threaded(ctx, jobs, self.threads)
        }
    }

    fn score_leaves(&self, ctx: &LeafSearchCtx<'_>, jobs: &[LeafSearchJob<'_>]) -> Vec<f32> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = self;
            return score_leaves_inline(ctx, jobs);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            score_leaves_threaded(ctx, jobs, self.threads)
        }
    }

    fn predict_opp(&self, ctx: &OppModelCtx<'_>, jobs: &[OppModelJob]) -> Vec<OppPrediction> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = self;
            return predict_opp_inline(ctx, jobs);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            predict_opp_threaded(ctx, jobs, self.threads)
        }
    }
}

/// Score one (world, mine, theirs) pair from `me`'s view.
pub fn payoff_me(
    world: &State,
    db: &CardDb,
    me: usize,
    mine: &Plan,
    their: &Plan,
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) -> f32 {
    bump_resolve();
    if me == 0 {
        score_leaf(world, db, me, [mine, their], weights, leaf_net)
    } else {
        score_leaf(world, db, me, [their, mine], weights, leaf_net)
    }
}

pub fn score_jobs_inline(ctx: &ScoreCtx<'_>, jobs: &[ScoreJob<'_>]) -> Vec<f32> {
    jobs.iter().map(|j| score_one(ctx, j)).collect()
}

fn score_one(ctx: &ScoreCtx<'_>, j: &ScoreJob<'_>) -> f32 {
    payoff_me(
        &ctx.worlds[j.world],
        ctx.db,
        ctx.me,
        j.mine,
        j.theirs,
        ctx.weights,
        ctx.net,
    )
}

/// Group per-seat jobs that share a `(world, mine, theirs)` leaf.
pub fn group_leaf_jobs<'a>(jobs: &'a [LeafSearchJob<'a>]) -> Vec<LeafGroup<'a>> {
    let mut groups: Vec<LeafGroup<'a>> = Vec::new();
    let mut index: Vec<((usize, usize, usize), usize)> = Vec::new();
    for (ji, j) in jobs.iter().enumerate() {
        let key = (
            j.world,
            j.mine as *const Plan as usize,
            j.theirs as *const Plan as usize,
        );
        if let Some((_, g)) = index.iter().find(|(k, _)| *k == key) {
            groups[*g].seats.push(LeafSeat {
                job: ji,
                seat: j.seat,
                seed: j.seed,
            });
        } else {
            index.push((key, groups.len()));
            groups.push(LeafGroup {
                world: j.world,
                mine: j.mine,
                theirs: j.theirs,
                seats: vec![LeafSeat {
                    job: ji,
                    seat: j.seat,
                    seed: j.seed,
                }],
            });
        }
    }
    groups
}

/// Unique resolved leaf plus the seats that search it.
pub struct LeafGroup<'a> {
    pub world: usize,
    pub mine: &'a Plan,
    pub theirs: &'a Plan,
    pub seats: Vec<LeafSeat>,
}

pub struct LeafSeat {
    pub job: usize,
    pub seat: usize,
    pub seed: u64,
}

/// Resolve `mine`/`theirs` on `world` from `me`'s view (prototype plan order).
pub fn resolve_leaf_state(
    world: &State,
    db: &CardDb,
    me: usize,
    mine: &Plan,
    theirs: &Plan,
) -> State {
    let mut s = world.clone();
    let mut pp = [mine, mine];
    pp[me] = mine;
    pp[1 - me] = theirs;
    crate::game::resolve_round(db, &mut s, pp);
    s
}

/// Score every seat of one unique leaf: resolve once, then a fresh sub-search
/// per seat (or the exact payoff when the leaf is not in [`Phase::Plan`]).
pub fn score_leaf_group(ctx: &LeafSearchCtx<'_>, g: &LeafGroup<'_>, out: &mut [f32]) {
    let leaf = resolve_leaf_state(&ctx.worlds[g.world], ctx.db, ctx.me, g.mine, g.theirs);
    let terminal = leaf.phase != Phase::Plan;
    if ctx.roll > 0 && !terminal && g.seats.len() == 2 {
        let mut sd = [0u64; 2];
        g.seats.iter().for_each(|s| sd[s.seat] = s.seed);
        let v = leaf_roll_value(
            &leaf,
            ctx.db,
            ctx.loc_pool,
            sd,
            ctx.deck_info,
            ctx.prior,
            ctx.net.clone(),
            ctx.sub_worlds,
            ctx.sub_cands,
            ctx.roll,
            ctx.rollm as f32 / 100.0,
        );
        for s in &g.seats {
            out[s.job] = if s.seat == 0 { v } else { 1.0 - v };
        }
        return;
    }
    for seat in &g.seats {
        let v = if terminal {
            leaf_value(&leaf, ctx.db, seat.seat, ctx.weights, ctx.net.as_deref())
        } else {
            leaf_subsearch_value(
                &leaf,
                ctx.db,
                seat.seat,
                ctx.loc_pool,
                seat.seed,
                ctx.deck_info,
                ctx.prior,
                ctx.net.clone(),
                ctx.sub_worlds,
                ctx.sub_cands,
                ctx.subo,
            )
        };
        out[seat.job] = v;
    }
}

pub fn score_leaves_inline(ctx: &LeafSearchCtx<'_>, jobs: &[LeafSearchJob<'_>]) -> Vec<f32> {
    if jobs.is_empty() {
        return Vec::new();
    }
    let groups = group_leaf_jobs(jobs);
    let mut out = vec![0.0f32; jobs.len()];
    for g in &groups {
        score_leaf_group(ctx, g, &mut out);
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn score_jobs_threaded(ctx: &ScoreCtx<'_>, jobs: &[ScoreJob<'_>], threads: usize) -> Vec<f32> {
    let n = jobs.len();
    if n == 0 {
        return Vec::new();
    }
    let n_threads = threads.max(1).min(n);
    if n_threads == 1 {
        return score_jobs_inline(ctx, jobs);
    }
    const CHUNK: usize = 8;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, f32)>> = (0..n_threads).map(|_| Vec::new()).collect();
    std::thread::scope(|s| {
        for part in parts.iter_mut() {
            s.spawn(|| loop {
                let start = next.fetch_add(CHUNK, Ordering::Relaxed);
                if start >= n {
                    break;
                }
                let end = (start + CHUNK).min(n);
                for i in start..end {
                    part.push((i, score_one(ctx, &jobs[i])));
                }
            });
        }
    });
    let mut out = vec![0.0f32; n];
    for part in parts {
        for (i, v) in part {
            out[i] = v;
        }
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn score_leaves_threaded(
    ctx: &LeafSearchCtx<'_>,
    jobs: &[LeafSearchJob<'_>],
    threads: usize,
) -> Vec<f32> {
    let groups = group_leaf_jobs(jobs);
    let n = groups.len();
    if n == 0 {
        return vec![0.0f32; jobs.len()];
    }
    let n_threads = threads.max(1).min(n);
    if n_threads == 1 {
        return score_leaves_inline(ctx, jobs);
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, f32)>> = (0..n_threads).map(|_| Vec::new()).collect();
    std::thread::scope(|s| {
        for part in parts.iter_mut() {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let mut local = vec![0.0f32; jobs.len()];
                score_leaf_group(ctx, &groups[i], &mut local);
                for seat in &groups[i].seats {
                    part.push((seat.job, local[seat.job]));
                }
            });
        }
    });
    let mut out = vec![0.0f32; jobs.len()];
    for part in parts {
        for (i, v) in part {
            out[i] = v;
        }
    }
    out
}

/// Test double: swap two results so identity tests actually observe the batch.
pub struct SwapScorer {
    pub inner: Arc<dyn PairScorer>,
    pub i: usize,
    pub j: usize,
}

impl PairScorer for SwapScorer {
    fn begin(&self, ctx: &ScoreCtx<'_>) {
        self.inner.begin(ctx);
    }

    fn score_pairs(&self, ctx: &ScoreCtx<'_>, jobs: &[ScoreJob<'_>]) -> Vec<f32> {
        let mut v = self.inner.score_pairs(ctx, jobs);
        if self.i < v.len() && self.j < v.len() {
            v.swap(self.i, self.j);
        }
        v
    }

    fn score_leaves(&self, ctx: &LeafSearchCtx<'_>, jobs: &[LeafSearchJob<'_>]) -> Vec<f32> {
        let mut v = self.inner.score_leaves(ctx, jobs);
        if self.i < v.len() && self.j < v.len() {
            v.swap(self.i, self.j);
        }
        v
    }

    fn predict_opp(&self, ctx: &OppModelCtx<'_>, jobs: &[OppModelJob]) -> Vec<OppPrediction> {
        let mut v = self.inner.predict_opp(ctx, jobs);
        if self.i < v.len() && self.j < v.len() {
            v.swap(self.i, self.j);
        }
        v
    }

    fn end(&self) {
        self.inner.end();
    }
}

/// Run one nested matrix search from `ctx.opp`'s seat on `job.world`.
pub fn predict_one(ctx: &OppModelCtx<'_>, job: &OppModelJob) -> OppPrediction {
    let mut m = crate::bot::matrix::MatrixPolicy::new(job.seed);
    m.deck_info = ctx.deck_info;
    if let Some(p) = ctx.prior {
        m = m.with_prior(p.clone());
    }
    m.weights = ctx.weights.clone();
    m.value = ctx.net.clone();
    m.worlds = ctx.oppw.max(1);
    m.cands = ctx.oppc.max(1);
    let world = &ctx.worlds[job.world];
    let pl = m.plan(world, ctx.db, ctx.opp, ctx.loc_pool);
    let (ps, qs) = m.last_mix().unwrap_or((vec![pl], vec![1.0]));
    filter_opp_mix(ps, qs)
}

fn filter_opp_mix(ps: Vec<Plan>, qs: Vec<f32>) -> OppPrediction {
    let mut v: Vec<(Plan, f32)> = ps.into_iter().zip(qs).filter(|x| x.1 >= 0.03).collect();
    if v.is_empty() {
        v.push((Vec::new(), 1.0));
    }
    let t: f32 = v.iter().map(|x| x.1).sum();
    OppPrediction {
        probs: v.iter().map(|x| x.1 / t).collect(),
        plans: v.into_iter().map(|x| x.0).collect(),
    }
}

pub fn predict_opp_inline(ctx: &OppModelCtx<'_>, jobs: &[OppModelJob]) -> Vec<OppPrediction> {
    let t0 = predict_tick();
    let out = jobs.iter().map(|j| predict_one(ctx, j)).collect();
    set_last_predict_ms(predict_elapsed_ms(t0));
    out
}

fn predict_tick() -> Option<std::time::Instant> {
    if cfg!(target_arch = "wasm32") {
        None
    } else {
        Some(std::time::Instant::now())
    }
}

fn predict_elapsed_ms(t0: Option<std::time::Instant>) -> f64 {
    match t0 {
        Some(t) => t.elapsed().as_secs_f64() * 1000.0,
        None => 0.0,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn predict_opp_threaded(
    ctx: &OppModelCtx<'_>,
    jobs: &[OppModelJob],
    threads: usize,
) -> Vec<OppPrediction> {
    let n = jobs.len();
    if n == 0 {
        set_last_predict_ms(0.0);
        return Vec::new();
    }
    let n_threads = threads.max(1).min(n);
    if n_threads == 1 {
        return predict_opp_inline(ctx, jobs);
    }
    let t0 = predict_tick();
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, OppPrediction)>> = (0..n_threads).map(|_| Vec::new()).collect();
    std::thread::scope(|s| {
        for part in parts.iter_mut() {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                part.push((i, predict_one(ctx, &jobs[i])));
            });
        }
    });
    let mut out = Vec::with_capacity(n);
    out.resize(
        n,
        OppPrediction {
            plans: Vec::new(),
            probs: Vec::new(),
        },
    );
    for part in parts {
        for (i, v) in part {
            out[i] = v;
        }
    }
    set_last_predict_ms(predict_elapsed_ms(t0));
    out
}
