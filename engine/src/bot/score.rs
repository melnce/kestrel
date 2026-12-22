//! Batched (world, my plan, their plan) scoring.
//!
//! Search stays synchronous and single-threaded in structure. A [`PairScorer`]
//! scores a list of independent plan-pairs; the caller assembles sums in today's
//! nested-loop order so results are bit-identical to the historical inline path.
//! Native tests / `matchup --search-threads` use [`ThreadScorer`] (`std::thread::scope`).
//! The browser coordinator supplies a scorer that blocks on helpers.

use std::sync::Arc;
use std::sync::OnceLock;

use crate::bot::eval::EvalWeights;
use crate::bot::matrix::bump_resolve;
use crate::bot::net::ValueNet;
use crate::bot::score_leaf;
use crate::db::CardDb;
use crate::plan::Plan;
use crate::state::State;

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

/// Score independent plan-pairs. Implementations must return `jobs.len()`
/// floats in job order. They must not draw from the policy RNG.
pub trait PairScorer: Send + Sync {
    /// Called once per decision after worlds are built, before any batch.
    fn begin(&self, _ctx: &ScoreCtx<'_>) {}

    /// Score `jobs` in a fixed order. Sums over results happen in the caller.
    fn score_pairs(&self, ctx: &ScoreCtx<'_>, jobs: &[ScoreJob<'_>]) -> Vec<f32>;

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

    fn end(&self) {
        self.inner.end();
    }
}
