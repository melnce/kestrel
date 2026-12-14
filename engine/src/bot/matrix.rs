//! Simultaneous-play bot: determinized worlds, candidate plans, regret matching.

use std::sync::Arc;

use crate::bot::candidates::candidates;
use crate::bot::determinize::determinize;
use crate::bot::eval::EvalWeights;
use crate::bot::hidden::{DeckInfo, OppPrior};
use crate::bot::net::ValueNet;
use crate::bot::{argmax, mulligan_cost_over, sample_discrete, try_resolve_eval, Policy};
use crate::db::{CardDb, LocId};
use crate::plan::Plan;
use crate::rng::Rng;
use crate::state::State;

/// Per-round matrix bot. Defaults: 8 worlds, 12 candidates, 2000 CFR iterations.
/// `deck_info` defaults to `Closed` (ladder); `prior` is filled from the card
/// db on the first `plan`/`mulligan` if unset. `OppPrior` is only used in Closed.
pub struct MatrixPolicy {
    pub worlds: usize,
    pub cands: usize,
    pub iters: usize,
    pub deterministic: bool,
    pub deck_info: DeckInfo,
    rng: Rng,
    pub weights: EvalWeights,
    prior: Option<OppPrior>,
    /// When set, non-terminal payoff-matrix leaves use the net instead of `evaluate_weighted`.
    pub value: Option<Arc<ValueNet>>,
    /// When true, greedy/noisy candidate generation also uses `value`. Default off.
    pub value_for_candidates: bool,
}

impl MatrixPolicy {
    pub fn new(seed: u64) -> Self {
        MatrixPolicy {
            worlds: 8,
            cands: 12,
            iters: 2000,
            deterministic: false,
            deck_info: DeckInfo::Closed,
            rng: Rng::new(seed),
            weights: EvalWeights::default(),
            prior: None,
            value: None,
            value_for_candidates: false,
        }
    }

    pub fn with_prior(mut self, prior: OppPrior) -> Self {
        self.prior = Some(prior);
        self
    }

    fn ensure_prior(&mut self, db: &CardDb) {
        if self.prior.is_none() {
            self.prior = Some(OppPrior::from_db(db));
        }
    }
}

impl Policy for MatrixPolicy {
    fn name(&self) -> String {
        "matrix".into()
    }

    fn mulligan(&mut self, st: &State, db: &CardDb, me: usize) -> u8 {
        self.ensure_prior(db);
        mulligan_cost_over(st, db, me, 4)
    }

    fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> Plan {
        self.ensure_prior(db);
        let worlds_n = self.worlds.max(1);
        let cands_n = self.cands.max(1);
        let mut worlds = Vec::with_capacity(worlds_n);
        let prior = self.prior.as_ref();
        for _ in 0..worlds_n {
            worlds.push(determinize(
                st,
                db,
                me,
                loc_pool,
                &mut self.rng,
                self.deck_info,
                prior,
            ));
        }
        let cand_net = if self.value_for_candidates {
            self.value.as_deref()
        } else {
            None
        };
        let leaf_net = self.value.as_deref();
        let mine = candidates(
            &worlds[0],
            db,
            me,
            cands_n,
            &mut self.rng,
            &self.weights,
            cand_net,
        );
        let mut theirs: Vec<Vec<Plan>> = Vec::with_capacity(worlds_n);
        for w in &worlds {
            theirs.push(candidates(
                w,
                db,
                1 - me,
                cands_n,
                &mut self.rng,
                &self.weights,
                cand_net,
            ));
        }
        let rows = mine.len();
        let cols = theirs.iter().map(|c| c.len()).max().unwrap_or(1);
        let mut a = vec![vec![0.0f32; cols]; rows];
        let nw = worlds.len() as f32;
        for i in 0..rows {
            for j in 0..cols {
                let mut sum = 0.0f32;
                for (w, world) in worlds.iter().enumerate() {
                    let their = &theirs[w];
                    let tj = their.len().saturating_sub(1).min(j);
                    let payoff = if me == 0 {
                        try_resolve_eval(
                            world,
                            db,
                            me,
                            [&mine[i], &their[tj]],
                            &self.weights,
                            leaf_net,
                        )
                    } else {
                        try_resolve_eval(
                            world,
                            db,
                            me,
                            [&their[tj], &mine[i]],
                            &self.weights,
                            leaf_net,
                        )
                    };
                    sum += payoff;
                }
                a[i][j] = sum / nw;
            }
        }
        let (p_me, _) = regret_matching(&a, self.iters);
        let idx = if self.deterministic {
            argmax(&p_me)
        } else {
            sample_discrete(&mut self.rng, &p_me)
        };
        mine[idx.min(mine.len() - 1)].clone()
    }
}

/// Average strategies of two-player regret matching on zero-sum payoffs `A`
/// (row player) versus `1 − A` (column player).
pub fn regret_matching(a: &[Vec<f32>], iters: usize) -> (Vec<f32>, Vec<f32>) {
    let n = a.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let m = a[0].len();
    if m == 0 {
        return (vec![0.0; n], Vec::new());
    }
    let mut r_row = vec![0.0f32; n];
    let mut r_col = vec![0.0f32; m];
    let mut s_row = vec![0.0f32; n];
    let mut s_col = vec![0.0f32; m];
    for _ in 0..iters {
        let p = regret_strategy(&r_row);
        let q = regret_strategy(&r_col);
        let mut u = vec![0.0f32; n];
        for i in 0..n {
            for j in 0..m {
                u[i] += a[i][j] * q[j];
            }
        }
        let mut v = vec![0.0f32; m];
        for j in 0..m {
            for i in 0..n {
                v[j] += (1.0 - a[i][j]) * p[i];
            }
        }
        let eu: f32 = u.iter().zip(p.iter()).map(|(x, y)| x * y).sum();
        let ev: f32 = v.iter().zip(q.iter()).map(|(x, y)| x * y).sum();
        for i in 0..n {
            r_row[i] += u[i] - eu;
        }
        for j in 0..m {
            r_col[j] += v[j] - ev;
        }
        for i in 0..n {
            s_row[i] += p[i];
        }
        for j in 0..m {
            s_col[j] += q[j];
        }
    }
    (normalize(s_row), normalize(s_col))
}

fn regret_strategy(r: &[f32]) -> Vec<f32> {
    let pos: Vec<f32> = r.iter().map(|x| x.max(0.0)).collect();
    let s: f32 = pos.iter().sum();
    if s <= 0.0 || !s.is_finite() {
        let n = r.len().max(1) as f32;
        return vec![1.0 / n; r.len()];
    }
    pos.into_iter().map(|x| x / s).collect()
}

fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let s: f32 = v.iter().sum();
    if s <= 0.0 || !s.is_finite() {
        let n = v.len().max(1) as f32;
        return vec![1.0 / n; v.len()];
    }
    for x in &mut v {
        *x /= s;
    }
    v
}
