//! Simultaneous-play bot: determinized worlds, candidate plans, regret matching.

use crate::bot::candidates::candidates;
use crate::bot::determinize::determinize;
use crate::bot::eval::{evaluate_weighted, EvalWeights};
use crate::bot::{argmax, mulligan_cost_over, sample_discrete, Policy};
use crate::db::{CardDb, LocId};
use crate::game;
use crate::plan::Plan;
use crate::rng::Rng;
use crate::state::State;

/// Per-round matrix bot. Defaults: 8 worlds, 12 candidates, 2000 CFR iterations.
pub struct MatrixPolicy {
    pub worlds: usize,
    pub cands: usize,
    pub iters: usize,
    pub deterministic: bool,
    rng: Rng,
    pub weights: EvalWeights,
}

impl MatrixPolicy {
    pub fn new(seed: u64) -> Self {
        MatrixPolicy {
            worlds: 8,
            cands: 12,
            iters: 2000,
            deterministic: false,
            rng: Rng::new(seed),
            weights: EvalWeights::default(),
        }
    }
}

impl Policy for MatrixPolicy {
    fn name(&self) -> String {
        "matrix".into()
    }

    fn mulligan(&mut self, st: &State, db: &CardDb, me: usize) -> u8 {
        mulligan_cost_over(st, db, me, 4)
    }

    fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> Plan {
        let worlds_n = self.worlds.max(1);
        let cands_n = self.cands.max(1);
        let mut worlds = Vec::with_capacity(worlds_n);
        for _ in 0..worlds_n {
            worlds.push(determinize(st, db, me, loc_pool, &mut self.rng));
        }
        let mine = candidates(&worlds[0], db, me, cands_n, &mut self.rng, &self.weights);
        let mut theirs: Vec<Vec<Plan>> = Vec::with_capacity(worlds_n);
        for w in &worlds {
            theirs.push(candidates(
                w,
                db,
                1 - me,
                cands_n,
                &mut self.rng,
                &self.weights,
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
                    let mut fork = world.clone();
                    if me == 0 {
                        game::resolve_round(db, &mut fork, [&mine[i], &their[tj]]);
                    } else {
                        game::resolve_round(db, &mut fork, [&their[tj], &mine[i]]);
                    }
                    sum += evaluate_weighted(&fork, db, me, &self.weights);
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
