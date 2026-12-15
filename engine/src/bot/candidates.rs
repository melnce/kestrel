//! A small set of distinct plans: pass, greedy, noisy greedy, random.

use crate::bot::eval::EvalWeights;
use crate::bot::net::ValueNet;
use crate::bot::{argmax, sample_discrete, try_resolve_eval};
use crate::db::CardDb;
use crate::plan::{legal_plays, validate, Plan, PlanState, Play};
use crate::rng::Rng;
use crate::sim::random_plan;
use crate::state::State;

/// Score at most this many extensions at each greedy step.
const EXT_CAP: usize = 48;

const TEMPS: &[f32] = &[0.02, 0.05, 0.1, 0.2, 0.45];

/// Up to `n` distinct plans for player `p` in `st`.
pub fn candidates(
    st: &State,
    db: &CardDb,
    p: usize,
    n: usize,
    rng: &mut Rng,
    eval: &EvalWeights,
    net: Option<&ValueNet>,
) -> Vec<Plan> {
    let n = n.max(1);
    let mut out: Vec<Plan> = Vec::new();
    push_unique(&mut out, Vec::new());

    push_unique(&mut out, climb(st, db, p, rng, eval, None, net));
    for &temp in TEMPS {
        if out.len() >= n {
            break;
        }
        push_unique(&mut out, climb(st, db, p, rng, eval, Some(temp), net));
    }
    let mut attempts = 0;
    while out.len() < n && attempts < n.saturating_mul(6) {
        attempts += 1;
        push_unique(&mut out, random_plan(st, db, p, rng));
    }
    out.truncate(n);
    out
}

/// Drop a play from each plan when the rest scores at least as well vs an empty
/// opponent plan, then collapse duplicates. Applied to *our* matrix candidates,
/// not the opponent's. Target side is never a filter: own-side bounce, buffs,
/// shields, and even damaging self-targets stay when they improve the score.
pub fn prune_candidates(
    st: &State,
    db: &CardDb,
    p: usize,
    plans: Vec<Plan>,
    eval: &EvalWeights,
    net: Option<&ValueNet>,
) -> Vec<Plan> {
    let mut pruned: Vec<Plan> = Vec::new();
    for plan in plans {
        let plan = prune_plan(st, db, p, plan, |pl| {
            score_vs_pass(st, db, p, pl, eval, net)
        });
        push_unique(&mut pruned, plan);
    }
    pruned
}

/// Try dropping each play from last to first. Drop it if the rest of the plan
/// stays legal and scores at least as well (`≥ score_with − 1e-4`). Does not
/// inspect target side.
pub fn prune_plan<S>(st: &State, db: &CardDb, p: usize, mut plan: Plan, mut score: S) -> Plan
where
    S: FnMut(&Plan) -> f32,
{
    if plan.is_empty() {
        return plan;
    }
    let mut best = score(&plan);
    let mut i = plan.len();
    while i > 0 {
        i -= 1;
        // Units and moves are simultaneous-play hedges; scoring them against
        // an empty opponent plan would drop them even when they matter vs a
        // real mix. Skip those kinds only — never by who the play targets.
        if !matches!(plan[i], Play::Spell { .. }) {
            continue;
        }
        let mut without = plan.clone();
        without.remove(i);
        if validate(st, db, p, &without).is_err() {
            continue;
        }
        let without_s = score(&without);
        if without_s >= best - 1e-4 {
            plan = without;
            best = without_s;
        }
    }
    plan
}

/// Hill-climb: keep the best legal extension while it improves `evaluate`.
pub fn greedy_plan(st: &State, db: &CardDb, p: usize, rng: &mut Rng, eval: &EvalWeights) -> Plan {
    climb(st, db, p, rng, eval, None, None)
}

fn climb(
    st: &State,
    db: &CardDb,
    p: usize,
    rng: &mut Rng,
    eval: &EvalWeights,
    temp: Option<f32>,
    net: Option<&ValueNet>,
) -> Plan {
    climb_scored(st, db, p, rng, temp, |pl| {
        score_vs_pass(st, db, p, pl, eval, net)
    })
}

/// Hill-climb with a caller-supplied score. Same extension cap and legal-play
/// machinery as the pass-scored climb used for candidates.
pub(crate) fn climb_scored<S>(
    st: &State,
    db: &CardDb,
    p: usize,
    rng: &mut Rng,
    temp: Option<f32>,
    mut score: S,
) -> Plan
where
    S: FnMut(&Plan) -> f32,
{
    let mut ps = PlanState::new(st, p);
    let mut plan: Plan = Vec::new();
    let mut best = score(&plan);
    loop {
        let legal = legal_plays(st, db, p, &ps);
        if legal.is_empty() {
            break;
        }
        let legal = cap_plays(legal, EXT_CAP, rng);
        let mut scores = Vec::with_capacity(legal.len());
        for play in &legal {
            let mut ext = plan.clone();
            ext.push(play.clone());
            scores.push(score(&ext));
        }
        let i = match temp {
            None => argmax(&scores),
            Some(t) => softmax_sample(rng, &scores, t),
        };
        if scores[i] > best {
            best = scores[i];
            ps.apply(st, db, p, &legal[i]);
            plan.push(legal[i].clone());
        } else {
            break;
        }
    }
    plan
}

pub(crate) fn score_vs_pass(
    st: &State,
    db: &CardDb,
    p: usize,
    plan: &Plan,
    eval: &EvalWeights,
    net: Option<&ValueNet>,
) -> f32 {
    let empty: Plan = Vec::new();
    if p == 0 {
        try_resolve_eval(st, db, p, [plan, &empty], eval, net)
    } else {
        try_resolve_eval(st, db, p, [&empty, plan], eval, net)
    }
}

fn cap_plays(mut plays: Vec<Play>, cap: usize, rng: &mut Rng) -> Vec<Play> {
    if plays.len() <= cap {
        return plays;
    }
    for i in 0..cap {
        let j = i + rng.below(plays.len() - i);
        plays.swap(i, j);
    }
    plays.truncate(cap);
    plays
}

fn softmax_sample(rng: &mut Rng, scores: &[f32], temp: f32) -> usize {
    if scores.is_empty() {
        return 0;
    }
    let t = temp.max(1e-6);
    let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut w: Vec<f32> = scores.iter().map(|s| ((s - m) / t).exp()).collect();
    let z: f32 = w.iter().sum();
    if !z.is_finite() || z <= 0.0 {
        return argmax(scores);
    }
    for x in &mut w {
        *x /= z;
    }
    sample_discrete(rng, &w)
}

fn push_unique(out: &mut Vec<Plan>, plan: Plan) -> bool {
    if out.iter().any(|q| q == &plan) {
        false
    } else {
        out.push(plan);
        true
    }
}
