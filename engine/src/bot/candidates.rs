//! A small set of distinct plans: pass, greedy, noisy greedy, optional
//! evaluator-ranked first-play anchors, then (opt-in) vs-reply / hold / lane
//! climbs, then random fill.

use crate::bot::eval::{evaluate_ongoing, EvalWeights};
use crate::bot::net::ValueNet;
use crate::bot::pnet::PolicyNet;
use crate::bot::{argmax, resolve_leaf, sample_discrete, try_resolve_eval};
use crate::card::Effect;
use crate::db::{CardDb, CardId};
use crate::plan::{legal_plays, validate, Plan, PlanState, Play};
use crate::rng::Rng;
use crate::sim::random_plan;
use crate::state::{State, Uid, LOCATIONS};

/// Score at most this many extensions at each greedy step.
const EXT_CAP: usize = 48;

const TEMPS: &[f32] = &[0.02, 0.05, 0.1, 0.2, 0.45];

/// How a plan entered [`candidates_tagged`]. Duplicates keep the first source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CandSource {
    Empty = 0,
    Greedy = 1,
    Noisy = 2,
    Enabler = 3,
    Anchor = 4,
    VsReply = 5,
    Holds = 6,
    Lanes = 7,
    Random = 8,
    /// Row added after candidate generation (double oracle).
    Oracle = 9,
    /// Row added from a neighbourhood of the solved mix (`mutate=K`).
    Mutate = 10,
}

impl CandSource {
    pub const COUNT: usize = 11;
    pub const ALL: [CandSource; Self::COUNT] = [
        CandSource::Empty,
        CandSource::Greedy,
        CandSource::Noisy,
        CandSource::Enabler,
        CandSource::Anchor,
        CandSource::VsReply,
        CandSource::Holds,
        CandSource::Lanes,
        CandSource::Random,
        CandSource::Oracle,
        CandSource::Mutate,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn as_str(self) -> &'static str {
        match self {
            CandSource::Empty => "empty",
            CandSource::Greedy => "greedy",
            CandSource::Noisy => "noisy",
            CandSource::Enabler => "enabler",
            CandSource::Anchor => "anchor",
            CandSource::VsReply => "vsreply",
            CandSource::Holds => "holds",
            CandSource::Lanes => "lanes",
            CandSource::Random => "random",
            CandSource::Oracle => "oracle",
            CandSource::Mutate => "mutate",
        }
    }
}

/// Terminal vs-pass band used by [`is_saturated`] and [`pack_saturated`].
pub const SAT_EPS: f32 = 1e-4;
const SAT_WIN_BASE: f32 = 2.0;
const SAT_LOSS_BASE: f32 = -1.0;

/// Pass-score is a decided game (`≥ 1 − 1e-4` or `≤ 1e-4`).
pub fn is_saturated(v: f32) -> bool {
    v >= 1.0 - SAT_EPS || v <= SAT_EPS
}

/// Lexicographic key: terminal win > non-terminal > terminal loss; within a
/// class `secondary` (reference reply / ongoing eval) decides.
///
/// Sabotage: returning `pass` unchanged makes the saturated-position
/// regression fail (every plan ties at 0 or 1).
pub fn pack_saturated(pass: f32, secondary: f32) -> f32 {
    let s = secondary.clamp(0.0, 1.0);
    if pass >= 1.0 - SAT_EPS {
        SAT_WIN_BASE + s
    } else if pass <= SAT_EPS {
        SAT_LOSS_BASE + s
    } else {
        pass
    }
}

/// Scores plans against an empty opponent plan, with an optional saturated
/// tie-break against a lazily computed reference reply of the other side.
pub struct PassScore<'a> {
    st: &'a State,
    db: &'a CardDb,
    eval: &'a EvalWeights,
    net: Option<&'a ValueNet>,
    sat: bool,
    refs: [Option<Plan>; 2],
}

impl<'a> PassScore<'a> {
    pub fn new(
        st: &'a State,
        db: &'a CardDb,
        eval: &'a EvalWeights,
        net: Option<&'a ValueNet>,
        sat: bool,
    ) -> Self {
        PassScore {
            st,
            db,
            eval,
            net,
            sat,
            refs: [None, None],
        }
    }

    /// Score `plan` for player `p`. Unsaturated pass scores are bit-identical
    /// to [`score_vs_pass`]; the reference reply is not computed and the
    /// policy RNG is not touched.
    pub fn score(&mut self, p: usize, plan: &Plan) -> f32 {
        let (leaf, pass) = self.resolve_vs(p, plan, &Vec::new());
        let _ = leaf;
        if !self.sat || !is_saturated(pass) {
            return pass;
        }
        let opp = 1 - p;
        if self.refs[opp].is_none() {
            let reply = self.compute_ref(opp);
            self.refs[opp] = Some(reply);
        }
        let reply = self.refs[opp].as_ref().unwrap();
        let (leaf_ref, vs_ref) = self.resolve_vs(p, plan, reply);
        let secondary = if is_saturated(vs_ref) {
            evaluate_ongoing(&leaf_ref, self.db, p, self.eval)
        } else {
            vs_ref
        };
        pack_saturated(pass, secondary)
    }

    fn resolve_vs(&self, p: usize, plan: &Plan, opp_plan: &Plan) -> (State, f32) {
        if p == 0 {
            resolve_leaf(self.st, self.db, p, [plan, opp_plan], self.eval, self.net)
        } else {
            resolve_leaf(self.st, self.db, p, [opp_plan, plan], self.eval, self.net)
        }
    }

    /// Other side's greedy climb vs our pass. Detached RNG so the policy
    /// stream is unchanged on unsaturated decisions (this is never called).
    fn compute_ref(&self, opp: usize) -> Plan {
        let mut rng = Rng::new(0);
        climb_scored(self.st, self.db, opp, &mut rng, None, |pl| {
            self.ref_score(opp, pl)
        })
    }

    fn ref_score(&self, opp: usize, plan: &Plan) -> f32 {
        let (leaf, pass) = self.resolve_vs(opp, plan, &Vec::new());
        if !is_saturated(pass) {
            return pass;
        }
        pack_saturated(pass, evaluate_ongoing(&leaf, self.db, opp, self.eval))
    }
}

/// Opt-in extra candidate sources. All default off (historical path).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CandExtra {
    /// Extra climbs scored vs the opponent's greedy plan instead of pass.
    pub vsreply: usize,
    /// Climbs that exclude the first K hand cards of the greedy plan.
    pub holds: usize,
    /// One climb per location, units/moves restricted to that lane plus spells.
    pub lanes: bool,
}

/// Up to `n` distinct plans for player `p` in `st`.
///
/// When `order` is set, also inject "repeat-enabler then best spell" plans and
/// try moving an enabler in front of a spell when that scores better. Off is
/// the historical climb (best singleton first).
///
/// When `anchors > 0`, after the enabler injection and before the random fill,
/// start that many greedy climbs from the highest-scoring legal first plays
/// (`rank_anchors`). `anchors = 0` is bit-identical to the historical path.
///
/// Opt-in sources (`vsreply`, `holds`, `lanes`) insert after anchors and
/// before the random fill. Defaults are off; [`candidates`] is a tagged wrap
/// with [`CandExtra::default`].
pub fn candidates(
    st: &State,
    db: &CardDb,
    p: usize,
    n: usize,
    rng: &mut Rng,
    eval: &EvalWeights,
    net: Option<&ValueNet>,
    order: bool,
    anchors: usize,
    pnet: Option<&PolicyNet>,
    sat: bool,
) -> Vec<Plan> {
    candidates_tagged(
        st,
        db,
        p,
        n,
        rng,
        eval,
        net,
        order,
        anchors,
        pnet,
        CandExtra::default(),
        sat,
    )
    .0
}

/// Like [`candidates`], with a parallel source tag per returned plan.
pub fn candidates_tagged(
    st: &State,
    db: &CardDb,
    p: usize,
    n: usize,
    rng: &mut Rng,
    eval: &EvalWeights,
    net: Option<&ValueNet>,
    order: bool,
    anchors: usize,
    pnet: Option<&PolicyNet>,
    extra: CandExtra,
    sat: bool,
) -> (Vec<Plan>, Vec<CandSource>) {
    let n = n.max(1);
    let mut out: Vec<Plan> = Vec::new();
    let mut srcs: Vec<CandSource> = Vec::new();
    push_unique_tagged(&mut out, &mut srcs, Vec::new(), CandSource::Empty);

    let mut scorer = PassScore::new(st, db, eval, net, sat);
    let mut climbed = climb_scored(st, db, p, rng, None, |pl| scorer.score(p, pl));
    if order {
        climbed = best_enabler_order(st, db, p, climbed, |pl| scorer.score(p, pl));
    }
    let greedy = climbed.clone();
    push_unique_tagged(&mut out, &mut srcs, climbed, CandSource::Greedy);
    for &temp in TEMPS {
        if out.len() >= n {
            break;
        }
        let mut noisy = climb_scored(st, db, p, rng, Some(temp), |pl| scorer.score(p, pl));
        if order {
            noisy = best_enabler_order(st, db, p, noisy, |pl| scorer.score(p, pl));
        }
        push_unique_tagged(&mut out, &mut srcs, noisy, CandSource::Noisy);
    }
    if order {
        inject_enabler_before_best_spell(st, db, p, &mut scorer, n, &mut out, &mut srcs);
    }
    if anchors > 0 && out.len() < n {
        let legal = legal_plays(st, db, p, &PlanState::new(st, p));
        let ranked = rank_anchors(st, db, p, &legal, pnet, &mut scorer);
        for (play, _) in ranked.into_iter().take(anchors) {
            if out.len() >= n {
                break;
            }
            let mut plan = climb_from(st, db, p, rng, None, vec![play], |pl| scorer.score(p, pl));
            if order {
                plan = best_enabler_order(st, db, p, plan, |pl| scorer.score(p, pl));
            }
            push_unique_tagged(&mut out, &mut srcs, plan, CandSource::Anchor);
        }
    }
    push_vsreply(
        st,
        db,
        p,
        n,
        rng,
        eval,
        net,
        order,
        extra.vsreply,
        &mut out,
        &mut srcs,
    );
    push_holds(
        st,
        db,
        p,
        n,
        rng,
        order,
        extra.holds,
        &greedy,
        &mut scorer,
        &mut out,
        &mut srcs,
    );
    if extra.lanes {
        push_lanes(st, db, p, n, rng, order, &mut scorer, &mut out, &mut srcs);
    }
    let mut attempts = 0;
    while out.len() < n && attempts < n.saturating_mul(6) {
        attempts += 1;
        let mut rand = random_plan(st, db, p, rng);
        if order {
            rand = best_enabler_order(st, db, p, rand, |pl| scorer.score(p, pl));
        }
        push_unique_tagged(&mut out, &mut srcs, rand, CandSource::Random);
    }
    out.truncate(n);
    srcs.truncate(out.len());
    debug_assert_eq!(out.len(), srcs.len());
    (out, srcs)
}

/// Rank legal root plays descending. Ties keep the original `legal` order.
///
/// With a policy net, scores are [`PolicyNet::logits`]; otherwise
/// [`PassScore`] of the singleton plan (saturated tie-break when `sat=1`).
pub(crate) fn rank_anchors(
    st: &State,
    db: &CardDb,
    p: usize,
    legal: &[Play],
    pnet: Option<&PolicyNet>,
    scorer: &mut PassScore<'_>,
) -> Vec<(Play, f32)> {
    let scores: Vec<f32> = if let Some(pn) = pnet {
        pn.logits(st, db, p, legal)
    } else {
        legal
            .iter()
            .map(|play| scorer.score(p, &vec![play.clone()]))
            .collect()
    };
    let mut ranked: Vec<(usize, Play, f32)> = legal
        .iter()
        .zip(scores.into_iter())
        .enumerate()
        .map(|(i, (play, s))| (i, play.clone(), s))
        .collect();
    ranked.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    ranked.into_iter().map(|(_, play, s)| (play, s)).collect()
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
    order: bool,
    sat: bool,
) -> Vec<Plan> {
    prune_candidates_tagged(st, db, p, plans, None, eval, net, order, sat).0
}

/// [`prune_candidates`] keeping the first source of each surviving unique plan.
pub fn prune_candidates_tagged(
    st: &State,
    db: &CardDb,
    p: usize,
    plans: Vec<Plan>,
    sources: Option<&[CandSource]>,
    eval: &EvalWeights,
    net: Option<&ValueNet>,
    order: bool,
    sat: bool,
) -> (Vec<Plan>, Vec<CandSource>) {
    let mut pruned: Vec<Plan> = Vec::new();
    let mut srcs: Vec<CandSource> = Vec::new();
    let mut scorer = PassScore::new(st, db, eval, net, sat);
    for (i, plan) in plans.into_iter().enumerate() {
        let plan = prune_plan(st, db, p, plan, order, |pl| scorer.score(p, pl));
        if push_unique(&mut pruned, plan) {
            if let Some(s) = sources {
                srcs.push(s.get(i).copied().unwrap_or(CandSource::Oracle));
            }
        }
    }
    (pruned, srcs)
}

/// Try dropping each play from last to first. Drop it if the rest of the plan
/// stays legal and scores at least as well (`≥ score_with − 1e-4`). Does not
/// inspect target side.
///
/// When `order` is set, first try moving a repeat-enabler in front of a spell
/// if that scores better, so prune cannot strip the enabler from a good pair
/// that was built in the wrong order.
pub fn prune_plan<S>(
    st: &State,
    db: &CardDb,
    p: usize,
    mut plan: Plan,
    order: bool,
    mut score: S,
) -> Plan
where
    S: FnMut(&Plan) -> f32,
{
    if plan.is_empty() {
        return plan;
    }
    if order {
        plan = best_enabler_order(st, db, p, plan, &mut score);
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
    score: S,
) -> Plan
where
    S: FnMut(&Plan) -> f32,
{
    climb_from(st, db, p, rng, temp, Vec::new(), score)
}

/// Like [`climb_scored`], starting from an initial plan (plays already applied
/// to `PlanState`). Same `EXT_CAP` and stop-when-no-improvement rule.
pub(crate) fn climb_from<S>(
    st: &State,
    db: &CardDb,
    p: usize,
    rng: &mut Rng,
    temp: Option<f32>,
    plan: Plan,
    score: S,
) -> Plan
where
    S: FnMut(&Plan) -> f32,
{
    climb_from_filtered(st, db, p, rng, temp, plan, score, |_| true)
}

/// [`climb_from`] that only considers extensions `allow` accepts.
fn climb_from_filtered<S, F>(
    st: &State,
    db: &CardDb,
    p: usize,
    rng: &mut Rng,
    temp: Option<f32>,
    plan: Plan,
    mut score: S,
    allow: F,
) -> Plan
where
    S: FnMut(&Plan) -> f32,
    F: FnMut(&Play) -> bool,
{
    climb_from_filtered_all(
        st,
        db,
        p,
        rng,
        temp,
        plan,
        |pls| pls.iter().map(|pl| score(pl)).collect(),
        allow,
    )
}

/// Like [`climb_scored`], scoring every extension of a step in one callback.
/// `score_all` must return `exts.len()` scores in that order and must not draw RNG.
pub(crate) fn climb_scored_batch<S>(
    st: &State,
    db: &CardDb,
    p: usize,
    rng: &mut Rng,
    temp: Option<f32>,
    score_all: S,
) -> Plan
where
    S: FnMut(&[Plan]) -> Vec<f32>,
{
    climb_from_filtered_all(st, db, p, rng, temp, Vec::new(), score_all, |_| true)
}

fn climb_from_filtered_all<S, F>(
    st: &State,
    db: &CardDb,
    p: usize,
    rng: &mut Rng,
    temp: Option<f32>,
    mut plan: Plan,
    mut score_all: S,
    mut allow: F,
) -> Plan
where
    S: FnMut(&[Plan]) -> Vec<f32>,
    F: FnMut(&Play) -> bool,
{
    let mut ps = PlanState::new(st, p);
    for play in &plan {
        ps.apply(st, db, p, play);
    }
    let mut best = score_all(std::slice::from_ref(&plan))
        .into_iter()
        .next()
        .unwrap_or(0.0);
    loop {
        let mut legal = legal_plays(st, db, p, &ps);
        legal.retain(|pl| allow(pl));
        if legal.is_empty() {
            break;
        }
        let legal = cap_plays(legal, EXT_CAP, rng);
        let mut exts = Vec::with_capacity(legal.len());
        for play in &legal {
            let mut ext = plan.clone();
            ext.push(play.clone());
            exts.push(ext);
        }
        let scores = score_all(&exts);
        debug_assert_eq!(scores.len(), exts.len());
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

/// Pairwise leaf score of `plan` vs `opp_plan` (same resolve as the matrix).
pub(crate) fn score_vs(
    st: &State,
    db: &CardDb,
    p: usize,
    plan: &Plan,
    opp_plan: &Plan,
    eval: &EvalWeights,
    net: Option<&ValueNet>,
) -> f32 {
    if p == 0 {
        try_resolve_eval(st, db, p, [plan, opp_plan], eval, net)
    } else {
        try_resolve_eval(st, db, p, [opp_plan, plan], eval, net)
    }
}

pub(crate) fn score_vs_pass(
    st: &State,
    db: &CardDb,
    p: usize,
    plan: &Plan,
    eval: &EvalWeights,
    net: Option<&ValueNet>,
) -> f32 {
    score_vs(st, db, p, plan, &Vec::new(), eval, net)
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

fn push_unique_tagged(
    out: &mut Vec<Plan>,
    srcs: &mut Vec<CandSource>,
    plan: Plan,
    src: CandSource,
) -> bool {
    if out.iter().any(|q| q == &plan) {
        false
    } else {
        out.push(plan);
        srcs.push(src);
        true
    }
}

/// Keep `plan` even when `out` is already at `n`: replace the last non-empty
/// slot so a repeat-enabler pair is not truncated away at small `n`.
fn push_protected_tagged(
    out: &mut Vec<Plan>,
    srcs: &mut Vec<CandSource>,
    plan: Plan,
    n: usize,
    src: CandSource,
) {
    if out.iter().any(|q| q == &plan) {
        return;
    }
    if out.len() < n {
        out.push(plan);
        srcs.push(src);
        return;
    }
    if n <= 1 {
        return;
    }
    out[n - 1] = plan;
    srcs[n - 1] = src;
}

/// Softmax temperatures for `vsreply`: greedy, then 0.1, 0.3, 0.5, …
fn vsreply_temp(i: usize) -> Option<f32> {
    if i == 0 {
        None
    } else {
        Some(0.1 + 0.2 * (i as f32 - 1.0))
    }
}

fn play_hand(play: &Play) -> Option<Uid> {
    match play {
        Play::Unit { hand, .. } | Play::Spell { hand, .. } => Some(*hand),
        Play::Move { .. } => None,
    }
}

fn greedy_hand_cards(plan: &Plan) -> Vec<Uid> {
    let mut seen = Vec::new();
    for play in plan {
        if let Some(h) = play_hand(play) {
            if !seen.contains(&h) {
                seen.push(h);
            }
        }
    }
    seen
}

fn play_in_lane(play: &Play, loc: u8) -> bool {
    match play {
        Play::Unit { l, .. } | Play::Move { l, .. } => *l == loc,
        Play::Spell { .. } => true,
    }
}

/// K climbs scored vs the opponent's greedy plan (computed once).
fn push_vsreply(
    st: &State,
    db: &CardDb,
    p: usize,
    n: usize,
    rng: &mut Rng,
    eval: &EvalWeights,
    net: Option<&ValueNet>,
    order: bool,
    k: usize,
    out: &mut Vec<Plan>,
    srcs: &mut Vec<CandSource>,
) {
    if k == 0 || out.len() >= n {
        return;
    }
    let opp = 1 - p;
    let opp_plan = climb(st, db, opp, rng, eval, None, net);
    for i in 0..k {
        if out.len() >= n {
            break;
        }
        let mut plan = climb_scored(st, db, p, rng, vsreply_temp(i), |pl| {
            score_vs(st, db, p, pl, &opp_plan, eval, net)
        });
        if order {
            plan = best_enabler_order(st, db, p, plan, |pl| {
                score_vs(st, db, p, pl, &opp_plan, eval, net)
            });
        }
        push_unique_tagged(out, srcs, plan, CandSource::VsReply);
    }
}

/// One climb per of the greedy plan's first K hand cards, with that card held.
fn push_holds(
    st: &State,
    db: &CardDb,
    p: usize,
    n: usize,
    rng: &mut Rng,
    order: bool,
    k: usize,
    greedy: &Plan,
    scorer: &mut PassScore<'_>,
    out: &mut Vec<Plan>,
    srcs: &mut Vec<CandSource>,
) {
    if k == 0 || out.len() >= n {
        return;
    }
    for &uid in greedy_hand_cards(greedy).iter().take(k) {
        if out.len() >= n {
            break;
        }
        let mut plan = climb_from_filtered(
            st,
            db,
            p,
            rng,
            None,
            Vec::new(),
            |pl| scorer.score(p, pl),
            |pl| play_hand(pl) != Some(uid),
        );
        if order {
            plan = best_enabler_order(st, db, p, plan, |pl| scorer.score(p, pl));
        }
        push_unique_tagged(out, srcs, plan, CandSource::Holds);
    }
}

/// One climb per location: unit plays/moves at that lane plus spells.
fn push_lanes(
    st: &State,
    db: &CardDb,
    p: usize,
    n: usize,
    rng: &mut Rng,
    order: bool,
    scorer: &mut PassScore<'_>,
    out: &mut Vec<Plan>,
    srcs: &mut Vec<CandSource>,
) {
    for loc in 0..LOCATIONS as u8 {
        if out.len() >= n {
            break;
        }
        let mut plan = climb_from_filtered(
            st,
            db,
            p,
            rng,
            None,
            Vec::new(),
            |pl| scorer.score(p, pl),
            |pl| play_in_lane(pl, loc),
        );
        if order {
            plan = best_enabler_order(st, db, p, plan, |pl| scorer.score(p, pl));
        }
        push_unique_tagged(out, srcs, plan, CandSource::Lanes);
    }
}

fn play_card(st: &State, p: usize, play: &Play) -> Option<CardId> {
    let hand = match play {
        Play::Spell { hand, .. } | Play::Unit { hand, .. } => *hand,
        Play::Move { .. } => return None,
    };
    st.players[p]
        .hand
        .iter()
        .find(|h| h.uid == hand)
        .map(|h| h.card)
}

/// True when this play is a spell whose effect sets `repeat_next_spell`.
fn play_repeats_next_spell(st: &State, db: &CardDb, p: usize, play: &Play) -> bool {
    if !matches!(play, Play::Spell { .. }) {
        return false;
    }
    play_card(st, p, play).is_some_and(|id| card_repeats_next_spell(db, id))
}

fn card_repeats_next_spell(db: &CardDb, id: CardId) -> bool {
    db.card(id)
        .spell
        .as_ref()
        .is_some_and(|b| effects_repeat_next_spell(&b.effects))
}

fn effects_repeat_next_spell(effects: &[Effect]) -> bool {
    effects.iter().any(|e| match e {
        Effect::Repeat { what } => what == "nextSpell",
        Effect::If {
            then, otherwise, ..
        } => {
            effects_repeat_next_spell(then)
                || otherwise
                    .as_ref()
                    .is_some_and(|o| effects_repeat_next_spell(o))
        }
        Effect::Choose { options } => options.iter().any(|o| effects_repeat_next_spell(o)),
        Effect::Chance { effects, .. } | Effect::Delayed { effects, .. } => {
            effects_repeat_next_spell(effects)
        }
        _ => false,
    })
}

/// If a repeat-enabler sits after a non-enabler spell, try moving it
/// immediately in front of each such spell. Keep the original on ties so a
/// lone enabler (Glinda, etc.) is not forced first.
fn best_enabler_order<S>(st: &State, db: &CardDb, p: usize, plan: Plan, mut score: S) -> Plan
where
    S: FnMut(&Plan) -> f32,
{
    if plan.len() < 2 {
        return plan;
    }
    let en_idx: Vec<usize> = plan
        .iter()
        .enumerate()
        .filter(|(_, pl)| play_repeats_next_spell(st, db, p, pl))
        .map(|(i, _)| i)
        .collect();
    if en_idx.is_empty() {
        return plan;
    }
    let sp_idx: Vec<usize> = plan
        .iter()
        .enumerate()
        .filter(|(_, pl)| {
            matches!(pl, Play::Spell { .. }) && !play_repeats_next_spell(st, db, p, pl)
        })
        .map(|(i, _)| i)
        .collect();
    if sp_idx.is_empty() {
        return plan;
    }
    let mut best = plan.clone();
    let mut best_s = score(&best);
    for &ei in &en_idx {
        for &si in &sp_idx {
            if ei < si {
                continue;
            }
            let mut cand = plan.clone();
            let play = cand.remove(ei);
            cand.insert(si, play);
            if validate(st, db, p, &cand).is_err() {
                continue;
            }
            let s = score(&cand);
            if s > best_s {
                best_s = s;
                best = cand;
            }
        }
    }
    best
}

/// Add `[enabler, best_spell]` when the hand holds a repeat-enabler. The climb
/// never builds this: the best singleton is the spell, and the enabler after it
/// does not repeat it.
fn inject_enabler_before_best_spell(
    st: &State,
    db: &CardDb,
    p: usize,
    scorer: &mut PassScore<'_>,
    n: usize,
    out: &mut Vec<Plan>,
    srcs: &mut Vec<CandSource>,
) {
    let ps = PlanState::new(st, p);
    let legal = legal_plays(st, db, p, &ps);
    let enablers: Vec<Play> = legal
        .iter()
        .filter(|pl| play_repeats_next_spell(st, db, p, pl))
        .cloned()
        .collect();
    if enablers.is_empty() {
        return;
    }
    let spells: Vec<Play> = legal
        .iter()
        .filter(|pl| matches!(pl, Play::Spell { .. }) && !play_repeats_next_spell(st, db, p, pl))
        .cloned()
        .collect();
    if spells.is_empty() {
        return;
    }
    for en in &enablers {
        let mut best_plan: Option<Plan> = None;
        let mut best_s = f32::NEG_INFINITY;
        for sp in &spells {
            let plan = vec![en.clone(), sp.clone()];
            if validate(st, db, p, &plan).is_err() {
                continue;
            }
            let s = scorer.score(p, &plan);
            if s > best_s {
                best_s = s;
                best_plan = Some(plan);
            }
        }
        if let Some(plan) = best_plan {
            push_protected_tagged(out, srcs, plan, n, CandSource::Enabler);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::CardDb;
    use crate::game::{self, Setup};
    use std::collections::HashSet;

    fn load_opening(seed: u64) -> (CardDb, State) {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
        let db = CardDb::load_dir(&dir).unwrap();
        let load_deck = |db: &CardDb, f: &str| {
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../decks")
                .join(f);
            db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
                .unwrap()
        };
        let pigs = load_deck(&db, "three-pigs.json");
        let arthur = load_deck(&db, "king-arthur.json");
        let pool = db.supported_locations();
        let mut st = game::new_game(
            &db,
            &Setup {
                decks: [pigs, arthur],
                location_pool: pool,
                seed,
            },
        );
        game::mulligan(&db, &mut st, 0, 0);
        game::mulligan(&db, &mut st, 1, 0);
        (db, st)
    }

    fn cands(st: &State, db: &CardDb, seed: u64, n: usize, anchors: usize) -> Vec<Plan> {
        let mut rng = Rng::new(seed);
        candidates(
            st,
            db,
            0,
            n,
            &mut rng,
            &EvalWeights::default(),
            None,
            true,
            anchors,
            None,
            true,
        )
    }

    /// Snapshots of `candidates(..., anchors=0)`. Remapped with A76 weighted
    /// location draw (same seeds, different openings). `anchors=0` must stay
    /// bit-identical across candidate-source refactors.
    #[test]
    fn candidates_anchors_zero_matches_main_snapshot() {
        const CASES: &[(u64, &str)] = &[
            (
                1,
                "[[], [Unit { hand: 3, l: 0, s: 0, targets: [], choices: [] }], [Unit { hand: 3, l: 2, s: 2, targets: [], choices: [] }], [Unit { hand: 3, l: 0, s: 2, targets: [], choices: [] }], [Unit { hand: 3, l: 1, s: 1, targets: [], choices: [] }], [Unit { hand: 3, l: 2, s: 1, targets: [], choices: [] }], [Spell { hand: 2, targets: [Char { p: 0, l: 1, s: 0 }], choices: [] }], [Spell { hand: 4, targets: [Char { p: 0, l: 1, s: 0 }], choices: [] }], [Spell { hand: 4, targets: [Char { p: 0, l: 2, s: 0 }], choices: [] }], [Unit { hand: 3, l: 1, s: 2, targets: [], choices: [] }], [Spell { hand: 2, targets: [Char { p: 0, l: 0, s: 1 }], choices: [] }], [Spell { hand: 2, targets: [Char { p: 0, l: 2, s: 0 }], choices: [] }]]",
            ),
            (
                7,
                "[[], [Unit { hand: 4, l: 0, s: 0, targets: [], choices: [] }], [Unit { hand: 4, l: 2, s: 1, targets: [], choices: [] }], [Unit { hand: 2, l: 0, s: 2, targets: [], choices: [] }], [Unit { hand: 2, l: 0, s: 0, targets: [], choices: [] }], [Unit { hand: 2, l: 2, s: 0, targets: [], choices: [] }], [Unit { hand: 4, l: 0, s: 2, targets: [], choices: [] }], [Unit { hand: 4, l: 1, s: 1, targets: [], choices: [] }], [Unit { hand: 4, l: 2, s: 0, targets: [], choices: [] }], [Unit { hand: 2, l: 2, s: 1, targets: [], choices: [] }], [Unit { hand: 4, l: 1, s: 0, targets: [], choices: [] }], [Unit { hand: 2, l: 1, s: 1, targets: [], choices: [] }]]",
            ),
            (
                42,
                "[[], [Unit { hand: 3, l: 0, s: 0, targets: [], choices: [] }], [Unit { hand: 3, l: 0, s: 1, targets: [], choices: [] }], [Unit { hand: 3, l: 1, s: 1, targets: [], choices: [] }], [Unit { hand: 3, l: 2, s: 2, targets: [], choices: [] }], [Spell { hand: 4, targets: [Char { p: 0, l: 1, s: 0 }], choices: [] }], [Spell { hand: 4, targets: [Char { p: 0, l: 2, s: 0 }], choices: [] }], [Spell { hand: 4, targets: [Char { p: 0, l: 0, s: 2 }], choices: [] }], [Unit { hand: 3, l: 1, s: 2, targets: [], choices: [] }], [Unit { hand: 3, l: 2, s: 1, targets: [], choices: [] }]]",
            ),
        ];
        for &(seed, expected) in CASES {
            let (db, st) = load_opening(seed);
            let got = cands(&st, &db, seed, 12, 0);
            assert_eq!(
                format!("{got:?}"),
                expected,
                "anchors=0 snapshot drifted at seed={seed}"
            );
        }
    }

    #[test]
    fn rank_anchors_sorts_by_score_desc_ties_by_legal_order() {
        let (db, st) = load_opening(1);
        let legal = legal_plays(&st, &db, 0, &PlanState::new(&st, 0));
        assert!(
            legal.len() >= 2,
            "opening needs several legal plays, got {}",
            legal.len()
        );
        let eval = EvalWeights::default();
        let mut scorer = PassScore::new(&st, &db, &eval, None, true);
        let ranked = rank_anchors(&st, &db, 0, &legal, None, &mut scorer);
        assert_eq!(ranked.len(), legal.len());
        for w in ranked.windows(2) {
            assert!(
                w[0].1 >= w[1].1,
                "not descending: {} then {}",
                w[0].1,
                w[1].1
            );
            if (w[0].1 - w[1].1).abs() <= 1e-12 {
                let i0 = legal.iter().position(|p| p == &w[0].0).unwrap();
                let i1 = legal.iter().position(|p| p == &w[1].0).unwrap();
                assert!(i0 < i1, "tied scores must keep legal order: {i0} vs {i1}");
            }
        }
        for (play, _) in &ranked {
            assert!(legal.iter().any(|p| p == play));
        }
    }

    /// Anchored climbs start from the ranked first play; `best_enabler_order`
    /// may move that play later, so we assert the anchor is *contained* in the
    /// plan, not that it is first.
    #[test]
    fn candidates_anchors_four_are_valid_unique_and_diverse() {
        let (db, st) = load_opening(1);
        let legal = legal_plays(&st, &db, 0, &PlanState::new(&st, 0));
        let distinct = legal.len();
        let want = 4.min(distinct);
        assert!(want >= 1, "opening has no legal plays");
        let eval = EvalWeights::default();
        let mut scorer = PassScore::new(&st, &db, &eval, None, true);
        let ranked = rank_anchors(&st, &db, 0, &legal, None, &mut scorer);
        let top: Vec<Play> = ranked.iter().take(want).map(|(p, _)| p.clone()).collect();
        let out = cands(&st, &db, 1, 16, 4);
        let mut seen = HashSet::new();
        for plan in &out {
            assert_eq!(validate(&st, &db, 0, plan), Ok(()), "invalid plan {plan:?}");
            assert!(seen.insert(plan.clone()), "duplicate plan {plan:?}");
        }
        let covered = top
            .iter()
            .filter(|anchor| out.iter().any(|plan| plan.iter().any(|pl| pl == *anchor)))
            .count();
        assert!(
            covered >= want,
            "expected ≥{want} of the top-{want} anchors in the set; covered={covered} top={top:?} out={out:?}"
        );
    }

    fn tagged(
        st: &State,
        db: &CardDb,
        seed: u64,
        n: usize,
        anchors: usize,
        extra: CandExtra,
    ) -> (Vec<Plan>, Vec<CandSource>) {
        let mut rng = Rng::new(seed);
        candidates_tagged(
            st,
            db,
            0,
            n,
            &mut rng,
            &EvalWeights::default(),
            None,
            true,
            anchors,
            None,
            extra,
            true,
        )
    }

    fn assert_valid_unique(st: &State, db: &CardDb, plans: &[Plan]) {
        let mut seen = HashSet::new();
        for plan in plans {
            assert_eq!(validate(st, db, 0, plan), Ok(()), "invalid {plan:?}");
            assert!(seen.insert(plan.clone()), "duplicate {plan:?}");
        }
    }

    /// Extra=off tagged output matches `candidates()` (and the main snapshot).
    #[test]
    fn extra_off_matches_candidates_and_snapshot() {
        for seed in [1u64, 7, 42] {
            let (db, st) = load_opening(seed);
            let plain = cands(&st, &db, seed, 12, 0);
            let (tagged_plans, srcs) = tagged(&st, &db, seed, 12, 0, CandExtra::default());
            assert_eq!(plain, tagged_plans, "seed={seed}");
            assert_eq!(plain.len(), srcs.len());
        }
        // Same snapshots as candidates_anchors_zero_matches_main_snapshot.
        let (db, st) = load_opening(1);
        let (got, _) = tagged(&st, &db, 1, 12, 0, CandExtra::default());
        assert_eq!(
            format!("{got:?}"),
            "[[], [Unit { hand: 3, l: 0, s: 0, targets: [], choices: [] }], [Unit { hand: 3, l: 2, s: 2, targets: [], choices: [] }], [Unit { hand: 3, l: 0, s: 2, targets: [], choices: [] }], [Unit { hand: 3, l: 1, s: 1, targets: [], choices: [] }], [Unit { hand: 3, l: 2, s: 1, targets: [], choices: [] }], [Spell { hand: 2, targets: [Char { p: 0, l: 1, s: 0 }], choices: [] }], [Spell { hand: 4, targets: [Char { p: 0, l: 1, s: 0 }], choices: [] }], [Spell { hand: 4, targets: [Char { p: 0, l: 2, s: 0 }], choices: [] }], [Unit { hand: 3, l: 1, s: 2, targets: [], choices: [] }], [Spell { hand: 2, targets: [Char { p: 0, l: 0, s: 1 }], choices: [] }], [Spell { hand: 2, targets: [Char { p: 0, l: 2, s: 0 }], choices: [] }]]"
        );
    }

    /// vsreply=4 on seed 2, n=24: every plan validates, no duplicates, and at
    /// least two rows are tagged `vsreply` (they were not already produced by
    /// greedy/noisy). Seed 1's A76 opening collides those climbs with greedy
    /// / noisy, so this uses seed 2. Set-difference vs extra=off is the wrong
    /// metric: extra=off fills those slots with `random_plan`, which can
    /// coincide with a vs-reply climb.
    #[test]
    fn vsreply_four_valid_unique_and_adds_plans() {
        let (db, st) = load_opening(2);
        let extra = CandExtra {
            vsreply: 4,
            ..CandExtra::default()
        };
        let (plans, srcs) = tagged(&st, &db, 2, 24, 0, extra);
        assert_eq!(plans.len(), srcs.len());
        assert_valid_unique(&st, &db, &plans);
        let n_vs = srcs.iter().filter(|s| **s == CandSource::VsReply).count();
        assert!(
            n_vs >= 2,
            "expected ≥2 vsreply-tagged plans on seed 2; got {n_vs} srcs={srcs:?} plans={plans:?}"
        );
        let (base, base_src) = tagged(&st, &db, 2, 24, 0, CandExtra::default());
        let prefix = srcs.iter().position(|s| *s == CandSource::VsReply).unwrap();
        assert_eq!(&plans[..prefix], &base[..prefix]);
        assert_eq!(&srcs[..prefix], &base_src[..prefix]);
    }

    /// holds=2: two climbs each exclude one of the greedy plan's first cards.
    /// On seed 2 (A76 opening) the greedy plan plays a unit, so at least one
    /// distinct hold row exists (the climb that is not allowed to play that
    /// unit). Seed 1's remapped opening produced 0 distinct holds.
    #[test]
    fn holds_two_valid_unique_and_excludes_greedy_card() {
        let (db, st) = load_opening(2);
        let extra = CandExtra {
            holds: 2,
            ..CandExtra::default()
        };
        let (plans, srcs) = tagged(&st, &db, 2, 24, 0, extra);
        assert_valid_unique(&st, &db, &plans);
        let n_hold = srcs.iter().filter(|s| **s == CandSource::Holds).count();
        assert!(
            n_hold >= 1,
            "expected ≥1 holds-tagged plan on seed 2; got {n_hold} srcs={srcs:?}"
        );
        let greedy: Plan = plans
            .iter()
            .zip(srcs.iter())
            .find(|(_, s)| **s == CandSource::Greedy)
            .map(|(p, _)| p.clone())
            .unwrap_or_default();
        let held = greedy_hand_cards(&greedy);
        assert!(!held.is_empty(), "greedy plan should play a card");
        let hold_plans: Vec<&Plan> = plans
            .iter()
            .zip(srcs.iter())
            .filter(|(_, s)| **s == CandSource::Holds)
            .map(|(p, _)| p)
            .collect();
        let omits_first = hold_plans
            .iter()
            .any(|p| p.iter().all(|pl| play_hand(pl) != Some(held[0])));
        assert!(
            omits_first,
            "a holds climb must omit greedy's first card {:?}; holds={hold_plans:?}",
            held[0]
        );
    }

    /// lanes=1: one climb per location. From an empty set, seed 2 yields 3
    /// distinct single-location plans (one unit placement per lane). Inserted
    /// after greedy/noisy, some collide with already-found rows, so
    /// `candidates_tagged` keeps ≥1 new `lanes` tag; every tagged lane plan
    /// still uses only one location. Seed 1's A76 opening kept 0 new lanes.
    #[test]
    fn lanes_one_valid_unique_and_three_lane_plans() {
        let (db, st) = load_opening(2);
        let eval = EvalWeights::default();
        let mut isolated = Vec::new();
        let mut iso_src = Vec::new();
        let mut rng = Rng::new(2);
        let mut scorer = PassScore::new(&st, &db, &eval, None, true);
        push_lanes(
            &st,
            &db,
            0,
            8,
            &mut rng,
            true,
            &mut scorer,
            &mut isolated,
            &mut iso_src,
        );
        assert_eq!(
            isolated.len(),
            3,
            "from empty, one climb per location; got {isolated:?}"
        );
        assert_valid_unique(&st, &db, &isolated);
        assert!(iso_src.iter().all(|s| *s == CandSource::Lanes));

        let extra = CandExtra {
            lanes: true,
            ..CandExtra::default()
        };
        let (plans, srcs) = tagged(&st, &db, 2, 24, 0, extra);
        assert_valid_unique(&st, &db, &plans);
        let lane_plans: Vec<&Plan> = plans
            .iter()
            .zip(srcs.iter())
            .filter(|(_, s)| **s == CandSource::Lanes)
            .map(|(p, _)| p)
            .collect();
        assert!(
            !lane_plans.is_empty(),
            "after greedy/noisy, ≥1 lane climb is new; srcs={srcs:?}"
        );
        for plan in isolated.iter().chain(lane_plans.iter().copied()) {
            let locs: HashSet<u8> = plan
                .iter()
                .filter_map(|pl| match pl {
                    Play::Unit { l, .. } | Play::Move { l, .. } => Some(*l),
                    Play::Spell { .. } => None,
                })
                .collect();
            assert!(
                locs.len() <= 1,
                "lane plan must not mix locations: {plan:?}"
            );
        }
    }

    /// Direct check that a vsreply climb is scored against the opponent greedy
    /// plan, not vs pass. Replay `push_vsreply`'s rng: opp greedy, then our
    /// climb, then the same enabler reorder. Sabotage that swaps in
    /// `score_vs_pass` makes `expected == wrong` fail the `assert_ne`, or makes
    /// `out` contain `wrong` instead of `expected`.
    #[test]
    fn pack_saturated_is_lexicographic_not_identity() {
        // Sabotage: `pack_saturated` returning `pass` makes the g437 regression
        // fail (every terminal plan ties at 0 or 1).
        assert!(
            pack_saturated(1.0, 0.0) > 1.0 - SAT_EPS,
            "a terminal win must outrank every non-terminal score"
        );
        assert!(pack_saturated(1.0, 1.0) > pack_saturated(1.0, 0.0));
        assert!(pack_saturated(0.0, 0.5) < SAT_EPS);
        assert!(pack_saturated(0.0, 1.0) > pack_saturated(0.0, 0.0));
        assert_eq!(pack_saturated(0.5, 1.0), 0.5);
        assert!(pack_saturated(1.0, 0.0) > pack_saturated(0.9, 1.0));
        assert!(pack_saturated(0.1, 0.0) > pack_saturated(0.0, 1.0));
    }

    #[test]
    fn vsreply_scores_against_opp_greedy_not_pass() {
        let eval = EvalWeights::default();
        let mut found = None;
        for seed in 1u64..80 {
            let (db, st) = load_opening(seed);
            let mut rng_e = Rng::new(seed);
            let opp = climb(&st, &db, 1, &mut rng_e, &eval, None, None);
            if opp.is_empty() {
                continue;
            }
            let mut expected = climb_scored(&st, &db, 0, &mut rng_e, None, |pl| {
                score_vs(&st, &db, 0, pl, &opp, &eval, None)
            });
            expected = best_enabler_order(&st, &db, 0, expected, |pl| {
                score_vs(&st, &db, 0, pl, &opp, &eval, None)
            });
            let mut rng_w = Rng::new(seed);
            let _ = climb(&st, &db, 1, &mut rng_w, &eval, None, None);
            let mut wrong = climb_scored(&st, &db, 0, &mut rng_w, None, |pl| {
                score_vs_pass(&st, &db, 0, pl, &eval, None)
            });
            wrong = best_enabler_order(&st, &db, 0, wrong, |pl| {
                score_vs_pass(&st, &db, 0, pl, &eval, None)
            });
            if expected != wrong {
                found = Some((seed, db, st, expected, wrong));
                break;
            }
        }
        let (seed, db, st, expected, wrong) =
            found.expect("no opening seed 1..80 where vs-reply greedy ≠ vs-pass greedy");
        assert_ne!(
            expected, wrong,
            "seed={seed} should separate vs-reply from vs-pass"
        );
        let mut out = Vec::new();
        let mut srcs = Vec::new();
        let mut rng = Rng::new(seed);
        push_vsreply(
            &st, &db, 0, 8, &mut rng, &eval, None, true, 1, &mut out, &mut srcs,
        );
        assert!(
            out.iter().any(|p| p == &expected),
            "push_vsreply must include the score_vs climb; seed={seed} expected={expected:?} out={out:?}"
        );
        assert!(
            !out.iter().any(|p| p == &wrong),
            "push_vsreply must not be the vs-pass climb; seed={seed} wrong={wrong:?} out={out:?}"
        );
        assert_eq!(srcs, vec![CandSource::VsReply]);
    }
}
