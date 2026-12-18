//! A small set of distinct plans: pass, greedy, noisy greedy, optional
//! evaluator-ranked first-play anchors, then random fill.

use crate::bot::eval::EvalWeights;
use crate::bot::net::ValueNet;
use crate::bot::pnet::PolicyNet;
use crate::bot::{argmax, sample_discrete, try_resolve_eval};
use crate::card::Effect;
use crate::db::{CardDb, CardId};
use crate::plan::{legal_plays, validate, Plan, PlanState, Play};
use crate::rng::Rng;
use crate::sim::random_plan;
use crate::state::State;

/// Score at most this many extensions at each greedy step.
const EXT_CAP: usize = 48;

const TEMPS: &[f32] = &[0.02, 0.05, 0.1, 0.2, 0.45];

/// Up to `n` distinct plans for player `p` in `st`.
///
/// When `order` is set, also inject "repeat-enabler then best spell" plans and
/// try moving an enabler in front of a spell when that scores better. Off is
/// the historical climb (best singleton first).
///
/// When `anchors > 0`, after the enabler injection and before the random fill,
/// start that many greedy climbs from the highest-scoring legal first plays
/// (`rank_anchors`). `anchors = 0` is bit-identical to the historical path.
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
) -> Vec<Plan> {
    let n = n.max(1);
    let mut out: Vec<Plan> = Vec::new();
    push_unique(&mut out, Vec::new());

    let mut climbed = climb(st, db, p, rng, eval, None, net);
    if order {
        climbed = best_enabler_order(st, db, p, climbed, |pl| {
            score_vs_pass(st, db, p, pl, eval, net)
        });
    }
    push_unique(&mut out, climbed);
    for &temp in TEMPS {
        if out.len() >= n {
            break;
        }
        let mut noisy = climb(st, db, p, rng, eval, Some(temp), net);
        if order {
            noisy = best_enabler_order(st, db, p, noisy, |pl| {
                score_vs_pass(st, db, p, pl, eval, net)
            });
        }
        push_unique(&mut out, noisy);
    }
    if order {
        inject_enabler_before_best_spell(st, db, p, eval, net, n, &mut out);
    }
    if anchors > 0 && out.len() < n {
        let legal = legal_plays(st, db, p, &PlanState::new(st, p));
        let ranked = rank_anchors(st, db, p, &legal, eval, net, pnet);
        for (play, _) in ranked.into_iter().take(anchors) {
            if out.len() >= n {
                break;
            }
            let mut plan = climb_from(st, db, p, rng, None, vec![play], |pl| {
                score_vs_pass(st, db, p, pl, eval, net)
            });
            if order {
                plan = best_enabler_order(st, db, p, plan, |pl| {
                    score_vs_pass(st, db, p, pl, eval, net)
                });
            }
            push_unique(&mut out, plan);
        }
    }
    let mut attempts = 0;
    while out.len() < n && attempts < n.saturating_mul(6) {
        attempts += 1;
        let mut rand = random_plan(st, db, p, rng);
        if order {
            rand = best_enabler_order(st, db, p, rand, |pl| {
                score_vs_pass(st, db, p, pl, eval, net)
            });
        }
        push_unique(&mut out, rand);
    }
    out.truncate(n);
    out
}

/// Rank legal root plays descending. Ties keep the original `legal` order.
///
/// With a policy net, scores are [`PolicyNet::logits`]; otherwise
/// `score_vs_pass` of the singleton plan (historical).
pub(crate) fn rank_anchors(
    st: &State,
    db: &CardDb,
    p: usize,
    legal: &[Play],
    eval: &EvalWeights,
    net: Option<&ValueNet>,
    pnet: Option<&PolicyNet>,
) -> Vec<(Play, f32)> {
    let scores: Vec<f32> = if let Some(pn) = pnet {
        pn.logits(st, db, p, legal)
    } else {
        legal
            .iter()
            .map(|play| score_vs_pass(st, db, p, &vec![play.clone()], eval, net))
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
) -> Vec<Plan> {
    let mut pruned: Vec<Plan> = Vec::new();
    for plan in plans {
        let plan = prune_plan(st, db, p, plan, order, |pl| {
            score_vs_pass(st, db, p, pl, eval, net)
        });
        push_unique(&mut pruned, plan);
    }
    pruned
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
    mut plan: Plan,
    mut score: S,
) -> Plan
where
    S: FnMut(&Plan) -> f32,
{
    let mut ps = PlanState::new(st, p);
    for play in &plan {
        ps.apply(st, db, p, play);
    }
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

/// Keep `plan` even when `out` is already at `n`: replace the last non-empty
/// slot so a repeat-enabler pair is not truncated away at small `n`.
fn push_protected(out: &mut Vec<Plan>, plan: Plan, n: usize) {
    if out.iter().any(|q| q == &plan) {
        return;
    }
    if out.len() < n {
        out.push(plan);
        return;
    }
    if n <= 1 {
        return;
    }
    out[n - 1] = plan;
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
    eval: &EvalWeights,
    net: Option<&ValueNet>,
    n: usize,
    out: &mut Vec<Plan>,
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
            let s = score_vs_pass(st, db, p, &plan, eval, net);
            if s > best_s {
                best_s = s;
                best_plan = Some(plan);
            }
        }
        if let Some(plan) = best_plan {
            push_protected(out, plan, n);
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
        )
    }

    /// Snapshots of `candidates(..., anchors=0)` on main, 2026-12-18, before
    /// the anchors parameter. `anchors=0` must stay bit-identical.
    #[test]
    fn candidates_anchors_zero_matches_main_snapshot() {
        const CASES: &[(u64, &str)] = &[
            (
                1,
                "[[], [Unit { hand: 3, l: 0, s: 0, targets: [], choices: [] }], [Unit { hand: 3, l: 2, s: 2, targets: [], choices: [] }], [Unit { hand: 3, l: 0, s: 2, targets: [], choices: [] }], [Unit { hand: 3, l: 1, s: 2, targets: [], choices: [] }], [Unit { hand: 3, l: 2, s: 0, targets: [], choices: [] }], [Unit { hand: 1, l: 0, s: 2, targets: [], choices: [] }], [Unit { hand: 1, l: 2, s: 0, targets: [], choices: [] }], [Unit { hand: 3, l: 1, s: 0, targets: [], choices: [] }], [Unit { hand: 1, l: 0, s: 0, targets: [], choices: [] }], [Unit { hand: 1, l: 2, s: 2, targets: [], choices: [] }], [Unit { hand: 1, l: 1, s: 2, targets: [], choices: [] }]]",
            ),
            (
                7,
                "[[], [Unit { hand: 3, l: 0, s: 1, targets: [], choices: [] }], [Unit { hand: 4, l: 1, s: 1, targets: [], choices: [] }], [Unit { hand: 4, l: 2, s: 1, targets: [], choices: [] }], [Unit { hand: 3, l: 2, s: 1, targets: [], choices: [] }], [Unit { hand: 3, l: 0, s: 0, targets: [], choices: [] }], [Unit { hand: 3, l: 2, s: 0, targets: [], choices: [] }], [Unit { hand: 4, l: 0, s: 1, targets: [], choices: [] }], [Unit { hand: 4, l: 2, s: 0, targets: [], choices: [] }], [Unit { hand: 4, l: 1, s: 0, targets: [], choices: [] }], [Unit { hand: 3, l: 1, s: 1, targets: [], choices: [] }], [Unit { hand: 3, l: 1, s: 0, targets: [], choices: [] }]]",
            ),
            (42, "[[]]"),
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
        let ranked = rank_anchors(&st, &db, 0, &legal, &EvalWeights::default(), None, None);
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
        let ranked = rank_anchors(&st, &db, 0, &legal, &EvalWeights::default(), None, None);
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
}
