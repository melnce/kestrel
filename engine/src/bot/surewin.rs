//! Look for a plan that wins this round whatever the opponent does.
//!
//! The search scores plans by sampled replies, so a plan that wins for certain
//! can lose the draw to one that merely wins often. This looks for the certain
//! win directly: list plans, keep those that win against an empty reply, and
//! accept the first that also beats every sampled reply.
//!
//! "Certain" means tested, not proven. Work is counted in resolved rounds, not
//! in time, so the result is the same on every machine.

use crate::bot::candidates::greedy_plan;
use crate::bot::determinize::determinize;
use crate::bot::eval::EvalWeights;
use crate::bot::hidden::{DeckInfo, OppPrior};
use crate::db::{CardDb, LocId};
use crate::game;
use crate::plan::{legal_plays, Plan, PlanState, Play};
use crate::rng::Rng;
use crate::sim;
use crate::state::{Outcome, State, BARRIERS_TO_LOSE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SureWinOptions {
    /// Plans tried against an empty reply.
    pub plans: usize,
    /// Skip the search when the barriers still needed have more health than this
    /// in total. 89 of the 90 certain wins in `puzzles.json` are within 16.
    pub reach: i32,
    /// Opponent hands, and random full-mana replies from each.
    pub hands: usize,
    pub replies: usize,
    /// Hands from which the opponent also looks for an answer to the plan, and
    /// the replies listed for each.
    pub answer_hands: usize,
    pub answers: usize,
    /// Rounds resolved while testing the plans that beat the empty reply.
    pub budget: usize,
}

impl Default for SureWinOptions {
    fn default() -> Self {
        SureWinOptions {
            plans: 3000,
            reach: 16,
            hands: 150,
            replies: 4,
            answer_hands: 8,
            answers: 300,
            budget: 12_000,
        }
    }
}

/// What the last search did, for measuring.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SureWinStats {
    pub plans: usize,
    /// Every plan was listed.
    pub complete: bool,
    /// Plans that beat an empty reply.
    pub open: usize,
    pub resolves: usize,
}

struct Table<'a> {
    db: &'a CardDb,
    me: usize,
    buf: State,
    resolves: usize,
}

impl Table<'_> {
    fn wins(&mut self, world: &State, plan: &Plan, reply: &Plan) -> bool {
        self.resolves += 1;
        self.buf.clone_from_reuse(world);
        let plans = if self.me == 0 {
            [plan, reply]
        } else {
            [reply, plan]
        };
        game::resolve_round(self.db, &mut self.buf, plans);
        self.buf.outcome == Some(Outcome::Win(self.me as u8))
    }
}

/// List plans depth first, up to `cap`. Orders that only swap identical cards
/// or independent moves are listed once. Returns false when the cap was hit.
fn list_plans(st: &State, db: &CardDb, me: usize, cap: usize, out: &mut Vec<Plan>) -> bool {
    struct Walk<'a> {
        st: &'a State,
        db: &'a CardDb,
        me: usize,
        cap: usize,
    }
    fn step(w: &Walk, ps: &PlanState, plan: &mut Plan, out: &mut Vec<Plan>) -> bool {
        if out.len() >= w.cap {
            return false;
        }
        out.push(plan.clone());
        let hand = &w.st.players[w.me].hand;
        for play in legal_plays(w.st, w.db, w.me, ps) {
            let repeats = match &play {
                Play::Unit { hand: uid, .. } | Play::Spell { hand: uid, .. } => {
                    let i = hand.iter().position(|h| h.uid == *uid).unwrap_or(0);
                    hand[..i].iter().any(|h| {
                        h.card == hand[i].card
                            && h.cost_delta == hand[i].cost_delta
                            && !ps.used_hand.contains(&h.uid)
                    })
                }
                Play::Move { unit, .. } => ps.moved.iter().any(|m| m > unit),
            };
            if repeats {
                continue;
            }
            let mut next = ps.clone();
            next.apply(w.st, w.db, w.me, &play);
            plan.push(play);
            let ok = step(w, &next, plan, out);
            plan.pop();
            if !ok {
                return false;
            }
        }
        true
    }
    let walk = Walk { st, db, me, cap };
    step(&walk, &PlanState::new(st, me), &mut Vec::new(), out)
}

/// Health left on the barriers `me` still has to break, cheapest first.
fn barrier_health_left(st: &State, me: usize) -> i32 {
    let opp = &st.players[1 - me];
    let mut hp: Vec<i32> = opp.barriers.iter().map(|b| b.hp).collect();
    hp.sort_unstable();
    let need = BARRIERS_TO_LOSE.saturating_sub(opp.destroyed) as usize;
    hp.iter().take(need).sum()
}

/// A reply that stops `plan`: the opponent's greedy plan, then listed replies.
/// `None` when nothing found within the budget stops it.
fn answer(
    table: &mut Table,
    worlds: &[State],
    plan: &Plan,
    opts: &SureWinOptions,
    rng: &mut Rng,
) -> Option<(State, Plan)> {
    let (db, opp) = (table.db, 1 - table.me);
    for w in worlds {
        let mut replies = vec![greedy_plan(w, db, opp, rng, &EvalWeights::default())];
        if !list_plans(w, db, opp, opts.answers, &mut replies) {
            replies.truncate(opts.answers / 3);
            while replies.len() < opts.answers {
                replies.push(sim::random_plan(w, db, opp, rng));
            }
        }
        for reply in replies {
            if !table.wins(w, plan, &reply) {
                return Some((w.clone(), reply));
            }
        }
    }
    None
}

/// A plan that beat every sampled reply, shortest first, or `None`.
#[allow(clippy::too_many_arguments)]
pub fn find(
    st: &State,
    db: &CardDb,
    me: usize,
    loc_pool: &[LocId],
    rng: &mut Rng,
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
    opts: &SureWinOptions,
) -> (Option<Plan>, SureWinStats) {
    let mut stats = SureWinStats::default();
    let mut table = Table {
        db,
        me,
        buf: st.clone(),
        resolves: 0,
    };
    if barrier_health_left(st, me) > opts.reach {
        return (None, stats);
    }
    let world = |rng: &mut Rng| determinize(st, db, me, loc_pool, rng, deck_info, prior);
    let first = world(rng);

    let mut plans = Vec::new();
    stats.complete = list_plans(st, db, me, opts.plans, &mut plans);
    if !stats.complete {
        // The walk stopped inside its first branches: draw from everywhere instead.
        plans.truncate(opts.plans / 3);
        while plans.len() < opts.plans {
            plans.push(sim::eager_plan(st, db, me, rng));
        }
        plans.sort_unstable_by_key(|p| format!("{p:?}"));
        plans.dedup();
    }
    stats.plans = plans.len();
    let pass = Plan::new();
    plans.retain(|p| table.wins(&first, p, &pass));
    plans.sort_by_key(|p| p.len());
    stats.open = plans.len();

    // Replies that stopped a plan are tried first on the next one.
    let mut replies: Vec<(State, Plan)> = Vec::new();
    let total = opts.hands * opts.replies;
    let mut hard: Vec<State> = Vec::new();
    let mut found = None;
    'plans: for plan in plans {
        let mut i = 0;
        while i < total.max(replies.len()) {
            if table.resolves - stats.plans >= opts.budget {
                break 'plans;
            }
            if i == replies.len() {
                let w = world(rng);
                for _ in 0..opts.replies {
                    let reply = sim::eager_plan(&w, db, 1 - me, rng);
                    replies.push((w.clone(), reply));
                }
            }
            if !table.wins(&replies[i].0, &plan, &replies[i].1) {
                let killer = replies.remove(i);
                replies.insert(0, killer);
                continue 'plans;
            }
            i += 1;
        }
        if hard.is_empty() {
            hard.extend((0..opts.answer_hands).map(|_| world(rng)));
        }
        match answer(&mut table, &hard, &plan, opts, rng) {
            Some(killer) => replies.insert(0, killer),
            None => {
                found = Some(plan);
                break;
            }
        }
    }
    stats.resolves = table.resolves;
    (found, stats)
}
