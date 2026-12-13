//! Per-round policies: random, greedy, and a regret-matching matrix bot.

pub mod candidates;
pub mod determinize;
pub mod eval;
pub mod hidden;
pub mod matrix;

use crate::db::{CardDb, CardId, LocId};
use crate::game::{self, Setup};
use crate::plan::Plan;
use crate::rng::Rng;
use crate::sim::{random_plan, GameResult};
use crate::state::{Phase, State};

pub use candidates::{candidates, greedy_plan};
pub use determinize::determinize;
pub use eval::{evaluate, EvalWeights};
pub use hidden::{sample_opponent_cards, seen_cards, DeckInfo, OppPrior};
pub use matrix::{regret_matching, MatrixPolicy};

/// A player: mulligan mask, then a plan each round, from `me`'s information.
pub trait Policy {
    fn name(&self) -> String;
    /// Opening mulligan mask (bit i = send back hand index i), from `me`'s view.
    fn mulligan(&mut self, st: &State, db: &CardDb, me: usize) -> u8;
    /// The plan for this round. `loc_pool` = the location pool the game drew from.
    fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> Plan;
}

/// Uniform random legal plays, matching `sim::random_plan` / a random 4-bit mulligan.
pub struct RandomPolicy {
    rng: Rng,
}

impl RandomPolicy {
    pub fn new(seed: u64) -> Self {
        RandomPolicy {
            rng: Rng::new(seed),
        }
    }
}

impl Policy for RandomPolicy {
    fn name(&self) -> String {
        "random".into()
    }

    fn mulligan(&mut self, _st: &State, _db: &CardDb, _me: usize) -> u8 {
        self.rng.below(16) as u8
    }

    fn plan(&mut self, st: &State, db: &CardDb, me: usize, _loc_pool: &[LocId]) -> Plan {
        random_plan(st, db, me, &mut self.rng)
    }
}

/// Hill-climb on one determinized world: the greedy candidate, no softmax.
/// Does not inspect hidden opponent cards itself; `determinize` applies `deck_info`.
pub struct GreedyPolicy {
    rng: Rng,
    weights: EvalWeights,
    pub deck_info: DeckInfo,
}

impl GreedyPolicy {
    pub fn new(seed: u64) -> Self {
        GreedyPolicy {
            rng: Rng::new(seed),
            weights: EvalWeights::default(),
            deck_info: DeckInfo::Closed,
        }
    }
}

impl Policy for GreedyPolicy {
    fn name(&self) -> String {
        "greedy".into()
    }

    fn mulligan(&mut self, st: &State, db: &CardDb, me: usize) -> u8 {
        mulligan_cost_over(st, db, me, 4)
    }

    fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> Plan {
        let world = determinize(st, db, me, loc_pool, &mut self.rng, self.deck_info, None);
        greedy_plan(&world, db, me, &mut self.rng, &self.weights)
    }
}

/// Send back opening cards costing more than `cost`.
pub fn mulligan_cost_over(st: &State, db: &CardDb, me: usize, cost: i32) -> u8 {
    let mut mask = 0u8;
    for (i, h) in st.players[me].hand.iter().enumerate() {
        if i >= 8 {
            break;
        }
        if crate::game::card_cost(st, db, me, h) > cost {
            mask |= 1 << i;
        }
    }
    mask
}

/// Play one game between two policies. Written like `sim::random_game`, but each
/// seat asks its `Policy` for the mulligan and the plan.
pub fn play_game(
    db: &CardDb,
    decks: [Vec<CardId>; 2],
    loc_pool: &[LocId],
    seed: u64,
    max_rounds: u32,
    policies: [&mut dyn Policy; 2],
) -> (State, GameResult) {
    let mut st = game::new_game(
        db,
        &Setup {
            decks,
            location_pool: loc_pool.to_vec(),
            seed,
        },
    );
    for p in 0..2 {
        let mask = policies[p].mulligan(&st, db, p);
        game::mulligan(db, &mut st, p, mask);
    }
    while st.phase == Phase::Plan && st.round <= max_rounds {
        let a = policies[0].plan(&st, db, 0, loc_pool);
        let b = policies[1].plan(&st, db, 1, loc_pool);
        game::resolve_round(db, &mut st, [&a, &b]);
    }
    let r = GameResult {
        outcome: st.outcome,
        rounds: st.round,
    };
    (st, r)
}

/// Resolve `plans` on a clone of `st` and evaluate. Closed sampling can put any
/// collectible in a look-ahead world; some Attack triggers clear the attacker
/// before `game::resolve_round` unwraps it. Treat that as 0.5 rather than abort.
pub(crate) fn try_resolve_eval(
    st: &State,
    db: &CardDb,
    me: usize,
    plans: [&Plan; 2],
    weights: &EvalWeights,
) -> f32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut fork = st.clone();
        game::resolve_round(db, &mut fork, plans);
        eval::evaluate_weighted(&fork, db, me, weights)
    }))
    .unwrap_or(0.5)
}

/// Uniform index in `0..n` from a `u64` draw, then a unit random in `[0, 1)`.
pub(crate) fn unit_f32(rng: &mut Rng) -> f32 {
    (rng.next_u64() as f64 / (u64::MAX as f64 + 1.0)) as f32
}

pub(crate) fn sample_discrete(rng: &mut Rng, probs: &[f32]) -> usize {
    if probs.is_empty() {
        return 0;
    }
    let mut u = unit_f32(rng);
    for (i, p) in probs.iter().enumerate() {
        if u < *p {
            return i;
        }
        u -= *p;
    }
    probs.len() - 1
}

pub(crate) fn argmax(xs: &[f32]) -> usize {
    let mut i = 0;
    for (k, v) in xs.iter().enumerate().skip(1) {
        if *v > xs[i] {
            i = k;
        }
    }
    i
}
