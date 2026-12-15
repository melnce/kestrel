//! Per-round policies: random, greedy, and a regret-matching matrix bot.

pub mod candidates;
pub mod datagen;
pub mod decks;
pub mod determinize;
pub mod encode;
pub mod eval;
pub mod features;
pub mod hidden;
pub mod matrix;
pub mod net;
pub mod par;
pub mod review;

use std::path::PathBuf;
use std::sync::Arc;

use crate::db::{CardDb, CardId, LocId};
use crate::game::{self, Setup};
use crate::plan::Plan;
use crate::rng::Rng;
use crate::sim::{random_plan, GameResult};
use crate::state::{Outcome, Phase, State, BARRIERS_TO_LOSE};

pub use candidates::{candidates, greedy_plan, prune_candidates, prune_plan};
pub use decks::{themed_deck, DeckMix, NamedDeck, ThemedPick};
pub use determinize::determinize;
pub use encode::{encode, Obs, Vocab, DENSE_LEN, IDS_LEN, LAYOUT_VERSION};
pub use eval::{evaluate, EvalWeights};
pub use hidden::{
    pad_from_decklist, sample_opponent_cards, seen_cards, DeckInfo, OppPrior,
    SAMPLE_OPPONENT_CALLS, SAMPLE_OPPONENT_PAD_EVENTS,
};
pub use matrix::{regret_matching, MatrixPolicy};
pub use net::{SharedNet, ValueNet};
pub use par::parallel_map;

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

/// Resolve `plans` on a clone of `st` and score the resulting position.
/// Terminal / `destroyed >= BARRIERS_TO_LOSE` leaves are exact; otherwise the
/// value net is used when provided, else the hand-written logistic eval.
pub(crate) fn try_resolve_eval(
    st: &State,
    db: &CardDb,
    me: usize,
    plans: [&Plan; 2],
    weights: &EvalWeights,
    net: Option<&ValueNet>,
) -> f32 {
    let mut fork = st.clone();
    game::resolve_round(db, &mut fork, plans);
    leaf_value(&fork, db, me, weights, net)
}

pub(crate) fn leaf_value(
    st: &State,
    db: &CardDb,
    me: usize,
    weights: &EvalWeights,
    net: Option<&ValueNet>,
) -> f32 {
    match st.outcome {
        Some(Outcome::Win(p)) if p as usize == me => return 1.0,
        Some(Outcome::Win(_)) => return 0.0,
        Some(Outcome::Draw) => return 0.5,
        None => {}
    }
    let opp = 1 - me;
    if st.players[me].destroyed >= BARRIERS_TO_LOSE {
        return 0.0;
    }
    if st.players[opp].destroyed >= BARRIERS_TO_LOSE {
        return 1.0;
    }
    if let Some(n) = net {
        return n.value(st, db, me);
    }
    eval::evaluate_weighted(st, db, me, weights)
}

/// CLI policy name: `random`, `greedy`, `matrix`, or `matrix-net:<path>`.
#[derive(Clone, Debug)]
pub enum PolicySpec {
    Random,
    Greedy,
    Matrix,
    MatrixNet(PathBuf),
}

impl PolicySpec {
    pub fn parse(s: &str) -> Result<Self, String> {
        if s == "random" {
            return Ok(Self::Random);
        }
        if s == "greedy" {
            return Ok(Self::Greedy);
        }
        if s == "matrix" {
            return Ok(Self::Matrix);
        }
        if let Some(p) = s.strip_prefix("matrix-net:") {
            if p.is_empty() {
                return Err("matrix-net: missing path".into());
            }
            return Ok(Self::MatrixNet(PathBuf::from(p)));
        }
        Err(format!(
            "unknown policy {s} (random|greedy|matrix|matrix-net:<path>)"
        ))
    }
}

impl std::fmt::Display for PolicySpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Random => write!(f, "random"),
            Self::Greedy => write!(f, "greedy"),
            Self::Matrix => write!(f, "matrix"),
            Self::MatrixNet(p) => write!(f, "matrix-net:{}", p.display()),
        }
    }
}

pub fn build_policy(
    spec: &PolicySpec,
    seed: u64,
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
    net: Option<Arc<ValueNet>>,
    worlds: usize,
    cands: usize,
) -> Result<Box<dyn Policy>, String> {
    Ok(match spec {
        PolicySpec::Random => Box::new(RandomPolicy::new(seed)),
        PolicySpec::Greedy => {
            let mut g = GreedyPolicy::new(seed);
            g.deck_info = deck_info;
            Box::new(g)
        }
        PolicySpec::Matrix | PolicySpec::MatrixNet(_) => {
            let mut m = MatrixPolicy::new(seed);
            m.deck_info = deck_info;
            m.worlds = worlds.max(1);
            m.cands = cands.max(1);
            if let Some(p) = prior {
                m = m.with_prior(p.clone());
            }
            if matches!(spec, PolicySpec::MatrixNet(_)) {
                m.value = Some(net.ok_or_else(|| "matrix-net: net not loaded".to_string())?);
            }
            Box::new(m)
        }
    })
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
