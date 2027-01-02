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
pub mod mutate;
pub mod net;
pub mod par;
pub mod pnet;
pub mod review;
pub mod score;
pub mod siblings;
pub mod wire;

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::Arc;

use crate::db::{CardDb, CardId, LocId};
use crate::game::{self, Setup};
use crate::plan::Plan;
use crate::rng::Rng;
use crate::sim::{random_plan, GameResult};
use crate::state::{Outcome, Phase, State, BARRIERS_TO_LOSE};

thread_local! {
    static LEAF_SCRATCH: RefCell<Vec<State>> = const { RefCell::new(Vec::new()) };
}

fn take_leaf_scratch(st: &State) -> State {
    LEAF_SCRATCH.with(|pool| match pool.borrow_mut().pop() {
        Some(mut s) => {
            s.clone_from_reuse(st);
            s
        }
        None => st.clone(),
    })
}

fn put_leaf_scratch(st: State) {
    LEAF_SCRATCH.with(|pool| pool.borrow_mut().push(st));
}

pub use candidates::{
    candidates, candidates_tagged, greedy_plan, is_saturated, pack_saturated, prune_candidates,
    prune_plan, CandExtra, CandSource, PassScore, SAT_EPS,
};
pub use decks::{themed_deck, DeckMix, NamedDeck, ThemedPick};
pub use determinize::{determinize, resample_chance, sample_hidden_hand};
pub use encode::{encode, Obs, Vocab, DENSE_LEN, IDS_LEN, LAYOUT_VERSION};
pub use eval::{evaluate, evaluate_ongoing, evaluate_weighted, EvalVersion, EvalWeights};
pub use hidden::{
    known_deck, known_deck_present, known_hand, pad_from_decklist, sample_decklist,
    sample_opponent_cards, seen_cards, unknown_hand_card, DeckInfo, OppPrior, WeightedLists,
    LIST_MISMATCH_DECAY, SAMPLE_OPPONENT_CALLS, SAMPLE_OPPONENT_PAD_EVENTS, SLOT_REPLACE_P,
};
pub use matrix::{
    leaf_subsearch_value, regret_matching, Cstats, MatrixOptions, MatrixPolicy, OppModel, Solve,
};
pub use mutate::{mutate_neighbour_pool, mutate_neighbours, NeighbourKind};
pub use net::{ArchKind, SharedNet, ValueNet};
pub use par::parallel_map;
pub use pnet::{encode_policy_play, PolicyNet, POLICY_DENSE_LEN, POLICY_IDS_LEN};
pub use score::{
    group_leaf_jobs, inline_scorer, last_predict_ms, payoff_me, predict_one, predict_opp_inline,
    resolve_leaf_state, score_jobs_inline, score_leaves_inline, set_last_predict_ms, InlineScorer,
    LeafSearchCtx, LeafSearchJob, OppModelCtx, OppModelJob, OppPrediction, PairScorer, ScoreCtx,
    ScoreJob, SwapScorer, ThreadScorer,
};
pub use siblings::{exact_leaf_value, parse_siblings_spec, SibRootRecord, SibSample};
pub use wire::{
    decode_complete, decode_jobs, decode_leaf_jobs, decode_om_jobs, decode_prediction,
    decode_worlds, encode_complete, encode_jobs, encode_leaf_jobs, encode_om_jobs,
    encode_prediction, encode_worlds, encoded_intern_len, is_leaf_jobs, is_om_jobs, EncodedLeaf,
    JobsBlob, LeafJobsBlob, OppJobsBlob, WorldsBlob,
};

/// A player: mulligan mask, then a plan each round, from `me`'s information.
pub trait Policy {
    fn name(&self) -> String;
    /// Opening mulligan mask (bit i = send back hand index i), from `me`'s view.
    /// `loc_pool` = the location pool the game drew from (same meaning as in [`Policy::plan`]).
    fn mulligan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> u8;
    /// The plan for this round. `loc_pool` = the location pool the game drew from.
    fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> Plan;
    /// Game value of the last `plan`, from `me`'s view, in `[0, 1]`.
    /// `None` when the policy has no search value (greedy / random).
    fn last_value(&self) -> Option<f32> {
        None
    }
    /// Final row set and mixed-strategy weights of the last solved root.
    /// `None` when the policy has no mix (greedy / random).
    fn last_mix(&self) -> Option<(Vec<Plan>, Vec<f32>)> {
        None
    }
    /// Per-source mix stats of own root rows. `None` unless `cstats=1`.
    fn cstats(&self) -> Option<&Cstats> {
        None
    }
    /// Eval / optional candidate net used by `rank_anchors` / greedy climbs.
    /// `None` when the policy has no leaf scorer (greedy / random).
    fn candidate_eval(&self) -> Option<(&EvalWeights, Option<&ValueNet>)> {
        None
    }
    /// Native search parallelism for matrix policies. Default no-op.
    fn set_search_threads(&mut self, n: usize) {
        let _ = n;
    }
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

    fn mulligan(&mut self, _st: &State, _db: &CardDb, _me: usize, _loc_pool: &[LocId]) -> u8 {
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

    fn mulligan(&mut self, st: &State, db: &CardDb, me: usize, _loc_pool: &[LocId]) -> u8 {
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

/// One representative mask per distinct multiset of sent-back card ids.
/// `cost_mask` (the cost-over-4 rule) is always the representative of its class;
/// other classes keep the lowest mask. Opening hand of four with one pair → 12.
pub fn unique_mulligan_masks(card_ids: &[CardId], cost_mask: u8) -> Vec<u8> {
    let n = card_ids.len().min(8);
    let n_masks = 1u16 << n;
    let mut seen: Vec<(Vec<CardId>, u8)> = Vec::new();
    for m in 0..n_masks {
        let mask = m as u8;
        let mut key = Vec::new();
        for (i, &id) in card_ids.iter().enumerate().take(n) {
            if mask & (1 << i) != 0 {
                key.push(id);
            }
        }
        key.sort_unstable();
        if let Some((_, rep)) = seen.iter_mut().find(|(k, _)| *k == key) {
            if mask == cost_mask {
                *rep = mask;
            }
        } else {
            seen.push((key, mask));
        }
    }
    seen.into_iter().map(|(_, m)| m).collect()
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
    let masks = [
        policies[0].mulligan(&st, db, 0, loc_pool),
        policies[1].mulligan(&st, db, 1, loc_pool),
    ];
    for p in 0..2 {
        game::mulligan(db, &mut st, p, masks[p]);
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
    score_leaf(st, db, me, plans, weights, net)
}

/// Resolve `plans` on a reused scratch clone of `st` and return only the score.
pub(crate) fn score_leaf(
    st: &State,
    db: &CardDb,
    me: usize,
    plans: [&Plan; 2],
    weights: &EvalWeights,
    net: Option<&ValueNet>,
) -> f32 {
    let mut fork = take_leaf_scratch(st);
    game::resolve_round(db, &mut fork, plans);
    let v = leaf_value(&fork, db, me, weights, net);
    put_leaf_scratch(fork);
    v
}

/// Resolve `plans` on a clone of `st` and return the leaf together with its score.
pub(crate) fn resolve_leaf(
    st: &State,
    db: &CardDb,
    me: usize,
    plans: [&Plan; 2],
    weights: &EvalWeights,
    net: Option<&ValueNet>,
) -> (State, f32) {
    let mut fork = st.clone();
    game::resolve_round(db, &mut fork, plans);
    let v = leaf_value(&fork, db, me, weights, net);
    (fork, v)
}

/// Score a leaf. Residual nets use the eval version in `residual_base`
/// (`eval_v1` when the json omitted it), not `weights`, so a Default eval
/// change cannot silently shift an existing residual net. Non-residual nets
/// and no-net leaves still use `weights` (plain matrix / greedy: eval_v2).
/// Ensembles (`ValueNet::members` non-empty) average member logits via
/// [`ValueNet::leaf_score`]; a single net takes that same helper's empty-members
/// path, which is the residual / `value` branch above.
pub fn leaf_value(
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
        return n.leaf_score(st, db, me);
    }
    eval::evaluate_weighted(st, db, me, weights)
}

/// CLI policy name: `random`, `greedy`, `matrix`, `matrix-net:<path>`,
/// with optional `@key=val,key=val` on the matrix forms.
#[derive(Clone, Debug, PartialEq)]
pub enum PolicySpec {
    Random,
    Greedy,
    Matrix(MatrixOptions),
    MatrixNet(PathBuf, MatrixOptions),
}

impl PolicySpec {
    pub fn parse(s: &str) -> Result<Self, String> {
        if s == "random" {
            return Ok(Self::Random);
        }
        if s == "greedy" {
            return Ok(Self::Greedy);
        }
        if s == "matrix" || s.starts_with("matrix@") {
            let opts = if let Some(rest) = s.strip_prefix("matrix@") {
                MatrixOptions::parse(rest)?
            } else {
                MatrixOptions::default()
            };
            return Ok(Self::Matrix(opts));
        }
        if let Some(rest) = s.strip_prefix("matrix-net:") {
            let (path, opts) = match rest.rsplit_once('@') {
                Some((p, o)) if o.contains('=') => (p, MatrixOptions::parse(o)?),
                _ => (rest, MatrixOptions::default()),
            };
            if path.is_empty() {
                return Err("matrix-net: missing path".into());
            }
            return Ok(Self::MatrixNet(PathBuf::from(path), opts));
        }
        Err(format!(
            "unknown policy {s} (random|greedy|matrix|matrix-net:<path>[@k=v,…])"
        ))
    }

    pub fn matrix_options(&self) -> Option<&MatrixOptions> {
        match self {
            Self::Matrix(o) | Self::MatrixNet(_, o) => Some(o),
            _ => None,
        }
    }
}

impl std::fmt::Display for PolicySpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Random => write!(f, "random"),
            Self::Greedy => write!(f, "greedy"),
            Self::Matrix(opts) => {
                let s = opts.to_string();
                if s.is_empty() {
                    write!(f, "matrix")
                } else {
                    write!(f, "matrix@{s}")
                }
            }
            Self::MatrixNet(p, opts) => {
                let s = opts.to_string();
                if s.is_empty() {
                    write!(f, "matrix-net:{}", p.display())
                } else {
                    write!(f, "matrix-net:{}@{s}", p.display())
                }
            }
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
        PolicySpec::Matrix(opts) | PolicySpec::MatrixNet(_, opts) => {
            let mut m = MatrixPolicy::new(seed);
            m.deck_info = deck_info;
            m.worlds = worlds.max(1);
            m.cands = cands.max(1);
            m.apply_options(opts);
            if let Some(p) = prior {
                m = m.with_prior(p.clone());
            }
            if matches!(spec, PolicySpec::MatrixNet(_, _)) {
                let n = net.ok_or_else(|| "matrix-net: net not loaded".to_string())?;
                if let Some(msg) = matrix::layout4_value_for_candidates_error(
                    m.value_for_candidates,
                    Some(n.layout_version),
                ) {
                    return Err(msg);
                }
                m.value = Some(n);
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

#[cfg(test)]
mod policy_spec_tests {
    use super::*;

    fn round_trip(s: &str) {
        let p = PolicySpec::parse(s).expect(s);
        assert_eq!(p.to_string(), s, "display");
        let p2 = PolicySpec::parse(&p.to_string()).expect("reparse");
        assert_eq!(p, p2);
    }

    #[test]
    fn parse_plain_policies() {
        round_trip("random");
        round_trip("greedy");
        round_trip("matrix");
        round_trip("matrix-net:nets/a.json");
        round_trip("matrix-net:a.json+b.json@worlds=4");
    }

    #[test]
    fn parse_matrix_option_suffix() {
        round_trip("matrix@solve=world");
        round_trip("matrix@solve=hand");
        round_trip("matrix@solve=hand,hands=8,chance=1");
        round_trip("matrix@solve=world,oracle=2");
        round_trip("matrix@solve=world,oracle=2,rm_plus=1");
        round_trip("matrix@solve=world,purify=0.6");
        round_trip("matrix@worlds=4,cands=8");
        round_trip("matrix-net:nets/a.json@solve=world");
        round_trip("matrix@oracle_worlds=2,oracle_support=3");
        round_trip("matrix@order=0,mana=0");
        round_trip("matrix@order=0");
        round_trip("matrix@mana=0");
        round_trip("matrix@anchors=6");
        round_trip("matrix@cands=16,anchors=4");
        round_trip("matrix@vsreply=4");
        round_trip("matrix@holds=2");
        round_trip("matrix@lanes=1");
        round_trip("matrix@cstats=1");
        round_trip("matrix@cands=16,anchors=4,vsreply=4,holds=2,lanes=1,cstats=1");
        round_trip("matrix@pnet=/tmp/p.json");
        round_trip(r"matrix@pnet=C:\nets\p.json");
        round_trip("matrix@worlds=4,cands=16,anchors=8,pnet=/tmp/p.json");
        round_trip("matrix@cands=16,anchors=4,pnet=/tmp/p.json,vsreply=4,holds=2,lanes=1,cstats=1");
        round_trip("matrix@deep=6");
        round_trip("matrix@deep=6,deep_cands=8");
        round_trip("matrix@deep=6,deep_cands=8,deep_iters=100,deep_mix=0.5");
        round_trip("matrix@worlds=4,cands=24,deep=6,anchors=12");
        round_trip("matrix@top2=5");
        round_trip("matrix@top2=5,top2w=4");
        round_trip("matrix@top2=5,top2w=4,top2c=6,top2sw=3,top2mix=0.5");
        round_trip("matrix@oracle=2,worlds=8,cands=32,mull=256,top2=5,mutate=8,anchors=16");
        round_trip("matrix@oppm=60");
        round_trip("matrix@oppm=100,oppw=4");
        round_trip("matrix@oppm=60,oppw=4,oppc=6");
        round_trip("matrix@omown=1");
        round_trip("matrix@oppm=100,omown=1");
        round_trip("matrix@oppm=100,omown=1,lean=1");
        round_trip("matrix@oracle=1,worlds=4,cands=12,oppm=60,omown=1,mutate=8,anchors=6");
        round_trip(
            "matrix@oracle=1,worlds=4,cands=12,top2=5,top2w=4,top2sw=1,oppm=100,omown=1,lean=1,mutate=8,anchors=6",
        );
        round_trip("matrix@oracle=1,worlds=4,cands=12,oppm=60,mutate=8,anchors=6");
        round_trip("matrix@mutate=8");
        round_trip("matrix@mutate=8,mutate_support=2,mutate_cap=10");
        round_trip("matrix@mutate=8,mutate_opp=0");
        round_trip("matrix@mutate=8,mutate_opp=3");
        round_trip("matrix@pruneq=1");
        round_trip("matrix@oracle=2,mutate=8,pruneq=1");
        round_trip("matrix@value_cands=1");
        round_trip("matrix@sat=0");
        round_trip("matrix@oracle=2,sat=0");
        round_trip("matrix@mull=32");
        round_trip("matrix@worlds=4,cands=8,mull=32");
        round_trip("matrix@oracle=2,worlds=8,cands=32,mull=256,mutate=8,anchors=16");
    }

    #[test]
    fn parse_order_mana_defaults_on() {
        let spec = PolicySpec::parse("matrix").unwrap();
        let opts = spec.matrix_options().unwrap();
        assert!(opts.order);
        assert!(opts.mana);
        assert_eq!(opts.anchors, 0);
        assert_eq!(opts.vsreply, 0);
        assert_eq!(opts.holds, 0);
        assert!(!opts.lanes);
        assert!(!opts.cstats);
        assert!(opts.pnet.is_none());
        assert_eq!(opts.deep, 0);
        assert_eq!(opts.deep_cands, 4);
        assert_eq!(opts.deep_iters, 300);
        assert_eq!(opts.deep_mix, 1.0);
        assert_eq!(opts.top2, 0);
        assert_eq!(opts.top2w, 3);
        assert_eq!(opts.top2c, 8);
        assert_eq!(opts.top2sw, 2);
        assert_eq!(opts.top2mix, 1.0);
        assert_eq!(opts.oppm, 0);
        assert_eq!(opts.oppw, 2);
        assert_eq!(opts.oppc, 8);
        assert!(!opts.omown);
        assert!(!opts.lean);
        assert_eq!(opts.mutate, 0);
        assert_eq!(opts.mutate_support, 4);
        assert_eq!(opts.mutate_cap, 128);
        assert_eq!(opts.mutate_opp, None);
        assert!(!opts.pruneq);
        assert!(opts.sat);
        assert_eq!(opts.mull, 0);
        assert_eq!(spec.to_string(), "matrix");
    }

    #[test]
    fn unique_mulligan_masks_collapses_a_pair() {
        let a = 7;
        let b = 11;
        let c = 13;
        let ids = [a, b, a, c];
        assert_eq!(1u16 << 4, 16);
        let lowest = unique_mulligan_masks(&ids, 0);
        assert_eq!(
            lowest.len(),
            12,
            "4 cards with one pair → 12 classes, got {lowest:?}"
        );
        assert!(
            lowest.contains(&1),
            "lowest mask for a singleton A is bit 0"
        );
        assert!(
            !lowest.contains(&4),
            "sending the other A (bit 2) is the same class as bit 0"
        );
        let cost_rep = unique_mulligan_masks(&ids, 4);
        assert_eq!(cost_rep.len(), 12);
        assert!(cost_rep.contains(&4), "cost-over-4 stays as its class rep");
        assert!(!cost_rep.contains(&1), "the other A is not also scored");
        let distinct = unique_mulligan_masks(&[1, 2, 3, 4], 0);
        assert_eq!(distinct.len(), 16);
    }

    #[test]
    fn mana_zero_clears_eval_weights() {
        let spec = PolicySpec::parse("matrix@mana=0").unwrap();
        let p = build_policy(&spec, 1, DeckInfo::Closed, None, None, 8, 12).unwrap();
        assert_eq!(p.name(), "matrix");
        let spec_on = PolicySpec::parse("matrix").unwrap();
        match (spec.matrix_options(), spec_on.matrix_options()) {
            (Some(off), Some(on)) => {
                assert!(!off.mana);
                assert!(on.mana);
            }
            _ => panic!("expected matrix options"),
        }
    }

    #[test]
    fn parse_unknown_key_is_error() {
        let e = PolicySpec::parse("matrix@foo=1").unwrap_err();
        assert!(e.contains("unknown"), "{e}");
    }

    #[test]
    fn parse_deep_rejects_unsupported_modes() {
        let e = PolicySpec::parse("matrix@solve=hand,deep=6").unwrap_err();
        assert!(e.contains("solve=pooled"), "{e}");
        let e = PolicySpec::parse("matrix@oracle=2,deep=6").unwrap_err();
        assert!(e.contains("oracle=0"), "{e}");
        let e = PolicySpec::parse("matrix@solve=world,deep=6").unwrap_err();
        assert!(e.contains("solve=world"), "{e}");
    }

    #[test]
    fn parse_mutate_rejects_unsupported_modes() {
        let e = PolicySpec::parse("matrix@solve=hand,mutate=4").unwrap_err();
        assert!(e.contains("solve=pooled"), "{e}");
        let e = PolicySpec::parse("matrix@solve=world,mutate=1").unwrap_err();
        assert!(e.contains("solve=world"), "{e}");
        let e = PolicySpec::parse("matrix@deep=6,mutate=4").unwrap_err();
        assert!(e.contains("deep=0"), "{e}");
    }

    #[test]
    fn parse_top2_rejects_unsupported_modes() {
        let e = PolicySpec::parse("matrix@solve=hand,top2=5").unwrap_err();
        assert!(e.contains("solve=pooled"), "{e}");
        let e = PolicySpec::parse("matrix@solve=world,top2=5").unwrap_err();
        assert!(e.contains("solve=world"), "{e}");
        let e = PolicySpec::parse("matrix@deep=6,top2=5").unwrap_err();
        assert!(e.contains("deep=0") && e.contains("top2=5"), "{e}");
    }

    #[test]
    fn parse_bad_solve_is_error() {
        let e = PolicySpec::parse("matrix@solve=nope").unwrap_err();
        assert!(e.contains("solve"), "{e}");
    }

    #[test]
    fn build_policy_applies_options() {
        let spec = PolicySpec::parse("matrix@solve=world,oracle=2,worlds=4,cands=6").unwrap();
        match &spec {
            PolicySpec::Matrix(opts) => {
                assert_eq!(opts.solve, Solve::PerWorld);
                assert_eq!(opts.oracle_iters, 2);
                assert_eq!(opts.worlds, Some(4));
                assert_eq!(opts.cands, Some(6));
            }
            other => panic!("{other}"),
        }
        let p = build_policy(&spec, 1, DeckInfo::Closed, None, None, 8, 12).unwrap();
        assert_eq!(p.name(), "matrix");
    }

    #[test]
    fn matrix_net_keeps_path_and_options() {
        let spec = PolicySpec::parse("matrix-net:nets/a.json@solve=world,rm_plus=1").unwrap();
        match spec {
            PolicySpec::MatrixNet(path, opts) => {
                assert_eq!(path.as_os_str(), "nets/a.json");
                assert_eq!(opts.solve, Solve::PerWorld);
                assert!(opts.rm_plus);
            }
            other => panic!("{other}"),
        }
    }
}
