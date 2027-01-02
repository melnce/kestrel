//! Simultaneous-play bot: determinized worlds, candidate plans, regret matching.

use std::cell::Cell;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use crate::bot::candidates::{
    candidates, candidates_tagged, climb_scored_batch, prune_candidates, prune_candidates_tagged,
    prune_plan, CandExtra, CandSource, PassScore,
};
use crate::bot::determinize::{determinize, resample_chance, sample_hidden_hand};
use crate::bot::eval::EvalWeights;
use crate::bot::hidden::{DeckInfo, OppPrior};
use crate::bot::mutate::mutate_neighbour_pool;
use crate::bot::net::ValueNet;
use crate::bot::pnet::PolicyNet;
use crate::bot::score::payoff_me;
use crate::bot::score::{
    inline_scorer, last_predict_ms, LeafSearchCtx, LeafSearchJob, OppModelCtx, OppModelJob,
    PairScorer, ScoreCtx, ScoreJob, ThreadScorer,
};
use crate::bot::{
    argmax, leaf_value, mulligan_cost_over, resolve_leaf, sample_discrete, unique_mulligan_masks,
    Policy,
};
use crate::db::{CardDb, CardId, LocId};
use crate::game;
use crate::plan::{hand_cost, validate, Plan, Play};
use crate::rng::Rng;
use crate::state::{Phase, State, BARRIERS_TO_LOSE};

const PHASE_DET: usize = 0;
const PHASE_OURS: usize = 1;
const PHASE_OPP: usize = 2;
const PHASE_FILL: usize = 3;
const PHASE_ORACLE: usize = 4;
const PHASE_MUTATE: usize = 5;
const PHASE_SOLVE: usize = 6;
const PHASE_PRUNE: usize = 7;
const PHASE_N: usize = 8;
const PHASE_NAME: [&str; PHASE_N] = [
    "det", "ours", "opp", "fill", "oracle", "mutate", "solve", "prune",
];

thread_local! {
    static RESOLVE_ON: Cell<bool> = const { Cell::new(false) };
    static RESOLVE_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// `std::time::Instant::now` panics on `wasm32-unknown-unknown` (rustc 1.100).
/// Timing is only for `KESTREL_MATRIX_LOG`; skip it in the sandbox wasm build
/// and when the log is off (no measurable cost on the default path).
fn matrix_tick() -> Option<Instant> {
    if cfg!(target_arch = "wasm32") {
        None
    } else if matrix_log_enabled() {
        Some(Instant::now())
    } else {
        None
    }
}

struct PhaseClock {
    on: bool,
    t0: Option<Instant>,
    ms: [f64; PHASE_N],
    resolves: [u64; PHASE_N],
}

impl PhaseClock {
    fn new() -> Self {
        let on = matrix_log_enabled();
        if on {
            RESOLVE_ON.with(|c| c.set(true));
            RESOLVE_COUNT.with(|c| c.set(0));
        }
        PhaseClock {
            on,
            t0: matrix_tick(),
            ms: [0.0; PHASE_N],
            resolves: [0; PHASE_N],
        }
    }

    fn tick(&self) -> Option<Instant> {
        if self.on {
            let _ = take_resolves();
            matrix_tick()
        } else {
            None
        }
    }

    fn add(&mut self, phase: usize, t0: Option<Instant>) {
        if !self.on {
            return;
        }
        let ms = t0
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        self.ms[phase] += ms;
        self.resolves[phase] += take_resolves();
    }
}

impl Drop for PhaseClock {
    fn drop(&mut self) {
        if self.on {
            RESOLVE_ON.with(|c| c.set(false));
        }
    }
}

fn take_resolves() -> u64 {
    RESOLVE_COUNT.with(|c| {
        let n = c.get();
        c.set(0);
        n
    })
}

pub(crate) fn bump_resolve() {
    if cfg!(target_arch = "wasm32") {
        return;
    }
    RESOLVE_ON.with(|on| {
        if on.get() {
            RESOLVE_COUNT.with(|c| c.set(c.get() + 1));
        }
    });
}

/// Fresh next-round matrix search from `seat` at an already-resolved leaf.
///
/// Matches the prototype: `MatrixPolicy::new(1)`, apply `worlds`/`cands` only,
/// copy `deck_info` / `value` / `prior`, then `reseed(seed)`. Eval weights stay
/// `Default` (the prototype does not copy them).
pub fn leaf_subsearch_value(
    st: &State,
    db: &CardDb,
    seat: usize,
    loc_pool: &[LocId],
    seed: u64,
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
    net: Option<Arc<ValueNet>>,
    sub_worlds: usize,
    sub_cands: usize,
    subo: usize,
) -> f32 {
    let mut m = MatrixPolicy::new(1);
    m.apply_options(&MatrixOptions {
        worlds: Some(sub_worlds),
        cands: Some(sub_cands),
        oppm: if subo > 0 { 100 } else { 0 },
        oppw: 1,
        oppc: subo.max(1),
        ..Default::default()
    });
    m.deck_info = deck_info;
    m.value = net;
    if let Some(p) = prior {
        m.prior = Some(p.clone());
    }
    m.reseed(seed);
    let _ = m.plan(st, db, seat, loc_pool);
    m.last_root_value.unwrap_or(0.5)
}

/// Test option `roll`: play the leaf out for `n` rounds with both seats'
/// small searches and value the last round's two mixes against each other in
/// the true (sampled) state. Returns seat 0's value.
pub fn leaf_roll_value(
    leaf: &State,
    db: &CardDb,
    loc_pool: &[LocId],
    seeds: [u64; 2],
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
    net: Option<Arc<ValueNet>>,
    sub_worlds: usize,
    sub_cands: usize,
    n: usize,
    lam: f32,
) -> f32 {
    let w = EvalWeights::default();
    let mut seat_v = None;
    let nv = |l: &State| {
        0.5 * (crate::bot::leaf_value(l, db, 0, &w, net.as_deref()) + 1.0
            - crate::bot::leaf_value(l, db, 1, &w, net.as_deref()))
    };
    let mix = |x: f32, s: Option<f32>| s.map_or(x, |s| lam * x + (1.0 - lam) * s);
    let mut st = leaf.clone();
    for d in 0..n {
        if st.phase != Phase::Plan || st.outcome.is_some() {
            return mix(nv(&st), seat_v);
        }
        let mut vals = [0.5f32; 2];
        let mut pl: Vec<Plan> = Vec::new();
        let mut mx: Vec<Vec<(Plan, f32)>> = Vec::new();
        for seat in 0..2 {
            let mut m = MatrixPolicy::new(1);
            m.apply_options(&MatrixOptions {
                worlds: Some(sub_worlds),
                cands: Some(sub_cands),
                ..Default::default()
            });
            m.deck_info = deck_info;
            m.value = net.clone();
            if let Some(p) = prior {
                m.prior = Some(p.clone());
            }
            m.reseed(seeds[seat].wrapping_add((d as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let p = m.plan(&st, db, seat, loc_pool);
            vals[seat] = m.last_root_value.unwrap_or(0.5);
            if d + 1 == n {
                let (ps, qs) = m.last_mix().unwrap_or((vec![p.clone()], vec![1.0]));
                let mut v: Vec<(Plan, f32)> =
                    ps.into_iter().zip(qs).filter(|x| x.1 >= 0.08).collect();
                if v.is_empty() {
                    v.push((p.clone(), 1.0));
                }
                let t: f32 = v.iter().map(|x| x.1).sum();
                v.iter_mut().for_each(|x| x.1 /= t);
                mx.push(v);
            }
            pl.push(p);
        }
        if d == 0 {
            seat_v = Some(0.5 * (vals[0] + 1.0 - vals[1]));
        }
        if d + 1 == n {
            let mut e = 0.0;
            for (x, px) in &mx[0] {
                for (y, py) in &mx[1] {
                    let mut s = st.clone();
                    crate::game::resolve_round(db, &mut s, [x, y]);
                    e += px * py * nv(&s);
                }
            }
            return mix(e, seat_v);
        }
        crate::game::resolve_round(db, &mut st, [&pl[0], &pl[1]]);
    }
    mix(nv(&st), seat_v)
}

/// How the payoff tensor is turned into a matrix game.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Solve {
    /// Average column `j` over worlds (historical behaviour).
    #[default]
    Pooled,
    /// One opponent mix per world; we keep a single row mix.
    PerWorld,
    /// One opponent mix per sampled hand, averaged over chance (locations + rng).
    PerHand,
}

/// CLI `@key=val` options for `matrix` / `matrix-net:<path>`.
#[derive(Clone, Debug, PartialEq)]
pub struct MatrixOptions {
    pub worlds: Option<usize>,
    pub cands: Option<usize>,
    pub solve: Solve,
    pub oracle_iters: usize,
    pub oracle_worlds: usize,
    pub oracle_support: usize,
    pub rm_plus: bool,
    pub purify: Option<f32>,
    pub hands: usize,
    pub chance: usize,
    /// Repeat-enabler-before-spell candidate injection and prune reorder.
    /// Default on; `order=0` is the historical climb.
    pub order: bool,
    /// Score `max_mana` / `bonus_next_round` in the hand-written eval.
    /// Default on; `mana=0` zeros those weights.
    pub mana: bool,
    /// Start this many greedy climbs from evaluator-ranked first plays
    /// (`rank_anchors`) before the random fill. Default 0 (historical).
    pub anchors: usize,
    /// Optional policy-net JSON path. Parsed on the first `=`, so Windows
    /// paths like `C:\x\p.json` work. Loaded once in [`MatrixPolicy::apply_options`].
    pub pnet: Option<String>,
    /// Extra climbs scored vs the opponent's greedy plan. Default 0 (off).
    pub vsreply: usize,
    /// Climbs that hold back the first K cards of the greedy plan. Default 0.
    pub holds: usize,
    /// One climb per location (units/moves at that lane plus spells). Default off.
    pub lanes: bool,
    /// Accumulate per-source mix stats on own root rows. Default off.
    pub cstats: bool,
    /// Replace the leaf of the top-K mix rows/cols with a solved next-round
    /// sub-game. `0` is today's one-round leaf (bit-identical). When set,
    /// default K in docs is 6; only `solve=pooled` with `oracle=0`.
    pub deep: usize,
    /// Candidate count per seat in each depth-2 sub-game. Default 4.
    pub deep_cands: usize,
    /// Regret-matching iterations for each depth-2 sub-game. Default 300.
    pub deep_iters: usize,
    /// Blend `A ← (1−a)·A + a·v₂`. Default `1.0` (replace).
    pub deep_mix: f32,
    /// After the round-1 solve, re-score the top-K own × top-K opponent mix
    /// cells with a small next-round search in the first W worlds. `0` is off.
    /// Only `solve=pooled`; incompatible with `deep>0`.
    pub top2: usize,
    /// Root worlds used for the next-round refine. Default 3.
    pub top2w: usize,
    /// Candidates per seat in each next-round sub-search. Default 8.
    pub top2c: usize,
    /// Worlds inside each next-round sub-search. Default 2.
    pub top2sw: usize,
    /// Blend `A ← A + mix·(v₂−A)` on the refined cells. Default `1.0`.
    pub top2mix: f32,
    /// Percent weight of the opponent's predicted own mix (0–100). Default 0
    /// (off). The nested search does not see our real hand.
    /// Inside `top2` at `oracle=1,worlds=8,cands=16,anchors=8,mutate=8,top2=5,top2w=8,top2sw=1`:
    /// `oppm=100` 811–689 over 1,500 games, +28 Elo [+13, +43], 0.38× time/move;
    /// `oppm=60` 792–708, +19.5 Elo [+5, +34].
    pub oppm: u32,
    /// Worlds inside each opponent-view prediction. Default 2.
    pub oppw: usize,
    /// Candidates per seat in each opponent-view prediction. Default 8.
    pub oppc: usize,
    /// Use the predicted opponent mix for own-candidate search, top2 refine
    /// order, and the final prune. Default off; only has an effect with
    /// `oppm>0`. Quick games vs off at
    /// `oracle=1,worlds=8,cands=16,anchors=8,mutate=8,top2=5,top2w=8,top2sw=1,oppm=100`:
    /// 3,105–2,892 with 3 draws over 6,000 games, pair score 0.5178
    /// [0.5072, 0.5283], +12 Elo [+5, +20], ~3% more time per move.
    /// Live-setting match (`omown=1` vs off, sibD_dist both sides, closed lists,
    /// `decks/meta`, 5,500 games): 2,861–2,638 with 1 draw, 2,750 pairs,
    /// pair score 0.5203 [0.5093, 0.5312], +14.1 Elo [+6.5, +21.7]
    /// (705f396, card 0.9.1).
    pub omown: bool,
    /// Drop the rank model and search own plays only against the prediction.
    /// Default off. Active only with `solve=pooled`, `oppm=100`, `omown=1` and
    /// `top2>0`; any other combination is a no-op (`lean=0`).
    /// Live-setting match (`worlds=128,top2=6,top2w=128,lean=1` vs the previous
    /// live bot `worlds=64,top2=5,top2w=64` with no `lean`, other live options
    /// and sibD_dist both sides, closed lists, `decks/meta`, 5,000 games):
    /// 2,579–2,420 with 1 draw, 2,500 pairs, pair score 0.5159 [0.5045, 0.5273],
    /// +11.1 Elo [+3.1, +19.0], about the same time per move (browser median
    /// 10.0 s on both sides with 4 helpers). Prototype `a4797bb6` on main
    /// `0c31b796` plays identically.
    pub lean: bool,
    /// Test option: judge a next-round leaf by playing it out for this many
    /// rounds with both seats' small searches, then the net. 0 = seat values.
    pub roll: usize,
    /// Test option: the next-round judge predicts the other seat's play
    /// (nested search with this many cands) and answers it. 0 = off.
    pub subo: usize,
    /// Weight (percent) of the played-out value; the rest is the seat value.
    pub rollm: usize,
    /// After the oracle rounds, search the neighbourhood of the solved mix
    /// and add up to this many improving rows (and columns). `0` is off.
    /// Only `solve=pooled`.
    pub mutate: usize,
    /// Top mix atoms whose neighbourhood is searched. Default 4.
    pub mutate_support: usize,
    /// Neighbour cap (uniform sample without replacement). Default 128.
    pub mutate_cap: usize,
    /// Max opponent columns the mutate round may add. `None` means the same
    /// as `mutate`. `Some(0)` skips the opponent side entirely.
    pub mutate_opp: Option<usize>,
    /// Final `prune_plan` under `solve=pooled` weights opponent columns by
    /// the solved `q` (aligned per world) instead of equally. Default off.
    pub pruneq: bool,
    /// Saturated vs-pass tie-break in candidate generation and prune.
    /// Default on; `sat=0` is today's pass-only scores.
    pub sat: bool,
    /// Score greedy/noisy candidates with the value net. Default off.
    /// Refused when the attached net is layout 4 (would see the real root).
    pub value_cands: bool,
    /// Opening mulligan worlds. `0` (default) is send-back-cost>4 and draws
    /// nothing from the policy rng. `K>0` with a value net scores one
    /// representative mask per sent-back card-id multiset over K worlds.
    pub mull: usize,
}

impl Default for MatrixOptions {
    fn default() -> Self {
        MatrixOptions {
            worlds: None,
            cands: None,
            solve: Solve::Pooled,
            oracle_iters: 0,
            oracle_worlds: 4,
            oracle_support: 4,
            rm_plus: false,
            purify: None,
            hands: 4,
            chance: 2,
            order: true,
            mana: true,
            anchors: 0,
            pnet: None,
            vsreply: 0,
            holds: 0,
            lanes: false,
            cstats: false,
            deep: 0,
            deep_cands: 4,
            deep_iters: 300,
            deep_mix: 1.0,
            top2: 0,
            top2w: 3,
            top2c: 8,
            top2sw: 2,
            top2mix: 1.0,
            oppm: 0,
            oppw: 2,
            oppc: 8,
            omown: false,
            lean: false,
            roll: 0,
            rollm: 100,
            subo: 0,
            mutate: 0,
            mutate_support: 4,
            mutate_cap: 128,
            mutate_opp: None,
            pruneq: false,
            sat: true,
            value_cands: false,
            mull: 0,
        }
    }
}

impl MatrixOptions {
    /// Parse `key=val,key=val`. Empty string is defaults.
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut opts = MatrixOptions::default();
        if s.is_empty() {
            return Ok(opts);
        }
        for part in s.split(',') {
            if part.is_empty() {
                continue;
            }
            let (k, v) = part
                .split_once('=')
                .ok_or_else(|| format!("matrix option {part}: want key=val"))?;
            match k {
                "solve" => {
                    opts.solve = match v {
                        "pooled" => Solve::Pooled,
                        "world" | "per-world" | "perworld" | "per_world" => Solve::PerWorld,
                        "hand" | "per-hand" | "perhand" | "per_hand" => Solve::PerHand,
                        other => {
                            return Err(format!(
                                "matrix option solve={other}: want pooled|world|hand"
                            ))
                        }
                    }
                }
                "oracle" => opts.oracle_iters = parse_usize(k, v)?,
                "oracle_worlds" => opts.oracle_worlds = parse_usize(k, v)?.max(1),
                "oracle_support" => opts.oracle_support = parse_usize(k, v)?.max(1),
                "rm_plus" => opts.rm_plus = parse_bool(k, v)?,
                "purify" => opts.purify = Some(parse_f32(k, v)?),
                "worlds" => opts.worlds = Some(parse_usize(k, v)?.max(1)),
                "cands" => opts.cands = Some(parse_usize(k, v)?.max(1)),
                "hands" => opts.hands = parse_usize(k, v)?.max(1),
                "chance" => opts.chance = parse_usize(k, v)?.max(1),
                "order" => opts.order = parse_bool(k, v)?,
                "mana" => opts.mana = parse_bool(k, v)?,
                "anchors" => opts.anchors = parse_usize(k, v)?,
                "pnet" => {
                    if v.is_empty() {
                        return Err("matrix option pnet=: missing path".into());
                    }
                    opts.pnet = Some(v.to_string());
                }
                "vsreply" => opts.vsreply = parse_usize(k, v)?,
                "holds" => opts.holds = parse_usize(k, v)?,
                "lanes" => opts.lanes = parse_bool(k, v)?,
                "cstats" => opts.cstats = parse_bool(k, v)?,
                "deep" => opts.deep = parse_usize(k, v)?,
                "deep_cands" => opts.deep_cands = parse_usize(k, v)?.max(1),
                "deep_iters" => opts.deep_iters = parse_usize(k, v)?,
                "deep_mix" => opts.deep_mix = parse_f32(k, v)?,
                "top2" => opts.top2 = parse_usize(k, v)?,
                "top2w" => opts.top2w = parse_usize(k, v)?,
                "top2c" => opts.top2c = parse_usize(k, v)?,
                "top2sw" => opts.top2sw = parse_usize(k, v)?,
                "top2mix" => opts.top2mix = parse_f32(k, v)?,
                "oppm" => {
                    let x = parse_usize(k, v)?;
                    if x > 100 {
                        return Err(format!("matrix option oppm={x}: want 0..=100"));
                    }
                    opts.oppm = x as u32;
                }
                "oppw" => opts.oppw = parse_usize(k, v)?,
                "oppc" => opts.oppc = parse_usize(k, v)?,
                "omown" => opts.omown = parse_bool(k, v)?,
                "subo" => opts.subo = parse_usize(k, v)?,
                "rollm" => opts.rollm = parse_usize(k, v)?,
                "roll" => opts.roll = parse_usize(k, v)?,
                "lean" => opts.lean = parse_bool(k, v)?,
                "mutate" => opts.mutate = parse_usize(k, v)?,
                "mutate_support" => opts.mutate_support = parse_usize(k, v)?.max(1),
                "mutate_cap" => opts.mutate_cap = parse_usize(k, v)?,
                "mutate_opp" => opts.mutate_opp = Some(parse_usize(k, v)?),
                "pruneq" => opts.pruneq = parse_bool(k, v)?,
                "sat" => opts.sat = parse_bool(k, v)?,
                "value_cands" => opts.value_cands = parse_bool(k, v)?,
                "mull" => opts.mull = parse_usize(k, v)?,
                other => return Err(format!("unknown matrix option {other}")),
            }
        }
        if opts.deep > 0 && opts.solve != Solve::Pooled {
            return Err(format!(
                "matrix option deep={}: only supported with solve=pooled (got solve={})",
                opts.deep,
                solve_name(opts.solve)
            ));
        }
        if opts.deep > 0 && opts.oracle_iters != 0 {
            return Err(format!(
                "matrix option deep={}: only supported with oracle=0 (got oracle={})",
                opts.deep, opts.oracle_iters
            ));
        }
        if opts.mutate > 0 && opts.solve != Solve::Pooled {
            return Err(format!(
                "matrix option mutate={}: only supported with solve=pooled (got solve={})",
                opts.mutate,
                solve_name(opts.solve)
            ));
        }
        if opts.mutate > 0 && opts.deep > 0 {
            return Err(format!(
                "matrix option mutate={}: only supported with deep=0 (got deep={})",
                opts.mutate, opts.deep
            ));
        }
        if opts.top2 > 0 && opts.solve != Solve::Pooled {
            return Err(format!(
                "matrix option top2={}: only supported with solve=pooled (got solve={})",
                opts.top2,
                solve_name(opts.solve)
            ));
        }
        if opts.top2 > 0 && opts.deep > 0 {
            return Err(format!(
                "matrix option top2={}: only supported with deep=0 (got deep={})",
                opts.top2, opts.deep
            ));
        }
        Ok(opts)
    }
}

impl fmt::Display for MatrixOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut parts: Vec<String> = Vec::new();
        if self.solve == Solve::PerWorld {
            parts.push("solve=world".into());
        } else if self.solve == Solve::PerHand {
            parts.push("solve=hand".into());
        }
        if self.oracle_iters != 0 {
            parts.push(format!("oracle={}", self.oracle_iters));
        }
        if self.oracle_worlds != 4 {
            parts.push(format!("oracle_worlds={}", self.oracle_worlds));
        }
        if self.oracle_support != 4 {
            parts.push(format!("oracle_support={}", self.oracle_support));
        }
        if self.rm_plus {
            parts.push("rm_plus=1".into());
        }
        if let Some(x) = self.purify {
            parts.push(format!("purify={x}"));
        }
        if let Some(w) = self.worlds {
            parts.push(format!("worlds={w}"));
        }
        if let Some(c) = self.cands {
            parts.push(format!("cands={c}"));
        }
        if self.mull != 0 {
            parts.push(format!("mull={}", self.mull));
        }
        if self.deep != 0 {
            parts.push(format!("deep={}", self.deep));
        }
        if self.deep_cands != 4 {
            parts.push(format!("deep_cands={}", self.deep_cands));
        }
        if self.deep_iters != 300 {
            parts.push(format!("deep_iters={}", self.deep_iters));
        }
        if self.deep_mix != 1.0 {
            parts.push(format!("deep_mix={}", self.deep_mix));
        }
        if self.top2 != 0 {
            parts.push(format!("top2={}", self.top2));
        }
        if self.top2w != 3 {
            parts.push(format!("top2w={}", self.top2w));
        }
        if self.top2c != 8 {
            parts.push(format!("top2c={}", self.top2c));
        }
        if self.top2sw != 2 {
            parts.push(format!("top2sw={}", self.top2sw));
        }
        if self.top2mix != 1.0 {
            parts.push(format!("top2mix={}", self.top2mix));
        }
        if self.oppm != 0 {
            parts.push(format!("oppm={}", self.oppm));
        }
        if self.oppw != 2 {
            parts.push(format!("oppw={}", self.oppw));
        }
        if self.oppc != 8 {
            parts.push(format!("oppc={}", self.oppc));
        }
        if self.omown {
            parts.push("omown=1".into());
        }
        if self.roll > 0 {
            parts.push(format!("roll={}", self.roll));
        }
        if self.subo > 0 {
            parts.push(format!("subo={}", self.subo));
        }
        if self.rollm != 100 {
            parts.push(format!("rollm={}", self.rollm));
        }
        if self.lean {
            parts.push("lean=1".into());
        }
        if self.mutate != 0 {
            parts.push(format!("mutate={}", self.mutate));
        }
        if self.mutate_support != 4 {
            parts.push(format!("mutate_support={}", self.mutate_support));
        }
        if self.mutate_cap != 128 {
            parts.push(format!("mutate_cap={}", self.mutate_cap));
        }
        if let Some(k) = self.mutate_opp {
            parts.push(format!("mutate_opp={k}"));
        }
        if self.pruneq {
            parts.push("pruneq=1".into());
        }
        if self.anchors != 0 {
            parts.push(format!("anchors={}", self.anchors));
        }
        if let Some(p) = &self.pnet {
            parts.push(format!("pnet={p}"));
        }
        if self.vsreply != 0 {
            parts.push(format!("vsreply={}", self.vsreply));
        }
        if self.holds != 0 {
            parts.push(format!("holds={}", self.holds));
        }
        if self.lanes {
            parts.push("lanes=1".into());
        }
        if self.cstats {
            parts.push("cstats=1".into());
        }
        if self.hands != 4 {
            parts.push(format!("hands={}", self.hands));
        }
        if self.chance != 2 {
            parts.push(format!("chance={}", self.chance));
        }
        if !self.order {
            parts.push("order=0".into());
        }
        if !self.mana {
            parts.push("mana=0".into());
        }
        if !self.sat {
            parts.push("sat=0".into());
        }
        if self.value_cands {
            parts.push("value_cands=1".into());
        }
        write!(f, "{}", parts.join(","))
    }
}

fn parse_usize(k: &str, v: &str) -> Result<usize, String> {
    v.parse::<usize>()
        .map_err(|_| format!("matrix option {k}={v}: want a non-negative integer"))
}

fn parse_f32(k: &str, v: &str) -> Result<f32, String> {
    let x: f32 = v
        .parse()
        .map_err(|_| format!("matrix option {k}={v}: want a number"))?;
    if !x.is_finite() {
        return Err(format!("matrix option {k}={v}: want a finite number"));
    }
    Ok(x)
}

fn solve_name(s: Solve) -> &'static str {
    match s {
        Solve::Pooled => "pooled",
        Solve::PerWorld => "world",
        Solve::PerHand => "hand",
    }
}

fn parse_bool(k: &str, v: &str) -> Result<bool, String> {
    match v {
        "1" | "true" | "yes" => Ok(true),
        "0" | "false" | "no" => Ok(false),
        other => Err(format!("matrix option {k}={other}: want 1|0|true|false")),
    }
}

/// Per-source mix stats for own root rows after pruning and solving.
#[derive(Clone, Debug)]
pub struct Cstats {
    pub decisions: u64,
    pub rows: [u64; CandSource::COUNT],
    pub mix: [f64; CandSource::COUNT],
    pub argmax: [u64; CandSource::COUNT],
}

impl Default for Cstats {
    fn default() -> Self {
        Cstats {
            decisions: 0,
            rows: [0; CandSource::COUNT],
            mix: [0.0; CandSource::COUNT],
            argmax: [0; CandSource::COUNT],
        }
    }
}

impl Cstats {
    pub fn is_empty(&self) -> bool {
        self.decisions == 0
    }

    pub fn merge(&mut self, other: &Cstats) {
        self.decisions += other.decisions;
        for i in 0..CandSource::COUNT {
            self.rows[i] += other.rows[i];
            self.mix[i] += other.mix[i];
            self.argmax[i] += other.argmax[i];
        }
    }

    fn record(&mut self, sources: &[CandSource], mix: &[f32]) {
        self.decisions += 1;
        if mix.is_empty() {
            return;
        }
        let top = argmax(mix);
        for (i, &p) in mix.iter().enumerate() {
            let src = sources.get(i).copied().unwrap_or(CandSource::Oracle);
            let idx = src.index();
            self.rows[idx] += 1;
            self.mix[idx] += p as f64;
            if i == top {
                self.argmax[idx] += 1;
            }
        }
    }

    /// Mix mass summed over sources for one accumulated run (should be ~decisions).
    pub fn mix_mass(&self) -> f64 {
        self.mix.iter().sum()
    }

    pub fn format_table(&self) -> String {
        let n = self.decisions.max(1) as f64;
        let mut lines = Vec::new();
        lines.push(format!(
            "  {:<10} {:>10} {:>10} {:>10}",
            "source", "rows/dec", "mix mass", "argmax"
        ));
        for src in CandSource::ALL {
            let i = src.index();
            if (src == CandSource::Oracle || src == CandSource::Mutate) && self.rows[i] == 0 {
                continue;
            }
            lines.push(format!(
                "  {:<10} {:10.3} {:10.3} {:10.3}",
                src.as_str(),
                self.rows[i] as f64 / n,
                self.mix[i] / n,
                self.argmax[i] as f64 / n
            ));
        }
        lines.join("\n")
    }
}

/// Predicted opponent mix of one sampled world, plus net payoffs `[row][plan]`.
#[derive(Clone, Debug, PartialEq)]
pub struct OppModel {
    pub plans: Vec<Vec<Plan>>,
    pub probs: Vec<Vec<f32>>,
    pub payoffs: Vec<Vec<Vec<f32>>>,
}

/// Per-round matrix bot. Defaults: 8 worlds, 12 candidates, 2000 CFR iterations.
/// `deck_info` defaults to `Closed` (ladder); `prior` is filled from the card
/// db on the first `plan`/`mulligan` if unset. `OppPrior` is only used in Closed.
#[derive(Clone)]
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
    pub solve: Solve,
    pub oracle_iters: usize,
    pub oracle_worlds: usize,
    pub oracle_support: usize,
    pub rm_plus: bool,
    pub purify: Option<f32>,
    pub hands: usize,
    pub chance: usize,
    pub order: bool,
    /// Evaluator-ranked first-play climbs before the random fill. 0 = off.
    pub anchors: usize,
    /// Path recorded from `pnet=`; the net is loaded once (with a card db on
    /// first `plan` when W_f must be folded).
    pnet_path: Option<String>,
    pub pnet: Option<Arc<PolicyNet>>,
    pub vsreply: usize,
    pub holds: usize,
    pub lanes: bool,
    pub cstats: bool,
    cstats_accum: Cstats,
    /// Replace top-K mix cells with a next-round sub-game value. `0` = off.
    pub deep: usize,
    pub deep_cands: usize,
    pub deep_iters: usize,
    pub deep_mix: f32,
    /// Re-score top-K mix cells with a next-round search. `0` = off.
    pub top2: usize,
    pub top2w: usize,
    pub top2c: usize,
    pub top2sw: usize,
    pub top2mix: f32,
    /// Percent weight of the opponent-view mix. Default 0 (off).
    pub oppm: u32,
    pub oppw: usize,
    pub oppc: usize,
    /// Own-side search / refine / prune vs the predicted opponent mix.
    pub omown: bool,
    /// Drop the rank model when the live combo is set. See [`MatrixOptions::lean`].
    pub lean: bool,
    pub roll: usize,
    pub subo: usize,
    pub rollm: usize,
    /// Location pool captured on the first `plan` when `top2>0` or `oppm>0`.
    t2_pool: Vec<LocId>,
    /// Last opponent-view prediction (plans, mix, payoffs) for tests / top2.
    om: Option<OppModel>,
    /// Wall ms of the last opponent-view prediction batch (`0` if off).
    last_om_ms: f64,
    /// Neighbourhood search of the solved mix. `0` = off.
    pub mutate: usize,
    pub mutate_support: usize,
    pub mutate_cap: usize,
    /// Opponent-column cap for the mutate round. `None` = same as `mutate`.
    pub mutate_opp: Option<usize>,
    /// Weight final pooled prune by solved `q`. Default off.
    pub pruneq: bool,
    last_mutate_rows: usize,
    last_mutate_cols: usize,
    last_mutate_mix: f32,
    last_mutate_delta: Option<f32>,
    last_phase_ms: [f64; PHASE_N],
    last_phase_resolves: [u64; PHASE_N],
    last_total_ms: f64,
    /// Max `|v₂ − A|` among refined cells of the last `deep` pass. `None` if off.
    last_deep_max_delta: Option<f32>,
    /// Non-terminal sub-games solved on the last `deep` pass.
    last_deep_subgames: usize,
    /// `pᵀ A q` of the last solved root, from `me`'s view, in `[0, 1]`.
    last_root_value: Option<f32>,
    /// Final row set and row mix of the last solved root (`mine`, `p` as
    /// `pick_row` sees them). Empty-plan early returns store `[[], [1.0]]`.
    last_root_mix: Option<(Vec<Plan>, Vec<f32>)>,
    /// Saturated vs-pass tie-break. Default on.
    pub sat: bool,
    /// Candidate counts before prune: (n, n with a spell).
    pub last_raw_cands: (usize, usize),
    /// Candidate counts after prune: (n, n with a spell).
    pub last_pruned_cands: (usize, usize),
    /// Native search threads. `1` (default) uses the inline scorer.
    pub search_threads: usize,
    /// Optional override (wasm helper coordinator). `None` uses [`Self::search_threads`].
    scorer: Option<Arc<dyn PairScorer>>,
    /// Opening mulligan worlds. `0` = cost-over-4 (no policy rng).
    pub mull: usize,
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
            solve: Solve::Pooled,
            oracle_iters: 0,
            oracle_worlds: 4,
            oracle_support: 4,
            rm_plus: false,
            purify: None,
            hands: 4,
            chance: 2,
            order: true,
            anchors: 0,
            pnet_path: None,
            pnet: None,
            vsreply: 0,
            holds: 0,
            lanes: false,
            cstats: false,
            cstats_accum: Cstats::default(),
            deep: 0,
            deep_cands: 4,
            deep_iters: 300,
            deep_mix: 1.0,
            top2: 0,
            top2w: 3,
            top2c: 8,
            top2sw: 2,
            top2mix: 1.0,
            oppm: 0,
            oppw: 2,
            oppc: 8,
            omown: false,
            lean: false,
            roll: 0,
            rollm: 100,
            subo: 0,
            t2_pool: Vec::new(),
            om: None,
            last_om_ms: 0.0,
            mutate: 0,
            mutate_support: 4,
            mutate_cap: 128,
            mutate_opp: None,
            pruneq: false,
            last_mutate_rows: 0,
            last_mutate_cols: 0,
            last_mutate_mix: 0.0,
            last_mutate_delta: None,
            last_phase_ms: [0.0; PHASE_N],
            last_phase_resolves: [0; PHASE_N],
            last_total_ms: 0.0,
            last_deep_max_delta: None,
            last_deep_subgames: 0,
            last_root_value: None,
            last_root_mix: None,
            sat: true,
            last_raw_cands: (0, 0),
            last_pruned_cands: (0, 0),
            search_threads: 1,
            scorer: None,
            mull: 0,
        }
    }

    /// Use this pair scorer for every batched plan-pair (wasm helpers, tests).
    pub fn with_scorer(mut self, scorer: Arc<dyn PairScorer>) -> Self {
        self.scorer = Some(scorer);
        self
    }

    pub fn set_scorer(&mut self, scorer: Arc<dyn PairScorer>) {
        self.scorer = Some(scorer);
    }

    fn pair_scorer(&self) -> Arc<dyn PairScorer> {
        if let Some(s) = &self.scorer {
            return s.clone();
        }
        if self.search_threads > 1 {
            return Arc::new(ThreadScorer::new(self.search_threads));
        }
        inline_scorer()
    }

    pub fn with_prior(mut self, prior: OppPrior) -> Self {
        self.prior = Some(prior);
        self
    }

    /// Attach an already-loaded policy net (wasm bundled bytes, tests).
    ///
    /// Does not set `pnet_path`, so [`Self::ensure_pnet`] will not try to load a
    /// filesystem path. Call after [`Self::apply_options`]: that method clears
    /// `pnet` when applying `pnet=` / a missing path.
    pub fn with_pnet(mut self, pnet: Arc<PolicyNet>) -> Self {
        self.pnet = Some(pnet);
        self
    }

    pub fn apply_options(&mut self, opts: &MatrixOptions) {
        if let Some(w) = opts.worlds {
            self.worlds = w.max(1);
        }
        if let Some(c) = opts.cands {
            self.cands = c.max(1);
        }
        self.solve = opts.solve;
        self.oracle_iters = opts.oracle_iters;
        self.oracle_worlds = opts.oracle_worlds.max(1);
        self.oracle_support = opts.oracle_support.max(1);
        self.rm_plus = opts.rm_plus;
        self.purify = opts.purify;
        self.hands = opts.hands.max(1);
        self.chance = opts.chance.max(1);
        self.order = opts.order;
        self.anchors = opts.anchors;
        self.pnet_path = opts.pnet.clone();
        self.pnet = None;
        if let Some(path) = &opts.pnet {
            match PolicyNet::load(path) {
                Ok(n) => self.pnet = Some(Arc::new(n)),
                Err(e) => {
                    let msg = e.to_string();
                    if !msg.contains("card db") {
                        panic!("pnet={path}: {e}");
                    }
                    // W_f fold needs a card db; load on first `plan`.
                }
            }
        }
        self.vsreply = opts.vsreply;
        self.holds = opts.holds;
        self.lanes = opts.lanes;
        self.cstats = opts.cstats;
        self.deep = opts.deep;
        self.deep_cands = opts.deep_cands.max(1);
        self.deep_iters = opts.deep_iters;
        self.deep_mix = opts.deep_mix;
        self.top2 = opts.top2;
        self.top2w = opts.top2w;
        self.top2c = opts.top2c;
        self.top2sw = opts.top2sw;
        self.top2mix = opts.top2mix;
        self.oppm = opts.oppm;
        self.oppw = opts.oppw;
        self.oppc = opts.oppc;
        self.omown = opts.omown;
        self.lean = opts.lean;
        self.roll = opts.roll;
        self.rollm = opts.rollm;
        self.subo = opts.subo;
        self.mutate = opts.mutate;
        self.mutate_support = opts.mutate_support.max(1);
        self.mutate_cap = opts.mutate_cap;
        self.mutate_opp = opts.mutate_opp;
        self.pruneq = opts.pruneq;
        self.sat = opts.sat;
        self.value_for_candidates = opts.value_cands;
        self.mull = opts.mull;
        if !opts.mana {
            self.weights.max_mana = 0.0;
            self.weights.bonus_next_round = 0.0;
        }
    }

    fn ensure_pnet(&mut self, db: &CardDb) {
        if self.pnet.is_some() {
            return;
        }
        let Some(path) = self.pnet_path.clone() else {
            return;
        };
        self.pnet = Some(Arc::new(
            PolicyNet::load_with_db(&path, Some(db)).unwrap_or_else(|e| panic!("pnet={path}: {e}")),
        ));
    }

    fn ensure_prior(&mut self, db: &CardDb) {
        if self.prior.is_none() {
            self.prior = Some(OppPrior::from_db(db));
        }
    }

    fn use_legacy_matrix(&self) -> bool {
        self.oppm == 0
            && self.solve == Solve::Pooled
            && self.oracle_iters == 0
            && self.mutate == 0
            && self.top2 == 0
    }

    /// Predicted opponent mixes of the last `plan` (`None` when `oppm=0`).
    pub fn last_om_mix(&self) -> Option<&OppModel> {
        self.om.as_ref()
    }

    /// Wall milliseconds of the last opponent-view prediction batch.
    pub fn last_om_ms(&self) -> f64 {
        self.last_om_ms
    }

    /// Rows added by the last `mutate` pass. `0` when `mutate=0`.
    pub fn last_mutate_rows(&self) -> usize {
        self.last_mutate_rows
    }

    /// Unique opponent plans added by the last `mutate` pass (pooled: cloned
    /// onto every world where the plan is legal, same as `oracle_round`).
    /// `0` when `mutate_opp=0`.
    pub fn last_mutate_cols(&self) -> usize {
        self.last_mutate_cols
    }

    /// Mix mass on `CandSource::Mutate` rows of the last solved root.
    pub fn last_mutate_mix(&self) -> f32 {
        self.last_mutate_mix
    }

    /// `value_after_mutate − value_before_mutate`. `None` when `mutate=0`.
    pub fn last_mutate_delta(&self) -> Option<f32> {
        self.last_mutate_delta
    }

    /// Per-phase ms from the last logged `plan` (zeros if the log is off).
    pub fn last_phase_ms(&self) -> [f64; 8] {
        self.last_phase_ms
    }

    /// Plan-pair resolves per phase from the last logged `plan`.
    pub fn last_phase_resolves(&self) -> [u64; 8] {
        self.last_phase_resolves
    }

    pub fn last_total_ms(&self) -> f64 {
        self.last_total_ms
    }

    fn record_phases(&mut self, clock: &PhaseClock) {
        if !clock.on {
            return;
        }
        self.last_phase_ms = clock.ms;
        self.last_phase_resolves = clock.resolves;
        self.last_total_ms = clock
            .t0
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
    }

    /// Max `|v₂ − A|` on the last `deep` refine. `None` when `deep=0`.
    pub fn last_deep_max_delta(&self) -> Option<f32> {
        self.last_deep_max_delta
    }

    /// Number of non-terminal depth-2 sub-games solved on the last `plan`.
    pub fn last_deep_subgames(&self) -> usize {
        self.last_deep_subgames
    }

    /// Policy-RNG state after the last `plan` / `mulligan` (bit-identity tests).
    pub fn rng_state(&self) -> u64 {
        self.rng.state()
    }

    /// Restart the policy RNG so two leaves of one sibling grid share search noise.
    pub fn reseed(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
    }
}

/// Score unique opening-mulligan masks over `k` shared determinized worlds.
/// `view` is the seat `leaf_value` is called with; production passes `me`.
/// Passing the opponent is a sabotage: it maximises their win probability.
fn choose_mulligan_mask(
    st: &State,
    db: &CardDb,
    me: usize,
    loc_pool: &[LocId],
    rng: &mut Rng,
    k: usize,
    weights: &EvalWeights,
    net: &ValueNet,
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
    view: usize,
    cost: u8,
) -> u8 {
    let ids: Vec<CardId> = st.players[me].hand.iter().map(|h| h.card).collect();
    let masks = unique_mulligan_masks(&ids, cost);
    let opp = 1 - me;
    let mut sums = vec![0.0f32; masks.len()];
    for _ in 0..k {
        let mut world = determinize(st, db, me, loc_pool, rng, deck_info, prior);
        // Draws after mulligan pick by index; sort so the true deck order
        // cannot leak into which replacements arrive.
        sort_own_deck(&mut world, me);
        // `st` may already have the opponent's opening applied (wasm vs-bot,
        // or play_game asking seats in order). Never re-mulligan that seat;
        // Closed/Open resampling already hid their real cards.
        let opp_mask = if world.players[opp].mulliganed {
            0
        } else {
            mulligan_cost_over(&world, db, opp, 4)
        };
        for (i, &mask) in masks.iter().enumerate() {
            let mut fork = world.clone();
            let (m0, m1) = if me == 0 {
                (mask, opp_mask)
            } else {
                (opp_mask, mask)
            };
            if !fork.players[0].mulliganed {
                game::mulligan(db, &mut fork, 0, m0);
            }
            if !fork.players[1].mulliganed {
                game::mulligan(db, &mut fork, 1, m1);
            }
            sums[i] += leaf_value(&fork, db, view, weights, Some(net));
        }
    }
    let mut best = masks.iter().position(|&m| m == cost).unwrap_or(0);
    for i in 0..masks.len() {
        if sums[i] > sums[best] {
            best = i;
        }
    }
    masks[best]
}

fn sort_own_deck(st: &mut State, me: usize) {
    let n = st.players[me].deck.len();
    if n <= 1 {
        return;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&i| st.players[me].deck[i]);
    if order.iter().copied().eq(0..n) {
        return;
    }
    let deck: Vec<_> = order.iter().map(|&i| st.players[me].deck[i]).collect();
    let delta = if st.deck_delta[me].is_empty() {
        None
    } else {
        Some(
            order
                .iter()
                .map(|&i| st.deck_delta[me].get(i).copied().unwrap_or((0, 0)))
                .collect::<Vec<_>>(),
        )
    };
    let muted = if st.deck_muted[me].is_empty() {
        None
    } else {
        Some(
            order
                .iter()
                .map(|&i| st.deck_muted[me].get(i).copied().unwrap_or(false))
                .collect::<Vec<_>>(),
        )
    };
    st.players[me].deck = deck;
    if let Some(d) = delta {
        st.deck_delta[me] = d;
    }
    if let Some(m) = muted {
        st.deck_muted[me] = m;
    }
    if let Some(old) = st.known_first_char[me] {
        if let Some(new_i) = order.iter().position(|&i| i == old as usize) {
            st.known_first_char[me] = Some(new_i as u16);
        } else {
            st.known_first_char[me] = None;
        }
    }
}

impl Policy for MatrixPolicy {
    fn name(&self) -> String {
        "matrix".into()
    }

    fn mulligan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> u8 {
        self.ensure_prior(db);
        let cost = mulligan_cost_over(st, db, me, 4);
        if self.mull == 0 {
            return cost;
        }
        let Some(net) = self.value.clone() else {
            return cost;
        };
        choose_mulligan_mask(
            st,
            db,
            me,
            loc_pool,
            &mut self.rng,
            self.mull,
            &self.weights,
            &net,
            self.deck_info,
            self.prior.as_ref(),
            me,
            cost,
        )
    }

    fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> Plan {
        if (self.top2 > 0 || self.oppm > 0) && self.t2_pool.is_empty() {
            self.t2_pool = loc_pool.to_vec();
        }
        self.om = None;
        self.last_om_ms = 0.0;
        if let Some(msg) = layout4_value_for_candidates_error(
            self.value_for_candidates,
            self.value.as_ref().map(|n| n.layout_version),
        ) {
            panic!("{msg}");
        }
        let mut clock = PhaseClock::new();
        self.last_deep_max_delta = None;
        self.last_deep_subgames = 0;
        self.last_mutate_rows = 0;
        self.last_mutate_cols = 0;
        self.last_mutate_mix = 0.0;
        self.last_mutate_delta = None;
        self.last_phase_ms = [0.0; PHASE_N];
        self.last_phase_resolves = [0; PHASE_N];
        self.last_total_ms = 0.0;
        if self.mutate > 0 && self.solve != Solve::Pooled {
            panic!(
                "matrix option mutate={}: only supported with solve=pooled (got solve={})",
                self.mutate,
                solve_name(self.solve)
            );
        }
        if self.deep > 0 && !self.use_legacy_matrix() {
            panic!(
                "matrix option deep={}: only supported with solve=pooled and oracle=0",
                self.deep
            );
        }
        if self.top2 > 0 && self.solve != Solve::Pooled {
            panic!(
                "matrix option top2={}: only supported with solve=pooled (got solve={})",
                self.top2,
                solve_name(self.solve)
            );
        }
        if self.top2 > 0 && self.deep > 0 {
            panic!(
                "matrix option top2={}: only supported with deep=0 (got deep={})",
                self.top2, self.deep
            );
        }
        self.ensure_prior(db);
        self.ensure_pnet(db);
        let cands_n = self.cands.max(1);
        let prior = self.prior.as_ref();
        let chance_n = if self.solve == Solve::PerHand {
            self.chance.max(1)
        } else {
            1
        };
        let t_det = clock.tick();
        let mut worlds = Vec::new();
        if self.solve == Solve::PerHand {
            let hands_n = self.hands.max(1);
            worlds.reserve(hands_n * chance_n);
            for _ in 0..hands_n {
                let hand = sample_hidden_hand(st, db, me, &mut self.rng, self.deck_info, prior);
                for _ in 0..chance_n {
                    worlds.push(resample_chance(&hand, db, loc_pool, &mut self.rng));
                }
            }
        } else {
            let worlds_n = self.worlds.max(1);
            worlds.reserve(worlds_n);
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
        }
        clock.add(PHASE_DET, t_det);
        let value = self.value.clone();
        let cand_net = if self.value_for_candidates {
            value.as_deref()
        } else {
            None
        };
        let leaf_net = value.as_deref();
        let extra = CandExtra {
            vsreply: self.vsreply,
            holds: self.holds,
            lanes: self.lanes,
        };
        let pnet_arc = self.pnet.clone();
        let pnet = pnet_arc.as_deref();
        let t_ours = clock.tick();
        let (raw_mine, raw_srcs) = candidates_tagged(
            &worlds[0],
            db,
            me,
            cands_n,
            &mut self.rng,
            &self.weights,
            cand_net,
            self.order,
            self.anchors,
            pnet,
            extra,
            self.sat,
        );
        self.last_raw_cands = (
            raw_mine.len(),
            raw_mine.iter().filter(|p| plan_has_spell(p)).count(),
        );
        let (mine, sources) = if self.cstats {
            prune_candidates_tagged(
                &worlds[0],
                db,
                me,
                raw_mine,
                Some(&raw_srcs),
                &self.weights,
                cand_net,
                self.order,
                self.sat,
            )
        } else {
            (
                prune_candidates(
                    &worlds[0],
                    db,
                    me,
                    raw_mine,
                    &self.weights,
                    cand_net,
                    self.order,
                    self.sat,
                ),
                Vec::new(),
            )
        };
        self.last_pruned_cands = (
            mine.len(),
            mine.iter().filter(|p| plan_has_spell(p)).count(),
        );
        clock.add(PHASE_OURS, t_ours);
        let t_opp = clock.tick();
        let mut theirs: Vec<Vec<Plan>> = Vec::with_capacity(worlds.len());
        if self.lean_active() {
            theirs = vec![vec![Vec::new()]; worlds.len()];
        } else if chance_n > 1 {
            let hands_n = worlds.len() / chance_n;
            for h in 0..hands_n {
                let (cands, _) = candidates_tagged(
                    &worlds[h * chance_n],
                    db,
                    1 - me,
                    cands_n,
                    &mut self.rng,
                    &self.weights,
                    cand_net,
                    self.order,
                    self.anchors,
                    pnet,
                    extra,
                    self.sat,
                );
                for _ in 0..chance_n {
                    theirs.push(cands.clone());
                }
            }
        } else {
            for w in &worlds {
                let (cands, _) = candidates_tagged(
                    w,
                    db,
                    1 - me,
                    cands_n,
                    &mut self.rng,
                    &self.weights,
                    cand_net,
                    self.order,
                    self.anchors,
                    pnet,
                    extra,
                    self.sat,
                );
                theirs.push(cands);
            }
        }
        clock.add(PHASE_OPP, t_opp);
        let weights = self.weights.clone();
        let scorer = self.pair_scorer();
        let ctx = ScoreCtx {
            worlds: &worlds,
            db,
            me,
            weights: &weights,
            net: leaf_net,
        };
        scorer.begin(&ctx);
        let out = if self.use_legacy_matrix() {
            self.plan_pooled(
                st,
                db,
                me,
                &worlds,
                mine,
                sources,
                theirs,
                leaf_net,
                &mut clock,
                scorer.as_ref(),
                &ctx,
            )
        } else {
            self.plan_advanced(
                st,
                db,
                me,
                &worlds,
                mine,
                sources,
                theirs,
                leaf_net,
                chance_n,
                &mut clock,
                scorer.as_ref(),
                &ctx,
            )
        };
        scorer.end();
        out
    }

    fn last_value(&self) -> Option<f32> {
        self.last_root_value
    }

    fn last_mix(&self) -> Option<(Vec<Plan>, Vec<f32>)> {
        self.last_root_mix.clone()
    }

    fn cstats(&self) -> Option<&Cstats> {
        if self.cstats && !self.cstats_accum.is_empty() {
            Some(&self.cstats_accum)
        } else {
            None
        }
    }

    fn candidate_eval(&self) -> Option<(&EvalWeights, Option<&ValueNet>)> {
        if let Some(msg) = layout4_value_for_candidates_error(
            self.value_for_candidates,
            self.value.as_ref().map(|n| n.layout_version),
        ) {
            panic!("{msg}");
        }
        let net = if self.value_for_candidates {
            self.value.as_deref()
        } else {
            None
        };
        Some((&self.weights, net))
    }

    fn set_search_threads(&mut self, n: usize) {
        self.search_threads = n.max(1);
    }
}

impl MatrixPolicy {
    fn plan_pooled(
        &mut self,
        st: &State,
        db: &CardDb,
        me: usize,
        worlds: &[State],
        mine: Vec<Plan>,
        sources: Vec<CandSource>,
        theirs: Vec<Vec<Plan>>,
        leaf_net: Option<&ValueNet>,
        clock: &mut PhaseClock,
        scorer: &dyn PairScorer,
        ctx: &ScoreCtx<'_>,
    ) -> Plan {
        let rows = mine.len();
        let cols = theirs.iter().map(|c| c.len()).max().unwrap_or(1);
        let mana: Vec<i32> = mine.iter().map(|p| mana_spent(st, db, me, p)).collect();
        let cand_net = if self.value_for_candidates {
            leaf_net
        } else {
            None
        };

        let t_fill = clock.tick();
        let (mine, sources, mut a, mut per_world, leaves) = if self.deep == 0 {
            let mut a = vec![vec![0.0f32; cols]; rows];
            for i in 0..rows {
                a[i] = payoff_row(scorer, ctx, &mine[i], &theirs, cols);
            }
            let kept = keep_shorter_tied_rows(&mine, &a, &mana);
            let mine: Vec<Plan> = kept.iter().map(|&i| mine[i].clone()).collect();
            let sources = keep_sources(&sources, &kept);
            let a: Vec<Vec<f32>> = kept.iter().map(|&i| a[i].clone()).collect();
            (mine, sources, a, None, None)
        } else {
            let (payoffs, leaves) =
                fill_payoffs_and_leaves(worlds, db, me, &mine, &theirs, &self.weights, leaf_net);
            let pooled = pool_payoffs(&payoffs);
            let kept = keep_shorter_tied_rows(&mine, &pooled, &mana);
            let mine: Vec<Plan> = kept.iter().map(|&i| mine[i].clone()).collect();
            let sources = keep_sources(&sources, &kept);
            let payoffs: Vec<Vec<Vec<f32>>> = payoffs
                .into_iter()
                .map(|w| kept.iter().map(|&i| w[i].clone()).collect())
                .collect();
            let leaves: Vec<Vec<Vec<State>>> = leaves
                .into_iter()
                .map(|w| kept.iter().map(|&i| w[i].clone()).collect())
                .collect();
            let a = pool_payoffs(&payoffs);
            (mine, sources, a, Some(payoffs), Some(leaves))
        };
        clock.add(PHASE_FILL, t_fill);

        if mine.is_empty() {
            let v = empty_plan_value(st, worlds, db, me, &self.weights, leaf_net).clamp(0.0, 1.0);
            self.last_root_value = Some(v);
            self.last_root_mix = Some((vec![Vec::new()], vec![1.0]));
            self.record_cstats(&[CandSource::Empty], &[1.0]);
            self.record_phases(clock);
            log_decision(rows, cols, 0, 0, v, v, clock);
            return Vec::new();
        }
        let t_solve = clock.tick();
        let (mut p_me, mut q_col) = if self.rm_plus {
            regret_matching_plus(&a, self.iters)
        } else {
            regret_matching(&a, self.iters)
        };
        if let (Some(payoffs), Some(leaves)) = (per_world.as_mut(), leaves.as_ref()) {
            self.refine_deep(payoffs, leaves, &p_me, &q_col, db, me, cand_net, leaf_net);
            a = pool_payoffs(payoffs);
            let solved = if self.rm_plus {
                regret_matching_plus(&a, self.iters)
            } else {
                regret_matching(&a, self.iters)
            };
            p_me = solved.0;
            q_col = solved.1;
        }
        clock.add(PHASE_SOLVE, t_solve);
        let value = mix_value(&a, &p_me, &q_col).clamp(0.0, 1.0);
        self.last_root_value = Some(value);
        self.last_root_mix = Some((mine.clone(), p_me.clone()));
        self.record_cstats(&sources, &p_me);
        let idx = pick_row(&mut self.rng, &p_me, self.deterministic, self.purify);
        let chosen = mine[idx.min(mine.len() - 1)].clone();
        let t_prune = clock.tick();
        let pruned = if self.pruneq {
            let q_al = pooled_q_aligned(&q_col, &theirs);
            prune_plan(st, db, me, chosen, self.order, |pl| {
                expected_vs_q_per_world(scorer, ctx, pl, &theirs, &q_al)
            })
        } else {
            prune_plan(st, db, me, chosen, self.order, |pl| {
                mean_row(&payoff_row(scorer, ctx, pl, &theirs, cols))
            })
        };
        clock.add(PHASE_PRUNE, t_prune);
        self.record_phases(clock);
        log_decision(mine.len(), cols, 0, self.oracle_iters, value, value, clock);
        pruned
    }

    /// Replace top-K mix cells with a next-round matrix value.
    ///
    /// Iteration order (policy rng): world, then picked rows (`p` desc, index),
    /// then picked cols (`q` desc, index). Each non-terminal cell draws own
    /// then opp [`candidates`] (`n = deep_cands`, no anchors).
    fn refine_deep(
        &mut self,
        payoffs: &mut [Vec<Vec<f32>>],
        leaves: &[Vec<Vec<State>>],
        p: &[f32],
        q: &[f32],
        db: &CardDb,
        me: usize,
        cand_net: Option<&ValueNet>,
        leaf_net: Option<&ValueNet>,
    ) {
        let k = self.deep;
        let rows_k = top_k_indices(p, k);
        let cols_k = top_k_indices(q, k);
        let blend = self.deep_mix;
        let n_cands = self.deep_cands.max(1);
        let iters = self.deep_iters;
        let mut max_delta = 0.0f32;
        let mut subgames = 0usize;
        for w in 0..payoffs.len() {
            for &i in &rows_k {
                if i >= payoffs[w].len() {
                    continue;
                }
                for &j in &cols_k {
                    if j >= payoffs[w][i].len() {
                        continue;
                    }
                    let old = payoffs[w][i][j];
                    let leaf = &leaves[w][i][j];
                    let v2 = if leaf_is_terminal(leaf) {
                        old
                    } else {
                        subgames += 1;
                        deep_subgame_value(
                            leaf,
                            db,
                            me,
                            n_cands,
                            iters,
                            &mut self.rng,
                            &self.weights,
                            cand_net,
                            leaf_net,
                            self.order,
                            self.sat,
                        )
                    };
                    let delta = (v2 - old).abs();
                    if delta > max_delta {
                        max_delta = delta;
                    }
                    payoffs[w][i][j] = (1.0 - blend) * old + blend * v2;
                }
            }
        }
        self.last_deep_max_delta = Some(max_delta);
        self.last_deep_subgames = subgames;
    }

    /// `lean=1` only changes search when the live combo is set. Otherwise it
    /// is bit-identical to `lean=0` (so `?oppm=60`, `?omown=0`, `?top2=0` keep
    /// working if a live string also carries `lean=1`).
    fn lean_active(&self) -> bool {
        self.lean && self.omown && self.oppm >= 100 && self.solve == Solve::Pooled && self.top2 > 0
    }

    /// Next-round search on the refined plays in stages. All plays see the
    /// first quarter of the worlds, the better half the second, the best two
    /// the rest. Survivors have always seen the same worlds. Returns a value
    /// per refined play (`NEG_INFINITY` for plays that did not survive).
    fn race_rows(
        &self,
        db: &CardDb,
        me: usize,
        worlds: &[State],
        mine: &[Plan],
        rows: &[usize],
        om: &OppModel,
        base: u64,
        wn: usize,
        scorer: &dyn PairScorer,
    ) -> Vec<f32> {
        let ev = om_row_ev(&om.payoffs, &om.probs, mine.len());
        let ev: Vec<f32> = rows.iter().map(|&i| ev[i]).collect();
        let mut corr = vec![0.0f32; rows.len()];
        let mut seen = 0usize;
        let mut alive: Vec<usize> = (0..rows.len()).collect();
        let mut out = vec![f32::NEG_INFINITY; rows.len()];
        for stage in 0..3 {
            let to = match stage {
                0 => (wn / 4).max(1),
                1 => (wn / 2).max(1),
                _ => wn,
            };
            if stage > 0 {
                let keep = if stage == 1 {
                    rows.len().div_ceil(2)
                } else {
                    2
                };
                alive.truncate(keep.max(2));
            }
            if to > seen {
                self.accumulate_om_leaf_corr(
                    db, me, worlds, mine, rows, &alive, om, seen, to, base, scorer, &mut corr,
                );
                seen = to;
            }
            let val = |ri: usize| ev[ri] + corr[ri] / seen as f32;
            alive.sort_by(|&x, &y| val(y).partial_cmp(&val(x)).unwrap().then(x.cmp(&y)));
        }
        alive.truncate(2);
        for &ri in &alive {
            out[ri] = ev[ri] + corr[ri] / seen as f32;
        }
        out
    }

    /// Score predicted opponent plays with mix ≥ 8% on `worlds[from..to]` for
    /// `alive` (indices into `rows`). Adds `q * top2mix * (v₂ − old)` into `corr`.
    fn accumulate_om_leaf_corr(
        &self,
        db: &CardDb,
        me: usize,
        worlds: &[State],
        mine: &[Plan],
        rows: &[usize],
        alive: &[usize],
        om: &OppModel,
        from: usize,
        to: usize,
        base: u64,
        scorer: &dyn PairScorer,
        corr: &mut [f32],
    ) {
        let mut jobs: Vec<LeafSearchJob<'_>> = Vec::new();
        let mut cells: Vec<(usize, f32, f32, bool)> = Vec::new();
        for w in from..to {
            for &ri in alive {
                let i = rows[ri];
                for (j, tp) in om.plans[w].iter().enumerate() {
                    if om.probs[w][j] < 0.08 {
                        continue;
                    }
                    let leaf =
                        crate::bot::score::resolve_leaf_state(&worlds[w], db, me, &mine[i], tp);
                    let terminal = leaf.phase != Phase::Plan;
                    cells.push((ri, om.payoffs[w][i][j], om.probs[w][j], terminal));
                    if terminal {
                        continue;
                    }
                    for seat in 0..2 {
                        jobs.push(LeafSearchJob {
                            world: w,
                            mine: &mine[i],
                            theirs: tp,
                            seat,
                            seed: base ^ ((w as u64) << 8 | seat as u64),
                        });
                    }
                }
            }
        }
        let vals = if jobs.is_empty() {
            Vec::new()
        } else {
            let lctx = LeafSearchCtx {
                worlds,
                db,
                me,
                loc_pool: &self.t2_pool,
                weights: &self.weights,
                net: self.value.clone(),
                deck_info: self.deck_info,
                prior: self.prior.as_ref(),
                roll: self.roll,
                rollm: self.rollm,
                subo: self.subo,
                sub_worlds: self.top2sw,
                sub_cands: self.top2c,
            };
            scorer.score_leaves(&lctx, &jobs)
        };
        let mut ji = 0;
        for (ri, old, q, terminal) in cells {
            if terminal {
                continue;
            }
            let v2 = 0.5 * (vals[ji + me] + 1.0 - vals[ji + 1 - me]);
            ji += 2;
            corr[ri] += q * self.top2mix * (v2 - old);
        }
    }

    fn plan_advanced(
        &mut self,
        st: &State,
        db: &CardDb,
        me: usize,
        worlds: &[State],
        mut mine: Vec<Plan>,
        mut sources: Vec<CandSource>,
        mut theirs: Vec<Vec<Plan>>,
        leaf_net: Option<&ValueNet>,
        chance_n: usize,
        clock: &mut PhaseClock,
        scorer: &dyn PairScorer,
        ctx: &ScoreCtx<'_>,
    ) -> Plan {
        let t_fill = clock.tick();
        let mut payoffs = fill_payoffs(scorer, ctx, &mine, &theirs);
        let cmp_rows = match self.solve {
            Solve::Pooled => pool_payoffs(&payoffs),
            Solve::PerWorld => concat_world_rows(&payoffs),
            Solve::PerHand => concat_world_rows(&average_chance_payoffs(&payoffs, chance_n)),
        };
        let mana: Vec<i32> = mine.iter().map(|p| mana_spent(st, db, me, p)).collect();
        let skip_rank = self.lean_active();
        let kept = if skip_rank {
            (0..mine.len()).collect()
        } else {
            keep_shorter_tied_rows(&mine, &cmp_rows, &mana)
        };
        mine = kept.iter().map(|&i| mine[i].clone()).collect();
        sources = keep_sources(&sources, &kept);
        for wpay in &mut payoffs {
            *wpay = kept.iter().map(|&i| wpay[i].clone()).collect();
        }
        clock.add(PHASE_FILL, t_fill);
        if mine.is_empty() {
            let v = empty_plan_value(st, &worlds, db, me, &self.weights, leaf_net).clamp(0.0, 1.0);
            self.last_root_value = Some(v);
            self.last_root_mix = Some((vec![Vec::new()], vec![1.0]));
            self.record_cstats(&[CandSource::Empty], &[1.0]);
            self.record_phases(clock);
            log_decision(0, 0, 0, self.oracle_iters, v, v, clock);
            return Vec::new();
        }

        let t_solve = clock.tick();
        let mut solved = solve_payoffs(
            &payoffs,
            &theirs,
            self.solve,
            chance_n,
            self.iters,
            self.rm_plus,
        );
        clock.add(PHASE_SOLVE, t_solve);
        let value_before = solved.value;
        let mut oracle_used = 0usize;
        for _ in 0..if skip_rank { 0 } else { self.oracle_iters } {
            let t_or = clock.tick();
            let added = self.oracle_round(
                db,
                me,
                worlds,
                &mut mine,
                &mut theirs,
                &mut payoffs,
                leaf_net,
                &solved,
                chance_n,
                scorer,
                ctx,
            );
            clock.add(PHASE_ORACLE, t_or);
            if !added {
                break;
            }
            oracle_used += 1;
            let t_solve = clock.tick();
            solved = solve_payoffs(
                &payoffs,
                &theirs,
                self.solve,
                chance_n,
                self.iters,
                self.rm_plus,
            );
            clock.add(PHASE_SOLVE, t_solve);
        }
        pad_oracle_sources(&mut sources, mine.len());
        if self.mutate > 0 && self.solve == Solve::Pooled && !skip_rank {
            let t_mu = clock.tick();
            let v_before_mu = solved.value;
            self.mutate_round(
                db,
                me,
                worlds,
                &mut mine,
                &mut sources,
                &mut theirs,
                &mut payoffs,
                leaf_net,
                &solved,
                scorer,
                ctx,
            );
            clock.add(PHASE_MUTATE, t_mu);
            let t_solve = clock.tick();
            solved = solve_payoffs(
                &payoffs,
                &theirs,
                self.solve,
                chance_n,
                self.iters,
                self.rm_plus,
            );
            clock.add(PHASE_SOLVE, t_solve);
            self.last_mutate_delta = Some(solved.value - v_before_mu);
            self.last_mutate_mix = mutate_mix_mass(&sources, &solved.p);
        }
        if self.oppm > 0 {
            self.opp_model_resolve(
                db,
                me,
                worlds,
                &mut mine,
                &theirs,
                &mut payoffs,
                &mut sources,
                &mut solved,
                scorer,
                ctx,
            );
        }
        if self.top2 > 0 {
            self.top2_resolve(
                db,
                me,
                worlds,
                &mine,
                &theirs,
                &payoffs,
                &mut solved,
                scorer,
            );
        }
        let value_after = solved.value.clamp(0.0, 1.0);
        self.last_root_value = Some(value_after);
        self.last_root_mix = Some((mine.clone(), solved.p.clone()));
        self.record_cstats(&sources, &solved.p);
        let cols_log = theirs.iter().map(|c| c.len()).max().unwrap_or(0);

        let idx = pick_row(&mut self.rng, &solved.p, self.deterministic, self.purify);
        let chosen = mine[idx.min(mine.len() - 1)].clone();
        let q = solved.q;
        let t_prune = clock.tick();
        let pruned = match self.solve {
            Solve::PerWorld | Solve::PerHand => prune_plan(st, db, me, chosen, self.order, |pl| {
                expected_vs_q_per_world(
                    scorer,
                    ctx,
                    pl,
                    &theirs,
                    &expand_q(&q, worlds.len(), chance_n),
                )
            }),
            Solve::Pooled => {
                if let (true, Some(om)) = (self.omown, self.om.as_ref()) {
                    prune_plan(st, db, me, chosen, self.order, |pl| {
                        expected_vs_q_per_world(scorer, ctx, pl, &om.plans, &om.probs)
                    })
                } else if self.pruneq {
                    let q_al = pooled_q_aligned(&q[0], &theirs);
                    prune_plan(st, db, me, chosen, self.order, |pl| {
                        expected_vs_q_per_world(scorer, ctx, pl, &theirs, &q_al)
                    })
                } else {
                    let cols = theirs.iter().map(|c| c.len()).max().unwrap_or(1);
                    prune_plan(st, db, me, chosen, self.order, |pl| {
                        mean_row(&payoff_row(scorer, ctx, pl, &theirs, cols))
                    })
                }
            }
        };
        clock.add(PHASE_PRUNE, t_prune);
        self.record_phases(clock);
        log_decision(
            mine.len(),
            cols_log,
            oracle_used,
            self.oracle_iters,
            value_before,
            value_after,
            clock,
        );
        pruned
    }

    /// Predict each world's opponent from their view (they do not see our
    /// hand), then blend that prediction into every column.
    fn opp_model_resolve(
        &mut self,
        db: &CardDb,
        me: usize,
        worlds: &[State],
        mine: &mut Vec<Plan>,
        theirs: &[Vec<Plan>],
        payoffs: &mut Vec<Vec<Vec<f32>>>,
        sources: &mut Vec<CandSource>,
        solved: &mut Solved,
        scorer: &dyn PairScorer,
        ctx: &ScoreCtx<'_>,
    ) {
        let base = self.rng.next_u64();
        let pool = self.t2_pool.clone();
        let jobs: Vec<OppModelJob> = (0..worlds.len())
            .map(|w| OppModelJob {
                world: w,
                seed: base ^ ((w as u64) << 8),
            })
            .collect();
        let om_ctx = OppModelCtx {
            worlds,
            db,
            opp: 1 - me,
            loc_pool: &pool,
            weights: &self.weights,
            net: self.value.clone(),
            deck_info: self.deck_info,
            prior: self.prior.as_ref(),
            oppw: self.oppw,
            oppc: self.oppc,
        };
        let preds = scorer.predict_opp(&om_ctx, &jobs);
        self.last_om_ms = last_predict_ms();
        let mut plans = Vec::with_capacity(preds.len());
        let mut probs = Vec::with_capacity(preds.len());
        for p in preds {
            plans.push(p.plans);
            probs.push(p.probs);
        }
        let mut pp = fill_payoffs(scorer, ctx, mine, &plans);
        if self.omown {
            self.omown_own_rows(
                db, me, worlds, mine, theirs, payoffs, sources, &plans, &probs, &mut pp, scorer,
                ctx,
            );
        }
        let lam = self.oppm as f32 / 100.0;
        let mut a = pool_payoffs(payoffs);
        for (i, row) in a.iter_mut().enumerate() {
            let mut e = 0.0f32;
            for w in 0..worlds.len() {
                for (j, q) in probs[w].iter().enumerate() {
                    e += q * pp[w][i][j];
                }
            }
            e /= worlds.len() as f32;
            for x in row.iter_mut() {
                *x = (1.0 - lam) * *x + lam * e;
            }
        }
        let (p, q) = regret_matching(&a, self.iters);
        solved.value = mix_value(&a, &p, &q);
        solved.p = p;
        solved.q = vec![q];
        self.om = Some(OppModel {
            plans,
            probs,
            payoffs: pp,
        });
    }

    /// After the opponent-view prediction: own candidates scored against
    /// those predicted plays. Default is two rounds (neighbours of the best
    /// four, plus one greedy climb in round 0). `lean` widens this: four
    /// rounds, neighbours of the best six at twice `mutate_cap`, and in the
    /// first two rounds three more climbs on rotating `oracle_worlds` groups
    /// (one greedy, two at temperature 0.02). Neighbour sample then climbs —
    /// that rng order matches the prototype.
    fn omown_own_rows(
        &mut self,
        db: &CardDb,
        me: usize,
        worlds: &[State],
        mine: &mut Vec<Plan>,
        theirs: &[Vec<Plan>],
        payoffs: &mut [Vec<Vec<f32>>],
        sources: &mut Vec<CandSource>,
        plans: &[Vec<Plan>],
        probs: &[Vec<f32>],
        pp: &mut Vec<Vec<Vec<f32>>>,
        scorer: &dyn PairScorer,
        ctx: &ScoreCtx<'_>,
    ) {
        if worlds.is_empty() {
            return;
        }
        let mixw: Vec<Vec<(usize, f32)>> = probs
            .iter()
            .map(|p| p.iter().copied().enumerate().collect())
            .collect();
        let ids: Vec<usize> = (0..self.oracle_worlds.min(worlds.len()).max(1)).collect();
        let strong = self.lean_active();
        let nw = self.oracle_worlds.min(worlds.len()).max(1);
        let rounds = if strong { 4 } else { 2 };
        let top_n = if strong { 6 } else { 4 };
        let cap = if strong {
            2 * self.mutate_cap
        } else {
            self.mutate_cap
        };
        for round in 0..rounds {
            let ev = om_row_ev(pp, probs, mine.len());
            let top = top_k_indices(&ev, top_n);
            let bases: Vec<Plan> = top.iter().map(|&i| mine[i].clone()).collect();
            let mut cand =
                mutate_neighbour_pool(&worlds[0], db, me, &bases, mine, cap, &mut self.rng);
            if round == 0 {
                let br = climb_scored_batch(&worlds[0], db, me, &mut self.rng, None, |pls| {
                    score_us_vs_mix_many(scorer, ctx, &ids, pls, plans, &mixw)
                });
                if !mine.contains(&br) && !cand.contains(&br) {
                    cand.push(br);
                }
            }
            if strong && round < 2 {
                for c in 0..3usize {
                    let o = (1 + c + 3 * round) * nw % worlds.len();
                    let ids2: Vec<usize> = (0..nw).map(|k| (o + k) % worlds.len()).collect();
                    let temp = if c == 0 { None } else { Some(0.02) };
                    let br = climb_scored_batch(&worlds[0], db, me, &mut self.rng, temp, |pls| {
                        score_us_vs_mix_many(scorer, ctx, &ids2, pls, plans, &mixw)
                    });
                    if !mine.contains(&br) && !cand.contains(&br) {
                        cand.push(br);
                    }
                }
            }
            let sc = score_us_vs_mix_many(scorer, ctx, &ids, &cand, plans, &mixw);
            let mut v: Vec<(Plan, f32)> = cand.into_iter().zip(sc).collect();
            v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            v.truncate(16);
            let t: Vec<Plan> = v.into_iter().map(|x| x.0).collect();
            let full = expected_vs_q_per_world_many(scorer, ctx, &t, plans, probs);
            let mut v: Vec<(Plan, f32)> = t.into_iter().zip(full).collect();
            v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let k = self.top2.max(1);
            let ranked = top_k_indices(&ev, k);
            let bar = ranked.last().map(|&i| ev[i]).unwrap_or(0.0);
            let mut n = 0;
            for (pl, x) in v {
                if n >= 8 || x <= bar + 1e-3 {
                    break;
                }
                add_row(scorer, ctx, mine, theirs, payoffs, pl.clone());
                let mut tmp = Vec::new();
                add_row(scorer, ctx, &mut tmp, plans, pp, pl);
                if !sources.is_empty() {
                    sources.push(CandSource::Mutate);
                }
                n += 1;
            }
            if n == 0 {
                break;
            }
        }
    }

    fn top2_resolve(
        &mut self,
        db: &CardDb,
        me: usize,
        worlds: &[State],
        mine: &[Plan],
        theirs: &[Vec<Plan>],
        payoffs: &[Vec<Vec<f32>>],
        solved: &mut Solved,
        scorer: &dyn PairScorer,
    ) {
        let k = self.top2;
        let wn = self.top2w;
        let c = self.top2c;
        let sw = self.top2sw;
        let mix = self.top2mix;
        let a = pool_payoffs(payoffs);
        let (p, q) = (solved.p.clone(), solved.q[0].clone());
        let row_ev: Vec<f32> = a
            .iter()
            .map(|r| r.iter().zip(&q).map(|(x, y)| x * y).sum())
            .collect();
        let row_ev = match self.om.as_ref() {
            Some(om) if self.omown => {
                let l = self.oppm as f32 / 100.0;
                let e = om_row_ev(&om.payoffs, &om.probs, mine.len());
                row_ev
                    .iter()
                    .zip(e)
                    .map(|(r, e)| (1.0 - l) * r + l * e)
                    .collect()
            }
            _ => row_ev,
        };
        let col_ev: Vec<f32> = (0..q.len())
            .map(|j| (0..p.len()).map(|i| p[i] * a[i][j]).sum())
            .collect();
        let pick = |w: &[f32], ev: &dyn Fn(usize) -> f32| {
            let mut ix: Vec<usize> = (0..w.len()).collect();
            ix.sort_by(|&x, &y| {
                let (kx, ky) = (
                    if w[x] > 0.02 { w[x] } else { 0.0 },
                    if w[y] > 0.02 { w[y] } else { 0.0 },
                );
                ky.partial_cmp(&kx)
                    .unwrap()
                    .then(ev(y).partial_cmp(&ev(x)).unwrap())
                    .then(x.cmp(&y))
            });
            ix.truncate(k);
            ix
        };
        let rows = pick(&p, &|i| row_ev[i]);
        let cols = pick(&q, &|j| -col_ev[j]);
        if rows.len() < 2 {
            return;
        }
        let wn = wn.min(worlds.len()).max(1);
        let base = self.rng.next_u64();
        let om = self.om.take();
        let lam = if om.is_some() {
            self.oppm as f32 / 100.0
        } else {
            0.0
        };
        if self.lean_active() {
            if let Some(om_ref) = om.as_ref() {
                let v = self.race_rows(db, me, worlds, mine, &rows, om_ref, base, wn, scorer);
                let best = (0..rows.len())
                    .max_by(|&x, &y| v[x].partial_cmp(&v[y]).unwrap().then(y.cmp(&x)))
                    .unwrap();
                solved.value = v[best];
                solved.p = vec![0.0; p.len()];
                solved.p[rows[best]] = 1.0;
                self.om = om;
                return;
            }
        }
        let pool = self.t2_pool.clone();
        let mut sub = vec![vec![0.0f32; cols.len()]; rows.len()];
        let empty: Plan = Vec::new();
        let nc = cols.len();
        let mut jobs: Vec<LeafSearchJob<'_>> = Vec::new();
        let mut cells: Vec<(usize, usize, f32, bool)> = Vec::new();
        let mut omq: Vec<f32> = Vec::new();
        if let Some(om) = om.as_ref() {
            for w in 0..wn {
                for (ri, &i) in rows.iter().enumerate() {
                    for (j, tp) in om.plans[w].iter().enumerate() {
                        if om.probs[w][j] < 0.08 {
                            continue;
                        }
                        let leaf =
                            crate::bot::score::resolve_leaf_state(&worlds[w], db, me, &mine[i], tp);
                        let terminal = leaf.phase != Phase::Plan;
                        cells.push((ri, nc + j, om.payoffs[w][i][j], terminal));
                        omq.push(om.probs[w][j]);
                        if terminal {
                            continue;
                        }
                        for seat in 0..2 {
                            jobs.push(LeafSearchJob {
                                world: w,
                                mine: &mine[i],
                                theirs: tp,
                                seat,
                                seed: base ^ ((w as u64) << 8 | seat as u64),
                            });
                        }
                    }
                }
            }
        }
        let rank_wn = if lam >= 1.0 { 0 } else { wn };
        for w in 0..rank_wn {
            for (ri, &i) in rows.iter().enumerate() {
                for (cj, &j) in cols.iter().enumerate() {
                    let tj = theirs[w].len().saturating_sub(1).min(j);
                    let old = payoffs[w][i][tj];
                    let tp = theirs[w].get(tj).unwrap_or(&empty);
                    let leaf =
                        crate::bot::score::resolve_leaf_state(&worlds[w], db, me, &mine[i], tp);
                    let terminal = leaf.phase != Phase::Plan;
                    cells.push((ri, cj, old, terminal));
                    if terminal {
                        continue;
                    }
                    for seat in 0..2 {
                        jobs.push(LeafSearchJob {
                            world: w,
                            mine: &mine[i],
                            theirs: tp,
                            seat,
                            seed: base ^ ((w as u64) << 8 | seat as u64),
                        });
                    }
                }
            }
        }
        let vals = if jobs.is_empty() {
            Vec::new()
        } else {
            let lctx = LeafSearchCtx {
                worlds,
                db,
                me,
                loc_pool: &pool,
                weights: &self.weights,
                net: self.value.clone(),
                deck_info: self.deck_info,
                prior: self.prior.as_ref(),
                roll: self.roll,
                rollm: self.rollm,
                subo: self.subo,
                sub_worlds: sw,
                sub_cands: c,
            };
            scorer.score_leaves(&lctx, &jobs)
        };
        drop(jobs);
        let mut ji = 0usize;
        let mut oi = 0usize;
        let mut omr = vec![0.0f32; rows.len()];
        for (ri, cj, old, terminal) in cells {
            let v2 = if terminal {
                old
            } else {
                let v = [vals[ji], vals[ji + 1]];
                ji += 2;
                0.5 * (v[me] + 1.0 - v[1 - me])
            };
            if cj >= nc {
                omr[ri] += omq[oi] * mix * (v2 - old) / wn as f32;
                oi += 1;
                continue;
            }
            sub[ri][cj] += mix * (v2 - old) / wn as f32;
        }
        for (ri, &i) in rows.iter().enumerate() {
            for (cj, &j) in cols.iter().enumerate() {
                sub[ri][cj] += a[i][j];
            }
        }
        if let Some(om) = om.as_ref() {
            for (ri, &i) in rows.iter().enumerate() {
                let mut e = 0.0f32;
                for w in 0..worlds.len() {
                    e += om.probs[w]
                        .iter()
                        .enumerate()
                        .map(|(j, q)| q * om.payoffs[w][i][j])
                        .sum::<f32>();
                }
                e = e / worlds.len() as f32 + omr[ri];
                for x in sub[ri].iter_mut() {
                    *x = (1.0 - lam) * *x + lam * e;
                }
            }
        }
        let (sp, sq) = regret_matching(&sub, self.iters);
        solved.value = mix_value(&sub, &sp, &sq);
        solved.p = vec![0.0; p.len()];
        for (ri, &i) in rows.iter().enumerate() {
            solved.p[i] = sp[ri];
        }
        let mut nq = vec![0.0; q.len()];
        for (cj, &j) in cols.iter().enumerate() {
            nq[j] = sq[cj];
        }
        solved.q[0] = nq;
        self.om = om;
    }

    fn oracle_round(
        &mut self,
        db: &CardDb,
        me: usize,
        worlds: &[State],
        mine: &mut Vec<Plan>,
        theirs: &mut [Vec<Plan>],
        payoffs: &mut [Vec<Vec<f32>>],
        leaf_net: Option<&ValueNet>,
        solved: &Solved,
        chance_n: usize,
        scorer: &dyn PairScorer,
        ctx: &ScoreCtx<'_>,
    ) -> bool {
        let mut added = false;
        let n_oracle_w = self.oracle_worlds.min(worlds.len()).max(1);
        let world_ids: Vec<usize> = (0..n_oracle_w).collect();
        let support = self.oracle_support.max(1);
        let chance_n = chance_n.max(1);

        let us_topk: Vec<Vec<(usize, f32)>> = match self.solve {
            Solve::Pooled => {
                let mix = top_support(&solved.q[0], support);
                worlds
                    .iter()
                    .enumerate()
                    .map(|(w, _)| pad_mix(&mix, theirs[w].len()))
                    .collect()
            }
            Solve::PerWorld => solved.q.iter().map(|qw| top_support(qw, support)).collect(),
            Solve::PerHand => {
                let mixes: Vec<Vec<(usize, f32)>> =
                    solved.q.iter().map(|qw| top_support(qw, support)).collect();
                (0..worlds.len())
                    .map(|w| mixes[w / chance_n].clone())
                    .collect()
            }
        };
        let weights = &self.weights;
        let br_us = {
            let theirs_r = &*theirs;
            let mix_r = &us_topk;
            let ids_r = &world_ids;
            climb_scored_batch(&worlds[0], db, me, &mut self.rng, None, |pls| {
                score_us_vs_mix_many(scorer, ctx, ids_r, pls, theirs_r, mix_r)
            })
        };
        let mut sat_scorer = PassScore::new(&worlds[0], db, weights, leaf_net, self.sat);
        let br_us = prune_plan(&worlds[0], db, me, br_us, self.order, |pl| {
            sat_scorer.score(me, pl)
        });
        let q_for_score = match self.solve {
            Solve::Pooled => solved.q_aligned(theirs),
            _ => expand_q(&solved.q, worlds.len(), chance_n),
        };
        let br_us_v = expected_vs_q_per_world(scorer, ctx, &br_us, theirs, &q_for_score);
        if br_us_v - solved.value > 1e-3 && !mine.iter().any(|p| p == &br_us) {
            add_row(scorer, ctx, mine, theirs, payoffs, br_us);
            added = true;
        }

        let our_topk = top_support(&solved.p, support);
        match self.solve {
            Solve::PerHand => {
                let n_hands = worlds.len() / chance_n;
                for h in 0..n_hands {
                    let base = h * chance_n;
                    let ids: Vec<usize> = (base..base + chance_n).collect();
                    let mut world_val = 0.0f32;
                    for c in 0..chance_n {
                        world_val += world_value(&payoffs[base + c], &solved.p, &solved.q[h]);
                    }
                    world_val /= chance_n as f32;
                    let opp_v = 1.0 - world_val;
                    let br = {
                        let mine_r = &*mine;
                        let mix_r = &our_topk;
                        let ids_r = &ids;
                        climb_scored_batch(&worlds[base], db, 1 - me, &mut self.rng, None, |pls| {
                            score_opp_vs_mix_avg_many(scorer, ctx, ids_r, pls, mine_r, mix_r)
                        })
                    };
                    let br_v = score_opp_vs_mix_avg(scorer, ctx, &ids, &br, mine, &our_topk);
                    if br_v - opp_v > 1e-3
                        && !theirs[base].iter().any(|p| p == &br)
                        && validate(&worlds[base], db, 1 - me, &br).is_ok()
                    {
                        for c in 0..chance_n {
                            if validate(&worlds[base + c], db, 1 - me, &br).is_ok()
                                && !theirs[base + c].iter().any(|p| p == &br)
                            {
                                add_col(
                                    scorer,
                                    ctx,
                                    base + c,
                                    mine,
                                    &mut theirs[base + c],
                                    &mut payoffs[base + c],
                                    br.clone(),
                                );
                            }
                        }
                        added = true;
                    }
                }
            }
            Solve::PerWorld => {
                for w in 0..worlds.len() {
                    let world_val = world_value(&payoffs[w], &solved.p, &solved.q[w]);
                    let opp_v = 1.0 - world_val;
                    let br = {
                        let world = &worlds[w];
                        let mine_r = &*mine;
                        let mix_r = &our_topk;
                        climb_scored_batch(world, db, 1 - me, &mut self.rng, None, |pls| {
                            score_opp_vs_mix_many(scorer, ctx, w, pls, mine_r, mix_r)
                        })
                    };
                    let br_v = score_opp_vs_mix(scorer, ctx, w, &br, mine, &our_topk);
                    if br_v - opp_v > 1e-3
                        && !theirs[w].iter().any(|p| p == &br)
                        && validate(&worlds[w], db, 1 - me, &br).is_ok()
                    {
                        add_col(scorer, ctx, w, mine, &mut theirs[w], &mut payoffs[w], br);
                        added = true;
                    }
                }
            }
            Solve::Pooled => {
                let br = {
                    let world = &worlds[0];
                    let mine_r = &*mine;
                    let mix_r = &our_topk;
                    climb_scored_batch(world, db, 1 - me, &mut self.rng, None, |pls| {
                        score_opp_vs_mix_many(scorer, ctx, 0, pls, mine_r, mix_r)
                    })
                };
                let br_v = score_opp_vs_mix(scorer, ctx, 0, &br, mine, &our_topk);
                let opp_v = 1.0 - solved.value;
                if br_v - opp_v > 1e-3 {
                    for w in 0..worlds.len() {
                        if !theirs[w].iter().any(|p| p == &br)
                            && validate(&worlds[w], db, 1 - me, &br).is_ok()
                        {
                            add_col(
                                scorer,
                                ctx,
                                w,
                                mine,
                                &mut theirs[w],
                                &mut payoffs[w],
                                br.clone(),
                            );
                            added = true;
                        }
                    }
                }
            }
        }
        added
    }

    fn record_cstats(&mut self, sources: &[CandSource], mix: &[f32]) {
        if self.cstats {
            self.cstats_accum.record(sources, mix);
        }
    }

    /// One neighbourhood pass around the solved mix. Pooled columns are
    /// aligned the same way as [`Self::oracle_round`]: a new opponent plan is
    /// `add_col`'d onto every world where it is legal and not already present.
    /// Our rows are shared across worlds (generated on `worlds[0]`).
    fn mutate_round(
        &mut self,
        db: &CardDb,
        me: usize,
        worlds: &[State],
        mine: &mut Vec<Plan>,
        sources: &mut Vec<CandSource>,
        theirs: &mut [Vec<Plan>],
        payoffs: &mut [Vec<Vec<f32>>],
        leaf_net: Option<&ValueNet>,
        solved: &Solved,
        scorer: &dyn PairScorer,
        ctx: &ScoreCtx<'_>,
    ) {
        let k = self.mutate;
        if k == 0 || worlds.is_empty() {
            return;
        }
        let support = self.mutate_support.max(1);
        let cap = self.mutate_cap;
        let n_screen_w = self.oracle_worlds.min(worlds.len()).max(1);
        let screen_ids: Vec<usize> = (0..n_screen_w).collect();
        let _ = leaf_net;
        let q_al = solved.q_aligned(theirs);

        let bases: Vec<Plan> = top_k_indices(&solved.p, support)
            .into_iter()
            .filter_map(|i| mine.get(i).cloned())
            .collect();
        let neigh = mutate_neighbour_pool(&worlds[0], db, me, &bases, mine, cap, &mut self.rng);
        // Screen vs top support of the pooled q, padded onto each world's
        // own columns — same alignment as `oracle_round` under Solve::Pooled.
        let us_screen: Vec<Vec<(usize, f32)>> = {
            let mix = top_support(
                solved.q.first().map(|x| x.as_slice()).unwrap_or(&[]),
                support,
            );
            worlds
                .iter()
                .enumerate()
                .map(|(w, _)| pad_mix(&mix, theirs[w].len()))
                .collect()
        };
        let screen_scores =
            score_us_vs_mix_many(scorer, ctx, &screen_ids, &neigh, theirs, &us_screen);
        let mut screened: Vec<(Plan, f32)> = neigh.into_iter().zip(screen_scores).collect();
        screened.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let take = (2 * k).min(screened.len());
        let top: Vec<Plan> = screened.drain(..take).map(|(pl, _)| pl).collect();
        let full_scores = expected_vs_q_per_world_many(scorer, ctx, &top, theirs, &q_al);
        let mut rescored: Vec<(Plan, f32)> = top.into_iter().zip(full_scores).collect();
        rescored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut added_rows = 0usize;
        for (pl, s) in rescored {
            if added_rows >= k {
                break;
            }
            if s - solved.value > 1e-3 && !mine.iter().any(|p| p == &pl) {
                add_row(scorer, ctx, mine, theirs, payoffs, pl);
                if !sources.is_empty() {
                    sources.push(CandSource::Mutate);
                }
                added_rows += 1;
            }
        }
        self.last_mutate_rows = added_rows;

        let k_opp = self.mutate_opp.unwrap_or(k);
        if k_opp == 0 {
            return;
        }

        let our_topk = top_support(&solved.p, support);
        let full_p: Vec<(usize, f32)> = solved
            .p
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, w)| *w > 0.0)
            .collect();
        let opp_v = 1.0 - solved.value;
        let mut opp_pool: Vec<Plan> = Vec::new();
        let mut opp_seen: std::collections::HashSet<Plan> = std::collections::HashSet::new();
        for w in 0..worlds.len() {
            let bases: Vec<Plan> = top_k_indices(&q_al[w], support)
                .into_iter()
                .filter_map(|j| theirs[w].get(j).cloned())
                .collect();
            let local = mutate_neighbour_pool(
                &worlds[w],
                db,
                1 - me,
                &bases,
                &theirs[w],
                cap,
                &mut self.rng,
            );
            for pl in local {
                if opp_seen.insert(pl.clone()) {
                    opp_pool.push(pl);
                }
            }
        }
        let opp_pool = crate::bot::mutate::sample_cap(opp_pool, cap, &mut self.rng);
        let opp_screen_scores =
            score_opp_legal_avg_many(scorer, ctx, &screen_ids, &opp_pool, mine, &our_topk);
        let mut opp_screened: Vec<(Plan, f32)> =
            opp_pool.into_iter().zip(opp_screen_scores).collect();
        opp_screened.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let take = (2 * k_opp).min(opp_screened.len());
        let opp_top: Vec<Plan> = opp_screened.drain(..take).map(|(pl, _)| pl).collect();
        let all: Vec<usize> = (0..worlds.len()).collect();
        let opp_full_scores = score_opp_legal_avg_many(scorer, ctx, &all, &opp_top, mine, &full_p);
        let mut opp_full: Vec<(Plan, f32)> = opp_top.into_iter().zip(opp_full_scores).collect();
        opp_full.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut added_cols = 0usize;
        for (br, s) in opp_full {
            if added_cols >= k_opp {
                break;
            }
            if s - opp_v <= 1e-3 {
                continue;
            }
            let mut did = false;
            for w in 0..worlds.len() {
                if !theirs[w].iter().any(|p| p == &br)
                    && validate(&worlds[w], db, 1 - me, &br).is_ok()
                {
                    add_col(
                        scorer,
                        ctx,
                        w,
                        mine,
                        &mut theirs[w],
                        &mut payoffs[w],
                        br.clone(),
                    );
                    did = true;
                }
            }
            if did {
                added_cols += 1;
            }
        }
        self.last_mutate_cols = added_cols;
    }
}

fn om_row_ev(pp: &[Vec<Vec<f32>>], probs: &[Vec<f32>], n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            pp.iter()
                .zip(probs)
                .map(|(w, q)| w[i].iter().zip(q).map(|(a, b)| a * b).sum::<f32>())
                .sum::<f32>()
                / pp.len() as f32
        })
        .collect()
}

fn mutate_mix_mass(sources: &[CandSource], mix: &[f32]) -> f32 {
    if sources.is_empty() {
        return 0.0;
    }
    mix.iter()
        .enumerate()
        .filter(|(i, _)| sources.get(*i) == Some(&CandSource::Mutate))
        .map(|(_, p)| *p)
        .sum()
}

fn opp_legal_worlds(ctx: &ScoreCtx<'_>, world_ids: &[usize], opp_plan: &Plan) -> Vec<usize> {
    let mut ids: Vec<usize> = Vec::new();
    for &w in world_ids {
        if w >= ctx.worlds.len() {
            continue;
        }
        if validate(&ctx.worlds[w], ctx.db, 1 - ctx.me, opp_plan).is_err() {
            continue;
        }
        ids.push(w);
    }
    if ids.is_empty() {
        // Plan is illegal on the cheap screen worlds (e.g. only legal later).
        // Fall back to any world so per-world neighbours are not dropped.
        for (w, world) in ctx.worlds.iter().enumerate() {
            if validate(world, ctx.db, 1 - ctx.me, opp_plan).is_ok() {
                ids.push(w);
            }
        }
    }
    ids
}

fn score_opp_legal_avg_many(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    world_ids: &[usize],
    plans: &[Plan],
    mine: &[Plan],
    mix: &[(usize, f32)],
) -> Vec<f32> {
    if plans.is_empty() {
        return Vec::new();
    }
    let mut jobs = Vec::new();
    let mut ps = Vec::new();
    let mut per_plan: Vec<Vec<usize>> = Vec::with_capacity(plans.len());
    for pl in plans {
        let ids = opp_legal_worlds(ctx, world_ids, pl);
        let mut world_ns = Vec::with_capacity(ids.len());
        for &w in &ids {
            let start = jobs.len();
            for &(i, p) in mix {
                if i >= mine.len() {
                    continue;
                }
                jobs.push(ScoreJob {
                    world: w,
                    mine: &mine[i],
                    theirs: pl,
                });
                ps.push(p);
            }
            world_ns.push(jobs.len() - start);
        }
        per_plan.push(world_ns);
    }
    let scores = scorer.score_pairs(ctx, &jobs);
    let mut idx = 0;
    let mut out = Vec::with_capacity(plans.len());
    for world_ns in per_plan {
        if world_ns.is_empty() {
            out.push(f32::NEG_INFINITY);
            continue;
        }
        let n_w = world_ns.len() as f32;
        let mut sum = 0.0f32;
        for n in world_ns {
            let mut u = 0.0f32;
            for _ in 0..n {
                u += ps[idx] * (1.0 - scores[idx]);
                idx += 1;
            }
            sum += u;
        }
        out.push(sum / n_w);
    }
    out
}

struct Solved {
    p: Vec<f32>,
    /// Per-world column mixes. Pooled mode stores one mix in `q[0]` over padded columns.
    q: Vec<Vec<f32>>,
    value: f32,
}

impl Solved {
    fn q_aligned(&self, theirs: &[Vec<Plan>]) -> Vec<Vec<f32>> {
        if self.q.len() == theirs.len() {
            return self.q.clone();
        }
        pooled_q_aligned(self.q.first().map(|x| x.as_slice()).unwrap_or(&[]), theirs)
    }
}

/// Expand a pooled (padded) column mix onto each world's own columns by
/// summing weights that collapse onto the same plan index. Matches
/// [`pool_payoffs`] / [`payoff_row`]: `j` maps to `min(j, n_cols-1)`.
fn pooled_q_aligned(q0: &[f32], theirs: &[Vec<Plan>]) -> Vec<Vec<f32>> {
    theirs
        .iter()
        .map(|cols| {
            let m = cols.len().max(1);
            let mut out = vec![0.0f32; m];
            for (j, w) in q0.iter().enumerate() {
                let tj = cols.len().saturating_sub(1).min(j);
                out[tj] += *w;
            }
            normalize(out)
        })
        .collect()
}

fn solve_payoffs(
    payoffs: &[Vec<Vec<f32>>],
    theirs: &[Vec<Plan>],
    solve: Solve,
    chance_n: usize,
    iters: usize,
    rm_plus: bool,
) -> Solved {
    let _ = theirs;
    match solve {
        Solve::Pooled => {
            let a = pool_payoffs(payoffs);
            let (p, q) = if rm_plus {
                regret_matching_plus(&a, iters)
            } else {
                regret_matching(&a, iters)
            };
            let value = mix_value(&a, &p, &q);
            Solved {
                p,
                q: vec![q],
                value,
            }
        }
        Solve::PerWorld => {
            let (p, q) = if rm_plus {
                regret_matching_per_world_plus(payoffs, iters)
            } else {
                regret_matching_per_world(payoffs, iters)
            };
            let value = mix_value_per_world(payoffs, &p, &q);
            Solved { p, q, value }
        }
        Solve::PerHand => {
            let avg = average_chance_payoffs(payoffs, chance_n);
            let (p, q) = if rm_plus {
                regret_matching_per_world_plus(&avg, iters)
            } else {
                regret_matching_per_world(&avg, iters)
            };
            let value = mix_value_per_world(&avg, &p, &q);
            Solved { p, q, value }
        }
    }
}

fn average_chance_payoffs(payoffs: &[Vec<Vec<f32>>], chance: usize) -> Vec<Vec<Vec<f32>>> {
    let chance = chance.max(1);
    if chance == 1 || payoffs.is_empty() {
        return payoffs.to_vec();
    }
    let hands = payoffs.len() / chance;
    let rows = payoffs[0].len();
    let mut out = Vec::with_capacity(hands);
    for h in 0..hands {
        let cols = payoffs[h * chance].first().map(|r| r.len()).unwrap_or(0);
        let mut mat = vec![vec![0.0f32; cols]; rows];
        let inv = 1.0 / chance as f32;
        for c in 0..chance {
            let w = &payoffs[h * chance + c];
            for i in 0..rows {
                for j in 0..cols.min(w[i].len()) {
                    mat[i][j] += w[i][j] * inv;
                }
            }
        }
        out.push(mat);
    }
    out
}

fn expand_q(q: &[Vec<f32>], n_worlds: usize, chance: usize) -> Vec<Vec<f32>> {
    let chance = chance.max(1);
    if q.len() == n_worlds {
        return q.to_vec();
    }
    if chance > 1 && q.len() * chance == n_worlds {
        return (0..n_worlds).map(|w| q[w / chance].clone()).collect();
    }
    q.to_vec()
}

fn score_opp_vs_mix_avg(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    world_ids: &[usize],
    opp_plan: &Plan,
    mine: &[Plan],
    mix: &[(usize, f32)],
) -> f32 {
    score_opp_vs_mix_avg_many(
        scorer,
        ctx,
        world_ids,
        std::slice::from_ref(opp_plan),
        mine,
        mix,
    )
    .into_iter()
    .next()
    .unwrap_or(0.0)
}

fn score_opp_vs_mix_avg_many(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    world_ids: &[usize],
    plans: &[Plan],
    mine: &[Plan],
    mix: &[(usize, f32)],
) -> Vec<f32> {
    if plans.is_empty() {
        return Vec::new();
    }
    if world_ids.is_empty() {
        return vec![0.0; plans.len()];
    }
    score_opp_vs_mix_worlds_many(scorer, ctx, world_ids, plans, mine, mix)
}

fn fill_payoffs(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    mine: &[Plan],
    theirs: &[Vec<Plan>],
) -> Vec<Vec<Vec<f32>>> {
    let mut jobs = Vec::new();
    for (w, _) in ctx.worlds.iter().enumerate() {
        for mi in mine {
            for th in &theirs[w] {
                jobs.push(ScoreJob {
                    world: w,
                    mine: mi,
                    theirs: th,
                });
            }
        }
    }
    let scores = scorer.score_pairs(ctx, &jobs);
    let mut it = scores.into_iter();
    ctx.worlds
        .iter()
        .enumerate()
        .map(|(w, _)| {
            mine.iter()
                .map(|_| {
                    theirs[w]
                        .iter()
                        .map(|_| it.next().expect("fill_payoffs score"))
                        .collect()
                })
                .collect()
        })
        .collect()
}

fn add_row(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    mine: &mut Vec<Plan>,
    theirs: &[Vec<Plan>],
    payoffs: &mut [Vec<Vec<f32>>],
    plan: Plan,
) {
    let mut jobs = Vec::new();
    for (w, _) in ctx.worlds.iter().enumerate() {
        for th in &theirs[w] {
            jobs.push(ScoreJob {
                world: w,
                mine: &plan,
                theirs: th,
            });
        }
    }
    let scores = scorer.score_pairs(ctx, &jobs);
    drop(jobs);
    let mut it = scores.into_iter();
    for (w, _) in ctx.worlds.iter().enumerate() {
        let row: Vec<f32> = theirs[w]
            .iter()
            .map(|_| it.next().expect("add_row score"))
            .collect();
        payoffs[w].push(row);
    }
    mine.push(plan);
}

fn add_col(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    w: usize,
    mine: &[Plan],
    theirs_w: &mut Vec<Plan>,
    payoffs_w: &mut [Vec<f32>],
    plan: Plan,
) {
    let jobs: Vec<ScoreJob<'_>> = mine
        .iter()
        .map(|mi| ScoreJob {
            world: w,
            mine: mi,
            theirs: &plan,
        })
        .collect();
    let scores = scorer.score_pairs(ctx, &jobs);
    drop(jobs);
    for (i, v) in scores.into_iter().enumerate() {
        payoffs_w[i].push(v);
    }
    theirs_w.push(plan);
}

fn pool_payoffs(payoffs: &[Vec<Vec<f32>>]) -> Vec<Vec<f32>> {
    let rows = payoffs.first().map(|w| w.len()).unwrap_or(0);
    let cols = payoffs
        .iter()
        .map(|w| w.first().map(|r| r.len()).unwrap_or(0))
        .max()
        .unwrap_or(0);
    let nw = payoffs.len().max(1) as f32;
    let mut a = vec![vec![0.0f32; cols]; rows];
    for i in 0..rows {
        for j in 0..cols {
            let mut sum = 0.0f32;
            for w in payoffs {
                if w[i].is_empty() {
                    continue;
                }
                let tj = w[i].len().saturating_sub(1).min(j);
                sum += w[i][tj];
            }
            a[i][j] = sum / nw;
        }
    }
    a
}

fn concat_world_rows(payoffs: &[Vec<Vec<f32>>]) -> Vec<Vec<f32>> {
    let rows = payoffs.first().map(|w| w.len()).unwrap_or(0);
    let mut out = vec![Vec::new(); rows];
    for w in payoffs {
        for i in 0..rows {
            out[i].extend_from_slice(&w[i]);
        }
    }
    out
}

#[allow(dead_code)]
fn score_us_vs_mix(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    world_ids: &[usize],
    plan: &Plan,
    theirs: &[Vec<Plan>],
    mix: &[Vec<(usize, f32)>],
) -> f32 {
    score_us_vs_mix_many(
        scorer,
        ctx,
        world_ids,
        std::slice::from_ref(plan),
        theirs,
        mix,
    )
    .into_iter()
    .next()
    .unwrap_or(0.0)
}

fn score_us_vs_mix_many(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    world_ids: &[usize],
    plans: &[Plan],
    theirs: &[Vec<Plan>],
    mix: &[Vec<(usize, f32)>],
) -> Vec<f32> {
    if plans.is_empty() {
        return Vec::new();
    }
    if world_ids.is_empty() {
        return vec![0.0; plans.len()];
    }
    let mut jobs = Vec::new();
    let mut qs = Vec::new();
    let mut per_plan: Vec<Vec<usize>> = Vec::with_capacity(plans.len());
    for plan in plans {
        let mut world_ns = Vec::with_capacity(world_ids.len());
        for &w in world_ids {
            let start = jobs.len();
            if w < mix.len() && w < theirs.len() {
                for &(j, q) in &mix[w] {
                    if j >= theirs[w].len() {
                        continue;
                    }
                    jobs.push(ScoreJob {
                        world: w,
                        mine: plan,
                        theirs: &theirs[w][j],
                    });
                    qs.push(q);
                }
            }
            world_ns.push(jobs.len() - start);
        }
        per_plan.push(world_ns);
    }
    let scores = scorer.score_pairs(ctx, &jobs);
    let mut idx = 0;
    let nw = world_ids.len() as f32;
    let mut out = Vec::with_capacity(plans.len());
    for world_ns in per_plan {
        let mut sum = 0.0f32;
        for n in world_ns {
            let mut u = 0.0f32;
            for _ in 0..n {
                u += qs[idx] * scores[idx];
                idx += 1;
            }
            sum += u;
        }
        out.push(sum / nw);
    }
    out
}

fn score_opp_vs_mix(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    w: usize,
    opp_plan: &Plan,
    mine: &[Plan],
    mix: &[(usize, f32)],
) -> f32 {
    score_opp_vs_mix_many(scorer, ctx, w, std::slice::from_ref(opp_plan), mine, mix)
        .into_iter()
        .next()
        .unwrap_or(0.0)
}

fn score_opp_vs_mix_many(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    w: usize,
    plans: &[Plan],
    mine: &[Plan],
    mix: &[(usize, f32)],
) -> Vec<f32> {
    score_opp_vs_mix_worlds_many(scorer, ctx, &[w], plans, mine, mix)
}

fn score_opp_vs_mix_worlds_many(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    world_ids: &[usize],
    plans: &[Plan],
    mine: &[Plan],
    mix: &[(usize, f32)],
) -> Vec<f32> {
    if plans.is_empty() {
        return Vec::new();
    }
    if world_ids.is_empty() {
        return vec![0.0; plans.len()];
    }
    let mut jobs = Vec::new();
    let mut ps = Vec::new();
    let mut per_plan: Vec<Vec<usize>> = Vec::with_capacity(plans.len());
    for pl in plans {
        let mut world_ns = Vec::with_capacity(world_ids.len());
        for &w in world_ids {
            let start = jobs.len();
            for &(i, p) in mix {
                if i >= mine.len() {
                    continue;
                }
                jobs.push(ScoreJob {
                    world: w,
                    mine: &mine[i],
                    theirs: pl,
                });
                ps.push(p);
            }
            world_ns.push(jobs.len() - start);
        }
        per_plan.push(world_ns);
    }
    let scores = scorer.score_pairs(ctx, &jobs);
    let mut idx = 0;
    let nw = world_ids.len() as f32;
    let mut out = Vec::with_capacity(plans.len());
    for world_ns in per_plan {
        let mut sum = 0.0f32;
        for n in world_ns {
            let mut u = 0.0f32;
            for _ in 0..n {
                u += ps[idx] * (1.0 - scores[idx]);
                idx += 1;
            }
            sum += u;
        }
        out.push(sum / nw);
    }
    out
}

fn expected_vs_q_per_world(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    plan: &Plan,
    theirs: &[Vec<Plan>],
    q: &[Vec<f32>],
) -> f32 {
    expected_vs_q_per_world_many(scorer, ctx, std::slice::from_ref(plan), theirs, q)
        .into_iter()
        .next()
        .unwrap_or(0.0)
}

fn expected_vs_q_per_world_many(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    plans: &[Plan],
    theirs: &[Vec<Plan>],
    q: &[Vec<f32>],
) -> Vec<f32> {
    if plans.is_empty() {
        return Vec::new();
    }
    if ctx.worlds.is_empty() {
        return vec![0.0; plans.len()];
    }
    let mut jobs = Vec::new();
    let mut wjs = Vec::new();
    let mut per_plan: Vec<Vec<usize>> = Vec::with_capacity(plans.len());
    for plan in plans {
        let mut world_ns = Vec::with_capacity(ctx.worlds.len());
        for (w, _) in ctx.worlds.iter().enumerate() {
            let qw = if w < q.len() { &q[w] } else { &q[0] };
            let start = jobs.len();
            if w < theirs.len() {
                for (j, their) in theirs[w].iter().enumerate() {
                    let wj = qw.get(j).copied().unwrap_or(0.0);
                    jobs.push(ScoreJob {
                        world: w,
                        mine: plan,
                        theirs: their,
                    });
                    wjs.push(wj);
                }
            }
            world_ns.push(jobs.len() - start);
        }
        per_plan.push(world_ns);
    }
    let scores = scorer.score_pairs(ctx, &jobs);
    let mut idx = 0;
    let nw = ctx.worlds.len() as f32;
    let mut out = Vec::with_capacity(plans.len());
    for world_ns in per_plan {
        let mut sum = 0.0f32;
        for n in world_ns {
            let mut u = 0.0f32;
            for _ in 0..n {
                u += wjs[idx] * scores[idx];
                idx += 1;
            }
            sum += u;
        }
        out.push(sum / nw);
    }
    out
}

fn top_support(weights: &[f32], k: usize) -> Vec<(usize, f32)> {
    if weights.is_empty() {
        return Vec::new();
    }
    let k = k.max(1).min(weights.len());
    let mut idx: Vec<usize> = (0..weights.len()).collect();
    idx.sort_by(|&i, &j| {
        weights[j]
            .partial_cmp(&weights[i])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(i.cmp(&j))
    });
    idx.truncate(k);
    let mut out: Vec<(usize, f32)> = idx.into_iter().map(|i| (i, weights[i].max(0.0))).collect();
    let s: f32 = out.iter().map(|(_, w)| *w).sum();
    if s <= 0.0 || !s.is_finite() {
        let u = 1.0 / out.len() as f32;
        for x in &mut out {
            x.1 = u;
        }
    } else {
        for x in &mut out {
            x.1 /= s;
        }
    }
    out
}

fn pad_mix(mix: &[(usize, f32)], n_cols: usize) -> Vec<(usize, f32)> {
    if n_cols == 0 {
        return Vec::new();
    }
    let mut collapsed = vec![0.0f32; n_cols];
    for &(j, w) in mix {
        let tj = n_cols.saturating_sub(1).min(j);
        collapsed[tj] += w;
    }
    collapsed
        .into_iter()
        .enumerate()
        .filter(|(_, w)| *w > 0.0)
        .collect()
}

fn world_value(a: &[Vec<f32>], p: &[f32], q: &[f32]) -> f32 {
    mix_value(a, p, q)
}

fn payoff_me_leaf(
    world: &State,
    db: &CardDb,
    me: usize,
    mine: &Plan,
    their: &Plan,
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) -> (State, f32) {
    bump_resolve();
    if me == 0 {
        resolve_leaf(world, db, me, [mine, their], weights, leaf_net)
    } else {
        resolve_leaf(world, db, me, [their, mine], weights, leaf_net)
    }
}

fn leaf_is_terminal(st: &State) -> bool {
    st.outcome.is_some()
        || st.players[0].destroyed >= BARRIERS_TO_LOSE
        || st.players[1].destroyed >= BARRIERS_TO_LOSE
}

/// Top-K indices by weight descending; ties keep the lower index.
fn top_k_indices(weights: &[f32], k: usize) -> Vec<usize> {
    if weights.is_empty() || k == 0 {
        return Vec::new();
    }
    let k = k.min(weights.len());
    let mut idx: Vec<usize> = (0..weights.len()).collect();
    idx.sort_by(|&i, &j| {
        weights[j]
            .partial_cmp(&weights[i])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(i.cmp(&j))
    });
    idx.truncate(k);
    idx
}

fn fill_payoffs_and_leaves(
    worlds: &[State],
    db: &CardDb,
    me: usize,
    mine: &[Plan],
    theirs: &[Vec<Plan>],
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) -> (Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<State>>>) {
    let rows = mine.len();
    let cols = theirs.iter().map(|c| c.len()).max().unwrap_or(1);
    let mut payoffs = Vec::with_capacity(worlds.len());
    let mut leaves = Vec::with_capacity(worlds.len());
    for (w, world) in worlds.iter().enumerate() {
        let n_their = theirs[w].len();
        let mut wpay = vec![vec![0.0f32; cols]; rows];
        let mut wleaf: Vec<Vec<State>> = (0..rows).map(|_| Vec::with_capacity(cols)).collect();
        for i in 0..rows {
            if n_their == 0 {
                continue;
            }
            for j in 0..n_their {
                let (leaf, v) =
                    payoff_me_leaf(world, db, me, &mine[i], &theirs[w][j], weights, leaf_net);
                wpay[i][j] = v;
                wleaf[i].push(leaf);
            }
            for j in n_their..cols {
                wpay[i][j] = wpay[i][n_their - 1];
                let pad = wleaf[i][n_their - 1].clone();
                wleaf[i].push(pad);
            }
        }
        payoffs.push(wpay);
        leaves.push(wleaf);
    }
    (payoffs, leaves)
}

/// Layout-4 nets may only score determinized worlds. `value_for_candidates`
/// feeds the net into greedy/noisy candidate generation; those callers can
/// pass the real root (datagen `candidate_eval`, a test that scores `st`).
/// Refuse the combination instead of peeking.
pub(crate) fn layout4_value_for_candidates_error(
    value_for_candidates: bool,
    layout_version: Option<u32>,
) -> Option<String> {
    if value_for_candidates && layout_version.unwrap_or(0) >= 4 {
        Some(
            "value_for_candidates is not supported with a layout-4 (full-view) net; \
             candidate scoring would see the real hidden state"
                .into(),
        )
    } else {
        None
    }
}

/// Layout-4 nets must not see the real hidden state. Average the sampled worlds
/// (already determinized) instead of scoring `st` directly. Layouts 1–3 keep
/// the historical `leaf_value(st, …)` path so their plans stay bit-identical.
fn empty_plan_value(
    st: &State,
    worlds: &[State],
    db: &CardDb,
    me: usize,
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) -> f32 {
    if leaf_net.map(|n| n.layout_version >= 4).unwrap_or(false) && !worlds.is_empty() {
        let mut s = 0.0f32;
        for w in worlds {
            s += leaf_value(w, db, me, weights, leaf_net);
        }
        s / worlds.len() as f32
    } else {
        leaf_value(st, db, me, weights, leaf_net)
    }
}

fn plan_has_spell(plan: &Plan) -> bool {
    plan.iter().any(|p| matches!(p, Play::Spell { .. }))
}

fn deep_subgame_value(
    leaf: &State,
    db: &CardDb,
    me: usize,
    n_cands: usize,
    iters: usize,
    rng: &mut Rng,
    weights: &EvalWeights,
    cand_net: Option<&ValueNet>,
    leaf_net: Option<&ValueNet>,
    order: bool,
    sat: bool,
) -> f32 {
    let mine = candidates(
        leaf, db, me, n_cands, rng, weights, cand_net, order, 0, None, sat,
    );
    let theirs = candidates(
        leaf,
        db,
        1 - me,
        n_cands,
        rng,
        weights,
        cand_net,
        order,
        0,
        None,
        sat,
    );
    if mine.is_empty() || theirs.is_empty() {
        return leaf_value(leaf, db, me, weights, leaf_net);
    }
    let mut sub = vec![vec![0.0f32; theirs.len()]; mine.len()];
    for (r, mi) in mine.iter().enumerate() {
        for (c, th) in theirs.iter().enumerate() {
            sub[r][c] = payoff_me(leaf, db, me, mi, th, weights, leaf_net);
        }
    }
    let (p, q) = regret_matching(&sub, iters);
    mix_value(&sub, &p, &q)
}

fn payoff_row(
    scorer: &dyn PairScorer,
    ctx: &ScoreCtx<'_>,
    mine: &Plan,
    theirs: &[Vec<Plan>],
    cols: usize,
) -> Vec<f32> {
    let nw = ctx.worlds.len().max(1) as f32;
    let mut jobs = Vec::with_capacity(cols * ctx.worlds.len());
    for j in 0..cols {
        for (w, _) in ctx.worlds.iter().enumerate() {
            let their = &theirs[w];
            let tj = their.len().saturating_sub(1).min(j);
            jobs.push(ScoreJob {
                world: w,
                mine,
                theirs: &their[tj],
            });
        }
    }
    let scores = scorer.score_pairs(ctx, &jobs);
    let mut row = vec![0.0f32; cols];
    let mut idx = 0;
    for j in 0..cols {
        let mut sum = 0.0f32;
        for _ in 0..ctx.worlds.len() {
            sum += scores[idx];
            idx += 1;
        }
        row[j] = sum / nw;
    }
    row
}

fn mean_row(row: &[f32]) -> f32 {
    if row.is_empty() {
        return 0.0;
    }
    row.iter().sum::<f32>() / row.len() as f32
}

fn mana_spent(st: &State, db: &CardDb, p: usize, plan: &Plan) -> i32 {
    plan.iter()
        .map(|play| match play {
            Play::Unit { hand, .. } | Play::Spell { hand, .. } => hand_cost(st, db, p, *hand),
            Play::Move { .. } => 0,
        })
        .sum()
}

fn rows_close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-4)
}

/// Among candidates whose payoff rows match within 1e-4 everywhere, keep the
/// shorter plan (then lower mana, then original index).
fn keep_sources(sources: &[CandSource], kept: &[usize]) -> Vec<CandSource> {
    if sources.is_empty() {
        return Vec::new();
    }
    kept.iter()
        .filter_map(|&i| sources.get(i).copied())
        .collect()
}

fn pad_oracle_sources(sources: &mut Vec<CandSource>, n: usize) {
    if sources.is_empty() {
        return;
    }
    while sources.len() < n {
        sources.push(CandSource::Oracle);
    }
}

fn keep_shorter_tied_rows(mine: &[Plan], a: &[Vec<f32>], mana: &[i32]) -> Vec<usize> {
    let n = mine.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        mine[i]
            .len()
            .cmp(&mine[j].len())
            .then(mana[i].cmp(&mana[j]))
            .then(i.cmp(&j))
    });
    let mut keep = vec![true; n];
    for (k, &i) in order.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        for &j in &order[k + 1..] {
            if keep[j] && rows_close(&a[i], &a[j]) {
                keep[j] = false;
            }
        }
    }
    keep.iter()
        .enumerate()
        .filter_map(|(i, k)| k.then_some(i))
        .collect()
}

fn pick_row(rng: &mut Rng, p: &[f32], deterministic: bool, purify: Option<f32>) -> usize {
    if deterministic {
        return argmax(p);
    }
    if let Some(th) = purify {
        let i = argmax(p);
        if p.get(i).copied().unwrap_or(0.0) >= th {
            return i;
        }
    }
    sample_discrete(rng, p)
}

fn log_decision(
    rows: usize,
    cols: usize,
    oracle_used: usize,
    oracle_max: usize,
    value_before: f32,
    value_after: f32,
    clock: &PhaseClock,
) {
    if !clock.on {
        return;
    }
    let ms = clock
        .t0
        .map(|t| t.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let mut phases = String::new();
    for i in 0..PHASE_N {
        phases.push_str(&format!(
            " {}={:.1}ms/{}",
            PHASE_NAME[i], clock.ms[i], clock.resolves[i]
        ));
    }
    eprintln!(
        "[matrix] rows={rows} cols={cols} oracle={oracle_used}/{oracle_max} value {value_before:.4}->{value_after:.4} {ms:.1}ms{phases}"
    );
}

fn matrix_log_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KESTREL_MATRIX_LOG").is_some())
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
    let mut p = Vec::with_capacity(n);
    let mut q = Vec::with_capacity(m);
    let mut u = vec![0.0f32; n];
    let mut v = vec![0.0f32; m];
    for _ in 0..iters {
        regret_strategy_into(&r_row, &mut p);
        regret_strategy_into(&r_col, &mut q);
        u.fill(0.0);
        for i in 0..n {
            for j in 0..m {
                u[i] += a[i][j] * q[j];
            }
        }
        v.fill(0.0);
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

/// RM+: clip cumulative regrets at 0; average iterates with linear weights.
pub fn regret_matching_plus(a: &[Vec<f32>], iters: usize) -> (Vec<f32>, Vec<f32>) {
    regret_matching_n(a, iters, true)
}

fn regret_matching_n(a: &[Vec<f32>], iters: usize, rm_plus: bool) -> (Vec<f32>, Vec<f32>) {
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
    let mut p = Vec::with_capacity(n);
    let mut q = Vec::with_capacity(m);
    let mut u = vec![0.0f32; n];
    let mut v = vec![0.0f32; m];
    for t in 0..iters {
        regret_strategy_into(&r_row, &mut p);
        regret_strategy_into(&r_col, &mut q);
        u.fill(0.0);
        for i in 0..n {
            for j in 0..m {
                u[i] += a[i][j] * q[j];
            }
        }
        v.fill(0.0);
        for j in 0..m {
            for i in 0..n {
                v[j] += (1.0 - a[i][j]) * p[i];
            }
        }
        let eu: f32 = u.iter().zip(p.iter()).map(|(x, y)| x * y).sum();
        let ev: f32 = v.iter().zip(q.iter()).map(|(x, y)| x * y).sum();
        let w = if rm_plus { (t + 1) as f32 } else { 1.0 };
        for i in 0..n {
            r_row[i] += u[i] - eu;
            if rm_plus {
                r_row[i] = r_row[i].max(0.0);
            }
            s_row[i] += w * p[i];
        }
        for j in 0..m {
            r_col[j] += v[j] - ev;
            if rm_plus {
                r_col[j] = r_col[j].max(0.0);
            }
            s_col[j] += w * q[j];
        }
    }
    (normalize(s_row), normalize(s_col))
}

/// Per-world regret matching: one row mix `p`, one column mix `q_w` per world.
/// `a[w][i][j]` is our payoff in world `w`.
pub fn regret_matching_per_world(a: &[Vec<Vec<f32>>], iters: usize) -> (Vec<f32>, Vec<Vec<f32>>) {
    regret_matching_per_world_n(a, iters, false)
}

pub fn regret_matching_per_world_plus(
    a: &[Vec<Vec<f32>>],
    iters: usize,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    regret_matching_per_world_n(a, iters, true)
}

fn regret_matching_per_world_n(
    a: &[Vec<Vec<f32>>],
    iters: usize,
    rm_plus: bool,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let nw = a.len();
    if nw == 0 {
        return (Vec::new(), Vec::new());
    }
    let n = a[0].len();
    if n == 0 {
        return (Vec::new(), vec![Vec::new(); nw]);
    }
    let ms: Vec<usize> = a
        .iter()
        .map(|w| w.first().map(|r| r.len()).unwrap_or(0))
        .collect();
    let mut r_row = vec![0.0f32; n];
    let mut r_col: Vec<Vec<f32>> = ms.iter().map(|&m| vec![0.0f32; m]).collect();
    let mut s_row = vec![0.0f32; n];
    let mut s_col: Vec<Vec<f32>> = ms.iter().map(|&m| vec![0.0f32; m]).collect();
    let mut p = Vec::with_capacity(n);
    let mut q: Vec<Vec<f32>> = ms.iter().map(|&m| Vec::with_capacity(m)).collect();
    let mut u = vec![0.0f32; n];
    let mut v: Vec<Vec<f32>> = ms.iter().map(|&m| vec![0.0f32; m]).collect();
    let inv_w = 1.0 / nw as f32;
    for t in 0..iters {
        regret_strategy_into(&r_row, &mut p);
        for w in 0..nw {
            regret_strategy_into(&r_col[w], &mut q[w]);
        }
        u.fill(0.0);
        for w in 0..nw {
            let m = ms[w];
            for i in 0..n {
                for j in 0..m {
                    u[i] += inv_w * a[w][i][j] * q[w][j];
                }
            }
        }
        for w in 0..nw {
            v[w].fill(0.0);
        }
        for w in 0..nw {
            for j in 0..ms[w] {
                for i in 0..n {
                    v[w][j] += (1.0 - a[w][i][j]) * p[i];
                }
            }
        }
        let eu: f32 = u.iter().zip(p.iter()).map(|(x, y)| x * y).sum();
        let wgt = if rm_plus { (t + 1) as f32 } else { 1.0 };
        for i in 0..n {
            r_row[i] += u[i] - eu;
            if rm_plus {
                r_row[i] = r_row[i].max(0.0);
            }
            s_row[i] += wgt * p[i];
        }
        for w in 0..nw {
            let ev: f32 = v[w].iter().zip(q[w].iter()).map(|(x, y)| x * y).sum();
            for j in 0..ms[w] {
                r_col[w][j] += v[w][j] - ev;
                if rm_plus {
                    r_col[w][j] = r_col[w][j].max(0.0);
                }
                s_col[w][j] += wgt * q[w][j];
            }
        }
    }
    (normalize(s_row), s_col.into_iter().map(normalize).collect())
}

fn mix_value(a: &[Vec<f32>], p: &[f32], q: &[f32]) -> f32 {
    if a.is_empty() || p.is_empty() || q.is_empty() {
        return 0.0;
    }
    let mut v = 0.0f32;
    for i in 0..a.len() {
        let pi = p.get(i).copied().unwrap_or(0.0);
        for j in 0..a[i].len() {
            let qj = q.get(j).copied().unwrap_or(0.0);
            v += pi * a[i][j] * qj;
        }
    }
    v
}

fn mix_value_per_world(a: &[Vec<Vec<f32>>], p: &[f32], q: &[Vec<f32>]) -> f32 {
    if a.is_empty() {
        return 0.0;
    }
    let mut v = 0.0f32;
    for (w, aw) in a.iter().enumerate() {
        let qw = q.get(w).map(|x| x.as_slice()).unwrap_or(&[]);
        v += mix_value(aw, p, qw);
    }
    v / a.len() as f32
}

/// Positive-regret mix. Same float ops as the previous allocating version:
/// `max(0)`, sequential sum, then `x / s` (or uniform `1/n` when the mass is 0).
fn regret_strategy_into(r: &[f32], out: &mut Vec<f32>) {
    out.clear();
    out.extend(r.iter().map(|x| x.max(0.0)));
    let s: f32 = out.iter().sum();
    if s <= 0.0 || !s.is_finite() {
        let n = r.len().max(1) as f32;
        let u = 1.0 / n;
        out.clear();
        out.resize(r.len(), u);
        return;
    }
    for x in out.iter_mut() {
        *x = *x / s;
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::Play;

    fn spell() -> Play {
        Play::Spell {
            hand: 1,
            targets: vec![],
            choices: vec![],
        }
    }

    #[test]
    fn drop_longer_when_rows_tie() {
        let mine = vec![vec![spell()], vec![], vec![spell(), spell()]];
        let a = vec![vec![0.5, 0.4], vec![0.5, 0.4], vec![0.5, 0.4]];
        let mana = vec![2, 0, 4];
        assert_eq!(keep_shorter_tied_rows(&mine, &a, &mana), vec![1]);
    }

    #[test]
    fn keep_distinct_rows() {
        let mine = vec![vec![], vec![spell()]];
        let a = vec![vec![0.1], vec![0.9]];
        let mana = vec![0, 1];
        assert_eq!(keep_shorter_tied_rows(&mine, &a, &mana), vec![0, 1]);
    }

    #[test]
    fn layout4_value_for_candidates_error_is_clear() {
        assert!(super::layout4_value_for_candidates_error(false, Some(4)).is_none());
        assert!(super::layout4_value_for_candidates_error(true, Some(3)).is_none());
        assert!(super::layout4_value_for_candidates_error(true, None).is_none());
        let e = super::layout4_value_for_candidates_error(true, Some(4)).unwrap();
        assert!(e.contains("layout-4"), "{e}");
        assert!(e.contains("value_for_candidates"), "{e}");
    }

    #[test]
    fn equal_len_prefers_lower_mana() {
        let mine = vec![vec![spell()], vec![spell()]];
        let a = vec![vec![0.5], vec![0.5]];
        let mana = vec![3, 1];
        assert_eq!(keep_shorter_tied_rows(&mine, &a, &mana), vec![1]);
    }

    #[test]
    fn per_world_matches_pooled_when_one_world() {
        let a = vec![
            vec![0.2, 0.8, 0.4],
            vec![0.7, 0.1, 0.6],
            vec![0.3, 0.5, 0.9],
        ];
        let (p1, q1) = regret_matching(&a, 2000);
        let (p2, q2) = regret_matching_per_world(&[a.clone()], 2000);
        assert_eq!(q2.len(), 1);
        for i in 0..3 {
            assert!((p1[i] - p2[i]).abs() < 1e-5, "p {p1:?} vs {p2:?}");
            assert!((q1[i] - q2[0][i]).abs() < 1e-5, "q {q1:?} vs {q2:?}");
        }
    }

    #[test]
    fn per_world_solve_uses_world_specific_columns() {
        // Crushing reply is column 0 in world 0 and column 1 in world 1.
        // Pooled RM forces one column index for both worlds (value 0.5).
        // Per-world RM lets each world pick its crushing column (value 0).
        let a = vec![
            vec![vec![0.0, 1.0], vec![0.0, 1.0]],
            vec![vec![1.0, 0.0], vec![1.0, 0.0]],
        ];
        let (p_w, q_w) = regret_matching_per_world(&a, 4000);
        let v = mix_value_per_world(&a, &p_w, &q_w);
        assert!(v < 0.05, "per-world value {v} p={p_w:?} q={q_w:?}");
        assert!(q_w[0][0] > 0.9, "world 0 should play col 0: {q_w:?}");
        assert!(q_w[1][1] > 0.9, "world 1 should play col 1: {q_w:?}");

        let pooled = pool_payoffs(&a);
        let (p_p, q_p) = regret_matching(&pooled, 4000);
        let v_p = mix_value(&pooled, &p_p, &q_p);
        assert!(
            (v_p - 0.5).abs() < 0.05,
            "pooled value {v_p} p={p_p:?} q={q_p:?}"
        );
    }

    #[test]
    fn keep_shorter_tied_rows_concatenates_worlds() {
        let mine = vec![vec![spell()], vec![]];
        // Same cells across both worlds → keep the shorter (empty) plan.
        let a3 = vec![
            vec![vec![0.4, 0.6], vec![0.4, 0.6]],
            vec![vec![0.7], vec![0.7]],
        ];
        let flat = concat_world_rows(&a3);
        let mana = vec![2, 0];
        assert_eq!(keep_shorter_tied_rows(&mine, &flat, &mana), vec![1]);
    }

    #[test]
    fn purify_plays_top_when_heavy_enough() {
        let mut rng = Rng::new(1);
        let p = vec![0.7, 0.3];
        assert_eq!(pick_row(&mut rng, &p, false, Some(0.6)), 0);
        // Below the threshold, sample (seed 1 is deterministic for this p).
        let mut rng = Rng::new(1);
        let idx = pick_row(&mut rng, &p, false, Some(0.9));
        let mut rng2 = Rng::new(1);
        assert_eq!(idx, sample_discrete(&mut rng2, &p));
    }

    #[test]
    fn matrix_options_parse_and_display_round_trip() {
        for s in [
            "",
            "solve=world",
            "solve=world,oracle=2",
            "solve=world,oracle=2,rm_plus=1",
            "solve=world,purify=0.6",
            "oracle_worlds=2,oracle_support=3",
            "worlds=4,cands=8",
            "order=0,mana=0",
            "order=0",
            "mana=0",
            "vsreply=4",
            "holds=2",
            "lanes=1",
            "cstats=1",
            "anchors=12,vsreply=4,holds=2,lanes=1,cstats=1",
            "pnet=/tmp/p.json",
            "anchors=12,pnet=/tmp/p.json,vsreply=4",
            "deep=6",
            "deep=6,deep_cands=8",
            "deep=6,deep_cands=8,deep_iters=100,deep_mix=0.5",
            "worlds=4,cands=24,deep=6",
            "top2=5",
            "top2=5,top2w=4",
            "top2=5,top2w=4,top2c=6,top2sw=3,top2mix=0.5",
            "oracle=2,worlds=8,cands=32,mull=256,top2=5,mutate=8,anchors=16",
            "oppm=60",
            "oppm=100,oppw=4",
            "oppm=60,oppw=4,oppc=6",
            "omown=1",
            "oppm=100,omown=1",
            "oppm=100,omown=1,lean=1",
            "oracle=1,worlds=4,cands=12,oppm=60,omown=1,mutate=8,anchors=6",
            "oracle=1,worlds=4,cands=12,top2=5,top2w=4,top2sw=1,oppm=100,omown=1,lean=1,mutate=8,anchors=6",
            "oracle=1,worlds=4,cands=12,oppm=60,mutate=8,anchors=6",
            "mutate=8",
            "mutate=8,mutate_support=2,mutate_cap=10",
            "mutate=8,mutate_opp=0",
            "mutate=8,mutate_opp=3",
            "pruneq=1",
            "oracle=2,mutate=8,pruneq=1",
            "sat=0",
            "mull=32",
            "worlds=4,cands=8,mull=32",
        ] {
            let opts = MatrixOptions::parse(s).unwrap();
            let shown = opts.to_string();
            let again = MatrixOptions::parse(&shown).unwrap();
            assert_eq!(opts, again, "s={s:?} shown={shown:?}");
            if !s.is_empty() {
                assert_eq!(shown, s, "canonical display");
            }
        }
        assert!(MatrixOptions::parse("foo=1")
            .unwrap_err()
            .contains("unknown"));
        assert_eq!(
            MatrixOptions::parse("solve=world").unwrap().solve,
            Solve::PerWorld
        );
        let hand = MatrixOptions::parse("solve=hand").unwrap();
        assert_eq!(hand.solve, Solve::PerHand);
        assert_eq!(hand.hands, 4);
        assert_eq!(hand.chance, 2);
        assert_eq!(hand.to_string(), "solve=hand");
        let hc = MatrixOptions::parse("solve=hand,hands=8,chance=1").unwrap();
        assert_eq!(hc.to_string(), "solve=hand,hands=8,chance=1");
        assert_eq!(MatrixOptions::parse(&hc.to_string()).unwrap(), hc);
        let d = MatrixOptions::parse("deep=6").unwrap();
        assert_eq!(d.deep, 6);
        assert_eq!(d.deep_cands, 4);
        assert_eq!(d.deep_iters, 300);
        assert_eq!(d.deep_mix, 1.0);
        assert_eq!(d.to_string(), "deep=6");
        let e = MatrixOptions::parse("solve=hand,deep=6").unwrap_err();
        assert!(e.contains("solve=pooled") && e.contains("deep=6"), "{e}");
        let e = MatrixOptions::parse("oracle=2,deep=6").unwrap_err();
        assert!(e.contains("oracle=0") && e.contains("deep=6"), "{e}");
        let e = MatrixOptions::parse("solve=world,deep=1").unwrap_err();
        assert!(e.contains("solve=world"), "{e}");
        let e = MatrixOptions::parse("solve=hand,mutate=4").unwrap_err();
        assert!(e.contains("solve=pooled") && e.contains("mutate=4"), "{e}");
        let e = MatrixOptions::parse("solve=world,mutate=1").unwrap_err();
        assert!(e.contains("solve=world"), "{e}");
        let e = MatrixOptions::parse("deep=6,mutate=4").unwrap_err();
        assert!(e.contains("deep=0") && e.contains("mutate=4"), "{e}");
        let t = MatrixOptions::parse("top2=5").unwrap();
        assert_eq!(t.top2, 5);
        assert_eq!(t.top2w, 3);
        assert_eq!(t.top2c, 8);
        assert_eq!(t.top2sw, 2);
        assert_eq!(t.top2mix, 1.0);
        assert_eq!(t.to_string(), "top2=5");
        let tw = MatrixOptions::parse("top2=5,top2w=4").unwrap();
        assert_eq!(tw.top2w, 4);
        assert_eq!(tw.to_string(), "top2=5,top2w=4");
        let e = MatrixOptions::parse("solve=hand,top2=5").unwrap_err();
        assert!(e.contains("solve=pooled") && e.contains("top2=5"), "{e}");
        let e = MatrixOptions::parse("solve=world,top2=1").unwrap_err();
        assert!(e.contains("solve=world"), "{e}");
        let e = MatrixOptions::parse("deep=6,top2=5").unwrap_err();
        assert!(e.contains("deep=0") && e.contains("top2=5"), "{e}");
        let om = MatrixOptions::parse("oppm=60").unwrap();
        assert_eq!(om.oppm, 60);
        assert_eq!(om.oppw, 2);
        assert_eq!(om.oppc, 8);
        assert_eq!(om.to_string(), "oppm=60");
        let omw = MatrixOptions::parse("oppm=60,oppw=4,oppc=6").unwrap();
        assert_eq!(omw.oppw, 4);
        assert_eq!(omw.oppc, 6);
        assert_eq!(omw.to_string(), "oppm=60,oppw=4,oppc=6");
        let e = MatrixOptions::parse("oppm=101").unwrap_err();
        assert!(e.contains("0..=100"), "{e}");
        let ow = MatrixOptions::parse("omown=1").unwrap();
        assert!(ow.omown);
        assert_eq!(ow.to_string(), "omown=1");
        let ow0 = MatrixOptions::parse("omown=0").unwrap();
        assert!(!ow0.omown);
        assert_eq!(ow0.to_string(), "");
        let owo = MatrixOptions::parse("oppm=100,omown=1").unwrap();
        assert_eq!(owo.oppm, 100);
        assert!(owo.omown);
        assert_eq!(owo.to_string(), "oppm=100,omown=1");
        let ln = MatrixOptions::parse("lean=1").unwrap();
        assert!(ln.lean);
        assert_eq!(ln.to_string(), "lean=1");
        let ln0 = MatrixOptions::parse("lean=0").unwrap();
        assert!(!ln0.lean);
        assert_eq!(ln0.to_string(), "");
        let lno = MatrixOptions::parse("oppm=100,omown=1,lean=1").unwrap();
        assert!(lno.lean);
        assert_eq!(lno.to_string(), "oppm=100,omown=1,lean=1");
        let e = MatrixOptions::parse("lean=2").unwrap_err();
        assert!(e.contains("lean"), "{e}");
        let m = MatrixOptions::parse("mutate=8").unwrap();
        assert_eq!(m.mutate, 8);
        assert_eq!(m.mutate_support, 4);
        assert_eq!(m.mutate_cap, 128);
        assert_eq!(m.mutate_opp, None);
        assert!(!m.pruneq);
        assert_eq!(m.to_string(), "mutate=8");
        let mo = MatrixOptions::parse("mutate=8,mutate_opp=0").unwrap();
        assert_eq!(mo.mutate, 8);
        assert_eq!(mo.mutate_opp, Some(0));
        assert_eq!(mo.to_string(), "mutate=8,mutate_opp=0");
        let p = MatrixOptions::parse("pruneq=1").unwrap();
        assert!(p.pruneq);
        assert_eq!(p.to_string(), "pruneq=1");
    }

    #[test]
    fn top_k_indices_desc_then_index() {
        let w = [0.2f32, 0.5, 0.5, 0.1];
        assert_eq!(top_k_indices(&w, 2), vec![1, 2]);
        assert_eq!(top_k_indices(&w, 1), vec![1]);
        assert_eq!(top_k_indices(&w, 8), vec![1, 2, 0, 3]);
        assert!(top_k_indices(&[], 3).is_empty());
        assert!(top_k_indices(&w, 0).is_empty());
    }

    #[test]
    fn per_hand_chance_one_equals_per_world() {
        let a = vec![
            vec![
                vec![0.2, 0.8, 0.4],
                vec![0.7, 0.1, 0.6],
                vec![0.3, 0.5, 0.9],
            ],
            vec![
                vec![0.9, 0.1, 0.4],
                vec![0.2, 0.6, 0.5],
                vec![0.4, 0.4, 0.8],
            ],
        ];
        let (p1, q1) = regret_matching_per_world(&a, 2000);
        let avg = average_chance_payoffs(&a, 1);
        assert_eq!(avg, a);
        let (p2, q2) = regret_matching_per_world(&avg, 2000);
        assert_eq!(q1.len(), q2.len());
        for i in 0..p1.len() {
            assert!((p1[i] - p2[i]).abs() < 1e-5, "p {p1:?} vs {p2:?}");
        }
        for h in 0..q1.len() {
            for j in 0..q1[h].len() {
                assert!((q1[h][j] - q2[h][j]).abs() < 1e-5, "q {q1:?} vs {q2:?}");
            }
        }
    }

    #[test]
    fn per_hand_cannot_exploit_chance_outcome() {
        // Same crushing-column game as per_world_solve_uses_world_specific_columns,
        // but the two matrices are chance samples of one hand. Per-world can pick
        // a different column in each sample (value 0). Per-hand must share one mix
        // (value 0.5).
        let a = vec![
            vec![vec![0.0, 1.0], vec![0.0, 1.0]],
            vec![vec![1.0, 0.0], vec![1.0, 0.0]],
        ];
        let (p_w, q_w) = regret_matching_per_world(&a, 4000);
        let v_w = mix_value_per_world(&a, &p_w, &q_w);
        assert!(v_w < 0.05, "per-world value {v_w}");
        assert!(q_w[0][0] > 0.9 && q_w[1][1] > 0.9);

        let avg = average_chance_payoffs(&a, 2);
        assert_eq!(avg.len(), 1);
        let (p_h, q_h) = regret_matching_per_world(&avg, 4000);
        let v_h = mix_value_per_world(&avg, &p_h, &q_h);
        assert!(
            (v_h - 0.5).abs() < 0.05,
            "per-hand value {v_h} p={p_h:?} q={q_h:?}"
        );
    }

    #[test]
    fn with_pnet_attaches_loaded_net_without_a_path() {
        let json = crate::bot::pnet::tiny_policy_json();
        let net = PolicyNet::from_json(&json).expect("tiny pnet");
        let m = MatrixPolicy::new(1).with_pnet(Arc::new(net));
        assert!(m.pnet.is_some());
        assert!(m.pnet_path.is_none());
    }

    #[test]
    fn apply_options_pnet_path_still_loads_from_filesystem() {
        let json = crate::bot::pnet::tiny_policy_json();
        let path = std::env::temp_dir().join(format!(
            "kestrel-tiny-pnet-{}-{}.json",
            std::process::id(),
            0x9e37u32
        ));
        std::fs::write(&path, &json).expect("write temp pnet");
        let mut m = MatrixPolicy::new(1);
        let opts = MatrixOptions::parse(&format!("pnet={}", path.display())).unwrap();
        m.apply_options(&opts);
        let _ = std::fs::remove_file(&path);
        assert_eq!(m.pnet_path, opts.pnet);
        assert!(
            m.pnet.is_some(),
            "native pnet=path must still load in apply_options"
        );
        // with_pnet after apply_options replaces the loaded net and does not
        // clear the recorded path (ensure_pnet is a no-op when pnet is Some).
        let replacement = PolicyNet::from_json(&json).expect("tiny pnet");
        let m = m.with_pnet(Arc::new(replacement));
        assert!(m.pnet.is_some());
        assert_eq!(m.pnet_path, opts.pnet);
    }

    /// Uniform column prune drops a shield that is only worth it against the
    /// actual `q`; `pruneq` (q-weighted, aligned per world) keeps it.
    #[test]
    fn pruneq_keeps_spell_that_uniform_column_prune_drops() {
        use crate::game::{self, Setup};
        use crate::plan::{Play, Target};
        use crate::state::{HandCard, Unit, LOCATIONS, SPACES};

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
        let db = crate::db::CardDb::load_dir(&dir).unwrap();
        let v = db.id("musketeer").unwrap();
        let leg = db.id("king-arthur").unwrap();
        let deck: Vec<_> = std::iter::once(leg)
            .chain(std::iter::repeat(v).take(24))
            .collect();
        let well = db.loc_id("loc-the-well").unwrap();
        let mut st = game::new_game(
            &db,
            &Setup {
                decks: [deck.clone(), deck],
                location_pool: vec![well; 3],
                seed: 3,
            },
        );
        game::mulligan(&db, &mut st, 0, 0);
        game::mulligan(&db, &mut st, 1, 0);
        for p in 0..2 {
            st.players[p].hand.clear();
            st.players[p].graveyard.clear();
            st.gy_delta[p].clear();
            st.players[p].mana = 10;
            st.players[p].max_mana = 10;
            for l in 0..LOCATIONS {
                for s in 0..SPACES {
                    st.board[p][l][s] = None;
                }
            }
        }
        st.priority = 0;
        for loc in st.locations.iter_mut() {
            loc.id = well;
            loc.revealed = true;
        }
        let pig = db.id("little-pig").unwrap();
        let pc = db.card(pig);
        st.board[0][0][0] = Some(Unit {
            uid: st.alloc_uid(),
            card: pig,
            owner: 0,
            power: pc.power,
            health: 1,
            damage: 0,
            traits: pc.traits.clone(),
            moved_this_round: false,
            move_used: false,
            played_this_round: false,
            doomed: false,
            muted: false,
            eor_power: 0,
            eor_health: 0,
            eor_grant: Default::default(),
        });
        let dm = db.id("defense-matrix").unwrap();
        let dm_uid = st.alloc_uid();
        st.players[0].hand.push(HandCard {
            uid: dm_uid,
            card: dm,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        });
        let wolf = db.id("big-bad-wolf").unwrap();
        let wolf_uid = st.alloc_uid();
        st.players[1].hand.push(HandCard {
            uid: wolf_uid,
            card: wolf,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        });
        let shield = vec![Play::Spell {
            hand: dm_uid,
            targets: vec![Target::Char { p: 0, l: 0, s: 0 }],
            choices: vec![],
        }];
        assert_eq!(crate::plan::validate(&st, &db, 0, &shield), Ok(()));
        let threat = vec![Play::Unit {
            hand: wolf_uid,
            l: 0,
            s: 0,
            targets: vec![],
            choices: vec![],
        }];
        assert_eq!(crate::plan::validate(&st, &db, 1, &threat), Ok(()));
        // Many pass columns dilute the threat under a uniform mean.
        let mut cols = vec![Vec::new(); 24];
        cols.push(threat);
        let n = cols.len();
        let worlds = [st.clone()];
        let theirs = [cols];
        let weights = EvalWeights::default();
        let mut q0 = vec![0.0f32; n];
        q0[n - 1] = 1.0;
        let q_al = pooled_q_aligned(&q0, &theirs);

        let ctx = ScoreCtx {
            worlds: &worlds,
            db: &db,
            me: 0,
            weights: &weights,
            net: None,
        };
        let scorer = crate::bot::score::InlineScorer;
        let uniform = prune_plan(&st, &db, 0, shield.clone(), true, |pl| {
            mean_row(&payoff_row(&scorer, &ctx, pl, &theirs, n))
        });
        let weighted = prune_plan(&st, &db, 0, shield.clone(), true, |pl| {
            expected_vs_q_per_world(&scorer, &ctx, pl, &theirs, &q_al)
        });
        assert!(
            uniform.is_empty(),
            "uniform columns should drop the shield: {uniform:?}"
        );
        assert_eq!(
            weighted, shield,
            "q on the wolf should keep the shield: {weighted:?}"
        );
    }

    fn load_tiny_net(db: &crate::db::CardDb) -> Arc<ValueNet> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../wasm/tests/fixtures/tiny_net.json");
        let bytes = std::fs::read(p).expect("tiny_net.json");
        Arc::new(ValueNet::from_bytes_with_db(&bytes, Some(db)).expect("fixture net"))
    }

    fn starter_deal(db: &crate::db::CardDb, seed: u64) -> (State, Vec<LocId>) {
        let load_deck = |f: &str| {
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../decks")
                .join(f);
            db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
                .unwrap()
        };
        let decks = [load_deck("three-pigs.json"), load_deck("king-arthur.json")];
        let pool = db.supported_locations();
        let st = game::new_game(
            db,
            &crate::game::Setup {
                decks,
                location_pool: pool.clone(),
                seed,
            },
        );
        (st, pool)
    }

    /// Scoring from the opponent's view must not be what `Policy::mulligan` returns.
    /// Sabotage: pass `view = 1 - me` into `choose_mulligan_mask` from `mulligan`.
    #[test]
    fn mull_net_scores_from_me_not_opponent() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
        let db = crate::db::CardDb::load_dir(&dir).unwrap();
        let net = load_tiny_net(&db);
        let weights = EvalWeights::default();
        let mut found = None;
        for seed in 1u64..120 {
            let (st, pool) = starter_deal(&db, seed);
            let me = 0usize;
            let cost = mulligan_cost_over(&st, &db, me, 4);
            let prior = OppPrior::from_db(&db);
            let pol_seed = 700 + seed;
            let me_mask = choose_mulligan_mask(
                &st,
                &db,
                me,
                &pool,
                &mut Rng::new(pol_seed),
                32,
                &weights,
                &net,
                DeckInfo::Closed,
                Some(&prior),
                me,
                cost,
            );
            let opp_mask = choose_mulligan_mask(
                &st,
                &db,
                me,
                &pool,
                &mut Rng::new(pol_seed),
                32,
                &weights,
                &net,
                DeckInfo::Closed,
                Some(&prior),
                1 - me,
                cost,
            );
            if me_mask != opp_mask {
                let mut pol = MatrixPolicy::new(pol_seed);
                pol.apply_options(&MatrixOptions::parse("mull=32").unwrap());
                pol.value = Some(net.clone());
                pol.deck_info = DeckInfo::Closed;
                let got = pol.mulligan(&st, &db, me, &pool);
                assert_eq!(
                    got, me_mask,
                    "seed {seed}: policy scored from the opponent (got {got}, me {me_mask}, opp {opp_mask})"
                );
                found = Some((seed, me_mask, opp_mask, got));
                break;
            }
        }
        let (seed, me_mask, opp_mask, got) =
            found.expect("need a deal where me-best != opp-best so sabotage would go red");
        assert_ne!(me_mask, opp_mask, "seed {seed}");
        assert_eq!(got, me_mask);
        println!("mull sabotage-sensitive seed {seed}: me={me_mask} opp={opp_mask} policy={got}");
    }

    #[test]
    fn sort_own_deck_keeps_known_first_on_the_buffed_card() {
        use crate::game::{self, Setup};

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
        let db = crate::db::CardDb::load_dir(&dir).unwrap();
        let mouse = db.id("mouse").unwrap();
        let musk = db.id("musketeer").unwrap();
        let spell = db.id("axe-throw").unwrap();
        let well = db.loc_id("loc-the-well").unwrap();
        let filler = vec![musk; 25];
        let mut st = game::new_game(
            &db,
            &Setup {
                decks: [filler.clone(), filler],
                location_pool: vec![well; 3],
                seed: 1,
            },
        );
        game::mulligan(&db, &mut st, 0, 0);
        game::mulligan(&db, &mut st, 1, 0);
        let mut cards = vec![musk, mouse, spell];
        cards.sort_unstable();
        cards.reverse();
        st.players[0].deck = cards.clone();
        st.deck_delta[0] = vec![(0, 0); 3];
        st.deck_muted[0] = vec![false; 3];
        let unit_i = cards
            .iter()
            .position(|&c| c == mouse)
            .expect("mouse in deck");
        st.known_first_char[0] = Some(unit_i as u16);
        st.deck_delta[0][unit_i] = (2, 2);
        sort_own_deck(&mut st, 0);
        let m = st.known_first_char[0].expect("mark survives reorder") as usize;
        assert_eq!(st.players[0].deck[m], mouse, "mark follows the card");
        assert_eq!(st.deck_delta[0][m], (2, 2), "buff stays on the marked card");
    }
}
