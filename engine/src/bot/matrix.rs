//! Simultaneous-play bot: determinized worlds, candidate plans, regret matching.

use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use crate::bot::candidates::{
    candidates, candidates_tagged, climb_scored, prune_candidates, prune_candidates_tagged,
    prune_plan, score_vs_pass, CandExtra, CandSource,
};
use crate::bot::determinize::{determinize, resample_chance, sample_hidden_hand};
use crate::bot::eval::EvalWeights;
use crate::bot::hidden::{DeckInfo, OppPrior};
use crate::bot::net::ValueNet;
use crate::bot::pnet::PolicyNet;
use crate::bot::{argmax, leaf_value, mulligan_cost_over, resolve_leaf, sample_discrete, Policy};
use crate::db::{CardDb, LocId};
use crate::plan::{hand_cost, validate, Plan, Play};
use crate::rng::Rng;
use crate::state::{State, BARRIERS_TO_LOSE};

/// `std::time::Instant::now` panics on `wasm32-unknown-unknown` (rustc 1.100).
/// Timing is only for `KESTREL_MATRIX_LOG`; skip it in the sandbox wasm build.
fn matrix_tick() -> Option<Instant> {
    if cfg!(target_arch = "wasm32") {
        None
    } else {
        Some(Instant::now())
    }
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
    /// Drop dead-on-entry units in `prune_plan` unless they beat `DEAD_EPS`.
    /// Default on; `deadprune=0` is the historical spells-only prune.
    pub deadprune: bool,
    /// Zero mix rows below this weight before sampling (`0` = today's
    /// `sample_discrete` over the full mix). If every row is below, argmax.
    pub minw: f32,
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
            deadprune: true,
            minw: 0.0,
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
                "deadprune" => opts.deadprune = parse_bool(k, v)?,
                "minw" => opts.minw = parse_f32(k, v)?,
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
        if !self.deadprune {
            parts.push("deadprune=0".into());
        }
        if self.minw != 0.0 {
            parts.push(format!("minw={}", self.minw));
        }
        if let Some(w) = self.worlds {
            parts.push(format!("worlds={w}"));
        }
        if let Some(c) = self.cands {
            parts.push(format!("cands={c}"));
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
            if src == CandSource::Oracle && self.rows[i] == 0 {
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
    pub solve: Solve,
    pub oracle_iters: usize,
    pub oracle_worlds: usize,
    pub oracle_support: usize,
    pub rm_plus: bool,
    pub purify: Option<f32>,
    pub deadprune: bool,
    pub minw: f32,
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
    /// Max `|v₂ − A|` among refined cells of the last `deep` pass. `None` if off.
    last_deep_max_delta: Option<f32>,
    /// Non-terminal sub-games solved on the last `deep` pass.
    last_deep_subgames: usize,
    /// `pᵀ A q` of the last solved root, from `me`'s view, in `[0, 1]`.
    last_root_value: Option<f32>,
    /// Final row set and row mix of the last solved root (`mine`, `p` as
    /// `pick_row` sees them). Empty-plan early returns store `[[], [1.0]]`.
    last_root_mix: Option<(Vec<Plan>, Vec<f32>)>,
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
            deadprune: true,
            minw: 0.0,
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
            last_deep_max_delta: None,
            last_deep_subgames: 0,
            last_root_value: None,
            last_root_mix: None,
        }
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
        self.deadprune = opts.deadprune;
        self.minw = opts.minw;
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
        self.solve == Solve::Pooled && self.oracle_iters == 0
    }

    /// Max `|v₂ − A|` on the last `deep` refine. `None` when `deep=0`.
    pub fn last_deep_max_delta(&self) -> Option<f32> {
        self.last_deep_max_delta
    }

    /// Number of non-terminal depth-2 sub-games solved on the last `plan`.
    pub fn last_deep_subgames(&self) -> usize {
        self.last_deep_subgames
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
        let t0 = matrix_tick();
        self.last_deep_max_delta = None;
        self.last_deep_subgames = 0;
        if self.deep > 0 && !self.use_legacy_matrix() {
            panic!(
                "matrix option deep={}: only supported with solve=pooled and oracle=0",
                self.deep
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
        let mut worlds = Vec::new();
        if self.solve == Solve::PerHand {
            let hands_n = self.hands.max(1);
            worlds.reserve(hands_n * chance_n);
            for _ in 0..hands_n {
                let hand = sample_hidden_hand(st, db, me, &mut self.rng, self.deck_info, prior);
                for _ in 0..chance_n {
                    worlds.push(resample_chance(&hand, loc_pool, &mut self.rng));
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
                self.deadprune,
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
                    self.deadprune,
                ),
                Vec::new(),
            )
        };
        let mut theirs: Vec<Vec<Plan>> = Vec::with_capacity(worlds.len());
        if chance_n > 1 {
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
                );
                theirs.push(cands);
            }
        }
        if self.use_legacy_matrix() {
            return self.plan_pooled(st, db, me, &worlds, mine, sources, theirs, leaf_net, t0);
        }
        self.plan_advanced(
            st, db, me, worlds, mine, sources, theirs, leaf_net, chance_n, t0,
        )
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
        let net = if self.value_for_candidates {
            self.value.as_deref()
        } else {
            None
        };
        Some((&self.weights, net))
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
        t0: Option<Instant>,
    ) -> Plan {
        let rows = mine.len();
        let cols = theirs.iter().map(|c| c.len()).max().unwrap_or(1);
        let mana: Vec<i32> = mine.iter().map(|p| mana_spent(st, db, me, p)).collect();
        let cand_net = if self.value_for_candidates {
            leaf_net
        } else {
            None
        };

        let (mine, sources, mut a, mut per_world, leaves) = if self.deep == 0 {
            let mut a = vec![vec![0.0f32; cols]; rows];
            for i in 0..rows {
                a[i] = payoff_row(
                    worlds,
                    db,
                    me,
                    &mine[i],
                    &theirs,
                    cols,
                    &self.weights,
                    leaf_net,
                );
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

        if mine.is_empty() {
            let v = leaf_value(st, db, me, &self.weights, leaf_net).clamp(0.0, 1.0);
            self.last_root_value = Some(v);
            self.last_root_mix = Some((vec![Vec::new()], vec![1.0]));
            self.record_cstats(&[CandSource::Empty], &[1.0]);
            log_decision(rows, cols, 0, 0, v, v, t0);
            return Vec::new();
        }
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
        let value = mix_value(&a, &p_me, &q_col).clamp(0.0, 1.0);
        self.last_root_value = Some(value);
        self.last_root_mix = Some((mine.clone(), p_me.clone()));
        self.record_cstats(&sources, &p_me);
        let idx = pick_row(
            &mut self.rng,
            &p_me,
            self.deterministic,
            self.purify,
            self.minw,
        );
        let chosen = mine[idx.min(mine.len() - 1)].clone();
        log_decision(mine.len(), cols, 0, self.oracle_iters, value, value, t0);
        prune_plan(st, db, me, chosen, self.order, self.deadprune, |pl| {
            mean_row(&payoff_row(
                worlds,
                db,
                me,
                pl,
                &theirs,
                cols,
                &self.weights,
                leaf_net,
            ))
        })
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

    fn plan_advanced(
        &mut self,
        st: &State,
        db: &CardDb,
        me: usize,
        worlds: Vec<State>,
        mut mine: Vec<Plan>,
        mut sources: Vec<CandSource>,
        mut theirs: Vec<Vec<Plan>>,
        leaf_net: Option<&ValueNet>,
        chance_n: usize,
        t0: Option<Instant>,
    ) -> Plan {
        let mut payoffs = fill_payoffs(&worlds, db, me, &mine, &theirs, &self.weights, leaf_net);
        let cmp_rows = match self.solve {
            Solve::Pooled => pool_payoffs(&payoffs),
            Solve::PerWorld => concat_world_rows(&payoffs),
            Solve::PerHand => concat_world_rows(&average_chance_payoffs(&payoffs, chance_n)),
        };
        let mana: Vec<i32> = mine.iter().map(|p| mana_spent(st, db, me, p)).collect();
        let kept = keep_shorter_tied_rows(&mine, &cmp_rows, &mana);
        mine = kept.iter().map(|&i| mine[i].clone()).collect();
        sources = keep_sources(&sources, &kept);
        for wpay in &mut payoffs {
            *wpay = kept.iter().map(|&i| wpay[i].clone()).collect();
        }
        if mine.is_empty() {
            let v = leaf_value(st, db, me, &self.weights, leaf_net).clamp(0.0, 1.0);
            self.last_root_value = Some(v);
            self.last_root_mix = Some((vec![Vec::new()], vec![1.0]));
            self.record_cstats(&[CandSource::Empty], &[1.0]);
            log_decision(0, 0, 0, self.oracle_iters, v, v, t0);
            return Vec::new();
        }

        let mut solved = solve_payoffs(
            &payoffs,
            &theirs,
            self.solve,
            chance_n,
            self.iters,
            self.rm_plus,
        );
        let value_before = solved.value;
        let mut oracle_used = 0usize;
        for _ in 0..self.oracle_iters {
            let added = self.oracle_round(
                db,
                me,
                &worlds,
                &mut mine,
                &mut theirs,
                &mut payoffs,
                leaf_net,
                &solved,
                chance_n,
            );
            if !added {
                break;
            }
            oracle_used += 1;
            solved = solve_payoffs(
                &payoffs,
                &theirs,
                self.solve,
                chance_n,
                self.iters,
                self.rm_plus,
            );
        }
        let value_after = solved.value.clamp(0.0, 1.0);
        self.last_root_value = Some(value_after);
        self.last_root_mix = Some((mine.clone(), solved.p.clone()));
        pad_oracle_sources(&mut sources, mine.len());
        self.record_cstats(&sources, &solved.p);
        let cols_log = theirs.iter().map(|c| c.len()).max().unwrap_or(0);
        log_decision(
            mine.len(),
            cols_log,
            oracle_used,
            self.oracle_iters,
            value_before,
            value_after,
            t0,
        );

        let idx = pick_row(
            &mut self.rng,
            &solved.p,
            self.deterministic,
            self.purify,
            self.minw,
        );
        let chosen = mine[idx.min(mine.len() - 1)].clone();
        let q = solved.q;
        match self.solve {
            Solve::PerWorld | Solve::PerHand => {
                prune_plan(st, db, me, chosen, self.order, self.deadprune, |pl| {
                    expected_vs_q_per_world(
                        &worlds,
                        db,
                        me,
                        pl,
                        &theirs,
                        &expand_q(&q, worlds.len(), chance_n),
                        &self.weights,
                        leaf_net,
                    )
                })
            }
            Solve::Pooled => {
                let cols = theirs.iter().map(|c| c.len()).max().unwrap_or(1);
                prune_plan(st, db, me, chosen, self.order, self.deadprune, |pl| {
                    mean_row(&payoff_row(
                        &worlds,
                        db,
                        me,
                        pl,
                        &theirs,
                        cols,
                        &self.weights,
                        leaf_net,
                    ))
                })
            }
        }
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
            let worlds_r = worlds;
            let theirs_r = &*theirs;
            let mix_r = &us_topk;
            let ids_r = &world_ids;
            climb_scored(&worlds[0], db, me, &mut self.rng, None, |pl| {
                score_us_vs_mix(
                    worlds_r, ids_r, db, me, pl, theirs_r, mix_r, weights, leaf_net,
                )
            })
        };
        let br_us = prune_plan(
            &worlds[0],
            db,
            me,
            br_us,
            self.order,
            self.deadprune,
            |pl| score_vs_pass(&worlds[0], db, me, pl, weights, leaf_net),
        );
        let q_for_score = match self.solve {
            Solve::Pooled => solved.q_aligned(theirs),
            _ => expand_q(&solved.q, worlds.len(), chance_n),
        };
        let br_us_v = expected_vs_q_per_world(
            worlds,
            db,
            me,
            &br_us,
            theirs,
            &q_for_score,
            weights,
            leaf_net,
        );
        if br_us_v - solved.value > 1e-3 && !mine.iter().any(|p| p == &br_us) {
            add_row(
                worlds, db, me, mine, theirs, payoffs, br_us, weights, leaf_net,
            );
            added = true;
        }

        let our_topk = top_support(&solved.p, support);
        match self.solve {
            Solve::PerHand => {
                let n_hands = worlds.len() / chance_n;
                for h in 0..n_hands {
                    let base = h * chance_n;
                    let slice = &worlds[base..base + chance_n];
                    let mut world_val = 0.0f32;
                    for c in 0..chance_n {
                        world_val += world_value(&payoffs[base + c], &solved.p, &solved.q[h]);
                    }
                    world_val /= chance_n as f32;
                    let opp_v = 1.0 - world_val;
                    let br = {
                        let mine_r = &*mine;
                        let mix_r = &our_topk;
                        climb_scored(&worlds[base], db, 1 - me, &mut self.rng, None, |pl| {
                            score_opp_vs_mix_avg(
                                slice, db, me, pl, mine_r, mix_r, weights, leaf_net,
                            )
                        })
                    };
                    let br_v = score_opp_vs_mix_avg(
                        slice, db, me, &br, mine, &our_topk, weights, leaf_net,
                    );
                    if br_v - opp_v > 1e-3
                        && !theirs[base].iter().any(|p| p == &br)
                        && validate(&worlds[base], db, 1 - me, &br).is_ok()
                    {
                        for c in 0..chance_n {
                            if validate(&worlds[base + c], db, 1 - me, &br).is_ok()
                                && !theirs[base + c].iter().any(|p| p == &br)
                            {
                                add_col(
                                    &worlds[base + c],
                                    db,
                                    me,
                                    mine,
                                    &mut theirs[base + c],
                                    &mut payoffs[base + c],
                                    br.clone(),
                                    weights,
                                    leaf_net,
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
                        climb_scored(world, db, 1 - me, &mut self.rng, None, |pl| {
                            score_opp_vs_mix(world, db, me, pl, mine_r, mix_r, weights, leaf_net)
                        })
                    };
                    let br_v = score_opp_vs_mix(
                        &worlds[w], db, me, &br, mine, &our_topk, weights, leaf_net,
                    );
                    if br_v - opp_v > 1e-3
                        && !theirs[w].iter().any(|p| p == &br)
                        && validate(&worlds[w], db, 1 - me, &br).is_ok()
                    {
                        add_col(
                            &worlds[w],
                            db,
                            me,
                            mine,
                            &mut theirs[w],
                            &mut payoffs[w],
                            br,
                            weights,
                            leaf_net,
                        );
                        added = true;
                    }
                }
            }
            Solve::Pooled => {
                let br = {
                    let world = &worlds[0];
                    let mine_r = &*mine;
                    let mix_r = &our_topk;
                    climb_scored(world, db, 1 - me, &mut self.rng, None, |pl| {
                        score_opp_vs_mix(world, db, me, pl, mine_r, mix_r, weights, leaf_net)
                    })
                };
                let br_v =
                    score_opp_vs_mix(&worlds[0], db, me, &br, mine, &our_topk, weights, leaf_net);
                let opp_v = 1.0 - solved.value;
                if br_v - opp_v > 1e-3 {
                    for w in 0..worlds.len() {
                        if !theirs[w].iter().any(|p| p == &br)
                            && validate(&worlds[w], db, 1 - me, &br).is_ok()
                        {
                            add_col(
                                &worlds[w],
                                db,
                                me,
                                mine,
                                &mut theirs[w],
                                &mut payoffs[w],
                                br.clone(),
                                weights,
                                leaf_net,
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
        // Pooled: expand padded mix onto each world's own columns by summing
        // weights that collapse onto the same plan index.
        let q0 = self.q.first().cloned().unwrap_or_default();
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
    worlds: &[State],
    db: &CardDb,
    me: usize,
    opp_plan: &Plan,
    mine: &[Plan],
    mix: &[(usize, f32)],
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) -> f32 {
    if worlds.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for world in worlds {
        sum += score_opp_vs_mix(world, db, me, opp_plan, mine, mix, weights, leaf_net);
    }
    sum / worlds.len() as f32
}

fn fill_payoffs(
    worlds: &[State],
    db: &CardDb,
    me: usize,
    mine: &[Plan],
    theirs: &[Vec<Plan>],
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) -> Vec<Vec<Vec<f32>>> {
    worlds
        .iter()
        .enumerate()
        .map(|(w, world)| {
            mine.iter()
                .map(|mi| {
                    theirs[w]
                        .iter()
                        .map(|th| payoff_me(world, db, me, mi, th, weights, leaf_net))
                        .collect()
                })
                .collect()
        })
        .collect()
}

fn add_row(
    worlds: &[State],
    db: &CardDb,
    me: usize,
    mine: &mut Vec<Plan>,
    theirs: &[Vec<Plan>],
    payoffs: &mut [Vec<Vec<f32>>],
    plan: Plan,
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) {
    for (w, world) in worlds.iter().enumerate() {
        let row: Vec<f32> = theirs[w]
            .iter()
            .map(|th| payoff_me(world, db, me, &plan, th, weights, leaf_net))
            .collect();
        payoffs[w].push(row);
    }
    mine.push(plan);
}

fn add_col(
    world: &State,
    db: &CardDb,
    me: usize,
    mine: &[Plan],
    theirs_w: &mut Vec<Plan>,
    payoffs_w: &mut [Vec<f32>],
    plan: Plan,
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) {
    for (i, mi) in mine.iter().enumerate() {
        payoffs_w[i].push(payoff_me(world, db, me, mi, &plan, weights, leaf_net));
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

fn score_us_vs_mix(
    worlds: &[State],
    world_ids: &[usize],
    db: &CardDb,
    me: usize,
    plan: &Plan,
    theirs: &[Vec<Plan>],
    mix: &[Vec<(usize, f32)>],
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) -> f32 {
    if world_ids.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for &w in world_ids {
        let mut u = 0.0f32;
        for &(j, q) in &mix[w] {
            if j >= theirs[w].len() {
                continue;
            }
            u += q * payoff_me(&worlds[w], db, me, plan, &theirs[w][j], weights, leaf_net);
        }
        sum += u;
    }
    sum / world_ids.len() as f32
}

fn score_opp_vs_mix(
    world: &State,
    db: &CardDb,
    me: usize,
    opp_plan: &Plan,
    mine: &[Plan],
    mix: &[(usize, f32)],
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) -> f32 {
    let mut u = 0.0f32;
    for &(i, p) in mix {
        if i >= mine.len() {
            continue;
        }
        u += p * (1.0 - payoff_me(world, db, me, &mine[i], opp_plan, weights, leaf_net));
    }
    u
}

fn expected_vs_q_per_world(
    worlds: &[State],
    db: &CardDb,
    me: usize,
    plan: &Plan,
    theirs: &[Vec<Plan>],
    q: &[Vec<f32>],
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) -> f32 {
    if worlds.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for (w, world) in worlds.iter().enumerate() {
        let qw = if w < q.len() { &q[w] } else { &q[0] };
        let mut u = 0.0f32;
        for (j, their) in theirs[w].iter().enumerate() {
            let wj = qw.get(j).copied().unwrap_or(0.0);
            u += wj * payoff_me(world, db, me, plan, their, weights, leaf_net);
        }
        sum += u;
    }
    sum / worlds.len() as f32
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

fn payoff_me(
    world: &State,
    db: &CardDb,
    me: usize,
    mine: &Plan,
    their: &Plan,
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) -> f32 {
    payoff_me_leaf(world, db, me, mine, their, weights, leaf_net).1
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
) -> f32 {
    let mine = candidates(
        leaf, db, me, n_cands, rng, weights, cand_net, order, 0, None,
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
    worlds: &[State],
    db: &CardDb,
    me: usize,
    mine: &Plan,
    theirs: &[Vec<Plan>],
    cols: usize,
    weights: &EvalWeights,
    leaf_net: Option<&ValueNet>,
) -> Vec<f32> {
    let nw = worlds.len().max(1) as f32;
    let mut row = vec![0.0f32; cols];
    for j in 0..cols {
        let mut sum = 0.0f32;
        for (w, world) in worlds.iter().enumerate() {
            let their = &theirs[w];
            let tj = their.len().saturating_sub(1).min(j);
            sum += payoff_me(world, db, me, mine, &their[tj], weights, leaf_net);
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

fn pick_row(
    rng: &mut Rng,
    p: &[f32],
    deterministic: bool,
    purify: Option<f32>,
    minw: f32,
) -> usize {
    if deterministic {
        return argmax(p);
    }
    if let Some(th) = purify {
        let i = argmax(p);
        if p.get(i).copied().unwrap_or(0.0) >= th {
            return i;
        }
    }
    if minw > 0.0 {
        let mut filtered: Vec<f32> = p.iter().map(|&x| if x < minw { 0.0 } else { x }).collect();
        let s: f32 = filtered.iter().sum();
        if s <= 0.0 || !s.is_finite() {
            return argmax(p);
        }
        for x in &mut filtered {
            *x /= s;
        }
        return sample_discrete(rng, &filtered);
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
    t0: Option<Instant>,
) {
    if !matrix_log_enabled() {
        return;
    }
    let ms = t0
        .map(|t| t.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    eprintln!(
        "[matrix] rows={rows} cols={cols} oracle={oracle_used}/{oracle_max} value {value_before:.4}->{value_after:.4} {ms:.1}ms"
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
    for t in 0..iters {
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
    let inv_w = 1.0 / nw as f32;
    for t in 0..iters {
        let p = regret_strategy(&r_row);
        let q: Vec<Vec<f32>> = r_col.iter().map(|r| regret_strategy(r)).collect();
        let mut u = vec![0.0f32; n];
        for w in 0..nw {
            let m = ms[w];
            for i in 0..n {
                for j in 0..m {
                    u[i] += inv_w * a[w][i][j] * q[w][j];
                }
            }
        }
        let mut v: Vec<Vec<f32>> = ms.iter().map(|&m| vec![0.0f32; m]).collect();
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
        assert_eq!(pick_row(&mut rng, &p, false, Some(0.6), 0.0), 0);
        // Below the threshold, sample (seed 1 is deterministic for this p).
        let mut rng = Rng::new(1);
        let idx = pick_row(&mut rng, &p, false, Some(0.9), 0.0);
        let mut rng2 = Rng::new(1);
        assert_eq!(idx, sample_discrete(&mut rng2, &p));
    }

    #[test]
    fn pick_row_minw_never_samples_below_floor() {
        let p = vec![0.001, 0.4, 0.599];
        for seed in 1u64..400 {
            let mut rng = Rng::new(seed);
            let i = pick_row(&mut rng, &p, false, None, 0.02);
            assert_ne!(i, 0, "seed {seed} sampled weight 0.001 under minw=0.02");
        }
        // Everything below the floor → argmax.
        let tiny = vec![0.001, 0.002, 0.003];
        for seed in 1u64..50 {
            let mut rng = Rng::new(seed);
            assert_eq!(pick_row(&mut rng, &tiny, false, None, 0.02), 2);
        }
    }

    #[test]
    fn pick_row_minw_zero_matches_sample_discrete() {
        let p = vec![0.05, 0.15, 0.8];
        for seed in 1u64..200 {
            let mut a = Rng::new(seed);
            let mut b = Rng::new(seed);
            assert_eq!(
                pick_row(&mut a, &p, false, None, 0.0),
                sample_discrete(&mut b, &p),
                "seed {seed}"
            );
        }
    }

    #[test]
    fn matrix_options_parse_and_display_round_trip() {
        for s in [
            "",
            "solve=world",
            "solve=world,oracle=2",
            "solve=world,oracle=2,rm_plus=1",
            "solve=world,purify=0.6",
            "deadprune=0",
            "minw=0.02",
            "deadprune=0,minw=0.02",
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
        let def = MatrixOptions::parse("").unwrap();
        assert!(def.deadprune);
        assert_eq!(def.minw, 0.0);
        assert_eq!(def.to_string(), "");
        let off = MatrixOptions::parse("deadprune=0,minw=0.02").unwrap();
        assert!(!off.deadprune);
        assert_eq!(off.minw, 0.02);
        assert_eq!(off.to_string(), "deadprune=0,minw=0.02");
        let e = MatrixOptions::parse("solve=hand,deep=6").unwrap_err();
        assert!(e.contains("solve=pooled") && e.contains("deep=6"), "{e}");
        let e = MatrixOptions::parse("oracle=2,deep=6").unwrap_err();
        assert!(e.contains("oracle=0") && e.contains("deep=6"), "{e}");
        let e = MatrixOptions::parse("solve=world,deep=1").unwrap_err();
        assert!(e.contains("solve=world"), "{e}");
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
}
