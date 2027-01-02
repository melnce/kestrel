//! Thin WASM wrapper. JSON strings in and out — the client has no game logic.

use kestrel_engine::bot::{
    known_deck_present, sample_opponent_cards, unknown_hand_card, DeckInfo, GreedyPolicy,
    MatrixPolicy, OppPrior, Policy, PolicyNet, PolicySpec, ValueNet, WeightedLists,
};
use kestrel_engine::db::{CardDb, CardId, Deck, LocId};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::{self, Plan, PlanState};
use kestrel_engine::record::{self, Record};
use kestrel_engine::rng::Rng;
use kestrel_engine::sim;
use kestrel_engine::snapshot;
use kestrel_engine::state::{Outcome, Phase, State, LOCATIONS, SPACES};
use kestrel_engine::view;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

/// When true, matrix/greedy/strongest see only a masked copy of the state
/// (player `p`'s information set). Flip to false to demonstrate the no-peek
/// test failing.
const APPLY_INFO_MASK: bool = true;

/// Matrix options for the sandbox "strongest" bot. `strongest_spec()` prefixes
/// `matrix@` or `matrix-net:<bundled>@` depending on whether a net is loaded.
const STRONGEST_OPTS: &str = "oracle=2,worlds=8,cands=32,anchors=16,mutate=8,mull=256";
/// Larger search (~4× pairs). Off in this PR unless `?bigsearch=1` forces it.
const STRONGEST_OPTS_PAR: &str = "oracle=2,worlds=16,cands=64,anchors=32,mutate=8,mull=256";
/// Today's options plus a next-round refine of the top mix cells in all 128
/// sampled worlds, one sub-world each (`top2sw=1`), with `oppm=100`, `omown=1`,
/// `lean=1`. Live-setting match (`worlds=128,top2=6,top2w=128,lean=1` vs the
/// previous live bot `worlds=64,top2=5,top2w=64` with no `lean`, other live
/// options and sibD_dist both sides, closed lists, `decks/meta`, 5,000 games):
/// 2,579–2,420 with 1 draw, 2,500 pairs, pair score 0.5159 [0.5045, 0.5273],
/// +11.1 Elo [+3.1, +19.0], about the same time per move (browser median
/// 10.0 s on both sides with 4 helpers). Prototype `a4797bb6` on main
/// `0c31b796` plays identically.
/// Live-setting match vs previous live (sibD_big_rank + sibD_big_rank50,
/// `worlds=24,top2w=24`), closed lists, `decks/meta`, first 2,450 of 2,900:
/// 1,342–1,107 with 1 draw, 1,225 pairs, pair score 0.5480 [0.5312, 0.5647],
/// +33.4 Elo [+21.7, +45.2], native 0.96× / browser 0.94× at 4 helpers.
/// Last 450 games cannot change the verdict. Card data before 0.9.1
/// (commit 4cce92b).
const STRONGEST_OPTS_TOP2: &str =
    "oracle=2,worlds=128,cands=32,anchors=16,mutate=8,mull=256,top2=6,top2w=128,top2sw=1,oppm=100,omown=1,lean=1";
/// Flip to true (one line) after the large setting's strength test finishes.
const PAR_USES_LARGE_OPTS: bool = false;
/// On after a paired test of `top2=5,top2w=3` vs today's options (538–461 /
/// 1,000 games, ~+27 Elo). `top2w=8` vs `top2w=3` at the live setting:
/// 1,983–1,815–2 over 3,800 games, ~+15 Elo [+4, +26], ~2.35× time/move.
/// Combo (this string vs live sibD_big `worlds=8,top2w=8`): 1,514–1,386
/// with 0 draws over 2,900 games, 1,450 pairs, pair score 0.5221 [0.5062,
/// 0.5379], +15.3 Elo [+4.3, +26.4], about 2.2× native / about 2.3× browser.
/// Pair alone vs sibD_big at worlds=4,cands=24,anchors=12, open lists, 8,000
/// games: 4,090–3,905 with 5 draws, +8.0 Elo [+1.7, +14.4].
/// Live-setting match of [`STRONGEST_OPTS_TOP2`] + sibD_dist vs previous
/// live (sibD_big_rank + sibD_big_rank50, worlds=24,top2w=24): 1,342–1,107
/// with 1 draw over first 2,450 of 2,900, 1,225 pairs, pair score 0.5480
/// [0.5312, 0.5647], +33.4 Elo [+21.7, +45.2], native 0.96× / browser
/// 0.94× at 4 helpers. Last 450 cannot change the verdict. Card data
/// before 0.9.1 (commit 4cce92b).
/// With this flag on, every strongest plan uses [`STRONGEST_OPTS_TOP2`],
/// including 0 helpers / no SharedArrayBuffer (inline in the bot worker).
/// `?top2=0` turns top2 off; `?top2=1` forces it. Coach and mulligan stay on
/// [`STRONGEST_OPTS`]. `?oppm=P` (0..=100) replaces `oppm=` in the live
/// string (or appends if missing). `?oppm=0` drops `oppm=` so the string
/// plays without opponent-view mix. `?omown=1` / `?omown=0` overlay
/// `omown=` the same way; live ships `omown=1`. `?lean=1` / `?lean=0`
/// overlay `lean=` the same way; live ships `lean=1`.
const PAR_USES_TOP2: bool = true;
/// Large options need this many live helpers (plus the coordinator) when
/// [`PAR_USES_LARGE_OPTS`] is on. `?bigsearch=1` bypasses the gate.
const MIN_HELPERS_LARGE: u32 = 4;
/// Flip after a paired test of the weighted closed-deck prior vs today's
/// known-deck / uniform sampler. Helpers receive already-determinized worlds
/// (`encode_worlds` → `parSetWorlds`); they do not re-sample, so they see the
/// same worlds as the coordinator regardless of this flag.
const USE_WEIGHTED_PRIOR: bool = false;

mod coach;
mod par;
mod puzzles;

thread_local! {
    /// Last matrix/strongest decision (plan, mix, probability bits, value bits).
    /// Test-only: Playwright identity compares more than the sampled move.
    static LAST_SEARCH: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn remember_search(pol: &MatrixPolicy, plan: &Plan) {
    let payload = match (pol.last_mix(), pol.last_value()) {
        (Some((mix, weights)), Some(v)) => json!({
            "plan": plan,
            "mix": mix,
            "pBits": weights.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "vBits": v.to_bits(),
        }),
        _ => Value::Null,
    };
    LAST_SEARCH.with(|s| *s.borrow_mut() = Some(payload.to_string()));
}

fn clear_search() {
    LAST_SEARCH.with(|s| *s.borrow_mut() = None);
}

#[cfg(kestrel_bundled_net)]
const BUNDLED_NET_BYTES: Option<&[u8]> =
    Some(include_bytes!(concat!(env!("OUT_DIR"), "/strongest.json")));
#[cfg(not(kestrel_bundled_net))]
const BUNDLED_NET_BYTES: Option<&[u8]> = None;

#[cfg(kestrel_bundled_pnet)]
const BUNDLED_PNET_BYTES: Option<&[u8]> = Some(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/strongest_pnet.json"
)));
#[cfg(not(kestrel_bundled_pnet))]
const BUNDLED_PNET_BYTES: Option<&[u8]> = None;

#[cfg(target_arch = "wasm32")]
mod js_console {
    use wasm_bindgen::prelude::*;
    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_namespace = console)]
        pub fn warn(s: &str);
    }
}

fn log_warn(msg: &str) {
    #[cfg(target_arch = "wasm32")]
    js_console::warn(msg);
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("{msg}");
}

#[cfg(test)]
fn strongest_spec() -> String {
    if strongest_net().is_some() {
        format!("matrix-net:<bundled>@{STRONGEST_OPTS}")
    } else {
        format!("matrix@{STRONGEST_OPTS}")
    }
}

fn bundled_net_bytes() -> Option<&'static [u8]> {
    BUNDLED_NET_BYTES.filter(|b| !b.is_empty())
}

/// Parse a net.json against the bundled card db. Returns `None` on any failure
/// (and logs one warning). Unknown vocab ids map to `<unknown>` the same way
/// native `ValueNet::load_with_db` does.
fn try_load_net(bytes: &[u8], db: &CardDb) -> Option<Arc<ValueNet>> {
    match ValueNet::from_bytes_with_db(bytes, Some(db)) {
        Ok(net) => Some(Arc::new(net)),
        Err(e) => {
            log_warn(&format!(
                "kestrel: bundled value net failed to load ({e}); falling back to matrix@{STRONGEST_OPTS}"
            ));
            None
        }
    }
}

/// Parsed bundled net, or `None` if missing / unloadable. Parsed once.
pub(crate) fn strongest_net() -> Option<Arc<ValueNet>> {
    static NET: std::sync::OnceLock<Option<Arc<ValueNet>>> = std::sync::OnceLock::new();
    NET.get_or_init(|| {
        let bytes = match bundled_net_bytes() {
            Some(b) => b,
            None => return None,
        };
        try_load_net(bytes, db())
    })
    .clone()
}

fn bundled_pnet_bytes() -> Option<&'static [u8]> {
    BUNDLED_PNET_BYTES.filter(|b| !b.is_empty())
}

/// Parse a policy-net JSON against the bundled card db. Returns `None` on any
/// failure (and logs one warning). Strongest then continues without a pnet.
fn try_load_pnet(bytes: &[u8], db: &CardDb) -> Option<Arc<PolicyNet>> {
    match PolicyNet::from_bytes_with_db(bytes, Some(db)) {
        Ok(net) => Some(Arc::new(net)),
        Err(e) => {
            log_warn(&format!(
                "kestrel: bundled policy net failed to load ({e}); strongest continues without pnet"
            ));
            None
        }
    }
}

/// Parsed bundled policy net, or `None` if missing / unloadable. Parsed once.
pub(crate) fn strongest_pnet() -> Option<Arc<PolicyNet>> {
    static NET: std::sync::OnceLock<Option<Arc<PolicyNet>>> = std::sync::OnceLock::new();
    NET.get_or_init(|| {
        let bytes = match bundled_pnet_bytes() {
            Some(b) => b,
            None => return None,
        };
        try_load_pnet(bytes, db())
    })
    .clone()
}

fn net_label(net: &ValueNet, json_len: usize) -> String {
    if let Some(name) = net
        .meta
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return name.to_string();
    }
    if let Some(gen) = net.meta.get("gen") {
        if let Some(s) = gen.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            return s.to_string();
        }
        if let Some(n) = gen.as_u64() {
            return format!("gen{n}");
        }
    }
    let mb = json_len as f64 / 1_000_000.0;
    format!("({mb:.1} MB)")
}

fn strongest_description_for(
    net: Option<&ValueNet>,
    json_len: Option<usize>,
    has_pnet: bool,
) -> String {
    match (net, json_len, has_pnet) {
        (Some(net), Some(len), true) => format!(
            "Strongest: value net {} + policy net + double oracle, 8x32",
            net_label(net, len)
        ),
        (Some(net), Some(len), false) => format!(
            "Strongest: value net {} + double oracle, 8x32",
            net_label(net, len)
        ),
        _ => "Strongest: double oracle, 8 worlds x 32 candidates (~0.3-0.9 s per round)".into(),
    }
}

fn strongest_description() -> String {
    strongest_description_for(
        strongest_net().as_deref(),
        bundled_net_bytes().map(|b| b.len()),
        strongest_pnet().is_some(),
    )
}

mod bundle;
use crate::bundle::{bundle, card_text, catalog_json, loc_text, version as bundle_version};

#[wasm_bindgen]
pub fn catalog() -> String {
    catalog_json()
}

#[wasm_bindgen]
pub fn version() -> String {
    bundle_version().to_string()
}

/// Policies the sandbox can run, with a one-line description each.
#[wasm_bindgen(js_name = botPolicies)]
pub fn bot_policies() -> String {
    json!([
        {
            "id": "strongest",
            "description": strongest_description()
        },
        {
            "id": "matrix",
            "description": "B1: determinized worlds + regret matching"
        },
        {
            "id": "greedy",
            "description": "B1: greedy hill-climb on one determinized world"
        },
        {
            "id": "random",
            "description": "Uniform random legal plays (including stop)"
        },
        {
            "id": "eager",
            "description": "Random legal plays until none remain"
        }
    ])
    .to_string()
}

pub(crate) fn db() -> &'static CardDb {
    &bundle().db
}

pub(crate) struct Inner {
    pub(crate) state: State,
    rec: Record,
    pub(crate) loc_pool: Vec<LocId>,
    /// Bot information: Closed (ladder default) or Open (known remaining list).
    pub(crate) deck_info: DeckInfo,
}

impl Clone for Inner {
    fn clone(&self) -> Self {
        Inner {
            state: self.state.clone(),
            rec: self.rec.clone(),
            loc_pool: self.loc_pool.clone(),
            deck_info: self.deck_info,
        }
    }
}

impl Inner {
    pub(crate) fn new(seed: u64, deck_a: &str, deck_b: &str) -> Result<Self, String> {
        let db = db();
        let a = parse_deck(deck_a)?;
        let b = parse_deck(deck_b)?;
        let ids_a = db.deck(&a).map_err(|e| e.to_string())?;
        let ids_b = db.deck(&b).map_err(|e| e.to_string())?;
        let pool = db.default_location_pool();
        if pool.is_empty() {
            return Err("no supported locations".into());
        }
        let state = game::new_game(
            db,
            &Setup {
                decks: [ids_a, ids_b],
                location_pool: pool.clone(),
                seed,
            },
        );
        let rec = Record {
            version: record::VERSION,
            start: snapshot::save(db, &state),
            mulligans: [0, 0],
            rounds: Vec::new(),
            meta: json!({
                "seed": seed,
                "decks": [a.name, b.name],
            }),
        };
        Ok(Inner {
            state,
            rec,
            loc_pool: pool,
            deck_info: DeckInfo::Closed,
        })
    }

    fn from_snapshot(json: &str) -> Result<Self, String> {
        let db = db();
        let state = snapshot::load(db, json)?;
        let rec = Record {
            version: record::VERSION,
            start: json.to_string(),
            mulligans: [0, 0],
            rounds: Vec::new(),
            meta: json!({ "from": "snapshot" }),
        };
        Ok(Inner {
            state,
            rec,
            loc_pool: db.default_location_pool(),
            deck_info: DeckInfo::Closed,
        })
    }

    fn from_record(json: &str, upto_rounds: usize) -> Result<Self, String> {
        let db = db();
        let mut rec: Record = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let n = upto_rounds.min(rec.rounds.len());
        rec.rounds.truncate(n);
        let state = record::replay(db, &rec, n)?;
        Ok(Inner {
            state,
            rec,
            loc_pool: db.default_location_pool(),
            deck_info: DeckInfo::Closed,
        })
    }

    fn snapshot(&self) -> String {
        snapshot::save(db(), &self.state)
    }

    fn record_json(&self) -> String {
        serde_json::to_string(&self.rec).expect("record serialises")
    }

    fn view(&self, viewer: i32) -> Result<String, String> {
        view_json(db(), &self.state, viewer)
    }

    pub(crate) fn mulligan(&mut self, p: usize, mask: u8) -> Result<(), String> {
        if p > 1 {
            return Err("player must be 0 or 1".into());
        }
        if self.state.phase != Phase::Mulligan {
            return Err("not in mulligan".into());
        }
        if self.state.players[p].mulliganed {
            return Err(format!("player {p} already mulliganed"));
        }
        self.rec.mulligans[p] = mask;
        game::mulligan(db(), &mut self.state, p, mask);
        Ok(())
    }

    fn parse_plan(plan_json: &str) -> Result<Plan, String> {
        if plan_json.trim().is_empty() {
            Ok(Vec::new())
        } else {
            serde_json::from_str(plan_json).map_err(|e| format!("plan json: {e}"))
        }
    }

    fn plan_state(&self, p: usize, plan_json: &str) -> Result<PlanState, String> {
        let plan = Self::parse_plan(plan_json)?;
        let mut ps = PlanState::new(&self.state, p);
        for play in &plan {
            ps.apply(&self.state, db(), p, play);
        }
        Ok(ps)
    }

    fn legal_plays(&self, p: usize, plan_so_far: &str) -> Result<String, String> {
        if p > 1 {
            return Err("player must be 0 or 1".into());
        }
        if self.state.phase != Phase::Plan {
            return Ok("[]".into());
        }
        let ps = self.plan_state(p, plan_so_far)?;
        let legal = plan::legal_plays(&self.state, db(), p, &ps);
        serde_json::to_string(&legal).map_err(|e| e.to_string())
    }

    /// View with this player's planned Moves already applied (plain relocation).
    /// Opponent plans are not applied; `view_json` still hides the other hand.
    fn plan_view(&self, p: usize, plan_json: &str, viewer: i32) -> Result<String, String> {
        if p > 1 {
            return Err("player must be 0 or 1".into());
        }
        let ps = self.plan_state(p, plan_json)?;
        let view_st = plan::planning_view(&self.state, p, &ps);
        view_json(db(), &view_st, viewer)
    }

    fn plan_mana_left(&self, p: usize, plan_json: &str) -> Result<i32, String> {
        if p > 1 {
            return Err("player must be 0 or 1".into());
        }
        Ok(self.plan_state(p, plan_json)?.mana_left)
    }

    fn validate(&self, p: usize, plan_json: &str) -> Result<i32, String> {
        if p > 1 {
            return Err("player must be 0 or 1".into());
        }
        let plan: Plan = serde_json::from_str(plan_json).map_err(|e| format!("plan json: {e}"))?;
        Ok(match plan::validate(&self.state, db(), p, &plan) {
            Ok(()) => -1,
            Err(i) => i as i32,
        })
    }

    fn resolve(&mut self, plan_a: &str, plan_b: &str) -> Result<String, String> {
        if self.state.phase != Phase::Plan {
            return Err("not in planning".into());
        }
        let a: Plan = serde_json::from_str(plan_a).map_err(|e| format!("plan A: {e}"))?;
        let b: Plan = serde_json::from_str(plan_b).map_err(|e| format!("plan B: {e}"))?;
        self.rec.rounds.push([a.clone(), b.clone()]);
        let (accepted, steps) = game::resolve_round_steps(db(), &mut self.state, [&a, &b]);
        let steps: Result<Vec<Value>, String> = steps
            .into_iter()
            .map(|s| {
                let view = serde_json::from_str::<Value>(&view_json(db(), &s.state, -1)?)
                    .map_err(|e| e.to_string())?;
                Ok(json!({
                    "label": s.label,
                    "view": view,
                }))
            })
            .collect();
        serde_json::to_string(&json!({
            "accepted": accepted,
            "steps": steps?,
        }))
        .map_err(|e| e.to_string())
    }

    fn bot_plan(&self, policy: &str, p: usize, seed: u64) -> Result<String, String> {
        if p > 1 {
            return Err("player must be 0 or 1".into());
        }
        clear_search();
        let plan = match policy {
            "random" | "eager" => {
                let mut rng = Rng::new(seed);
                sim::bot_plan(policy, &self.state, db(), p, &mut rng)?
            }
            "matrix" | "greedy" => {
                let st = policy_state(&self.state, p, seed, self.deck_info);
                match policy {
                    "matrix" => {
                        let mut pol = MatrixPolicy::new(seed);
                        pol.deck_info = self.deck_info;
                        if self.deck_info == DeckInfo::Closed {
                            pol = pol.with_prior(sandbox_prior().clone());
                        }
                        pol.set_scorer(par::wasm_scorer());
                        let plan = pol.plan(&st, db(), p, &self.loc_pool);
                        remember_search(&pol, &plan);
                        plan
                    }
                    "greedy" => {
                        let mut pol = GreedyPolicy::new(seed);
                        pol.deck_info = self.deck_info;
                        pol.plan(&st, db(), p, &self.loc_pool)
                    }
                    _ => unreachable!(),
                }
            }
            "strongest" => self.strongest_play_plan(p, seed, strongest_net(), strongest_pnet())?,
            other => {
                let spec =
                    PolicySpec::parse(other).map_err(|_| format!("unknown policy {other}"))?;
                let PolicySpec::Matrix(opts) = spec else {
                    return Err(format!("unknown policy {other}"));
                };
                let st = policy_state(&self.state, p, seed, self.deck_info);
                let mut pol = MatrixPolicy::new(seed);
                pol.deck_info = self.deck_info;
                pol.apply_options(&opts);
                if self.deck_info == DeckInfo::Closed {
                    pol = pol.with_prior(sandbox_prior().clone());
                }
                pol.set_scorer(par::wasm_scorer());
                let plan = pol.plan(&st, db(), p, &self.loc_pool);
                remember_search(&pol, &plan);
                plan
            }
        };
        serde_json::to_string(&plan).map_err(|e| e.to_string())
    }

    fn strongest_play_plan(
        &self,
        p: usize,
        seed: u64,
        net: Option<Arc<ValueNet>>,
        pnet: Option<Arc<PolicyNet>>,
    ) -> Result<Plan, String> {
        self.strongest_plan(p, seed, net, pnet)
    }

    fn strongest_plan(
        &self,
        p: usize,
        seed: u64,
        net: Option<Arc<ValueNet>>,
        pnet: Option<Arc<PolicyNet>>,
    ) -> Result<Plan, String> {
        self.strongest_plan_with(p, seed, net, pnet, &strongest_opts())
    }

    fn strongest_plan_with(
        &self,
        p: usize,
        seed: u64,
        net: Option<Arc<ValueNet>>,
        pnet: Option<Arc<PolicyNet>>,
        opts: &str,
    ) -> Result<Plan, String> {
        let st = policy_state(&self.state, p, seed, self.deck_info);
        let mut pol = strongest_matrix_opts(seed, self.deck_info, net, pnet, opts)?;
        pol.set_scorer(par::wasm_scorer());
        let plan = pol.plan(&st, db(), p, &self.loc_pool);
        remember_search(&pol, &plan);
        Ok(plan)
    }

    fn bot_mulligan(&self, policy: &str, p: usize, seed: u64) -> Result<u8, String> {
        if p > 1 {
            return Err("player must be 0 or 1".into());
        }
        match policy {
            "random" | "eager" => {
                let mut rng = Rng::new(seed);
                sim::bot_mulligan(policy, &mut rng)
            }
            "matrix" => {
                let st = policy_state(&self.state, p, seed, self.deck_info);
                let mut pol = MatrixPolicy::new(seed);
                pol.deck_info = self.deck_info;
                if self.deck_info == DeckInfo::Closed {
                    pol = pol.with_prior(sandbox_prior().clone());
                }
                Ok(pol.mulligan(&st, db(), p, &self.loc_pool))
            }
            "strongest" => {
                let st = policy_state(&self.state, p, seed, self.deck_info);
                let mut pol =
                    strongest_matrix(seed, self.deck_info, strongest_net(), strongest_pnet())?;
                Ok(pol.mulligan(&st, db(), p, &self.loc_pool))
            }
            "greedy" => {
                let st = policy_state(&self.state, p, seed, self.deck_info);
                let mut pol = GreedyPolicy::new(seed);
                pol.deck_info = self.deck_info;
                Ok(pol.mulligan(&st, db(), p, &self.loc_pool))
            }
            other => Err(format!("unknown policy {other}")),
        }
    }
}

pub(crate) fn strongest_matrix(
    seed: u64,
    deck_info: DeckInfo,
    net: Option<Arc<ValueNet>>,
    pnet: Option<Arc<PolicyNet>>,
) -> Result<MatrixPolicy, String> {
    strongest_matrix_opts(seed, deck_info, net, pnet, STRONGEST_OPTS)
}

pub(crate) fn strongest_matrix_opts(
    seed: u64,
    deck_info: DeckInfo,
    net: Option<Arc<ValueNet>>,
    pnet: Option<Arc<PolicyNet>>,
    opts: &str,
) -> Result<MatrixPolicy, String> {
    let spec = if net.is_some() {
        format!("matrix-net:<bundled>@{opts}")
    } else {
        format!("matrix@{opts}")
    };
    let parsed = PolicySpec::parse(&spec)?;
    let opts = parsed
        .matrix_options()
        .ok_or_else(|| format!("{spec} is not a matrix spec"))?;
    debug_assert!(
        opts.pnet.is_none(),
        "STRONGEST_OPTS must not contain pnet= (wasm has no filesystem); got {spec}"
    );
    let mut pol = MatrixPolicy::new(seed);
    pol.deck_info = deck_info;
    pol.worlds = 8;
    pol.cands = 12;
    pol.apply_options(opts);
    pol.value = net;
    // Attach a preloaded pnet after apply_options (which resets `pnet` to None).
    // Only when the value net is present — same pairing as a measured native
    // `matrix-net:…@…,pnet=…` spec. `pnet_path` stays None so ensure_pnet is a
    // no-op and never tries to load a path.
    if pol.value.is_some() {
        if let Some(pn) = pnet {
            pol = pol.with_pnet(pn);
        }
    }
    if deck_info == DeckInfo::Closed {
        pol = pol.with_prior(sandbox_prior().clone());
    }
    Ok(pol)
}

/// Choose today's vs large vs top2 options from the flags, test forces, and the live pool.
/// Pure so flipping the constants stays testable. Coach and mulligan always use
/// [`STRONGEST_OPTS`]. `skip_top2` is `?top2=0`; `forced_top2` (`?top2=1`) still wins.
/// When [`PAR_USES_TOP2`] is on, strongest plans use [`STRONGEST_OPTS_TOP2`]
/// regardless of helper count or isolation.
fn choose_strongest_opts(
    par_uses_large: bool,
    forced_large: bool,
    par_uses_top2: bool,
    forced_top2: bool,
    par_active: bool,
    helpers: u32,
    skip_top2: bool,
) -> &'static str {
    if forced_large {
        return STRONGEST_OPTS_PAR;
    }
    if forced_top2 {
        return STRONGEST_OPTS_TOP2;
    }
    if par_uses_large && par_active && helpers >= MIN_HELPERS_LARGE {
        return STRONGEST_OPTS_PAR;
    }
    if skip_top2 {
        return STRONGEST_OPTS;
    }
    if par_uses_top2 {
        return STRONGEST_OPTS_TOP2;
    }
    STRONGEST_OPTS
}

fn strongest_opts() -> String {
    let base = choose_strongest_opts(
        PAR_USES_LARGE_OPTS,
        par::large_requested(),
        PAR_USES_TOP2,
        par::top2_requested(),
        par::par_active(),
        par::helpers(),
        par::skip_top2(),
    );
    overlay_lean(
        &overlay_omown(
            &overlay_oppm(base, par::oppm_requested()),
            par::omown_requested(),
        ),
        par::lean_requested(),
    )
}

/// Apply `?oppm=P` to a live options string. Replaces an existing `oppm=`
/// instead of appending a second one. `P=0` strips `oppm=` so the spec plays
/// without opponent-view mix (`oppm=0` is bit-identical to omitted).
fn overlay_oppm(base: &str, requested: Option<u32>) -> String {
    overlay_csv_key(base, "oppm", requested)
}

/// Apply `?omown=0|1`. `1` replaces or appends `omown=1`; `0` strips `omown=`.
fn overlay_omown(base: &str, requested: Option<u32>) -> String {
    overlay_csv_key(base, "omown", requested)
}

/// Apply `?lean=0|1`. `1` replaces or appends `lean=1`; `0` strips `lean=`.
fn overlay_lean(base: &str, requested: Option<u32>) -> String {
    overlay_csv_key(base, "lean", requested)
}

fn overlay_csv_key(base: &str, key: &str, requested: Option<u32>) -> String {
    let prefix = format!("{key}=");
    let Some(p) = requested else {
        return base.to_string();
    };
    if p == 0 {
        return base
            .split(',')
            .filter(|k| !k.is_empty() && !k.starts_with(&prefix))
            .collect::<Vec<_>>()
            .join(",");
    }
    let mut replaced = false;
    let mut out: Vec<String> = Vec::new();
    for k in base.split(',') {
        if k.is_empty() {
            continue;
        }
        if k.starts_with(&prefix) {
            out.push(format!("{key}={p}"));
            replaced = true;
        } else {
            out.push(k.to_string());
        }
    }
    if !replaced {
        out.push(format!("{key}={p}"));
    }
    out.join(",")
}

#[cfg(test)]
fn strongest_spec_for(has_net: bool) -> String {
    let opts = strongest_opts();
    if has_net {
        format!("matrix-net:<bundled>@{opts}")
    } else {
        format!("matrix@{opts}")
    }
}

/// Options string the sandbox strongest bot will use (for the worker log line).
#[wasm_bindgen(js_name = strongestOpts)]
pub fn strongest_opts_js() -> String {
    strongest_opts()
}

pub(crate) fn policy_state(st: &State, p: usize, seed: u64, deck_info: DeckInfo) -> State {
    if APPLY_INFO_MASK {
        mask_hidden_with(st, p, seed, deck_info)
    } else {
        st.clone()
    }
}

pub(crate) fn sandbox_prior() -> &'static OppPrior {
    static P: std::sync::OnceLock<OppPrior> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let b = bundle();
        let mut prior = OppPrior::from_db(&b.db);
        prior.known_decks = b
            .decks
            .iter()
            .filter(|d| !d.clash && !d.mine)
            .filter_map(|d| b.db.deck(&d.deck).ok())
            .collect();
        if USE_WEIGHTED_PRIOR {
            let w = WeightedLists::from_json(crate::bundle::CLOSED_DECKS_JSON, &b.db)
                .unwrap_or_else(|e| panic!("sandbox weighted prior: {e}"));
            prior.weighted = Some(Arc::new(w));
        }
        prior
    })
}

/// Mask `st` to player `p`'s information, then resample hidden cards with `seed`.
/// Closed (default): opponent unknown hand + deck are sampled from the bundle
/// prior, not the true remaining list. Open: true remaining pooled, sorted, and
/// redealt. `p`'s own deck is sorted. Unrevealed locations get a fixed
/// placeholder id. The state's RNG is `Rng::new(seed)`. Public-knowledge
/// opponent hand cards (`known_hand` tracker and non-zero `hand_deltas`)
/// and known deck copies stay. Temporary / cost-modified cards are not
/// pinned unless they are in the tracker.
#[cfg(test)]
fn mask_hidden(st: &State, p: usize, seed: u64) -> State {
    mask_hidden_with(st, p, seed, DeckInfo::Closed)
}

fn mask_hidden_with(st: &State, p: usize, seed: u64, deck_info: DeckInfo) -> State {
    let mut rng = Rng::new(seed);
    let mut st = st.clone();
    kestrel_engine::game::resample_own_known_first(&mut st, db(), p, &mut rng);
    let mut out = match deck_info {
        DeckInfo::Closed => sample_opponent_cards(&st, db(), p, sandbox_prior(), &mut rng),
        DeckInfo::Open => {
            let mut out = st.clone();
            let opp = 1 - p;
            let unknown_idx: Vec<usize> = out.players[opp]
                .hand
                .iter()
                .enumerate()
                .filter(|(_, h)| unknown_hand_card(&out, opp, h))
                .map(|(i, _)| i)
                .collect();
            let n_unknown = unknown_idx.len();
            let known_d = known_deck_present(&out, opp);
            let mut skip = known_d.clone();
            let mark_at = st.known_first_char[opp];
            let mut pool: Vec<(CardId, (i32, i32), bool)> = unknown_idx
                .iter()
                .map(|&i| (out.players[opp].hand[i].card, (0, 0), false))
                .collect();
            pool.extend(
                out.players[opp]
                    .deck
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &c)| {
                        if let Some(k) = skip.iter().position(|&id| id == c) {
                            skip.swap_remove(k);
                            return None;
                        }
                        let d = out.deck_delta[opp].get(i).copied().unwrap_or((0, 0));
                        Some((c, d, mark_at == Some(i as u16)))
                    }),
            );
            pool.sort_unstable_by_key(|&(c, d, _)| (c, d));
            if n_unknown > 0 && !pool.is_empty() {
                for i in 0..n_unknown {
                    let j = i + rng.below(pool.len() - i);
                    pool.swap(i, j);
                    out.players[opp].hand[unknown_idx[i]].card = pool[i].0;
                }
            }
            let mut deck: Vec<CardId> = pool[n_unknown..].iter().map(|(c, _, _)| *c).collect();
            let mut rest_delta: Vec<(i32, i32)> =
                pool[n_unknown..].iter().map(|(_, d, _)| *d).collect();
            let marked_in_deck = pool[n_unknown..].iter().position(|(_, _, m)| *m);
            deck.extend_from_slice(&known_d);
            rest_delta.extend(std::iter::repeat((0, 0)).take(known_d.len()));
            out.players[opp].deck = deck;
            if rest_delta.iter().all(|&d| d == (0, 0)) {
                out.deck_delta[opp].clear();
            } else {
                out.deck_delta[opp] = rest_delta;
            }
            if !unknown_idx.is_empty() {
                let resampled: Vec<_> = unknown_idx
                    .iter()
                    .map(|&i| out.players[opp].hand[i].uid)
                    .collect();
                out.hand_deltas.retain(|(u, _, _)| !resampled.contains(u));
            }
            let had_mark = mark_at.is_some();
            let mark_buff = mark_at
                .and_then(|i| st.deck_delta[opp].get(i as usize).copied())
                .unwrap_or((2, 2));
            out.known_first_char[opp] = None;
            if let Some(i) = marked_in_deck {
                out.known_first_char[opp] = Some(i as u16);
            } else if had_mark {
                kestrel_engine::game::place_known_first_char(
                    &mut out,
                    db(),
                    opp,
                    &mut rng,
                    mark_buff,
                );
            }
            out
        }
    };

    let n_me = out.players[p].deck.len();
    let mark = out.known_first_char[p];
    let mut mine: Vec<(CardId, (i32, i32), usize)> = (0..n_me)
        .map(|i| {
            (
                out.players[p].deck[i],
                out.deck_delta[p].get(i).copied().unwrap_or((0, 0)),
                i,
            )
        })
        .collect();
    mine.sort_unstable_by_key(|&(c, d, _)| (c, d));
    out.players[p].deck = mine.iter().map(|(c, _, _)| *c).collect();
    if out.deck_delta[p].is_empty() && mine.iter().all(|(_, d, _)| *d == (0, 0)) {
        // keep empty
    } else {
        out.deck_delta[p] = mine.iter().map(|(_, d, _)| *d).collect();
    }
    if let Some(m) = mark {
        if let Some(new_i) = mine.iter().position(|(_, _, old)| *old == m as usize) {
            out.known_first_char[p] = Some(new_i as u16);
        }
    }

    for loc in &mut out.locations {
        if !loc.revealed {
            loc.id = 0;
        }
    }
    out.rng = Rng::new(seed);
    out
}

fn parse_deck_info(s: &str) -> Result<DeckInfo, JsValue> {
    match s.trim().to_ascii_lowercase().as_str() {
        "open" => Ok(DeckInfo::Open),
        "closed" | "" => Ok(DeckInfo::Closed),
        other => Err(JsValue::from_str(&format!(
            "deckInfo must be \"open\" or \"closed\", got {other}"
        ))),
    }
}

fn parse_deck(s: &str) -> Result<Deck, String> {
    let t = s.trim();
    if t.starts_with('{') {
        return serde_json::from_str(t).map_err(|e| format!("deck json: {e}"));
    }
    let name = t.trim_end_matches(".json");
    let b = bundle();
    b.decks
        .iter()
        .find(|d| d.file.trim_end_matches(".json") == name || d.deck.name == t)
        .map(|d| d.deck.clone())
        .ok_or_else(|| format!("unknown deck {s}"))
}

fn view_json(db: &CardDb, st: &State, viewer: i32) -> Result<String, String> {
    let god = viewer < 0;
    let hide_p = if god { None } else { Some(1 - viewer as usize) };
    if !god && viewer != 0 && viewer != 1 {
        return Err("viewer must be 0, 1, or -1".into());
    }
    let players: Vec<Value> = (0..2)
        .map(|p| {
            let pl = &st.players[p];
            let hide_hand = hide_p == Some(p);
            let hide_deck = !god;
            let hand = if hide_hand {
                json!({ "count": pl.hand.len() })
            } else {
                json!(pl
                    .hand
                    .iter()
                    .map(|h| {
                        let id = db.card(h.card).id.clone();
                        view::hand_card(
                            db,
                            st,
                            p,
                            h.card,
                            Some(h.uid),
                            Some(h),
                            h.cost_delta,
                            h.temporary,
                            &card_text(&id),
                        )
                    })
                    .collect::<Vec<_>>())
            };
            json!({
                "mana": pl.mana,
                "maxMana": pl.max_mana,
                "destroyed": pl.destroyed,
                "fatigue": pl.fatigue,
                "legendary": db.card(pl.legendary).id,
                "hand": hand,
                "deckCount": pl.deck.len(),
                "deck": if hide_deck { Value::Null } else { json!(pl.deck.iter().map(|c| db.card(*c).id.clone()).collect::<Vec<_>>()) },
                "graveyard": pl.graveyard.iter().map(|c| db.card(*c).id.clone()).collect::<Vec<_>>(),
                "barriers": pl.barriers.iter().map(|b| json!({
                    "hp": b.hp,
                    "max": b.max,
                    "respawned": b.respawned,
                    "shield": b.shield,
                })).collect::<Vec<_>>(),
                "emblems": pl.emblems.iter().map(|e| json!({
                    "id": db.card(e.card).id,
                    "untilEndOfRound": e.until_end_of_round,
                })).collect::<Vec<_>>(),
                "mulliganed": pl.mulliganed,
            })
        })
        .collect();
    let board: Vec<Vec<Vec<Value>>> = (0..2)
        .map(|p| {
            (0..LOCATIONS)
                .map(|l| {
                    (0..SPACES)
                        .map(|s| match &st.board[p][l][s] {
                            None => Value::Null,
                            Some(u) => view::board_unit_from(
                                db,
                                st,
                                p,
                                l,
                                s,
                                u,
                                &card_text(&db.card(u.card).id),
                            ),
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let locations: Vec<Value> = (0..LOCATIONS)
        .map(|i| {
            let l = &st.locations[i];
            if l.revealed || god {
                view::location(db, st, i, &loc_text(&db.location(l.id).id))
            } else {
                json!({ "revealed": false })
            }
        })
        .collect();
    let phase = match st.phase {
        Phase::Mulligan => "Mulligan",
        Phase::Plan => "Plan",
        Phase::Over => "Over",
    };
    let outcome = match st.outcome {
        None => Value::Null,
        Some(Outcome::Draw) => json!("draw"),
        Some(Outcome::Win(p)) => json!({ "win": p }),
    };
    serde_json::to_string(&json!({
        "round": st.round,
        "priority": st.priority,
        "phase": phase,
        "outcome": outcome,
        "viewer": viewer,
        "players": players,
        "board": board,
        "locations": locations,
        "movesThisGame": st.moves_this_game,
        "faceDown": st.face_down,
    }))
    .map_err(|e| e.to_string())
}

fn seed_from_js(seed: &JsValue) -> Result<u64, JsValue> {
    if let Some(n) = seed.as_f64() {
        if n.is_finite() && n >= 0.0 {
            return Ok(n as u64);
        }
    }
    if let Some(s) = seed.as_string() {
        return s
            .parse::<u64>()
            .map_err(|e| JsValue::from_str(&e.to_string()));
    }
    if let Ok(b) = js_sys::BigInt::new(seed) {
        if let Ok(s) = b.to_string(10) {
            let s = String::from(s);
            if let Ok(v) = s.parse::<u64>() {
                return Ok(v);
            }
        }
    }
    Err(JsValue::from_str(
        "seed must be a non-negative number, bigint, or decimal string",
    ))
}

#[wasm_bindgen]
pub struct Game {
    inner: Inner,
}

#[wasm_bindgen]
impl Game {
    #[wasm_bindgen(constructor)]
    pub fn new(seed: JsValue, deck_a: &str, deck_b: &str) -> Result<Game, JsValue> {
        let seed = seed_from_js(&seed)?;
        Inner::new(seed, deck_a, deck_b)
            .map(|inner| Game { inner })
            .map_err(JsValue::from)
    }

    #[wasm_bindgen(js_name = fromSnapshot)]
    pub fn from_snapshot(json: &str) -> Result<Game, JsValue> {
        Inner::from_snapshot(json)
            .map(|inner| Game { inner })
            .map_err(JsValue::from)
    }

    #[wasm_bindgen(js_name = fromRecord)]
    pub fn from_record(json: &str, upto_rounds: u32) -> Result<Game, JsValue> {
        Inner::from_record(json, upto_rounds as usize)
            .map(|inner| Game { inner })
            .map_err(JsValue::from)
    }

    pub fn snapshot(&self) -> String {
        self.inner.snapshot()
    }

    pub fn record(&self) -> String {
        self.inner.record_json()
    }

    #[wasm_bindgen(js_name = clone)]
    pub fn js_clone(&self) -> Game {
        Game {
            inner: self.inner.clone(),
        }
    }

    pub fn view(&self, viewer: i32) -> Result<String, JsValue> {
        self.inner.view(viewer).map_err(JsValue::from)
    }

    /// Board view with player `p`'s planned Moves already applied.
    #[wasm_bindgen(js_name = planView)]
    pub fn plan_view(&self, p: i32, plan_json: &str, viewer: i32) -> Result<String, JsValue> {
        if p < 0 {
            return Err(JsValue::from_str("player must be 0 or 1"));
        }
        self.inner
            .plan_view(p as usize, plan_json, viewer)
            .map_err(JsValue::from)
    }

    pub fn mulligan(&mut self, p: i32, mask: u8) -> Result<(), JsValue> {
        if p < 0 {
            return Err(JsValue::from_str("player must be 0 or 1"));
        }
        self.inner.mulligan(p as usize, mask).map_err(JsValue::from)
    }

    #[wasm_bindgen(js_name = legalPlays)]
    pub fn legal_plays(&self, p: i32, plan_so_far_json: &str) -> Result<String, JsValue> {
        if p < 0 {
            return Err(JsValue::from_str("player must be 0 or 1"));
        }
        self.inner
            .legal_plays(p as usize, plan_so_far_json)
            .map_err(JsValue::from)
    }

    #[wasm_bindgen(js_name = planManaLeft)]
    pub fn plan_mana_left(&self, p: i32, plan_json: &str) -> Result<i32, JsValue> {
        if p < 0 {
            return Err(JsValue::from_str("player must be 0 or 1"));
        }
        self.inner
            .plan_mana_left(p as usize, plan_json)
            .map_err(JsValue::from)
    }

    pub fn validate(&self, p: i32, plan_json: &str) -> Result<i32, JsValue> {
        if p < 0 {
            return Err(JsValue::from_str("player must be 0 or 1"));
        }
        self.inner
            .validate(p as usize, plan_json)
            .map_err(JsValue::from)
    }

    pub fn resolve(&mut self, plan_a_json: &str, plan_b_json: &str) -> Result<String, JsValue> {
        self.inner
            .resolve(plan_a_json, plan_b_json)
            .map_err(JsValue::from)
    }

    /// Bot deck-info mode: `"closed"` (default, ladder) or `"open"` (known remaining list).
    #[wasm_bindgen(js_name = setDeckInfo)]
    pub fn set_deck_info(&mut self, mode: &str) -> Result<(), JsValue> {
        self.inner.deck_info = parse_deck_info(mode)?;
        Ok(())
    }

    #[wasm_bindgen(js_name = deckInfo)]
    pub fn deck_info(&self) -> String {
        match self.inner.deck_info {
            DeckInfo::Open => "open".into(),
            DeckInfo::Closed => "closed".into(),
        }
    }

    #[wasm_bindgen(js_name = botPlan)]
    pub fn bot_plan(&self, policy: &str, p: i32, seed: JsValue) -> Result<String, JsValue> {
        if p < 0 {
            return Err(JsValue::from_str("player must be 0 or 1"));
        }
        let seed = seed_from_js(&seed)?;
        self.inner
            .bot_plan(policy, p as usize, seed)
            .map_err(JsValue::from)
    }

    /// Test-only: last `botPlan` mix / value bits (null JSON if that policy has none).
    #[wasm_bindgen(js_name = lastSearchDecision)]
    pub fn last_search_decision(&self) -> String {
        LAST_SEARCH.with(|s| s.borrow().clone().unwrap_or_else(|| "null".into()))
    }

    #[wasm_bindgen(js_name = botMulligan)]
    pub fn bot_mulligan(&self, policy: &str, p: i32, seed: JsValue) -> Result<u8, JsValue> {
        if p < 0 {
            return Err(JsValue::from_str("player must be 0 or 1"));
        }
        let seed = seed_from_js(&seed)?;
        self.inner
            .bot_mulligan(policy, p as usize, seed)
            .map_err(JsValue::from)
    }

    /// Strongest mix rows (`mix > 0`) from `p`'s masked view. Inline scorer.
    #[wasm_bindgen(js_name = coachCandidates)]
    pub fn coach_candidates(&self, p: i32, seed: JsValue) -> Result<String, JsValue> {
        if p < 0 {
            return Err(JsValue::from_str("player must be 0 or 1"));
        }
        let seed = seed_from_js(&seed)?;
        crate::coach::candidates_json(
            &self.inner.state,
            &self.inner.loc_pool,
            self.inner.deck_info,
            p as usize,
            seed,
        )
        .map_err(JsValue::from)
    }

    /// Paired play-out samples `first..first+count` for `plansJson`.
    /// Sample `g` depends only on (state, p, plans, seed, g, options).
    #[wasm_bindgen(js_name = coachSamples)]
    pub fn coach_samples(
        &self,
        p: i32,
        plans_json: &str,
        seed: JsValue,
        first: u32,
        count: u32,
        horizon: u32,
        full: bool,
    ) -> Result<String, JsValue> {
        if p < 0 {
            return Err(JsValue::from_str("player must be 0 or 1"));
        }
        let seed = seed_from_js(&seed)?;
        crate::coach::samples_json(
            &self.inner.state,
            &self.inner.loc_pool,
            self.inner.deck_info,
            p as usize,
            plans_json,
            seed,
            first,
            count,
            horizon,
            full,
        )
        .map_err(JsValue::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_engine::state::{HandCard, Unit};

    fn starter_ids() -> &'static [&'static str] {
        &[
            "bagheera",
            "rumple",
            "axe-throw",
            "mind-palace",
            "piglet",
            "big-bad-wolf",
            "wicked-witch-of-the-west",
            "flying-monkey",
            "en-passant",
            "ali-baba",
            "frog-prince",
            "impundulu",
            "lightning-strike",
            "ellen-trechend",
            "three-not-so-little-pigs",
            "not-so-little-pig",
            "little-pig",
            "king-arthur",
            "defense-matrix",
            "musketeer",
            "roo",
            "shahrazad",
            "shield-maiden",
            "dark-omen",
            "cowardly-lion",
            "spellbook",
            "lancelot",
            "fairy-godmother",
            "boitata",
        ]
    }

    fn deck_json(file: &str) -> String {
        let d = bundle().decks.iter().find(|d| d.file == file).expect(file);
        serde_json::to_string(&d.raw).unwrap()
    }

    fn last_search_json() -> String {
        LAST_SEARCH.with(|s| s.borrow().clone().unwrap_or_else(|| "null".into()))
    }

    fn par_case_workers(n: usize) -> usize {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .clamp(1, n.max(1))
    }

    /// Spread `n` cases over `available_parallelism()` workers. A panic in a
    /// worker fails the test (`thread::scope`).
    fn par_cases(n: usize, f: impl Fn(usize) + Sync) {
        if n == 0 {
            return;
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let workers = par_case_workers(n);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    f(i);
                });
            }
        });
    }

    #[test]
    fn clash_and_own_decks_in_bundle_and_sandbox_prior_excludes_them() {
        let b = bundle();
        let db = &b.db;
        let clash: Vec<_> = b.decks.iter().filter(|d| d.clash).collect();
        assert_eq!(clash.len(), 14, "expected 14 clash deck files");
        for d in &clash {
            assert!(
                db.deck(&d.deck).is_ok(),
                "{}: deck must parse in bundled db",
                d.path
            );
            assert!(!d.meta, "{} must not be meta", d.path);
        }
        let mine: Vec<_> = b.decks.iter().filter(|d| d.mine).collect();
        assert_eq!(mine.len(), 1, "expected 1 own deck file");
        for d in &mine {
            assert!(db.deck(&d.deck).is_ok(), "{}: deck must parse", d.path);
            assert!(!d.meta && !d.clash, "{} must be in one group", d.path);
        }
        let neither: Vec<_> = b
            .decks
            .iter()
            .filter(|d| !d.clash && !d.meta && !d.mine)
            .collect();
        assert_eq!(neither.len(), 2, "starter decks only");
        let known = b.decks.iter().filter(|d| !d.clash && !d.mine).count();
        let prior = sandbox_prior();
        assert_eq!(
            prior.known_decks.len(),
            known,
            "known_decks must be every bundled deck except clash and mine"
        );
        for d in clash.iter().chain(&mine) {
            let ids = db.deck(&d.deck).expect("deck ids");
            assert!(
                !prior.known_decks.iter().any(|k| k == &ids),
                "{} must not appear in sandbox_prior known_decks",
                d.path
            );
        }
        assert!(
            sandbox_prior().weighted.is_none(),
            "USE_WEIGHTED_PRIOR is false; leave known_decks-only until the paired test"
        );
    }

    #[test]
    fn shipped_closed_decks_skips_none() {
        let w = WeightedLists::from_json(crate::bundle::CLOSED_DECKS_JSON, &bundle().db)
            .expect("parse priors/closed-decks.json");
        assert_eq!(
            w.skipped, 0,
            "shipped prior skipped {} lists (unknown/unsupported cards)",
            w.skipped
        );
        assert_eq!(w.kept, 1646, "expected 1,646 kept lists");
    }

    #[test]
    fn catalog_has_starter_cards_and_decks() {
        let cat: Value = serde_json::from_str(&catalog()).unwrap();
        let ids: std::collections::HashSet<String> = cat["cards"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["id"].as_str().unwrap().to_string())
            .collect();
        for id in starter_ids() {
            assert!(ids.contains(*id), "missing starter card {id}");
        }
        let decks = cat["decks"].as_array().unwrap();
        let legendaries: Vec<String> = decks
            .iter()
            .map(|d| d["legendary"].as_str().unwrap().to_string())
            .collect();
        assert!(
            legendaries.iter().any(|l| l == "three-not-so-little-pigs"),
            "{legendaries:?}"
        );
        assert!(
            legendaries.iter().any(|l| l == "king-arthur"),
            "{legendaries:?}"
        );
        let files: Vec<&str> = decks.iter().map(|d| d["file"].as_str().unwrap()).collect();
        let king = files.iter().position(|f| *f == "king-arthur.json").unwrap();
        let pigs_idx = files.iter().position(|f| *f == "three-pigs.json").unwrap();
        let first_mine = decks
            .iter()
            .position(|d| d["mine"].as_bool() == Some(true))
            .expect("own decks in catalog");
        let first_clash = decks
            .iter()
            .position(|d| d["clash"].as_bool() == Some(true))
            .expect("clash decks in catalog");
        let first_meta = decks
            .iter()
            .position(|d| d["meta"].as_bool() == Some(true))
            .expect("meta decks in catalog");
        assert!(
            king < first_mine && pigs_idx < first_mine && first_mine < first_clash && first_clash < first_meta,
            "order starters < mine < clash < meta: king={king} pigs={pigs_idx} first_mine={first_mine} first_clash={first_clash} first_meta={first_meta} files={files:?}"
        );
        assert_eq!(king, 0, "{files:?}");
        assert_eq!(pigs_idx, 1, "{files:?}");
        assert_eq!(decks[king]["meta"], false);
        assert_eq!(decks[pigs_idx]["meta"], false);
        assert_eq!(decks[first_meta]["meta"], true);
        assert_eq!(decks[first_clash]["clash"], true);
        assert!(!cat["version"].as_str().unwrap().is_empty());
        let piglet = cat["cards"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["id"] == "piglet")
            .unwrap();
        assert!(piglet["text"].as_str().unwrap().contains("On Reveal"));
        let pigs = cat["cards"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["id"] == "three-not-so-little-pigs")
            .unwrap();
        assert!(
            pigs["gameStart"].as_str().unwrap().contains("Game Start"),
            "{}",
            pigs["gameStart"]
        );
    }

    #[test]
    fn eager_vs_random_reaches_over_or_cap() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(1, &a, &b).unwrap();
        let m0 = g.bot_mulligan("eager", 0, 11).unwrap();
        let m1 = g.bot_mulligan("random", 1, 12).unwrap();
        g.mulligan(0, m0).unwrap();
        g.mulligan(1, m1).unwrap();
        let mut n = 0u32;
        while n < 200 {
            let v: Value = serde_json::from_str(&g.view(-1).unwrap()).unwrap();
            if v["phase"] == "Over" {
                break;
            }
            n += 1;
            let pa = g.bot_plan("eager", 0, 1000 + n as u64).unwrap();
            let pb = g.bot_plan("random", 1, 2000 + n as u64).unwrap();
            g.resolve(&pa, &pb).unwrap();
        }
        let v: Value = serde_json::from_str(&g.view(-1).unwrap()).unwrap();
        assert!(
            v["phase"] == "Over" || n == 200,
            "phase={} rounds={n}",
            v["phase"]
        );
    }

    #[test]
    fn view_hides_opponent_hand_ids() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(42, &a, &b).unwrap();
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 0).unwrap();
        let god: Value = serde_json::from_str(&g.view(-1).unwrap()).unwrap();
        let hidden = g.view(0).unwrap();
        let hidden_v: Value = serde_json::from_str(&hidden).unwrap();
        assert!(
            hidden_v["players"][1]["hand"].get("count").is_some(),
            "{}",
            hidden_v["players"][1]["hand"]
        );
        assert!(hidden_v["players"][1]["hand"].as_array().is_none());
        assert!(hidden_v["players"][1]["deck"].is_null());
        let empty_fd = json!([
            [
                [false, false, false],
                [false, false, false],
                [false, false, false]
            ],
            [
                [false, false, false],
                [false, false, false],
                [false, false, false]
            ]
        ]);
        assert_eq!(god["faceDown"], empty_fd);
        assert_eq!(hidden_v["faceDown"], empty_fd);
        let p0: std::collections::HashSet<String> = god["players"][0]["hand"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["id"].as_str().unwrap().to_string())
            .collect();
        let mut public = p0.clone();
        for p in 0..2 {
            for l in god["board"][p].as_array().unwrap() {
                for s in l.as_array().unwrap() {
                    if let Some(id) = s.get("id").and_then(|x| x.as_str()) {
                        public.insert(id.to_string());
                    }
                }
            }
            for id in god["players"][p]["graveyard"].as_array().unwrap() {
                public.insert(id.as_str().unwrap().to_string());
            }
            public.insert(god["players"][p]["legendary"].as_str().unwrap().to_string());
        }
        for c in god["players"][1]["hand"].as_array().unwrap() {
            let id = c["id"].as_str().unwrap();
            if !public.contains(id) {
                let needle = format!("\"{id}\"");
                assert!(!hidden.contains(&needle), "view(0) leaked P1 hand id {id}");
            }
        }
    }

    #[test]
    fn plan_view_empty_plan_matches_view_and_hides_opponent_hand() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(42, &a, &b).unwrap();
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 0).unwrap();
        let god = g.view(-1).unwrap();
        assert_eq!(g.plan_view(0, "[]", -1).unwrap(), god);
        let hidden = g.view(0).unwrap();
        let plan_hidden = g.plan_view(0, "[]", 0).unwrap();
        assert_eq!(plan_hidden, hidden);
        let hidden_v: Value = serde_json::from_str(&plan_hidden).unwrap();
        assert!(hidden_v["players"][1]["hand"].as_array().is_none());
    }

    fn first_unit_play(legal: &[Value]) -> Option<Value> {
        legal.iter().find(|p| p["play"] == "unit").cloned()
    }

    #[test]
    fn resolve_step_views_carry_face_down() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut found: Option<(Inner, Value, Value)> = None;
        for seed in 0u64..200 {
            let mut g = Inner::new(seed, &a, &b).unwrap();
            g.mulligan(0, 0).unwrap();
            g.mulligan(1, 0).unwrap();
            let legal0: Vec<Value> =
                serde_json::from_str(&g.legal_plays(0, "[]").unwrap()).unwrap();
            let legal1: Vec<Value> =
                serde_json::from_str(&g.legal_plays(1, "[]").unwrap()).unwrap();
            if let (Some(u0), Some(u1)) = (first_unit_play(&legal0), first_unit_play(&legal1)) {
                found = Some((g, u0, u1));
                break;
            }
        }
        let (mut g, u0, u1) = found.expect("some seed has a legal unit for both players");
        let pa = serde_json::to_string(&json!([u0])).unwrap();
        let pb = serde_json::to_string(&json!([u1])).unwrap();
        let result: Value = serde_json::from_str(&g.resolve(&pa, &pb).unwrap()).unwrap();
        let steps = result["steps"].as_array().unwrap();
        assert!(!steps.is_empty());
        for step in steps {
            let fd = &step["view"]["faceDown"];
            assert_eq!(fd.as_array().unwrap().len(), 2, "{fd}");
            for p in 0..2 {
                assert_eq!(fd[p].as_array().unwrap().len(), 3);
                for l in 0..3 {
                    assert_eq!(fd[p][l].as_array().unwrap().len(), 3);
                    for s in 0..3 {
                        assert!(fd[p][l][s].as_bool().is_some());
                    }
                }
            }
        }
        let l0 = u0["l"].as_u64().unwrap() as usize;
        let s0 = u0["s"].as_u64().unwrap() as usize;
        let l1 = u1["l"].as_u64().unwrap() as usize;
        let s1 = u1["s"].as_u64().unwrap() as usize;
        let pri = steps[0]["view"]["priority"].as_u64().unwrap() as usize;
        let other = 1 - pri;
        let (ol, os) = if other == 0 { (l0, s0) } else { (l1, s1) };
        assert_eq!(
            steps[0]["view"]["faceDown"][other][ol][os],
            json!(true),
            "other player's planned unit is still face-down after the first play"
        );
    }

    #[test]
    fn from_record_matches_snapshot_bytes() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(7, &a, &b).unwrap();
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 3).unwrap();
        for n in 0..8u64 {
            let v: Value = serde_json::from_str(&g.view(-1).unwrap()).unwrap();
            if v["phase"] == "Over" {
                break;
            }
            let pa = g.bot_plan("eager", 0, 50 + n).unwrap();
            let pb = g.bot_plan("random", 1, 80 + n).unwrap();
            g.resolve(&pa, &pb).unwrap();
        }
        let snap = g.snapshot();
        let rec = g.record_json();
        let parsed: Record = serde_json::from_str(&rec).unwrap();
        let g2 = Inner::from_record(&rec, parsed.rounds.len()).unwrap();
        assert_eq!(g2.snapshot(), snap);
    }

    #[test]
    fn plan_mana_left_subtracts_known_cost() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(2, &a, &b).unwrap();
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 0).unwrap();
        let start = g.state.players[0].mana;
        let legal: Vec<Value> = serde_json::from_str(&g.legal_plays(0, "[]").unwrap()).unwrap();
        let play = legal
            .iter()
            .find(|p| p["play"] == "unit" || p["play"] == "spell")
            .expect("a unit or spell play");
        let uid = play["hand"].as_u64().expect("hand uid");
        let view: Value = serde_json::from_str(&g.view(0).unwrap()).unwrap();
        let cost = view["players"][0]["hand"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["uid"].as_u64() == Some(uid))
            .expect("hand card")["cost"]
            .as_i64()
            .unwrap() as i32;
        assert!(cost > 0, "cost {cost}");
        let plan = serde_json::to_string(&json!([play])).unwrap();
        let left = g.plan_mana_left(0, &plan).unwrap();
        assert_eq!(left, start - cost, "start={start} cost={cost} left={left}");
        assert_eq!(g.plan_mana_left(0, "[]").unwrap(), start);
    }

    fn play_to_midgame(seed: u64, min_round: u32, max_round: u32) -> Option<Inner> {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(seed, &a, &b).unwrap();
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 0).unwrap();
        let target = min_round + (seed % (max_round - min_round + 1) as u64) as u32;
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 1);
        while g.state.phase == Phase::Plan && g.state.round < target {
            let pa = sim::random_plan(&g.state, db(), 0, &mut rng);
            let pb = sim::random_plan(&g.state, db(), 1, &mut rng);
            let pa = serde_json::to_string(&pa).unwrap();
            let pb = serde_json::to_string(&pb).unwrap();
            g.resolve(&pa, &pb).unwrap();
        }
        if g.state.phase != Phase::Plan {
            return None;
        }
        if g.state.round < min_round || g.state.round > max_round {
            return None;
        }
        Some(g)
    }

    fn perturb_hidden_p0(st: &mut State) -> bool {
        let opp = 1;
        let mut swapped = false;
        let hand_n = st.players[opp].hand.len();
        let deck_n = st.players[opp].deck.len();
        'swap: for hi in 0..hand_n {
            let h = &st.players[opp].hand[hi];
            if !unknown_hand_card(st, opp, h) {
                continue;
            }
            for di in 0..deck_n {
                if st.players[opp].deck[di] != st.players[opp].hand[hi].card {
                    let card = st.players[opp].hand[hi].card;
                    st.players[opp].hand[hi].card = st.players[opp].deck[di];
                    st.players[opp].deck[di] = card;
                    if di < st.deck_delta[opp].len() {
                        st.deck_delta[opp][di] = (0, 0);
                    }
                    swapped = true;
                    break 'swap;
                }
            }
        }
        if !swapped {
            return false;
        }
        if st.players[0].deck.len() >= 2 {
            st.players[0].deck.rotate_left(1);
            if !st.deck_delta[0].is_empty() {
                while st.deck_delta[0].len() < st.players[0].deck.len() {
                    st.deck_delta[0].push((0, 0));
                }
                st.deck_delta[0].rotate_left(1);
            }
        } else {
            return false;
        }
        let pool = db().supported_locations();
        let revealed: Vec<LocId> = st
            .locations
            .iter()
            .filter(|l| l.revealed)
            .map(|l| l.id)
            .collect();
        for loc in st.locations.iter_mut() {
            if loc.revealed {
                continue;
            }
            if let Some(&id) = pool
                .iter()
                .find(|id| **id != loc.id && !revealed.contains(id))
            {
                loc.id = id;
            } else {
                loc.id = loc.id.wrapping_add(17);
            }
        }
        true
    }

    #[test]
    fn bot_policies_lists_strongest_first() {
        let v: Value = serde_json::from_str(&bot_policies()).unwrap();
        let ids: Vec<&str> = v
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["strongest", "matrix", "greedy", "random", "eager"]);
        for p in v.as_array().unwrap() {
            assert!(!p["description"].as_str().unwrap().is_empty(), "{p}");
        }
        let desc = v.as_array().unwrap()[0]["description"].as_str().unwrap();
        assert!(desc.contains("double oracle"), "{desc}");
        if strongest_net().is_some() {
            assert!(desc.contains("value net"), "{desc}");
            assert!(desc.contains("8x32"), "{desc}");
            if strongest_pnet().is_some() {
                assert!(desc.contains("policy net"), "{desc}");
            } else {
                assert!(
                    !desc.contains("policy net"),
                    "no bundled pnet: description must not mention it: {desc}"
                );
            }
        } else {
            assert!(desc.contains("8 worlds"), "{desc}");
            assert!(desc.contains("32 candidates"), "{desc}");
            assert!(!desc.contains("policy net"), "{desc}");
        }
    }

    #[test]
    fn strongest_spec_parses_like_matchup() {
        let spec_s = strongest_spec();
        let spec = PolicySpec::parse(&spec_s).unwrap();
        let opts = spec.matrix_options().expect("matrix spec");
        assert_eq!(opts.oracle_iters, 2);
        assert_eq!(opts.worlds, Some(8));
        assert_eq!(opts.cands, Some(32));
        assert_eq!(opts.anchors, 16);
        assert_eq!(opts.mutate, 8);
        assert_eq!(opts.mull, 256);
        if strongest_net().is_some() {
            assert!(spec_s.starts_with("matrix-net:<bundled>@"), "{spec_s}");
        } else {
            assert_eq!(spec_s, format!("matrix@{STRONGEST_OPTS}"));
        }
        assert!(
            !STRONGEST_OPTS.split(',').any(|p| p.starts_with("pnet=")),
            "STRONGEST_OPTS must not contain pnet= (wasm has no filesystem): {STRONGEST_OPTS}"
        );
        assert!(
            opts.pnet.is_none(),
            "parsed strongest opts must not set pnet"
        );
        assert_eq!(
            strongest_spec_for(false),
            format!("matrix@{STRONGEST_OPTS_TOP2}"),
            "default strongest plans use top2 even with 0 helpers"
        );
        assert_eq!(
            strongest_spec_for(true),
            format!("matrix-net:<bundled>@{STRONGEST_OPTS_TOP2}")
        );
        let par = PolicySpec::parse(&format!("matrix@{STRONGEST_OPTS_PAR}")).unwrap();
        let po = par.matrix_options().unwrap();
        assert_eq!(po.worlds, Some(16));
        assert_eq!(po.cands, Some(64));
        assert_eq!(po.anchors, 32);
        assert_eq!(po.mutate, 8);
        assert_eq!(po.mull, 256);
        assert!(!PAR_USES_LARGE_OPTS, "large opts stay off in this PR");
        assert!(PAR_USES_TOP2, "top2 opts are the default strongest search");
        assert_eq!(MIN_HELPERS_LARGE, 4);
        assert_eq!(
            choose_strongest_opts(false, false, false, false, true, 8, false),
            STRONGEST_OPTS
        );
        assert_eq!(
            choose_strongest_opts(true, false, false, false, false, 0, false),
            STRONGEST_OPTS,
            "large flag without helpers stays on today's options"
        );
        assert_eq!(
            choose_strongest_opts(
                true,
                false,
                false,
                false,
                true,
                MIN_HELPERS_LARGE - 1,
                false
            ),
            STRONGEST_OPTS
        );
        assert_eq!(
            choose_strongest_opts(true, false, false, false, true, MIN_HELPERS_LARGE, false),
            STRONGEST_OPTS_PAR
        );
        assert_eq!(
            choose_strongest_opts(false, true, false, false, false, 0, false),
            STRONGEST_OPTS_PAR,
            "?bigsearch=1 forces large even with no helpers"
        );
        assert_eq!(
            choose_strongest_opts(true, true, false, false, false, 0, false),
            STRONGEST_OPTS_PAR
        );
        assert_eq!(
            choose_strongest_opts(false, false, true, false, false, 0, false),
            STRONGEST_OPTS_TOP2,
            "top2 with 0 helpers / no pool"
        );
        assert_eq!(
            choose_strongest_opts(false, false, true, false, true, 2, false),
            STRONGEST_OPTS_TOP2,
            "top2 with 2 helpers"
        );
        assert_eq!(
            choose_strongest_opts(false, false, true, false, true, 4, false),
            STRONGEST_OPTS_TOP2
        );
        assert_eq!(
            choose_strongest_opts(false, false, false, true, false, 0, false),
            STRONGEST_OPTS_TOP2,
            "?top2=1 forces top2 even with no helpers"
        );
        assert_eq!(
            choose_strongest_opts(false, false, true, false, false, 0, true),
            STRONGEST_OPTS,
            "skip_top2 (?top2=0) stays on today's options"
        );
        assert_eq!(
            choose_strongest_opts(false, false, true, true, false, 0, true),
            STRONGEST_OPTS_TOP2,
            "?top2=1 ignores skip_top2"
        );
        let t2 = PolicySpec::parse(&format!("matrix@{STRONGEST_OPTS_TOP2}")).unwrap();
        let t2o = t2.matrix_options().unwrap();
        assert_eq!(t2o.worlds, Some(128));
        assert_eq!(t2o.top2, 6);
        assert_eq!(t2o.top2w, 128);
        assert_eq!(t2o.top2sw, 1);
        assert_eq!(t2o.oppm, 100);
        assert!(t2o.omown, "STRONGEST_OPTS_TOP2 ships omown=1");
        assert!(t2o.lean, "STRONGEST_OPTS_TOP2 ships lean=1");
        assert!(
            STRONGEST_OPTS_TOP2.contains("oppm=100"),
            "STRONGEST_OPTS_TOP2 ships oppm=100"
        );
        assert!(
            STRONGEST_OPTS_TOP2.contains("omown=1"),
            "STRONGEST_OPTS_TOP2 ships omown=1"
        );
        assert!(
            STRONGEST_OPTS_TOP2.contains("lean=1"),
            "STRONGEST_OPTS_TOP2 ships lean=1"
        );
        assert_eq!(
            STRONGEST_OPTS_TOP2.matches("oppm=").count(),
            1,
            "live string has one oppm="
        );
        assert_eq!(
            STRONGEST_OPTS_TOP2.matches("omown=").count(),
            1,
            "live string has one omown="
        );
        assert_eq!(
            STRONGEST_OPTS_TOP2.matches("lean=").count(),
            1,
            "live string has one lean="
        );
        par::set_search_oppm(60);
        let with60 = strongest_opts();
        assert!(
            with60.contains("oppm=60"),
            "query oppm replaces live opts: {with60}"
        );
        assert!(
            !with60.contains("oppm=100"),
            "query must not leave a second oppm=: {with60}"
        );
        assert_eq!(with60.matches("oppm=").count(), 1, "{with60}");
        par::set_search_oppm(0);
        let with0 = strongest_opts();
        assert!(
            !with0.contains("oppm="),
            "?oppm=0 plays without oppm=: {with0}"
        );
        let spec0 = PolicySpec::parse(&format!("matrix@{with0}")).unwrap();
        assert_eq!(spec0.matrix_options().unwrap().oppm, 0);
        par::set_search_oppm(-1);
        assert!(
            strongest_opts().contains("oppm=100"),
            "clearing the query restores live oppm=100: {}",
            strongest_opts()
        );
        par::set_search_omown(1);
        let with_own = strongest_opts();
        assert!(
            with_own.contains("omown=1"),
            "?omown=1 must not duplicate live omown: {with_own}"
        );
        assert!(
            with_own.contains("oppm=100"),
            "omown overlay must keep live oppm: {with_own}"
        );
        assert_eq!(with_own.matches("omown=").count(), 1, "{with_own}");
        par::set_search_omown(0);
        let own0 = strongest_opts();
        assert!(
            !own0.contains("omown="),
            "?omown=0 plays without omown=: {own0}"
        );
        par::set_search_omown(-1);
        assert!(
            strongest_opts().contains("omown=1"),
            "clearing query restores live omown=1: {}",
            strongest_opts()
        );
        par::set_search_lean(1);
        let with_lean = strongest_opts();
        assert!(
            with_lean.contains("lean=1"),
            "?lean=1 must not duplicate live lean: {with_lean}"
        );
        assert_eq!(with_lean.matches("lean=").count(), 1, "{with_lean}");
        par::set_search_lean(0);
        let lean0 = strongest_opts();
        assert!(
            !lean0.contains("lean="),
            "?lean=0 plays without lean=: {lean0}"
        );
        par::set_search_lean(-1);
        assert!(
            strongest_opts().contains("lean=1"),
            "clearing query restores live lean=1: {}",
            strongest_opts()
        );
    }

    #[test]
    fn overlay_oppm_replaces_or_strips() {
        assert_eq!(
            overlay_oppm("oracle=2,oppm=100,mull=256", None),
            "oracle=2,oppm=100,mull=256"
        );
        assert_eq!(
            overlay_oppm("oracle=2,oppm=100,mull=256", Some(60)),
            "oracle=2,oppm=60,mull=256"
        );
        assert_eq!(
            overlay_oppm("oracle=2,oppm=100,mull=256", Some(0)),
            "oracle=2,mull=256"
        );
        assert_eq!(
            overlay_oppm("oracle=2,mull=256", Some(60)),
            "oracle=2,mull=256,oppm=60"
        );
        assert_eq!(
            overlay_oppm("oracle=2,mull=256", Some(0)),
            "oracle=2,mull=256"
        );
        let stripped = overlay_oppm(STRONGEST_OPTS_TOP2, Some(0));
        assert!(
            !stripped.contains("oppm="),
            "?oppm=0 must drop oppm= from live: {stripped}"
        );
        assert!(
            stripped.contains("omown=1"),
            "?oppm=0 keeps live omown=1: {stripped}"
        );
        assert!(
            stripped.contains("lean=1"),
            "?oppm=0 keeps live lean=1: {stripped}"
        );
        let spec = PolicySpec::parse(&format!("matrix@{stripped}")).unwrap();
        assert_eq!(spec.matrix_options().unwrap().oppm, 0);
        let replaced = overlay_oppm(STRONGEST_OPTS_TOP2, Some(40));
        assert_eq!(replaced.matches("oppm=").count(), 1);
        assert!(replaced.contains("oppm=40"));
        assert!(!replaced.contains("oppm=100"));
    }

    #[test]
    fn overlay_omown_replaces_or_strips() {
        assert_eq!(
            overlay_omown("oracle=2,oppm=100,mull=256", None),
            "oracle=2,oppm=100,mull=256"
        );
        assert_eq!(
            overlay_omown("oracle=2,oppm=100,mull=256", Some(1)),
            "oracle=2,oppm=100,mull=256,omown=1"
        );
        assert_eq!(
            overlay_omown("oracle=2,oppm=100,omown=1,mull=256", Some(0)),
            "oracle=2,oppm=100,mull=256"
        );
        assert_eq!(
            overlay_omown("oracle=2,oppm=100,omown=1,mull=256", Some(1)),
            "oracle=2,oppm=100,omown=1,mull=256"
        );
        assert_eq!(
            overlay_omown(STRONGEST_OPTS_TOP2, None),
            STRONGEST_OPTS_TOP2,
            "live string already has omown=1"
        );
        let live = overlay_omown(STRONGEST_OPTS_TOP2, Some(1));
        assert!(live.contains("omown=1"), "{live}");
        assert_eq!(live.matches("omown=").count(), 1);
        assert!(live.contains("oppm=100"));
        let spec = PolicySpec::parse(&format!("matrix@{live}")).unwrap();
        let o = spec.matrix_options().unwrap();
        assert!(o.omown);
        assert_eq!(o.oppm, 100);
        let stripped = overlay_omown(live.as_str(), Some(0));
        assert!(!stripped.contains("omown="), "{stripped}");
    }

    #[test]
    fn overlay_lean_replaces_or_strips() {
        assert_eq!(
            overlay_lean("oracle=2,oppm=100,mull=256", None),
            "oracle=2,oppm=100,mull=256"
        );
        assert_eq!(
            overlay_lean("oracle=2,oppm=100,mull=256", Some(1)),
            "oracle=2,oppm=100,mull=256,lean=1"
        );
        assert_eq!(
            overlay_lean("oracle=2,oppm=100,lean=1,mull=256", Some(0)),
            "oracle=2,oppm=100,mull=256"
        );
        assert_eq!(
            overlay_lean("oracle=2,oppm=100,lean=1,mull=256", Some(1)),
            "oracle=2,oppm=100,lean=1,mull=256"
        );
        assert_eq!(
            overlay_lean(STRONGEST_OPTS_TOP2, None),
            STRONGEST_OPTS_TOP2,
            "live string already has lean=1"
        );
        let live = overlay_lean(STRONGEST_OPTS_TOP2, Some(1));
        assert!(live.contains("lean=1"), "{live}");
        assert_eq!(live.matches("lean=").count(), 1);
        assert!(live.contains("omown=1"));
        let spec = PolicySpec::parse(&format!("matrix@{live}")).unwrap();
        let o = spec.matrix_options().unwrap();
        assert!(o.lean);
        assert!(o.omown);
        let stripped = overlay_lean(live.as_str(), Some(0));
        assert!(!stripped.contains("lean="), "{stripped}");
        assert!(stripped.contains("omown=1"), "{stripped}");
    }

    /// Sandbox ships `wasm/nets/strongest.json` at build time; a parse failure
    /// silently falls back to plain matrix (see `strongest_spec_parses_like_matchup`).
    #[test]
    fn bundled_strongest_net_loads_set_arch() {
        use kestrel_engine::bot::ArchKind;

        let bytes =
            bundled_net_bytes().expect("wasm/nets/strongest.json should be bundled at build time");
        assert!(!bytes.is_empty(), "bundled net should not be empty");
        let net = strongest_net()
            .expect("bundled strongest net should parse and load, not fall back to matrix");
        assert_eq!(net.kind, ArchKind::Set, "sandbox net uses set architecture");
        assert_eq!(
            net.layout_version, 4,
            "sandbox net uses encoding layout v4 (full view)"
        );
        assert!(
            net.members.is_empty() || net.members.len() == 1,
            "bundled net is the single sibD_dist member, got {}",
            net.members.len()
        );
        assert_eq!(
            net.residual_base,
            kestrel_engine::bot::eval::EvalVersion::V1,
            "sibD_dist residual_base"
        );
        assert_eq!(
            net.meta.get("full_view").and_then(|v| v.as_bool()),
            Some(true),
            "sibD_dist was trained --full-view"
        );
        let spec_s = strongest_spec();
        assert!(
            spec_s.starts_with("matrix-net:<bundled>@"),
            "loaded net must use matrix-net spec, not fallback: {spec_s}"
        );
    }

    /// Layout 4 encodes the opponent's real private cards if fed the raw root.
    /// Search must go through `policy_state` (sampled worlds) so swapping those
    /// cards cannot change the plan, mix, or value.
    #[test]
    fn bundled_layout4_encodes_private_cards_but_search_does_not_peek() {
        use kestrel_engine::bot::encode::{encode_layout, Obs, ID_OPP_HAND, N_HAND};

        let net = strongest_net().expect("bundled net");
        assert_eq!(net.layout_version, 4);
        let mut found = None;
        let mut seed = 1u64;
        while seed < 400 {
            if let Some(g) = play_to_midgame(seed, 3, 6) {
                let mut hidden = g.state.clone();
                if perturb_hidden_p0(&mut hidden) {
                    found = Some((g, hidden, seed));
                    break;
                }
            }
            seed += 1;
        }
        let (g, hidden, seed) = found.expect("a midgame with swappable hidden cards");
        let mut obs_a = Obs::default();
        let mut obs_b = Obs::default();
        encode_layout(
            &g.state,
            db(),
            0,
            &net.vocab,
            &mut obs_a,
            net.layout_version,
        );
        encode_layout(&hidden, db(), 0, &net.vocab, &mut obs_b, net.layout_version);
        let ha = &obs_a.ids[ID_OPP_HAND..ID_OPP_HAND + N_HAND];
        let hb = &obs_b.ids[ID_OPP_HAND..ID_OPP_HAND + N_HAND];
        assert_ne!(
            ha, hb,
            "layout-4 encode of the real root must see private opponent cards (seed {seed})"
        );
        let plan_seed = 10_000 + seed;
        let pa = g.bot_plan("strongest", 0, plan_seed).unwrap();
        let sa = last_search_json();
        let mut g2 = g.clone();
        g2.state = hidden;
        let pb = g2.bot_plan("strongest", 0, plan_seed).unwrap();
        let sb = last_search_json();
        assert_eq!(pa, pb, "strongest plan leaked hidden cards seed {seed}");
        assert_eq!(
            sa, sb,
            "strongest mix/value leaked hidden cards seed {seed}"
        );
    }

    /// Obliterate fixture (`engine/tests/saturate.rs`): sandbox `STRONGEST_OPTS`
    /// must still win with the bundled net (closed deck info, 16 policy seeds).
    /// Record 437027280 now ends on round 9 under 0.9.1; this is the same
    /// synthetic dead board the engine sat tests use.
    #[test]
    fn g437027280_obliterate_16_of_16_with_strongest_opts() {
        use kestrel_engine::plan::Play;
        use std::path::Path;
        const BOT: usize = 1;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
        let db = CardDb::load_dir(&dir).unwrap();
        let well = db.loc_id("loc-the-well").unwrap();
        let leg = db.id("king-arthur").unwrap();
        let v = db.id("musketeer").unwrap();
        let deck: Vec<CardId> = std::iter::once(leg)
            .chain(std::iter::repeat(v).take(24))
            .collect();
        let mut st = game::new_game(
            &db,
            &Setup {
                decks: [deck.clone(), deck],
                location_pool: vec![well; 3],
                seed: 7,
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
        st.round = 10;
        st.phase = Phase::Plan;
        st.priority = BOT as u8;
        for loc in st.locations.iter_mut() {
            loc.id = well;
            loc.revealed = true;
        }
        let opp = 1 - BOT;
        st.players[opp].destroyed = 1;
        st.players[opp].barriers[0].hp = 6;
        st.players[opp].barriers[0].shield = false;
        let bun = db.id("paul-bunyan").unwrap();
        let traits = db.card(bun).traits.clone();
        let bun_hp = db.card(bun).health.max(1);
        let bun_uid = st.alloc_uid();
        st.board[BOT][0][0] = Some(Unit {
            uid: bun_uid,
            card: bun,
            owner: BOT as u8,
            power: 6,
            health: bun_hp,
            damage: 0,
            traits,
            moved_this_round: false,
            move_used: false,
            played_this_round: false,
            doomed: false,
            muted: false,
            eor_power: 0,
            eor_health: 0,
            eor_grant: Default::default(),
        });
        let obl = db.id("obliterate").unwrap();
        let obl_uid = st.alloc_uid();
        st.players[BOT].hand.push(HandCard {
            uid: obl_uid,
            card: obl,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        });
        let pig = db.id("little-pig").unwrap();
        let pig_uid = st.alloc_uid();
        st.players[opp].hand.push(HandCard {
            uid: pig_uid,
            card: pig,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        });
        let pool = db.supported_locations();
        let net =
            strongest_net().expect("bundled net required for sandbox strongest obliterate gate");
        let obl = db.id("obliterate").unwrap();
        let mut hits = 0usize;
        for seed in 0..16u64 {
            let mut bot =
                strongest_matrix(seed, DeckInfo::Closed, Some(net.clone()), strongest_pnet())
                    .expect("strongest matrix");
            bot.deterministic = true;
            let plan = bot.plan(&st, &db, BOT, &pool);
            let has = plan.iter().any(|play| match play {
                Play::Spell { hand, .. } | Play::Unit { hand, .. } => st.players[BOT]
                    .hand
                    .iter()
                    .any(|h| h.uid == *hand && h.card == obl),
                Play::Move { .. } => false,
            });
            if has {
                hits += 1;
            }
        }
        assert_eq!(
            hits, 16,
            "sandbox STRONGEST_OPTS must cast Obliterate 16/16; got {hits}/16"
        );
    }

    #[test]
    fn truncated_bundled_net_bytes_fail_to_load() {
        let bytes = bundled_net_bytes().expect("bundled net bytes");
        let truncated = &bytes[..bytes.len() / 2];
        assert!(
            try_load_net(truncated, db()).is_none(),
            "truncated net json must not load"
        );
    }

    fn replace_opp_decklist(st: &mut State) {
        let opp = 1;
        let used: std::collections::HashSet<CardId> = st.players[opp]
            .hand
            .iter()
            .filter(|h| unknown_hand_card(st, opp, h))
            .map(|h| h.card)
            .chain(st.players[opp].deck.iter().copied())
            .collect();
        let others: Vec<CardId> = (0..db().cards.len() as CardId)
            .filter(|&id| {
                let c = db().card(id);
                !c.token && !c.legendary && !used.contains(&id)
            })
            .collect();
        let mut k = 0usize;
        let unknown: Vec<usize> = st.players[opp]
            .hand
            .iter()
            .enumerate()
            .filter(|(_, h)| unknown_hand_card(st, opp, h))
            .map(|(i, _)| i)
            .collect();
        for i in unknown {
            st.players[opp].hand[i].card = others[k % others.len()];
            k += 1;
        }
        let reserved = known_deck_present(st, opp);
        let mut skip = reserved.clone();
        let mut new_deck = Vec::new();
        for &c in &st.players[opp].deck {
            if let Some(i) = skip.iter().position(|&id| id == c) {
                skip.swap_remove(i);
                new_deck.push(c);
            } else {
                new_deck.push(others[k % others.len()]);
                k += 1;
            }
        }
        st.players[opp].deck = new_deck;
        st.deck_delta[opp].clear();
    }

    #[test]
    fn mask_hidden_ignores_opponent_decklist() {
        let mut rng_seed = 1u64;
        let mut cases = 0u32;
        while cases < 20 && rng_seed < 400 {
            if let Some(g) = play_to_midgame(rng_seed, 3, 6) {
                let n_hidden = g.state.players[1]
                    .hand
                    .iter()
                    .filter(|h| unknown_hand_card(&g.state, 1, h))
                    .count()
                    + g.state.players[1].deck.len();
                if n_hidden == 0 {
                    rng_seed += 1;
                    continue;
                }
                let mut alt = g.state.clone();
                replace_opp_decklist(&mut alt);
                assert_ne!(
                    (alt.players[1].hand.clone(), alt.players[1].deck.clone()),
                    (
                        g.state.players[1].hand.clone(),
                        g.state.players[1].deck.clone()
                    ),
                    "seed {rng_seed}: decklist swap should change P1 remaining cards"
                );
                let plan_seed = 10_000 + rng_seed;
                let masked_a = mask_hidden(&g.state, 0, plan_seed);
                let masked_b = mask_hidden(&alt, 0, plan_seed);
                assert_eq!(
                    masked_a.players[1].hand, masked_b.players[1].hand,
                    "mask: P1 hand seed {rng_seed}"
                );
                assert_eq!(
                    masked_a.players[1].deck, masked_b.players[1].deck,
                    "mask: P1 deck seed {rng_seed}"
                );
                cases += 1;
            }
            rng_seed += 1;
        }
        assert_eq!(cases, 20, "could not collect 20 mid-game states");
    }

    /// Open masking must keep a public `hand_deltas` card (Koschei +2/+2) and
    /// must not move that delta onto a resampled uid.
    #[test]
    fn mask_hidden_open_keeps_hand_delta_card() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(1, &a, &b).unwrap();
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 0).unwrap();
        let koschei = db().id("koschei").unwrap();
        let musk = db().id("musketeer").unwrap();
        let wolf = db().id("big-bad-wolf").unwrap();
        let uid_k = g.state.alloc_uid();
        let uid_a = g.state.alloc_uid();
        let uid_b = g.state.alloc_uid();
        g.state.players[1].hand = vec![
            HandCard {
                uid: uid_k,
                card: koschei,
                cost_delta: 0,
                temporary: false,
                discard_before_combat: None,
                muted: false,
                paid_cost: 0,
            },
            HandCard {
                uid: uid_a,
                card: musk,
                cost_delta: 0,
                temporary: false,
                discard_before_combat: None,
                muted: false,
                paid_cost: 0,
            },
            HandCard {
                uid: uid_b,
                card: wolf,
                cost_delta: 0,
                temporary: false,
                discard_before_combat: None,
                muted: false,
                paid_cost: 0,
            },
        ];
        g.state.hand_deltas = vec![(uid_k, 2, 2)];
        g.state.known_hand[1] = vec![(uid_k, koschei)];
        g.state.players[1].deck = vec![musk, wolf, musk, wolf, musk];
        g.state.deck_delta[1].clear();

        for seed in 1u64..=80 {
            let out = mask_hidden_with(&g.state, 0, seed, DeckInfo::Open);
            let k = out.players[1]
                .hand
                .iter()
                .find(|h| h.uid == uid_k)
                .expect("koschei uid");
            assert_eq!(k.card, koschei, "seed {seed}: Koschei card id");
            assert_eq!(
                out.hand_deltas,
                vec![(uid_k, 2, 2)],
                "seed {seed}: delta stays on Koschei only"
            );
            let unknown_uids: Vec<_> = out.players[1]
                .hand
                .iter()
                .filter(|h| h.uid != uid_k)
                .map(|h| h.uid)
                .collect();
            assert_eq!(unknown_uids, vec![uid_a, uid_b], "seed {seed}");
            assert!(
                !out.hand_deltas
                    .iter()
                    .any(|&(u, _, _)| unknown_uids.contains(&u)),
                "seed {seed}: resampled uids must not keep a delta"
            );
        }
    }

    fn open_mask_opponent_cards(st: &State, p: usize, seed: u64) -> (Vec<CardId>, Vec<CardId>) {
        let masked = mask_hidden_with(st, p, seed, DeckInfo::Open);
        let opp = 1 - p;
        let hand: Vec<CardId> = masked.players[opp].hand.iter().map(|h| h.card).collect();
        let deck = masked.players[opp].deck.clone();
        (hand, deck)
    }

    fn multiset_sorted(cards: &[CardId]) -> Vec<CardId> {
        let mut v: Vec<CardId> = cards.to_vec();
        v.sort_unstable();
        v
    }

    #[test]
    fn mask_hidden_open_preserves_remaining_multiset_and_hand_deck_partition() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(42, &a, &b).unwrap();
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 0).unwrap();
        let pig = db().id("little-pig").unwrap();
        let wolf = db().id("big-bad-wolf").unwrap();
        let musk = db().id("musketeer").unwrap();
        g.state.players[1].hand = vec![
            HandCard {
                uid: g.state.alloc_uid(),
                card: pig,
                cost_delta: 0,
                temporary: false,
                discard_before_combat: None,
                muted: false,
                paid_cost: 0,
            },
            HandCard {
                uid: g.state.alloc_uid(),
                card: wolf,
                cost_delta: 0,
                temporary: false,
                discard_before_combat: None,
                muted: false,
                paid_cost: 0,
            },
        ];
        g.state.known_hand[1].clear();
        g.state.players[1].deck = vec![pig, wolf, musk, musk];
        g.state.known_deck[1].clear();
        g.state.deck_delta[1].clear();

        let true_pool = multiset_sorted(&[pig, wolf, pig, wolf, musk, musk]);
        for seed in 1u64..=40 {
            let (hand, deck) = open_mask_opponent_cards(&g.state, 0, seed);
            let masked_pool =
                multiset_sorted(&hand.iter().chain(deck.iter()).copied().collect::<Vec<_>>());
            assert_eq!(
                masked_pool, true_pool,
                "seed {seed}: Open mask must keep the true remaining multiset"
            );
        }

        let mut alt = g.state.clone();
        alt.players[1].hand[0].card = musk;
        alt.players[1].deck = vec![pig, wolf, musk, pig];
        for seed in 1u64..=40 {
            let a_m = open_mask_opponent_cards(&g.state, 0, seed);
            let b_m = open_mask_opponent_cards(&alt, 0, seed);
            assert_eq!(
                a_m, b_m,
                "seed {seed}: partition of the same multiset must not change Open mask"
            );
        }
    }

    #[test]
    fn mask_hidden_open_pins_known_deck_and_not_unknown_hand() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(1, &a, &b).unwrap();
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 0).unwrap();
        let musk = db().id("musketeer").unwrap();
        let wolf = db().id("big-bad-wolf").unwrap();
        let pumpkin = db().id("pumpkin").unwrap();
        let pig = db().id("little-pig").unwrap();
        let uid_k = g.state.alloc_uid();
        let uid_u = g.state.alloc_uid();
        g.state.players[1].hand = vec![
            HandCard {
                uid: uid_k,
                card: musk,
                cost_delta: 0,
                temporary: false,
                discard_before_combat: None,
                muted: false,
                paid_cost: 0,
            },
            HandCard {
                uid: uid_u,
                card: wolf,
                cost_delta: 0,
                temporary: false,
                discard_before_combat: None,
                muted: false,
                paid_cost: 0,
            },
        ];
        g.state.known_hand[1] = vec![(uid_k, musk)];
        g.state.players[1].deck = vec![pig, pig, pumpkin, pumpkin, pumpkin];
        g.state.known_deck[1] = vec![pumpkin, pumpkin, pumpkin];
        g.state.deck_delta[1].clear();

        let mut unknown_changed = false;
        for seed in 1u64..=80 {
            let out = mask_hidden_with(&g.state, 0, seed, DeckInfo::Open);
            let k = out.players[1].hand.iter().find(|h| h.uid == uid_k).unwrap();
            assert_eq!(k.card, musk, "seed {seed}: known hand pinned");
            let n_pump = out.players[1]
                .deck
                .iter()
                .filter(|&&c| c == pumpkin)
                .count();
            assert_eq!(n_pump, 3, "seed {seed}: known Pumpkins stay in the deck");
            if out.players[1]
                .hand
                .iter()
                .find(|h| h.uid == uid_u)
                .unwrap()
                .card
                != wolf
            {
                unknown_changed = true;
            }
        }
        assert!(
            unknown_changed,
            "Open mask must resample unknown hand cards (would fail if they were pinned)"
        );
    }

    #[test]
    fn mask_hidden_closed_does_not_peek_morgan_or_shahryar() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(1, &a, &b).unwrap();
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 0).unwrap();
        let freeze = db().id("freeze").unwrap();
        let rain = db().id("rain-of-arrows").unwrap();
        let musk = db().id("musketeer").unwrap();
        let wolf = db().id("big-bad-wolf").unwrap();
        let uid_m = g.state.alloc_uid();
        let uid_s = g.state.alloc_uid();
        g.state.players[1].hand = vec![
            HandCard {
                uid: uid_m,
                card: freeze,
                cost_delta: -2,
                temporary: false,
                discard_before_combat: None,
                muted: false,
                paid_cost: 0,
            },
            HandCard {
                uid: uid_s,
                card: musk,
                cost_delta: 0,
                temporary: false,
                discard_before_combat: Some(2),
                muted: false,
                paid_cost: 0,
            },
        ];
        g.state.known_hand[1].clear();
        g.state.hand_deltas.clear();
        g.state.players[1].deck = vec![wolf, musk, wolf];
        g.state.deck_delta[1].clear();

        let mut alt = g.state.clone();
        alt.players[1].hand[0].card = rain;
        alt.players[1].hand[1].card = wolf;

        for seed in 1u64..=80 {
            let masked_a = mask_hidden(&g.state, 0, seed);
            let masked_b = mask_hidden(&alt, 0, seed);
            assert_eq!(
                masked_a.players[1].hand, masked_b.players[1].hand,
                "seed {seed}: Closed mask must ignore Morgan/Shahryar ids"
            );
            assert_eq!(
                masked_a.players[1].deck, masked_b.players[1].deck,
                "seed {seed}: Closed mask deck"
            );
        }
    }

    #[test]
    fn no_peek_matrix_and_greedy_ignore_hidden_info() {
        let mut rng_seed = 1u64;
        let mut cases = Vec::new();
        while cases.len() < 30 && rng_seed < 400 {
            if let Some(g) = play_to_midgame(rng_seed, 3, 6) {
                let mut hidden = g.state.clone();
                if perturb_hidden_p0(&mut hidden) {
                    assert_ne!(
                        hidden.players[1].hand, g.state.players[1].hand,
                        "seed {rng_seed}: swap should change P1 hand"
                    );
                    cases.push((g, hidden, rng_seed));
                }
            }
            rng_seed += 1;
        }
        assert_eq!(cases.len(), 30, "could not collect 30 mid-game states");

        let matrix_ok = std::sync::atomic::AtomicU32::new(0);
        let greedy_ok = std::sync::atomic::AtomicU32::new(0);
        let strongest_ok = std::sync::atomic::AtomicU32::new(0);
        par_cases(cases.len(), |i| {
            let (g, hidden, seed) = &cases[i];
            let plan_seed = 10_000 + *seed;
            let masked_a = mask_hidden(&g.state, 0, plan_seed);
            let masked_b = mask_hidden(hidden, 0, plan_seed);
            assert_eq!(
                masked_a.players[0].deck, masked_b.players[0].deck,
                "mask: P0 deck seed {seed}"
            );
            assert_eq!(
                masked_a.players[1].deck, masked_b.players[1].deck,
                "mask: P1 deck seed {seed}"
            );
            assert_eq!(masked_a.rng, masked_b.rng, "mask: rng seed {seed}");
            for l in 0..LOCATIONS {
                if !g.state.locations[l].revealed {
                    assert_eq!(masked_a.locations[l].id, 0);
                    assert_eq!(masked_b.locations[l].id, 0);
                }
            }
            let mut g2 = g.clone();
            g2.state = hidden.clone();
            let pm_a = g.bot_plan("matrix", 0, plan_seed).unwrap();
            let pm_b = g2.bot_plan("matrix", 0, plan_seed).unwrap();
            if pm_a == pm_b {
                matrix_ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                eprintln!(
                    "matrix mismatch case {i} seed {seed}: {pm_a} vs {pm_b} (mask={APPLY_INFO_MASK})"
                );
            }
            let pg_a = g.bot_plan("greedy", 0, plan_seed).unwrap();
            let pg_b = g2.bot_plan("greedy", 0, plan_seed).unwrap();
            if pg_a == pg_b {
                greedy_ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                eprintln!(
                    "greedy mismatch case {i} seed {seed}: {pg_a} vs {pg_b} (mask={APPLY_INFO_MASK})"
                );
            }
            let ps_a = g.bot_plan("strongest", 0, plan_seed).unwrap();
            let search_a = last_search_json();
            let ps_b = g2.bot_plan("strongest", 0, plan_seed).unwrap();
            let search_b = last_search_json();
            if ps_a == ps_b && search_a == search_b {
                strongest_ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                eprintln!(
                    "strongest mismatch case {i} seed {seed}: {ps_a} vs {ps_b} search {search_a} vs {search_b} (mask={APPLY_INFO_MASK})"
                );
            }
        });
        let matrix_ok = matrix_ok.load(std::sync::atomic::Ordering::Relaxed);
        let greedy_ok = greedy_ok.load(std::sync::atomic::Ordering::Relaxed);
        let strongest_ok = strongest_ok.load(std::sync::atomic::Ordering::Relaxed);
        println!(
            "no-peek: matrix {matrix_ok}/30 identical, greedy {greedy_ok}/30 identical, strongest {strongest_ok}/30 identical (APPLY_INFO_MASK={APPLY_INFO_MASK})"
        );
        assert_eq!(
            matrix_ok, 30,
            "matrix no-peek {matrix_ok}/30 (APPLY_INFO_MASK={APPLY_INFO_MASK})"
        );
        assert_eq!(
            greedy_ok, 30,
            "greedy no-peek {greedy_ok}/30 (APPLY_INFO_MASK={APPLY_INFO_MASK})"
        );
        assert_eq!(
            strongest_ok, 30,
            "strongest no-peek {strongest_ok}/30 (APPLY_INFO_MASK={APPLY_INFO_MASK})"
        );
    }

    #[test]
    fn no_peek_oppm_ignores_hidden_info() {
        let mut rng_seed = 1u64;
        let mut cases = Vec::new();
        while cases.len() < 8 && rng_seed < 200 {
            if let Some(g) = play_to_midgame(rng_seed, 2, 4) {
                let mut hidden = g.state.clone();
                if perturb_hidden_p0(&mut hidden) {
                    cases.push((g, hidden, rng_seed));
                }
            }
            rng_seed += 1;
        }
        assert!(cases.len() >= 4, "could not collect oppm no-peek cases");
        for spec in [
            "matrix@oracle=1,worlds=2,cands=6,anchors=4,mutate=2,oppm=60,oppw=1,oppc=4",
            "matrix@oracle=1,worlds=2,cands=6,anchors=4,mutate=2,oppm=100,oppw=1,oppc=4",
            "matrix@oracle=1,worlds=2,cands=6,anchors=4,mutate=2,oppm=100,omown=1,oppw=1,oppc=4",
            "matrix@oracle=1,worlds=2,cands=6,anchors=4,mutate=2,top2=5,top2w=2,top2sw=1,oppm=100,omown=1,lean=1,oppw=1,oppc=4",
        ] {
            for (g, hidden, seed) in &cases {
                let plan_seed = 20_000 + *seed;
                let mut g2 = g.clone();
                g2.state = hidden.clone();
                let a = g.bot_plan(spec, 0, plan_seed).unwrap();
                let sa = last_search_json();
                let b = g2.bot_plan(spec, 0, plan_seed).unwrap();
                let sb = last_search_json();
                assert_eq!(a, b, "{spec} seed {seed} plan peeked");
                assert_eq!(sa, sb, "{spec} seed {seed} mix peeked");
            }
        }
    }

    #[test]
    fn matrix_vs_greedy_twenty_games() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut matrix_wins = 0u32;
        let mut greedy_wins = 0u32;
        let mut draws = 0u32;
        for seed in 1u64..=20 {
            let mut g = Inner::new(seed, &a, &b).unwrap();
            let m0 = g
                .bot_mulligan("matrix", 0, seed.wrapping_mul(3) + 1)
                .unwrap();
            let m1 = g
                .bot_mulligan("greedy", 1, seed.wrapping_mul(5) + 2)
                .unwrap();
            g.mulligan(0, m0).unwrap();
            g.mulligan(1, m1).unwrap();
            let mut n = 0u32;
            while n < 200 {
                if g.state.phase == Phase::Over {
                    break;
                }
                n += 1;
                let pa = g
                    .bot_plan("matrix", 0, 100_000 + seed * 200 + n as u64)
                    .unwrap();
                let pb = g
                    .bot_plan("greedy", 1, 200_000 + seed * 200 + n as u64)
                    .unwrap();
                g.resolve(&pa, &pb).unwrap();
            }
            assert!(
                g.state.phase == Phase::Over || n == 200,
                "seed {seed} stuck phase={:?} rounds={n}",
                g.state.phase
            );
            match g.state.outcome {
                Some(Outcome::Win(0)) => matrix_wins += 1,
                Some(Outcome::Win(1)) => greedy_wins += 1,
                _ => draws += 1,
            }
        }
        let pct = 100.0 * matrix_wins as f64 / 20.0;
        println!(
            "matrix vs greedy (20 games, P0=matrix P1=greedy): matrix {matrix_wins} greedy {greedy_wins} draws/cap {draws}; matrix win {pct:.1}%"
        );
    }

    #[test]
    fn matrix_bot_plan_native_timing() {
        let mut samples = Vec::new();
        let mut seed = 7u64;
        while samples.len() < 12 && seed < 80 {
            if let Some(g) = play_to_midgame(seed, 3, 6) {
                let t0 = std::time::Instant::now();
                let plan = g.bot_plan("matrix", 0, 9_000 + seed).unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert!(plan.starts_with('['), "{plan}");
                samples.push(ms);
            }
            seed += 1;
        }
        assert!(samples.len() >= 8, "only {} timing samples", samples.len());
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = samples[samples.len() / 2];
        let max = samples[samples.len() - 1];
        println!(
            "native botPlan(matrix): n={} median {med:.2} ms, max {max:.2} ms samples={samples:?}",
            samples.len()
        );
    }

    #[test]
    fn strongest_bot_plan_native_timing() {
        let mut samples = Vec::new();
        let mut seed = 7u64;
        while samples.len() < 8 && seed < 80 {
            if let Some(g) = play_to_midgame(seed, 3, 6) {
                let t0 = std::time::Instant::now();
                let plan = g.bot_plan("strongest", 0, 9_000 + seed).unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert!(plan.starts_with('['), "{plan}");
                samples.push(ms);
            }
            seed += 1;
        }
        assert!(samples.len() >= 6, "only {} timing samples", samples.len());
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = samples[samples.len() / 2];
        let max = samples[samples.len() - 1];
        println!(
            "native botPlan(strongest): n={} median {med:.2} ms, max {max:.2} ms samples={samples:?}",
            samples.len()
        );
    }

    const FIXTURE_NET_JSON: &str = include_str!("../tests/fixtures/tiny_net.json");

    /// Layout-v1 zero-weight policy net (same shape as engine `tiny_policy_json`).
    fn tiny_pnet_json() -> String {
        use kestrel_engine::bot::encode::{in_dim_for, layout_json_for, LAYOUT_VERSION_V1};
        use kestrel_engine::bot::POLICY_DENSE_LEN;
        const EMB: usize = 1;
        const H: usize = 1;
        let vocab_n = 3usize;
        let inn = in_dim_for(EMB, LAYOUT_VERSION_V1);
        let zeros_mat = |rows: usize, cols: usize| json!(vec![vec![0.0f64; cols]; rows]);
        let zeros_vec = |n: usize| json!(vec![0.0f64; n]);
        let emb_table = || zeros_mat(vocab_n, EMB);
        json!({
            "kind": "policy",
            "format_version": 1,
            "encoding": layout_json_for(LAYOUT_VERSION_V1),
            "vocab": ["", "<unknown>", "<unrevealed>"],
            "arch": { "emb": EMB, "trunk": [H], "play": H, "head": H },
            "weights": {
                "emb_board": emb_table(),
                "emb_loc": emb_table(),
                "emb_hand": emb_table(),
                "emb_deck": emb_table(),
                "emb_own_gy": emb_table(),
                "emb_opp_gy": emb_table(),
                "emb_leg": emb_table(),
                "emb_play": emb_table(),
                "trunk": [{ "w": zeros_mat(H, inn), "b": zeros_vec(H) }],
                "play": [{ "w": zeros_mat(H, 2 * EMB + POLICY_DENSE_LEN), "b": zeros_vec(H) }],
                "head": [
                    { "w": zeros_mat(H, 3 * H), "b": zeros_vec(H) },
                    { "w": zeros_mat(1, H), "b": zeros_vec(1) },
                ],
            },
            "meta": { "name": "tiny-pnet" },
        })
        .to_string()
    }

    fn fixture_net() -> Arc<ValueNet> {
        static N: std::sync::OnceLock<Arc<ValueNet>> = std::sync::OnceLock::new();
        N.get_or_init(|| {
            Arc::new(
                ValueNet::from_bytes_with_db(FIXTURE_NET_JSON.as_bytes(), Some(db()))
                    .expect("fixture net loads against bundled db"),
            )
        })
        .clone()
    }

    fn drop_vocab_id(json: &str, id: &str) -> String {
        let mut v: Value = serde_json::from_str(json).unwrap();
        let vocab = v["vocab"].as_array_mut().unwrap();
        let idx = vocab
            .iter()
            .position(|x| x.as_str() == Some(id))
            .unwrap_or_else(|| panic!("vocab missing {id}"));
        vocab.remove(idx);
        for name in [
            "emb_board",
            "emb_loc",
            "emb_hand",
            "emb_deck",
            "emb_own_gy",
            "emb_opp_gy",
            "emb_leg",
        ] {
            v["weights"][name]
                .as_array_mut()
                .unwrap_or_else(|| panic!("{name}"))
                .remove(idx);
        }
        v.to_string()
    }

    fn zero_last_layer(json: &str) -> String {
        let mut v: Value = serde_json::from_str(json).unwrap();
        v["residual"] = json!(true);
        // Pin the current default eval so a zero last layer matches no-net strongest
        // (eval_v2). Missing residual_base is eval_v1 and would diverge on mana.
        v["residual_base"] = json!("eval_v2");
        let last = v["weights"]["layers"]
            .as_array_mut()
            .unwrap()
            .last_mut()
            .unwrap();
        for row in last["w"].as_array_mut().unwrap() {
            for x in row.as_array_mut().unwrap() {
                *x = json!(0.0);
            }
        }
        for x in last["b"].as_array_mut().unwrap() {
            *x = json!(0.0);
        }
        v.to_string()
    }

    #[test]
    fn strongest_from_inline_ensemble_json() {
        let member: Value = serde_json::from_str(FIXTURE_NET_JSON).unwrap();
        let ens = json!({ "ensemble": [member.clone(), member] });
        let bytes = ens.to_string();
        let net = ValueNet::from_bytes_with_db(bytes.as_bytes(), Some(db()))
            .expect("sandbox must load inline ensemble json");
        assert_eq!(
            net.members.len(),
            2,
            "fixture ensemble should keep both members"
        );
        let mut rng_seed = 7u64;
        let g = loop {
            if let Some(g) = play_to_midgame(rng_seed, 3, 6) {
                break g;
            }
            rng_seed += 1;
            assert!(rng_seed < 80, "no mid-game state");
        };
        let plan = g
            .strongest_plan(0, 9_000 + rng_seed, Some(Arc::new(net)), None)
            .expect("strongest policy from inline ensemble");
        assert_eq!(plan::validate(&g.state, db(), 0, &plan), Ok(()));
    }

    #[test]
    fn fixture_net_is_small_and_residual() {
        assert!(
            FIXTURE_NET_JSON.len() < 1_000_000,
            "fixture {} bytes; keep under 1 MB",
            FIXTURE_NET_JSON.len()
        );
        let net = fixture_net();
        assert!(net.residual, "fixture must be residual");
        assert_eq!(net.emb, 8);
        assert_eq!(net.hidden, vec![32, 16]);
    }

    #[test]
    fn load_net_failures_do_not_panic() {
        assert!(try_load_net(b"not json", db()).is_none());
        assert!(try_load_net(b"{}", db()).is_none());
        assert!(try_load_net(br#"{"format_version":99}"#, db()).is_none());
        assert!(try_load_net(b"", db()).is_none());
    }

    #[test]
    fn older_vocab_net_loads_against_bundled_db() {
        let shrunk = drop_vocab_id(FIXTURE_NET_JSON, "piglet");
        let net = try_load_net(shrunk.as_bytes(), db()).expect("older vocab should load");
        assert!(
            net.vocab.get("piglet") != 0,
            "play vocab still has piglet from the bundled db"
        );
        if let Some(g) = play_to_midgame(11, 3, 6) {
            let plan = g
                .strongest_plan(0, 99, Some(net), None)
                .expect("plan with remapped vocab");
            assert_eq!(plan::validate(&g.state, db(), 0, &plan), Ok(()));
        }
    }

    #[test]
    fn strongest_description_uses_meta_name_or_size() {
        let mut v: Value = serde_json::from_str(FIXTURE_NET_JSON).unwrap();
        v["meta"]["name"] = json!("gen3");
        let named = ValueNet::from_json_with_db(&v.to_string(), Some(db())).unwrap();
        assert_eq!(
            strongest_description_for(Some(&named), Some(v.to_string().len()), false),
            "Strongest: value net gen3 + double oracle, 8x32"
        );
        assert_eq!(
            strongest_description_for(Some(&named), Some(v.to_string().len()), true),
            "Strongest: value net gen3 + policy net + double oracle, 8x32"
        );
        v["meta"].as_object_mut().unwrap().remove("name");
        let unnamed = ValueNet::from_json_with_db(&v.to_string(), Some(db())).unwrap();
        let desc = strongest_description_for(Some(&unnamed), Some(2_700_000), false);
        assert_eq!(
            desc, "Strongest: value net (2.7 MB) + double oracle, 8x32",
            "{desc}"
        );
        assert_eq!(
            strongest_description_for(None, None, false),
            "Strongest: double oracle, 8 worlds x 32 candidates (~0.3-0.9 s per round)"
        );
        assert_eq!(
            strongest_description_for(None, None, true),
            "Strongest: double oracle, 8 worlds x 32 candidates (~0.3-0.9 s per round)"
        );
    }

    #[test]
    fn strongest_with_net_legal_and_no_peek() {
        let net = fixture_net();
        let mut rng_seed = 1u64;
        let mut cases = Vec::new();
        while cases.len() < 30 && rng_seed < 400 {
            if let Some(g) = play_to_midgame(rng_seed, 3, 6) {
                let mut hidden = g.state.clone();
                if perturb_hidden_p0(&mut hidden) {
                    cases.push((g, hidden, rng_seed));
                }
            }
            rng_seed += 1;
        }
        assert_eq!(cases.len(), 30, "could not collect 30 mid-game states");

        let ok = std::sync::atomic::AtomicU32::new(0);
        par_cases(cases.len(), |i| {
            let (g, hidden, seed) = &cases[i];
            let plan_seed = 10_000 + *seed;
            let plan = g
                .strongest_plan(0, plan_seed, Some(net.clone()), None)
                .expect("strongest-with-net plan");
            assert_eq!(
                plan::validate(&g.state, db(), 0, &plan),
                Ok(()),
                "illegal plan case {i} seed {seed}"
            );
            let mut g2 = g.clone();
            g2.state = hidden.clone();
            let pa = serde_json::to_string(&plan).unwrap();
            let pb = serde_json::to_string(
                &g2.strongest_plan(0, plan_seed, Some(net.clone()), None)
                    .expect("strongest-with-net plan on perturbed"),
            )
            .unwrap();
            if pa == pb {
                ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                eprintln!("strongest-with-net mismatch case {i} seed {seed}: {pa} vs {pb}");
            }
        });
        let ok = ok.load(std::sync::atomic::Ordering::Relaxed);
        println!("no-peek strongest-with-net: {ok}/30 identical");
        assert_eq!(ok, 30, "strongest-with-net no-peek {ok}/30");
    }

    #[test]
    fn residual_zero_last_layer_matches_no_net_strongest() {
        let json = zero_last_layer(FIXTURE_NET_JSON);
        let net = Arc::new(
            ValueNet::from_json_with_db(&json, Some(db())).expect("zero last layer residual"),
        );
        assert!(net.residual);
        let mut matched = 0u32;
        let mut tried = 0u32;
        let mut seed = 3u64;
        while tried < 5 && seed < 80 {
            if let Some(g) = play_to_midgame(seed, 3, 6) {
                let plan_seed = 50_000 + seed;
                let with = serde_json::to_string(
                    &g.strongest_plan(0, plan_seed, Some(net.clone()), None)
                        .unwrap(),
                )
                .unwrap();
                let without = serde_json::to_string(
                    &g.strongest_plan(0, plan_seed, None, None)
                        .expect("no-net strongest"),
                )
                .unwrap();
                if with == without {
                    matched += 1;
                } else {
                    eprintln!("residual-zero mismatch seed {seed}: {with} vs {without}");
                }
                tried += 1;
            }
            seed += 1;
        }
        assert_eq!(tried, 5, "only {tried} residual-zero samples");
        assert_eq!(
            matched, 5,
            "residual zero last layer should match no-net strongest ({matched}/5)"
        );
    }

    #[test]
    fn strongest_with_net_native_timing() {
        let net = fixture_net();
        let mut samples = Vec::new();
        let mut seed = 7u64;
        while samples.len() < 8 && seed < 80 {
            if let Some(g) = play_to_midgame(seed, 3, 6) {
                let t0 = std::time::Instant::now();
                let plan = g
                    .strongest_plan(0, 9_000 + seed, Some(net.clone()), None)
                    .unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(plan::validate(&g.state, db(), 0, &plan), Ok(()));
                samples.push(ms);
            }
            seed += 1;
        }
        assert!(samples.len() >= 6, "only {} timing samples", samples.len());
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = samples[samples.len() / 2];
        let max = samples[samples.len() - 1];
        println!(
            "native botPlan(strongest-with-net): n={} median {med:.2} ms, max {max:.2} ms samples={samples:?}",
            samples.len()
        );
    }

    #[test]
    fn strongest_pnet_is_none_without_bundled_file() {
        assert!(
            bundled_pnet_bytes().is_none(),
            "this PR must not ship wasm/nets/strongest_pnet.json"
        );
        assert!(
            strongest_pnet().is_none(),
            "strongest_pnet() must be None until a file is dropped in"
        );
        let pol = strongest_matrix(1, DeckInfo::Closed, strongest_net(), strongest_pnet())
            .expect("strongest matrix");
        assert!(
            pol.pnet.is_none(),
            "strongest must not attach a pnet when none is bundled"
        );
    }

    #[test]
    fn strongest_plans_without_pnet_are_deterministic() {
        assert!(strongest_pnet().is_none());
        let net = strongest_net();
        let mut n = 0u32;
        let mut seed = 3u64;
        while n < 5 && seed < 80 {
            if let Some(g) = play_to_midgame(seed, 3, 6) {
                let plan_seed = 50_000 + seed;
                let a = g.bot_plan("strongest", 0, plan_seed).unwrap();
                let b = serde_json::to_string(
                    &g.strongest_plan(0, plan_seed, net.clone(), None)
                        .expect("no-pnet strongest"),
                )
                .unwrap();
                let c = g.bot_plan("strongest", 0, plan_seed).unwrap();
                assert_eq!(a, b, "bot_plan vs strongest_plan seed {seed}");
                assert_eq!(a, c, "same seed must be deterministic seed {seed}");
                let plan: Plan = serde_json::from_str(&a).unwrap();
                assert_eq!(plan::validate(&g.state, db(), 0, &plan), Ok(()));
                n += 1;
            }
            seed += 1;
        }
        assert_eq!(n, 5, "only {n} no-pnet strongest samples");
    }

    #[test]
    fn load_pnet_failures_do_not_panic() {
        assert!(try_load_pnet(b"not json", db()).is_none());
        assert!(try_load_pnet(b"{}", db()).is_none());
        assert!(try_load_pnet(br#"{"kind":"value","format_version":1}"#, db()).is_none());
        assert!(try_load_pnet(b"", db()).is_none());
    }

    #[test]
    fn fixture_pnet_bytes_load_and_strongest_plans_validate() {
        let bytes = tiny_pnet_json();
        let pnet = try_load_pnet(bytes.as_bytes(), db()).expect("fixture pnet loads");
        let net = fixture_net();
        let pol = strongest_matrix(1, DeckInfo::Closed, Some(net.clone()), Some(pnet.clone()))
            .expect("strongest with fixture pnet");
        assert!(
            pol.pnet.is_some(),
            "strongest policy built with a loaded pnet must keep it"
        );

        let without_net = strongest_matrix(1, DeckInfo::Closed, None, Some(pnet.clone()))
            .expect("strongest without value net");
        assert!(
            without_net.pnet.is_none(),
            "pnet is only attached together with a value net"
        );

        let mut n = 0u32;
        let mut seed = 5u64;
        while n < 4 && seed < 80 {
            if let Some(g) = play_to_midgame(seed, 3, 6) {
                let plan = g
                    .strongest_plan(0, 9_000 + seed, Some(net.clone()), Some(pnet.clone()))
                    .expect("strongest with fixture pnet");
                assert_eq!(
                    plan::validate(&g.state, db(), 0, &plan),
                    Ok(()),
                    "illegal plan seed {seed}"
                );
                n += 1;
            }
            seed += 1;
        }
        assert_eq!(n, 4, "only {n} fixture-pnet strongest samples");
    }

    #[test]
    fn strongest_mulligan_matches_engine_policy() {
        let net = strongest_net().expect("bundled net");
        assert_eq!(
            PolicySpec::parse(&format!("matrix@{STRONGEST_OPTS}"))
                .unwrap()
                .matrix_options()
                .unwrap()
                .mull,
            256
        );
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        for seed in [1u64, 7, 11, 42] {
            let g = Inner::new(seed, &a, &b).unwrap();
            let p = 0usize;
            let pol_seed = 1_000 + seed;
            let from_bot = g.bot_mulligan("strongest", p, pol_seed).unwrap();
            let st = policy_state(&g.state, p, pol_seed, g.deck_info);
            let mut pol =
                strongest_matrix(pol_seed, g.deck_info, Some(net.clone()), strongest_pnet())
                    .expect("strongest matrix");
            let from_engine = pol.mulligan(&st, db(), p, &g.loc_pool);
            assert_eq!(
                from_bot, from_engine,
                "strongest bot_mulligan vs engine policy seed {seed}"
            );
            let n = g.state.players[p].hand.len().min(8);
            assert!(
                from_bot < (1 << n),
                "mask {from_bot} has bits beyond hand len {n} seed {seed}"
            );
        }
        let g = Inner::new(3, &a, &b).unwrap();
        let cost = kestrel_engine::bot::mulligan_cost_over(
            &policy_state(&g.state, 0, 11, g.deck_info),
            db(),
            0,
            4,
        );
        let matrix = g.bot_mulligan("matrix", 0, 11).unwrap();
        assert_eq!(matrix, cost, "sandbox matrix stays on the cost rule");
    }

    #[test]
    fn view_json_barrier_shield_visible_to_all_viewers() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(42, &a, &b).unwrap();
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 0).unwrap();
        g.state.players[0].barriers[0].shield = true;
        for viewer in [-1i32, 0, 1] {
            let v: Value = serde_json::from_str(&g.view(viewer).unwrap()).unwrap();
            for l in 0..3 {
                let p0 = v["players"][0]["barriers"][l]["shield"]
                    .as_bool()
                    .unwrap_or(false);
                let p1 = v["players"][1]["barriers"][l]["shield"]
                    .as_bool()
                    .unwrap_or(false);
                assert_eq!(p0, l == 0, "viewer {viewer} P0 L{l}");
                assert!(!p1, "viewer {viewer} P1 L{l}");
            }
        }
    }

    #[test]
    fn mask_hidden_open_known_first_follows_buffed_character() {
        let a = deck_json("three-pigs.json");
        let b = deck_json("king-arthur.json");
        let mut g = Inner::new(1, &a, &b).unwrap();
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 0).unwrap();
        let mouse = db().id("mouse").unwrap();
        let musk = db().id("musketeer").unwrap();
        let wolf = db().id("big-bad-wolf").unwrap();
        g.state.players[1].hand = vec![
            HandCard {
                uid: g.state.alloc_uid(),
                card: wolf,
                cost_delta: 0,
                temporary: false,
                discard_before_combat: None,
                muted: false,
                paid_cost: 0,
            },
            HandCard {
                uid: g.state.alloc_uid(),
                card: wolf,
                cost_delta: 0,
                temporary: false,
                discard_before_combat: None,
                muted: false,
                paid_cost: 0,
            },
        ];
        g.state.players[1].deck = vec![mouse, musk, musk];
        g.state.deck_delta[1] = vec![(2, 2), (0, 0), (0, 0)];
        g.state.deck_muted[1] = vec![false; 3];
        g.state.known_first_char[1] = Some(0);
        for seed in 1u64..=40 {
            let out = mask_hidden_with(&g.state, 0, seed, DeckInfo::Open);
            match out.known_first_char[1] {
                None => {}
                Some(i) => {
                    let i = i as usize;
                    assert!(
                        i < out.players[1].deck.len(),
                        "seed {seed}: mark {i} past deck"
                    );
                    let card = db().card(out.players[1].deck[i]);
                    assert_eq!(
                        card.kind,
                        kestrel_engine::card::Kind::Unit,
                        "seed {seed}: mark must be a character"
                    );
                    let d = out.deck_delta[1].get(i).copied().unwrap_or((0, 0));
                    assert_eq!(
                        d,
                        (2, 2),
                        "seed {seed}: mark must sit on the buffed card, got {d:?}"
                    );
                    let n_buff = out.deck_delta[1].iter().filter(|&&x| x == (2, 2)).count();
                    assert_eq!(
                        n_buff, 1,
                        "seed {seed}: place-anew must not leave a second +2/+2"
                    );
                }
            }
        }
    }
}
