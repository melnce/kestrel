//! Thin WASM wrapper. JSON strings in and out — the client has no game logic.

use kestrel_engine::db::{CardDb, CardId, Deck};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::{self, Plan, PlanState};
use kestrel_engine::record::{self, Record};
use kestrel_engine::rng::Rng;
use kestrel_engine::sim;
use kestrel_engine::snapshot;
use kestrel_engine::state::{Outcome, Phase, State, LOCATIONS, SPACES};
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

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

pub(crate) fn db() -> &'static CardDb {
    &bundle().db
}

struct Inner {
    state: State,
    rec: Record,
}

impl Clone for Inner {
    fn clone(&self) -> Self {
        Inner {
            state: self.state.clone(),
            rec: self.rec.clone(),
        }
    }
}

impl Inner {
    fn new(seed: u64, deck_a: &str, deck_b: &str) -> Result<Self, String> {
        let db = db();
        let a = parse_deck(deck_a)?;
        let b = parse_deck(deck_b)?;
        let ids_a = db.deck(&a).map_err(|e| e.to_string())?;
        let ids_b = db.deck(&b).map_err(|e| e.to_string())?;
        let pool = db.supported_locations();
        if pool.is_empty() {
            return Err("no supported locations".into());
        }
        let state = game::new_game(
            db,
            &Setup {
                decks: [ids_a, ids_b],
                location_pool: pool,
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
        Ok(Inner { state, rec })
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
        Ok(Inner { state, rec })
    }

    fn from_record(json: &str, upto_rounds: usize) -> Result<Self, String> {
        let db = db();
        let mut rec: Record = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let n = upto_rounds.min(rec.rounds.len());
        rec.rounds.truncate(n);
        let state = record::replay(db, &rec, n)?;
        Ok(Inner { state, rec })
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

    fn mulligan(&mut self, p: usize, mask: u8) -> Result<(), String> {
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

    fn legal_plays(&self, p: usize, plan_so_far: &str) -> Result<String, String> {
        if p > 1 {
            return Err("player must be 0 or 1".into());
        }
        if self.state.phase != Phase::Plan {
            return Ok("[]".into());
        }
        let plan: Plan = if plan_so_far.trim().is_empty() {
            Vec::new()
        } else {
            serde_json::from_str(plan_so_far).map_err(|e| format!("plan json: {e}"))?
        };
        let mut ps = PlanState::new(&self.state, p);
        for play in &plan {
            ps.apply(&self.state, db(), p, play);
        }
        let legal = plan::legal_plays(&self.state, db(), p, &ps);
        serde_json::to_string(&legal).map_err(|e| e.to_string())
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
        let mut rng = Rng::new(seed);
        let plan = sim::bot_plan(policy, &self.state, db(), p, &mut rng)?;
        serde_json::to_string(&plan).map_err(|e| e.to_string())
    }

    fn bot_mulligan(&self, policy: &str, _p: usize, seed: u64) -> Result<u8, String> {
        let mut rng = Rng::new(seed);
        sim::bot_mulligan(policy, &mut rng)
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
                    .map(|h| card_obj(db, h.card, Some(h.uid), h.cost_delta, h.temporary))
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
                            Some(u) => json!({
                                "uid": u.uid,
                                "id": db.card(u.card).id,
                                "name": db.card(u.card).name,
                                "power": u.power,
                                "health": u.health,
                                "damage": u.damage,
                                "remaining": u.remaining(),
                                "traits": u.traits,
                                "owner": u.owner,
                                "movedThisRound": u.moved_this_round,
                                "text": card_text(&db.card(u.card).id),
                            }),
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let locations: Vec<Value> = st
        .locations
        .iter()
        .map(|l| {
            if l.revealed || god {
                let loc = db.location(l.id);
                json!({
                    "id": loc.id,
                    "name": loc.name,
                    "text": loc_text(&loc.id),
                    "revealed": l.revealed,
                })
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
    }))
    .map_err(|e| e.to_string())
}

fn card_obj(
    db: &CardDb,
    card: CardId,
    uid: Option<u32>,
    cost_delta: i32,
    temporary: bool,
) -> Value {
    let c = db.card(card);
    json!({
        "uid": uid,
        "id": c.id,
        "name": c.name,
        "kind": c.kind,
        "cost": (c.cost + cost_delta).max(0),
        "printedCost": c.cost,
        "costDelta": cost_delta,
        "power": c.power,
        "health": c.health,
        "alignment": c.alignment,
        "legendary": c.legendary,
        "token": c.token,
        "text": card_text(&c.id),
        "traits": c.traits,
        "temporary": temporary,
    })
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let decks: Vec<String> = cat["decks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["legendary"].as_str().unwrap().to_string())
            .collect();
        assert!(
            decks.iter().any(|l| l == "three-not-so-little-pigs"),
            "{decks:?}"
        );
        assert!(decks.iter().any(|l| l == "king-arthur"), "{decks:?}");
        assert!(!cat["version"].as_str().unwrap().is_empty());
        let piglet = cat["cards"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["id"] == "piglet")
            .unwrap();
        assert!(piglet["text"].as_str().unwrap().contains("On Reveal"));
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
}
