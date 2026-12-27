//! Puzzle sets for the sandbox. States and seeds stay on this side: they hold
//! 64-bit numbers that JavaScript would round.

use kestrel_engine::bot::DeckInfo;
use kestrel_engine::plan::Plan;
use kestrel_engine::puzzle::{self, PuzzleSet, Reply};
use kestrel_engine::record::{self, Record};
use kestrel_engine::snapshot;
use kestrel_engine::state::State;
use serde_json::json;
use wasm_bindgen::prelude::*;

use crate::{db, Game, Inner};

#[wasm_bindgen]
pub struct Puzzles {
    set: PuzzleSet,
}

fn game_at(state: State, id: &str) -> Inner {
    let db = db();
    let rec = Record {
        version: record::VERSION,
        start: snapshot::save(db, &state),
        mulligans: [0, 0],
        rounds: Vec::new(),
        meta: json!({ "from": "puzzle", "puzzle": id }),
    };
    Inner {
        state,
        rec,
        loc_pool: db.supported_locations(),
        deck_info: DeckInfo::Open,
    }
}

impl Puzzles {
    fn reply(&self, id: &str, i: usize) -> Result<&Reply, String> {
        self.set
            .get(id)?
            .replies
            .get(i)
            .ok_or_else(|| format!("{id} has no reply {i}"))
    }

    fn list_json(&self) -> String {
        let rows: Vec<_> = self
            .set
            .puzzles
            .iter()
            .map(|p| {
                json!({
                    "id": p.id,
                    "group": p.group,
                    "title": p.title,
                    "seat": p.seat,
                    "round": p.round,
                    "forced": p.forced,
                    "target": p.target,
                    "replies": p.replies.len(),
                    "level": p.level,
                    "solutions": p.solutions,
                    "played": p.played,
                    "playedWins": p.played_wins,
                })
            })
            .collect();
        json!(rows).to_string()
    }

    fn position(&self, id: &str) -> Result<Inner, String> {
        let state = self.set.position(db(), self.set.get(id)?)?;
        Ok(game_at(state, id))
    }

    fn reply_position(&self, id: &str, i: usize) -> Result<Inner, String> {
        let p = self.set.get(id)?;
        let state = self.set.position(db(), p)?;
        let world = puzzle::reply_world(db(), &state, p.seat as usize, self.reply(id, i)?)?;
        Ok(game_at(world, id))
    }

    fn check_json(&self, id: &str, plan_json: &str) -> Result<String, String> {
        let p = self.set.get(id)?;
        let plan: Plan = serde_json::from_str(plan_json).map_err(|e| format!("plan json: {e}"))?;
        let wins = self.set.check(db(), p, &plan)?;
        Ok(json!({ "solved": p.solved(&wins), "wins": wins }).to_string())
    }
}

#[wasm_bindgen]
impl Puzzles {
    #[wasm_bindgen(constructor)]
    pub fn new(text: &str) -> Result<Puzzles, JsValue> {
        PuzzleSet::parse(text)
            .map(|set| Puzzles { set })
            .map_err(JsValue::from)
    }

    /// Every puzzle without its state and replies.
    pub fn list(&self) -> String {
        self.list_json()
    }

    /// The position to solve.
    pub fn game(&self, id: &str) -> Result<Game, JsValue> {
        self.position(id)
            .map(|inner| Game { inner })
            .map_err(JsValue::from)
    }

    /// `{solved, wins}`: whether the plan wins against each stored reply.
    pub fn check(&self, id: &str, plan_json: &str) -> Result<String, JsValue> {
        self.check_json(id, plan_json).map_err(JsValue::from)
    }

    /// The position with the opponent holding the hand of reply `i`.
    #[wasm_bindgen(js_name = replyGame)]
    pub fn reply_game(&self, id: &str, i: u32) -> Result<Game, JsValue> {
        self.reply_position(id, i as usize)
            .map(|inner| Game { inner })
            .map_err(JsValue::from)
    }

    #[wasm_bindgen(js_name = replyPlan)]
    pub fn reply_plan(&self, id: &str, i: u32) -> Result<String, JsValue> {
        let reply = self.reply(id, i as usize).map_err(JsValue::from)?;
        Ok(json!(reply.plan).to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_engine::state::Outcome;
    use serde_json::Value;

    fn set() -> Puzzles {
        let text = include_str!("../../puzzles/puzzles.json");
        Puzzles {
            set: PuzzleSet::parse(text).unwrap(),
        }
    }

    fn check(ps: &Puzzles, id: &str, plan: &Plan) -> (bool, Vec<bool>) {
        let v: Value =
            serde_json::from_str(&ps.check_json(id, &json!(plan).to_string()).unwrap()).unwrap();
        let wins = v["wins"].as_array().unwrap();
        (
            v["solved"].as_bool().unwrap(),
            wins.iter().map(|w| w.as_bool().unwrap()).collect(),
        )
    }

    #[test]
    fn stored_solution_solves_and_the_play_from_the_game_does_not() {
        let ps = set();
        for p in &ps.set.puzzles {
            assert!(check(&ps, &p.id, &p.solutions[0]).0, "{}", p.id);
            assert!(!check(&ps, &p.id, &p.played).0, "{}", p.id);
        }
    }

    /// What the sandbox shows for a reply is what the check counted.
    #[test]
    fn playing_a_reply_out_gives_the_checked_result() {
        let ps = set();
        for p in &ps.set.puzzles {
            let (_, wins) = check(&ps, &p.id, &p.played);
            for (i, win) in wins.iter().enumerate() {
                let mut g = ps.reply_position(&p.id, i).unwrap();
                let mine = json!(p.played).to_string();
                let theirs = json!(p.replies[i].plan).to_string();
                let (a, b) = if p.seat == 0 {
                    (mine, theirs)
                } else {
                    (theirs, mine)
                };
                g.resolve(&a, &b).unwrap();
                assert_eq!(
                    g.state.outcome == Some(Outcome::Win(p.seat)),
                    *win,
                    "{} reply {i}",
                    p.id
                );
            }
        }
    }

    #[test]
    fn list_holds_no_state_and_no_replies() {
        let ps = set();
        let rows: Vec<Value> = serde_json::from_str(&ps.list_json()).unwrap();
        assert_eq!(rows.len(), ps.set.puzzles.len());
        for (row, p) in rows.iter().zip(&ps.set.puzzles) {
            assert!(row.get("state").is_none());
            assert_eq!(row["replies"], json!(p.replies.len()));
        }
    }
}
