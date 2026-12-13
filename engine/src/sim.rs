//! Random-legal players, whole games, and JSONL traces.

use serde::Serialize;

use crate::db::{CardDb, CardId, LocId};
use crate::game::{self, Setup};
use crate::plan::{legal_plays, Plan, PlanState};
use crate::rng::Rng;
use crate::state::{Outcome, Phase, State};

/// Build a plan by picking uniformly among legal plays plus "stop", until stop.
pub fn random_plan(st: &State, db: &CardDb, p: usize, rng: &mut Rng) -> Plan {
    crate::game::with_statics_pin(db, st, || {
        let mut ps = PlanState::new(st, p);
        let mut plan = Vec::new();
        loop {
            let legal = legal_plays(st, db, p, &ps);
            let i = rng.below(legal.len() + 1);
            if i == legal.len() {
                return plan;
            }
            ps.apply(st, db, p, &legal[i]);
            plan.push(legal[i].clone());
        }
    })
}

/// Like [`random_plan`], but never stops while a legal play exists.
pub fn eager_plan(st: &State, db: &CardDb, p: usize, rng: &mut Rng) -> Plan {
    crate::game::with_statics_pin(db, st, || {
        let mut ps = PlanState::new(st, p);
        let mut plan = Vec::new();
        loop {
            let legal = legal_plays(st, db, p, &ps);
            if legal.is_empty() {
                return plan;
            }
            let i = rng.below(legal.len());
            ps.apply(st, db, p, &legal[i]);
            plan.push(legal[i].clone());
        }
    })
}

/// `"random"` or `"eager"`. Unknown names are an error.
pub fn bot_plan(
    policy: &str,
    st: &State,
    db: &CardDb,
    p: usize,
    rng: &mut Rng,
) -> Result<Plan, String> {
    match policy {
        "random" => Ok(random_plan(st, db, p, rng)),
        "eager" => Ok(eager_plan(st, db, p, rng)),
        other => Err(format!("unknown policy {other}")),
    }
}

/// `"random"`: uniform mask over 4 opening cards (`0..16`). `"eager"`: keep all (`0`).
pub fn bot_mulligan(policy: &str, rng: &mut Rng) -> Result<u8, String> {
    match policy {
        "random" => Ok(rng.below(16) as u8),
        "eager" => Ok(0),
        other => Err(format!("unknown policy {other}")),
    }
}

#[derive(Serialize)]
pub struct TraceLine<'a> {
    pub round: u32,
    pub priority: u8,
    pub plans: [&'a Plan; 2],
    pub accepted: [usize; 2],
    pub barriers: [[i32; 3]; 2],
    pub destroyed: [u8; 2],
    pub outcome: Option<Outcome>,
}

pub struct GameResult {
    pub outcome: Option<Outcome>,
    pub rounds: u32,
}

/// Play one game between two random-legal players. `trace` gets one JSON line per round.
pub fn random_game(
    db: &CardDb,
    decks: [Vec<CardId>; 2],
    pool: Vec<LocId>,
    seed: u64,
    max_rounds: u32,
    mut trace: Option<&mut dyn std::io::Write>,
) -> (State, GameResult) {
    let mut st = game::new_game(
        db,
        &Setup {
            decks,
            location_pool: pool,
            seed,
        },
    );
    let mut rng = Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 1);
    for p in 0..2 {
        let mask = rng.below(16) as u8;
        game::mulligan(db, &mut st, p, mask);
    }
    while st.phase == Phase::Plan && st.round <= max_rounds {
        let a = random_plan(&st, db, 0, &mut rng);
        let b = random_plan(&st, db, 1, &mut rng);
        let (round, priority) = (st.round, st.priority);
        let accepted = game::resolve_round(db, &mut st, [&a, &b]);
        if let Some(w) = trace.as_deref_mut() {
            let line = TraceLine {
                round,
                priority,
                plans: [&a, &b],
                accepted,
                barriers: [0, 1].map(|p| st.players[p].barriers.map(|b| b.hp)),
                destroyed: [st.players[0].destroyed, st.players[1].destroyed],
                outcome: st.outcome,
            };
            serde_json::to_writer(&mut *w, &line).ok();
            writeln!(w).ok();
        }
    }
    let r = GameResult {
        outcome: st.outcome,
        rounds: st.round,
    };
    (st, r)
}
