//! Whole-game records: start snapshot, mulligans, and every committed plan.
//!
//! The RNG lives inside [`State`], so replaying a record is deterministic.

use serde::{Deserialize, Serialize};

use crate::db::CardDb;
use crate::game;
use crate::plan::Plan;
use crate::snapshot;
use crate::state::{Phase, State};

pub const VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub version: u32,
    /// [`snapshot::save`] JSON taken right after [`game::new_game`] (`Phase::Mulligan`).
    pub start: String,
    pub mulligans: [u8; 2],
    pub rounds: Vec<[Plan; 2]>,
    /// Decks, seed, names, free-form.
    pub meta: serde_json::Value,
}

/// Replay `rec` through mulligans and the first `upto_rounds` committed rounds.
pub fn replay(db: &CardDb, rec: &Record, upto_rounds: usize) -> Result<State, String> {
    if rec.version != VERSION {
        return Err(format!(
            "record version {} (engine reads {VERSION})",
            rec.version
        ));
    }
    let mut st = snapshot::load(db, &rec.start)?;
    if st.phase == Phase::Mulligan {
        for p in 0..2 {
            if !st.players[p].mulliganed {
                game::mulligan(db, &mut st, p, rec.mulligans[p]);
            }
        }
    }
    let n = upto_rounds.min(rec.rounds.len());
    for i in 0..n {
        if st.phase != Phase::Plan {
            break;
        }
        let [ref a, ref b] = rec.rounds[i];
        game::resolve_round(db, &mut st, [a, b]);
    }
    Ok(st)
}
