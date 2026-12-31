//! "Win this round" puzzles: a position, and the opponent replies an answer is
//! tested against.
//!
//! Rounds are simultaneous, so an answer is judged against a fixed list of
//! replies, each with the opponent hand it came from. A `forced` puzzle is
//! solved only by a plan that wins against every stored reply; otherwise the
//! plan must win against at least `target` of them.

use serde::{Deserialize, Serialize};

use crate::db::{CardDb, CardId};
use crate::game;
use crate::plan::{self, Plan};
use crate::rng::Rng;
use crate::snapshot::{self, Snapshot};
use crate::state::{Outcome, State};

pub const VERSION: u32 = 1;

/// One opponent hand and what the opponent plays from it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reply {
    /// Card ids, by position in the opponent's hand.
    pub hand: Vec<String>,
    /// Seeds the round's random choices. Kept below 2^53 so JSON readers agree.
    pub seed: u64,
    pub plan: Plan,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Puzzle {
    pub id: String,
    /// `yours`, `stream` or `bots`.
    pub group: String,
    pub title: String,
    /// The player who has to find the win.
    pub seat: u8,
    pub round: u32,
    pub forced: bool,
    /// Replies the answer must beat. Equals `replies.len()` when `forced`.
    pub target: usize,
    /// 1 (easy) to 3 (hard).
    pub level: u8,
    /// [`State`] JSON. A string, because it holds a 64-bit RNG state.
    pub state: String,
    pub replies: Vec<Reply>,
    /// Shortest winning plans, best first.
    pub solutions: Vec<Plan>,
    /// What was really played, and how many replies it beats.
    pub played: Plan,
    pub played_wins: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PuzzleSet {
    pub version: u32,
    /// Name tables for every `Puzzle::state`, as in [`Snapshot`].
    pub cards: Vec<String>,
    pub locations: Vec<String>,
    pub puzzles: Vec<Puzzle>,
}

impl PuzzleSet {
    pub fn parse(text: &str) -> Result<Self, String> {
        let set: PuzzleSet = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if set.version != VERSION {
            return Err(format!(
                "puzzle set version {} (engine reads {VERSION})",
                set.version
            ));
        }
        Ok(set)
    }

    pub fn get(&self, id: &str) -> Result<&Puzzle, String> {
        self.puzzles
            .iter()
            .find(|p| p.id == id)
            .ok_or_else(|| format!("unknown puzzle {id}"))
    }

    /// The position as stored, with card and location ids of `db`.
    pub fn position(&self, db: &CardDb, puzzle: &Puzzle) -> Result<State, String> {
        let snap = Snapshot {
            version: snapshot::VERSION,
            cards: self.cards.clone(),
            locations: self.locations.clone(),
            state: serde_json::from_str(&puzzle.state).map_err(|e| e.to_string())?,
        };
        let text = serde_json::to_string(&snap).map_err(|e| e.to_string())?;
        snapshot::load(db, &text)
    }

    /// For each reply, whether `plan` wins this round against it.
    pub fn check(&self, db: &CardDb, puzzle: &Puzzle, plan: &Plan) -> Result<Vec<bool>, String> {
        let st = self.position(db, puzzle)?;
        let seat = puzzle.seat as usize;
        plan::validate(&st, db, seat, plan).map_err(|i| format!("illegal play {i}"))?;
        puzzle
            .replies
            .iter()
            .map(|r| {
                let mut world = reply_world(db, &st, seat, r)?;
                Ok(wins(db, &mut world, seat, plan, &r.plan))
            })
            .collect()
    }

    /// The puzzle still holds: every stored solution solves it, what was really
    /// played does not, and every reply is legal for the hand it came from.
    pub fn verify(&self, db: &CardDb, puzzle: &Puzzle) -> Result<(), String> {
        if puzzle.forced && puzzle.target != puzzle.replies.len() {
            return Err("a forced puzzle must target every reply".into());
        }
        if puzzle.solutions.is_empty() {
            return Err("no solution".into());
        }
        let st = self.position(db, puzzle)?;
        let seat = puzzle.seat as usize;
        for (i, r) in puzzle.replies.iter().enumerate() {
            let world = reply_world(db, &st, seat, r)?;
            plan::validate(&world, db, 1 - seat, &r.plan)
                .map_err(|k| format!("reply {i}: illegal play {k}"))?;
        }
        for (i, plan) in puzzle.solutions.iter().enumerate() {
            let wins = self.check(db, puzzle, plan)?;
            if !puzzle.solved(&wins) {
                return Err(format!("solution {i} no longer solves it"));
            }
        }
        let wins = self.check(db, puzzle, &puzzle.played)?;
        if puzzle.solved(&wins) {
            return Err("the play from the game solves it".into());
        }
        if wins.iter().filter(|w| **w).count() != puzzle.played_wins {
            return Err("the play from the game beats a different number of replies".into());
        }
        Ok(())
    }
}

impl Puzzle {
    pub fn solved(&self, wins: &[bool]) -> bool {
        wins.iter().filter(|w| **w).count() >= self.target
    }
}

/// `st` with the opponent holding `reply.hand`; the rest of their cards form the deck.
pub fn reply_world(db: &CardDb, st: &State, seat: usize, reply: &Reply) -> Result<State, String> {
    let mut out = st.clone();
    let opp = 1 - seat;
    if reply.hand.len() != out.players[opp].hand.len() {
        return Err("reply hand size differs from the position".into());
    }
    let hand: Vec<CardId> = reply
        .hand
        .iter()
        .map(|n| db.id(n).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let changed = out.players[opp]
        .hand
        .iter()
        .zip(&hand)
        .any(|(h, c)| h.card != *c);
    if changed {
        let mut pool = out.players[opp].deck.clone();
        pool.extend(out.players[opp].hand.iter().map(|h| h.card));
        for card in &hand {
            let i = pool
                .iter()
                .position(|c| c == card)
                .ok_or_else(|| format!("{} is not among the unseen cards", db.card(*card).id))?;
            pool.swap_remove(i);
        }
        pool.sort_unstable();
        let mut swapped = Vec::new();
        for (h, card) in out.players[opp].hand.iter_mut().zip(&hand) {
            if h.card != *card {
                h.card = *card;
                swapped.push(h.uid);
            }
        }
        out.players[opp].deck = pool;
        // Per-card deck buffs are stored by deck position, which no longer applies.
        out.deck_delta[opp].clear();
        out.deck_muted[opp].clear();
        out.known_first_char[opp] = None;
        out.hand_deltas.retain(|(uid, _, _)| !swapped.contains(uid));
    }
    out.rng = Rng::new(reply.seed);
    Ok(out)
}

/// Resolve the round and report whether `seat` won it.
pub fn wins(db: &CardDb, world: &mut State, seat: usize, plan: &Plan, reply: &Plan) -> bool {
    let plans = if seat == 0 {
        [plan, reply]
    } else {
        [reply, plan]
    };
    game::resolve_round(db, world, plans);
    world.outcome == Some(Outcome::Win(seat as u8))
}
