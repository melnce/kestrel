//! Flat, cloneable game state. Everything a game needs, the RNG included.

use serde::{Deserialize, Serialize};

use crate::card::Traits;
use crate::db::{CardId, LocId};
use crate::rng::Rng;

pub const LOCATIONS: usize = 3;
pub const SPACES: usize = 3;
pub const HAND_LIMIT: usize = 10;
pub const MANA_CAP: i32 = 10;
pub const BARRIER_START: i32 = 20;
pub const BARRIER_RESPAWN: i32 = 40;
pub const BARRIERS_TO_LOSE: u8 = 2;

pub type Uid = u32;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Unit {
    pub uid: Uid,
    pub card: CardId,
    pub owner: u8,
    pub power: i32,
    pub health: i32,
    pub damage: i32,
    pub traits: Traits,
    pub moved_this_round: bool,
    #[serde(default)]
    pub doomed: bool,
    /// Holy Water: triggered abilities do not run.
    #[serde(default)]
    pub muted: bool,
    /// Power added by `until: endOfRound` buffs; subtracted at end of round.
    #[serde(default)]
    pub eor_power: i32,
    #[serde(default)]
    pub eor_health: i32,
    /// Traits granted only until end of round (Heroic Charge).
    #[serde(default)]
    pub eor_grant: Traits,
}

impl Unit {
    pub fn remaining(&self) -> i32 {
        self.health - self.damage
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandCard {
    pub uid: Uid,
    pub card: CardId,
    pub cost_delta: i32,
    pub temporary: bool,
    /// Discard before combat of round `n` (Impundulu's Lightning Strike).
    pub discard_before_combat: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Barrier {
    pub hp: i32,
    pub max: i32,
    pub respawned: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Player {
    pub hand: Vec<HandCard>,
    /// Unordered multiset: a draw is a uniform pick.
    pub deck: Vec<CardId>,
    pub graveyard: Vec<CardId>,
    pub mana: i32,
    pub max_mana: i32,
    pub bonus_next_round: i32,
    pub barriers: [Barrier; LOCATIONS],
    pub destroyed: u8,
    pub fatigue: i32,
    pub legendary: CardId,
    /// Round-long or game-long abilities created by spells (Spellbook).
    pub emblems: Vec<Emblem>,
    pub mulliganed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Emblem {
    /// The card whose effect created it; its `emblem` op holds the ability.
    pub card: CardId,
    pub until_end_of_round: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Location {
    pub id: LocId,
    pub revealed: bool,
    /// Mothman: this location has no abilities for the rest of the game. [A30]
    #[serde(default)]
    pub ruined: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    Mulligan,
    Plan,
    Over,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    Win(u8),
    Draw,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct State {
    pub round: u32,
    /// Player whose plays resolve first this round.
    pub priority: u8,
    pub phase: Phase,
    pub players: [Player; 2],
    /// board[player][location][space]
    pub board: [[[Option<Unit>; SPACES]; LOCATIONS]; 2],
    pub locations: [Location; LOCATIONS],
    pub rng: Rng,
    pub next_uid: Uid,
    pub outcome: Option<Outcome>,
    /// Allies moved this game, per player (Dorothy).
    pub moves_this_game: [u32; 2],
    /// A character was played from hand at [player][location] this round.
    #[serde(default)]
    pub played_this_round: [[bool; LOCATIONS]; 2],
    /// Players who discarded at least once this round (bit 0 = P0, bit 1 = P1).
    #[serde(default)]
    pub discarded_this_round: u8,
    /// Discards per player this game (`timesDiscardedThisGame`).
    #[serde(default)]
    pub times_discarded_this_game: [u32; 2],
    /// Location ability firstOnly: [location] bitmask (bit 0 = P0, bit 1 = P1, bit 7 = global).
    #[serde(default)]
    pub loc_first_only: [u8; LOCATIONS],
    /// Unit/hand ability firstOnly keys: (uid, ability index).
    #[serde(default)]
    pub first_only_fired: Vec<(Uid, u16)>,
    /// oncePerRound keys: (uid, ability index) already fired this round.
    #[serde(default)]
    pub once_per_round: Vec<(Uid, u16)>,
    /// Power/health deltas for cards in hand, keyed by hand uid (Koschei).
    #[serde(default)]
    pub hand_deltas: Vec<(Uid, i32, i32)>,
    /// Parallel to each player's graveyard: power/health deltas of those cards.
    #[serde(default)]
    pub gy_delta: [Vec<(i32, i32)>; 2],
    /// Parallel to each player's deck: power/health deltas (Mary).
    #[serde(default)]
    pub deck_delta: [Vec<(i32, i32)>; 2],
    /// Merlin's Prophecy: extra resolutions remaining for the next spell this round.
    #[serde(default)]
    pub repeat_next_spell: [u8; 2],
    /// Spells played from hand this round (Merlin's first-spell repeat).
    #[serde(default)]
    pub spells_this_round: [u8; 2],
    /// Planned characters sitting face-down during reveal: [player][location][space].
    /// Empty (all false) is omitted so end-of-game snapshots stay stable. [A38]
    #[serde(default, skip_serializing_if = "face_down_vacant")]
    pub face_down: [[[bool; SPACES]; LOCATIONS]; 2],
}

fn face_down_vacant(fd: &[[[bool; SPACES]; LOCATIONS]; 2]) -> bool {
    !fd.iter().flatten().flatten().any(|&b| b)
}

impl State {
    pub fn unit(&self, p: usize, l: usize, s: usize) -> Option<&Unit> {
        self.board[p][l][s].as_ref()
    }

    pub fn find_uid(&self, uid: Uid) -> Option<(usize, usize, usize)> {
        for p in 0..2 {
            for l in 0..LOCATIONS {
                for s in 0..SPACES {
                    if self.board[p][l][s].as_ref().is_some_and(|u| u.uid == uid) {
                        return Some((p, l, s));
                    }
                }
            }
        }
        None
    }

    pub fn empty_spaces(&self, p: usize, l: usize) -> Vec<usize> {
        (0..SPACES).filter(|&s| self.space_free(p, l, s)).collect()
    }

    /// No revealed unit and no face-down planned character on this space. [A38]
    pub fn space_free(&self, p: usize, l: usize, s: usize) -> bool {
        self.board[p][l][s].is_none() && !self.face_down[p][l][s]
    }

    pub fn alloc_uid(&mut self) -> Uid {
        self.next_uid += 1;
        self.next_uid
    }

    pub fn is_over(&self) -> bool {
        self.outcome.is_some()
    }
}
