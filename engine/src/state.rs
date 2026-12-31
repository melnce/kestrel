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

/// Per-`resolve_round` cap on trigger firings (bug guard, not a rule).
/// `MAX_DEPTH` bounds each chain; branching (two Muffets) is ~2^64 work.
/// 2,000 seeded matrix games (seed 207) peaked at 37 triggers/round;
/// 10_000 is the floor (~270× that peak, above the 50× target).
pub const TRIGGER_BUDGET: u32 = 10_000;

/// Per-round trigger-budget counters. Omitted from snapshots and from
/// `PartialEq` so load/save and exactness hashes are unchanged.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriggerBook {
    pub remaining: u32,
    pub hits: u32,
    pub fired: u32,
    pub max: u32,
}

impl Default for TriggerBook {
    fn default() -> Self {
        Self {
            remaining: TRIGGER_BUDGET,
            hits: 0,
            fired: 0,
            max: 0,
        }
    }
}

impl PartialEq for TriggerBook {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for TriggerBook {}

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
    /// Keyword Move already spent this game. Effect moves do not set this.
    /// Never reset while the unit stays in play. Dorothy ignores it (`moveEachRound`).
    #[serde(default)]
    pub move_used: bool,
    /// Played from hand this round (Jabberwock, Sherlock).
    #[serde(default)]
    pub played_this_round: bool,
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
    /// Permanent ability removal (Steam v0.9.1). Follows the card through zones.
    #[serde(default)]
    pub muted: bool,
    /// Mana paid for this card at reveal start. 0 while it sits in hand.
    /// Copy, so `State` clone grows by 4 bytes and no extra heap. Old saves
    /// load as 0; snapshots omit a zero value.
    #[serde(default, skip_serializing_if = "i32_is_zero")]
    pub paid_cost: i32,
}

fn i32_is_zero(v: &i32) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Barrier {
    pub hp: i32,
    pub max: i32,
    pub respawned: bool,
    /// Queen Guinevere: next damage instance is fully absorbed. [A59]
    #[serde(default)]
    pub shield: bool,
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
    /// Permanent mana offset that may exceed `MANA_CAP` (El Charro Negro, Piggy Bank). [A56]
    #[serde(default)]
    pub mana_perm: i32,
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
    /// Characters played from hand this round, in play order (A7): (uid, owner, loc).
    #[serde(default)]
    pub played_chars_this_round: Vec<(Uid, u8, u8)>,
    /// Start-of-reveal snapshot: an accepted planned Unit play of this player
    /// targeted this location. A Move is not a play. Face-down, dead, moved, or
    /// Jabberwock-pulled enemies still count. [game data 0.9.1]
    #[serde(default)]
    pub planned_here: [[bool; LOCATIONS]; 2],
    /// Any character moved this round (Moriarty). Survives the mover leaving play.
    #[serde(default)]
    pub any_moved_this_round: bool,
    /// Characters returned from play to a hand this game (Cinderella). Global. [A54]
    #[serde(default)]
    pub returned_to_hand_this_game: u32,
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
    /// Parallel to each player's graveyard: permanent mute (v0.9.1).
    #[serde(default)]
    pub gy_muted: [Vec<bool>; 2],
    /// Parallel to each player's deck: power/health deltas (Mary).
    #[serde(default)]
    pub deck_delta: [Vec<(i32, i32)>; 2],
    /// Parallel to each player's deck: permanent mute (v0.9.1).
    #[serde(default)]
    pub deck_muted: [Vec<bool>; 2],
    /// Deck index of the known first character (Davy Crockett). `None` until
    /// a trigger picks one. Ends when that card leaves the deck or cards are
    /// shuffled into it. The index is engine bookkeeping: views hide deck
    /// order, and determinize re-samples which remaining character it is.
    /// [A1] [game data 0.9.1]
    #[serde(default)]
    pub known_first_char: [Option<u16>; 2],
    /// Merlin's Prophecy: extra resolutions remaining for the next spell this round.
    #[serde(default)]
    pub repeat_next_spell: [u8; 2],
    /// Spells played from hand this round (Merlin's first-spell repeat).
    #[serde(default)]
    pub spells_this_round: [u8; 2],
    /// Merlin uids that have already repeated a spell this round. A Merlin
    /// that enters later is unmarked, so it still repeats the next spell.
    /// [game data 0.9.1]
    #[serde(default)]
    pub repeat_first_spell_used: Vec<Uid>,
    /// Face-down planned characters during reveal: [player][location][space].
    /// `true` while that player's planned character waits face-down on the space;
    /// all false outside reveal. Public bools only — card identity is in
    /// `face_down_hand` (skip-serialized, must not leak). [A38]
    #[serde(default)]
    pub face_down: [[[bool; SPACES]; LOCATIONS]; 2],
    /// Hand uid occupying each face-down space (0 = none). Parallel to `face_down`.
    /// Copy-sized; omitted from snapshots and views so hidden cards do not leak.
    #[serde(default, skip_serializing)]
    pub face_down_hand: [[[Uid; SPACES]; LOCATIONS]; 2],
    /// 1-based plan-order index of the face-down card on that space (0 = none).
    #[serde(default, skip_serializing)]
    pub face_down_seq: [[[u8; SPACES]; LOCATIONS]; 2],
    /// Hand cards the *other* player can identify, keyed by hand uid with the
    /// public card id: bounced/returned from board or graveyard, named
    /// `addToHand`, revealed creates. Not random draws (Genie). Bookkeeping
    /// only — omitted from snapshots so exactness hashes stay stable.
    #[serde(default, skip_serializing)]
    pub known_hand: [Vec<(Uid, CardId)>; 2],
    /// Named cards a public effect shuffled into this player's deck (Pumpkins).
    /// Count by card id; position unknown. Bookkeeping only; not snapshotted.
    #[serde(default, skip_serializing)]
    pub known_deck: [Vec<CardId>; 2],
    /// Per-`resolve_round` trigger budget. Reset at the start of each round.
    /// Bookkeeping only — omitted from snapshots so exactness hashes stay
    /// stable, and ignored by `PartialEq`.
    #[serde(default, skip_serializing)]
    pub triggers: TriggerBook,
    /// Unit whose own On Reveal is resolving. Other sources' auras, location
    /// statics, and emblems do not apply to it until this is cleared.
    /// Bookkeeping only — omitted from snapshots (always `None` at rest).
    #[serde(default, skip_serializing)]
    pub revealing: Option<Uid>,
    /// Accepted planned Unit/Spell cards, set aside at the start of reveal
    /// until each play resolves (A70). Empty at rest. Identities must not leak
    /// in views or snapshots — omitted from serialization like `known_hand`.
    #[serde(default, skip_serializing)]
    pub planned_aside: [Vec<HandCard>; 2],
    /// Combat: queue On Kill until both hits of a simultaneous exchange land.
    /// Empty at rest; omitted from snapshots.
    #[serde(default, skip_serializing)]
    pub pending_kills: Vec<(Uid, u32)>,
    /// When true, `damage_unit` queues Kill instead of firing it.
    #[serde(default, skip_serializing)]
    pub defer_kills: bool,
}

impl State {
    pub fn unit(&self, p: usize, l: usize, s: usize) -> Option<&Unit> {
        self.board[p][l][s].as_ref()
    }

    pub fn find_uid(&self, uid: Uid) -> Option<(usize, usize, usize)> {
        self.find_uid_hint(uid, None)
    }

    /// Check `hint` first (the unit often has not moved). Falls back to a
    /// full 18-slot scan. Unrolled so the common miss is 18 compare-and-branch
    /// with no loop counter.
    #[inline]
    pub fn find_uid_hint(
        &self,
        uid: Uid,
        hint: Option<(usize, usize, usize)>,
    ) -> Option<(usize, usize, usize)> {
        if let Some((p, l, s)) = hint {
            if self.board[p][l][s].as_ref().is_some_and(|u| u.uid == uid) {
                return Some((p, l, s));
            }
        }
        let b = &self.board;
        macro_rules! chk {
            ($p:expr, $l:expr, $s:expr) => {
                if b[$p][$l][$s].as_ref().is_some_and(|u| u.uid == uid) {
                    return Some(($p, $l, $s));
                }
            };
        }
        chk!(0, 0, 0);
        chk!(0, 0, 1);
        chk!(0, 0, 2);
        chk!(0, 1, 0);
        chk!(0, 1, 1);
        chk!(0, 1, 2);
        chk!(0, 2, 0);
        chk!(0, 2, 1);
        chk!(0, 2, 2);
        chk!(1, 0, 0);
        chk!(1, 0, 1);
        chk!(1, 0, 2);
        chk!(1, 1, 0);
        chk!(1, 1, 1);
        chk!(1, 1, 2);
        chk!(1, 2, 0);
        chk!(1, 2, 1);
        chk!(1, 2, 2);
        None
    }

    pub fn empty_spaces(&self, p: usize, l: usize) -> Vec<usize> {
        let mut v = Vec::with_capacity(SPACES);
        for s in 0..SPACES {
            if self.space_free(p, l, s) {
                v.push(s);
            }
        }
        v
    }

    /// No revealed unit and no face-down planned character on this space. [A38]
    pub fn space_free(&self, p: usize, l: usize, s: usize) -> bool {
        self.board[p][l][s].is_none() && !self.face_down[p][l][s]
    }

    pub fn clear_face_down(&mut self, p: usize, l: usize, s: usize) {
        self.face_down[p][l][s] = false;
        self.face_down_hand[p][l][s] = 0;
        self.face_down_seq[p][l][s] = 0;
    }

    pub fn occupy_face_down(&mut self, p: usize, l: usize, s: usize, hand: Uid, seq: u8) {
        self.face_down[p][l][s] = true;
        self.face_down_hand[p][l][s] = hand;
        self.face_down_seq[p][l][s] = seq;
    }

    /// Current space of a face-down planned card, by its hand uid.
    pub fn find_face_down_hand(&self, p: usize, uid: Uid) -> Option<(usize, usize)> {
        if uid == 0 {
            return None;
        }
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                if self.face_down_hand[p][l][s] == uid {
                    return Some((l, s));
                }
            }
        }
        None
    }

    pub fn alloc_uid(&mut self) -> Uid {
        self.next_uid += 1;
        self.next_uid
    }

    pub fn is_over(&self) -> bool {
        self.outcome.is_some()
    }

    /// Public knowledge: `owner`'s hand card is identified. Does not affect rules.
    pub fn note_known_hand(&mut self, owner: usize, uid: Uid, card: CardId) {
        if let Some((_, id)) = self.known_hand[owner].iter_mut().find(|(u, _)| *u == uid) {
            *id = card;
            return;
        }
        self.known_hand[owner].push((uid, card));
    }

    /// Drop public-hand tracking when the card leaves hand.
    pub fn forget_known_hand(&mut self, owner: usize, uid: Uid) {
        self.known_hand[owner].retain(|(u, _)| *u != uid);
    }

    /// Public knowledge: `n` copies of `card` were shuffled into `owner`'s deck.
    pub fn note_known_deck(&mut self, owner: usize, card: CardId, n: usize) {
        self.known_deck[owner].extend(std::iter::repeat(card).take(n));
    }

    /// One copy of `card` left `owner`'s deck (drawn or burned).
    pub fn forget_known_deck_card(&mut self, owner: usize, card: CardId) {
        if let Some(i) = self.known_deck[owner].iter().position(|&c| c == card) {
            self.known_deck[owner].swap_remove(i);
        }
    }

    /// `Clone` that reuses this state's `Vec` allocations when they have
    /// enough capacity. Same bytes as `clone` / `clone_from`.
    ///
    /// Exhaustive destructure: a new `State` field is a compile error here.
    pub fn clone_from_reuse(&mut self, src: &Self) {
        let State {
            round,
            priority,
            phase,
            players,
            board,
            locations,
            rng,
            next_uid,
            outcome,
            moves_this_game,
            played_this_round,
            played_chars_this_round,
            planned_here,
            any_moved_this_round,
            returned_to_hand_this_game,
            discarded_this_round,
            times_discarded_this_game,
            loc_first_only,
            first_only_fired,
            once_per_round,
            hand_deltas,
            gy_delta,
            gy_muted,
            deck_delta,
            deck_muted,
            known_first_char,
            repeat_next_spell,
            spells_this_round,
            repeat_first_spell_used,
            face_down,
            face_down_hand,
            face_down_seq,
            known_hand,
            known_deck,
            triggers,
            revealing,
            planned_aside,
            pending_kills,
            defer_kills,
        } = src;
        self.round = *round;
        self.priority = *priority;
        self.phase = *phase;
        self.players[0].clone_from_reuse(&players[0]);
        self.players[1].clone_from_reuse(&players[1]);
        self.board.clone_from(board);
        self.locations.clone_from(locations);
        self.rng = rng.clone();
        self.next_uid = *next_uid;
        self.outcome = *outcome;
        self.moves_this_game = *moves_this_game;
        self.played_this_round = *played_this_round;
        self.played_chars_this_round
            .clone_from(played_chars_this_round);
        self.planned_here = *planned_here;
        self.any_moved_this_round = *any_moved_this_round;
        self.returned_to_hand_this_game = *returned_to_hand_this_game;
        self.discarded_this_round = *discarded_this_round;
        self.times_discarded_this_game = *times_discarded_this_game;
        self.loc_first_only = *loc_first_only;
        self.first_only_fired.clone_from(first_only_fired);
        self.once_per_round.clone_from(once_per_round);
        self.hand_deltas.clone_from(hand_deltas);
        self.gy_delta[0].clone_from(&gy_delta[0]);
        self.gy_delta[1].clone_from(&gy_delta[1]);
        self.gy_muted[0].clone_from(&gy_muted[0]);
        self.gy_muted[1].clone_from(&gy_muted[1]);
        self.deck_delta[0].clone_from(&deck_delta[0]);
        self.deck_delta[1].clone_from(&deck_delta[1]);
        self.deck_muted[0].clone_from(&deck_muted[0]);
        self.deck_muted[1].clone_from(&deck_muted[1]);
        self.known_first_char = *known_first_char;
        self.repeat_next_spell = *repeat_next_spell;
        self.spells_this_round = *spells_this_round;
        self.repeat_first_spell_used
            .clone_from(repeat_first_spell_used);
        self.face_down = *face_down;
        self.face_down_hand = *face_down_hand;
        self.face_down_seq = *face_down_seq;
        self.known_hand[0].clone_from(&known_hand[0]);
        self.known_hand[1].clone_from(&known_hand[1]);
        self.known_deck[0].clone_from(&known_deck[0]);
        self.known_deck[1].clone_from(&known_deck[1]);
        self.triggers = triggers.clone();
        self.revealing = *revealing;
        self.planned_aside[0].clone_from(&planned_aside[0]);
        self.planned_aside[1].clone_from(&planned_aside[1]);
        self.pending_kills.clone_from(pending_kills);
        self.defer_kills = *defer_kills;
    }
}

impl Player {
    /// Exhaustive destructure: a new `Player` field is a compile error here.
    fn clone_from_reuse(&mut self, src: &Self) {
        let Player {
            hand,
            deck,
            graveyard,
            mana,
            max_mana,
            bonus_next_round,
            mana_perm,
            barriers,
            destroyed,
            fatigue,
            legendary,
            emblems,
            mulliganed,
        } = src;
        self.hand.clone_from(hand);
        self.deck.clone_from(deck);
        self.graveyard.clone_from(graveyard);
        self.mana = *mana;
        self.max_mana = *max_mana;
        self.bonus_next_round = *bonus_next_round;
        self.mana_perm = *mana_perm;
        self.barriers = *barriers;
        self.destroyed = *destroyed;
        self.fatigue = *fatigue;
        self.legendary = *legendary;
        self.emblems.clone_from(emblems);
        self.mulliganed = *mulliganed;
    }
}
