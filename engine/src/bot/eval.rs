//! Hand-written position value in `[0, 1]`, from `me`'s seat.

use crate::db::CardDb;
use crate::game::{self};
use crate::state::{Barrier, Outcome, State, BARRIERS_TO_LOSE, BARRIER_START, LOCATIONS, SPACES};

/// Named weights on the linear advantage.
///
/// `Default` is [`EvalWeights::v2`] (mana terms). Residual nets pin a version via
/// `residual_base` in `net.json` so a Default change cannot silently shift them.
#[derive(Debug, Clone)]
pub struct EvalWeights {
    /// Per enemy destroyed barrier, minus own.
    pub destroyed: f32,
    /// Per current barrier HP (own minus enemy), summed over lanes.
    pub barrier_hp: f32,
    /// Near-break: `1 / (hp + 1)` on enemy barriers minus own.
    pub near_break: f32,
    /// Near-break: (max-hp)^2 / max^2 on enemy barriers minus own.
    pub barrier_sq: f32,
    /// Sum of unit power on the board, own minus enemy.
    pub unit_power: f32,
    /// Sum of remaining unit health, own minus enemy.
    pub unit_health: f32,
    /// Power in a space with no character across (hits the barrier next combat).
    pub unblocked: f32,
    /// Cards in hand, own minus enemy.
    pub hand: f32,
    /// Fatigue counters: enemy minus own (higher fatigue is worse).
    pub fatigue: f32,
    /// Cards left in deck, own minus enemy.
    pub deck: f32,
    /// Permanent mana cap, own minus enemy. Default ≈ one average hand card
    /// (`hand`), slightly above so spending a card for +1 max_mana is a small plus.
    pub max_mana: f32,
    /// Mana granted for next round, own minus enemy. Default ≈ one third of
    /// `max_mana` (a one-shot bump is worth less than a cap increase).
    pub bonus_next_round: f32,
}

impl EvalWeights {
    /// Weights before the mana terms. Residual nets without `residual_base`
    /// use this (the eval they were trained against).
    pub fn v1() -> Self {
        EvalWeights {
            destroyed: 2.2,
            barrier_hp: 0.035,
            near_break: 2.4,
            barrier_sq: 0.84,
            unit_power: 0.07,
            unit_health: 0.035,
            unblocked: 0.09,
            hand: 0.035,
            fatigue: 0.25,
            deck: 0.015,
            max_mana: 0.0,
            bonus_next_round: 0.0,
        }
    }

    /// Current default: [`EvalWeights::v1`] plus own−opp `max_mana` (0.04) and
    /// `bonus_next_round` (0.013). Plain matrix / greedy use this.
    pub fn v2() -> Self {
        let mut w = Self::v1();
        w.max_mana = 0.04;
        w.bonus_next_round = 0.013;
        w
    }
}

impl Default for EvalWeights {
    fn default() -> Self {
        Self::v2()
    }
}

/// Which [`EvalWeights`] a residual net was trained against.
/// Missing `residual_base` in `net.json` is [`EvalVersion::V1`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalVersion {
    V1,
    V2,
}

impl EvalVersion {
    /// The version [`EvalWeights::default`] currently is.
    pub const CURRENT: Self = Self::V2;

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "eval_v1" => Ok(Self::V1),
            "eval_v2" => Ok(Self::V2),
            other => Err(format!(
                "unknown residual_base {other:?} (want eval_v1 or eval_v2)"
            )),
        }
    }

    /// CLI `--hand-eval v1|v2`.
    pub fn parse_cli(s: &str) -> Result<Self, String> {
        match s {
            "v1" | "eval_v1" => Ok(Self::V1),
            "v2" | "eval_v2" => Ok(Self::V2),
            other => Err(format!("--hand-eval {other}: want v1|v2")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::V1 => "eval_v1",
            Self::V2 => "eval_v2",
        }
    }

    pub fn weights(self) -> EvalWeights {
        match self {
            Self::V1 => EvalWeights::v1(),
            Self::V2 => EvalWeights::v2(),
        }
    }
}

impl std::fmt::Display for EvalVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Respawned barriers start at 40 max; counting that raw HP made a break look
/// better than a 3 HP original. Scale max>20 respawns back to `BARRIER_START`
/// so the destroyed term is the only change. Unbroken 20-max lanes are unchanged.
fn barrier_eval_hp(b: Barrier) -> (f32, f32) {
    if b.respawned && b.max > BARRIER_START {
        let scale = BARRIER_START as f32 / b.max as f32;
        (b.hp as f32 * scale, BARRIER_START as f32)
    } else {
        (b.hp as f32, b.max.max(1) as f32)
    }
}

fn logistic(x: f32) -> f32 {
    if x > 16.0 {
        1.0
    } else if x < -16.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// Win estimate from `me`'s view. Terminal positions are exact; else a logistic
/// of a weighted sum of board, hand and fatigue features.
pub fn evaluate(st: &State, db: &CardDb, me: usize) -> f32 {
    evaluate_weighted(st, db, me, &EvalWeights::default())
}

pub fn evaluate_weighted(st: &State, db: &CardDb, me: usize, w: &EvalWeights) -> f32 {
    match st.outcome {
        Some(Outcome::Win(p)) if p as usize == me => return 1.0,
        Some(Outcome::Win(_)) => return 0.0,
        Some(Outcome::Draw) => return 0.5,
        None => {}
    }
    let opp = 1 - me;
    if st.players[me].destroyed >= BARRIERS_TO_LOSE {
        return 0.0;
    }
    if st.players[opp].destroyed >= BARRIERS_TO_LOSE {
        return 1.0;
    }
    evaluate_ongoing(st, db, me, w)
}

/// Hand-written logistic eval of barrier damage and board, ignoring whether
/// the game is already over. Used as a saturated-score gradient only.
pub fn evaluate_ongoing(st: &State, db: &CardDb, me: usize, w: &EvalWeights) -> f32 {
    let opp = 1 - me;
    let snap = game::statics_snap(db, st);
    let mut x = 0.0f32;
    x += w.destroyed * (st.players[opp].destroyed as f32 - st.players[me].destroyed as f32);

    for l in 0..LOCATIONS {
        let (mh, mm) = barrier_eval_hp(st.players[me].barriers[l]);
        let (oh, om) = barrier_eval_hp(st.players[opp].barriers[l]);
        x += w.barrier_hp * (mh - oh);
        x += w.near_break * (1.0 / (oh + 1.0) - 1.0 / (mh + 1.0));
        x += w.barrier_sq * (((om - oh) / om).powi(2) - ((mm - mh) / mm).powi(2));
    }

    let mut my_pow = 0.0;
    let mut their_pow = 0.0;
    let mut my_hp = 0.0;
    let mut their_hp = 0.0;
    let mut my_unb = 0.0;
    let mut their_unb = 0.0;
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            let mine = st.board[me][l][s]
                .as_ref()
                .filter(|u| !u.doomed)
                .filter(|_| game::unit_remaining_snap(st, me, l, s, &snap) > 0);
            let theirs = st.board[opp][l][s]
                .as_ref()
                .filter(|u| !u.doomed)
                .filter(|_| game::unit_remaining_snap(st, opp, l, s, &snap) > 0);
            if mine.is_some() {
                let pow = game::unit_power_snap(st, me, l, s, &snap) as f32;
                my_pow += pow;
                my_hp += game::unit_remaining_snap(st, me, l, s, &snap) as f32;
                // Rulebook 2.3 / 7.4: space *s* faces space *s*; empty across hits the barrier.
                if theirs.is_none() && !game::unit_traits_snap(db, st, me, l, s, &snap).stun {
                    my_unb += pow;
                }
            }
            if theirs.is_some() {
                let pow = game::unit_power_snap(st, opp, l, s, &snap) as f32;
                their_pow += pow;
                their_hp += game::unit_remaining_snap(st, opp, l, s, &snap) as f32;
                if mine.is_none() && !game::unit_traits_snap(db, st, opp, l, s, &snap).stun {
                    their_unb += pow;
                }
            }
        }
    }
    x += w.unit_power * (my_pow - their_pow);
    x += w.unit_health * (my_hp - their_hp);
    x += w.unblocked * (my_unb - their_unb);
    x += w.hand * (st.players[me].hand.len() as f32 - st.players[opp].hand.len() as f32);
    x += w.fatigue * (st.players[opp].fatigue as f32 - st.players[me].fatigue as f32);
    x += w.deck * (st.players[me].deck.len() as f32 - st.players[opp].deck.len() as f32);
    x += w.max_mana * (st.players[me].max_mana as f32 - st.players[opp].max_mana as f32);
    x += w.bonus_next_round
        * (st.players[me].bonus_next_round as f32 - st.players[opp].bonus_next_round as f32);

    logistic(x).clamp(0.0, 1.0)
}
