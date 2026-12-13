//! Resample everything `me` cannot see.

use crate::bot::hidden::{resample_open_split, sample_opponent_cards, DeckInfo, OppPrior};
use crate::db::{CardDb, LocId};
use crate::rng::Rng;
use crate::state::State;

/// Copy of `st` in which hidden information is redrawn from `me`'s information
/// set. `DeckInfo::Open`: the opponent's remaining cards (unknown hand + deck)
/// are treated as known — the bot knows the remaining multiset but not the
/// split (the pool is sorted so the true split cannot leak). `DeckInfo::Closed`:
/// only the opponent Legendary and seen public cards are known; the rest is
/// sampled from `prior` (uniform over the collectible pool, or a known deck).
/// Unrevealed locations are redrawn from `loc_pool` minus revealed ids;
/// `st.rng` is reseeded.
pub fn determinize(
    st: &State,
    db: &CardDb,
    me: usize,
    loc_pool: &[LocId],
    rng: &mut Rng,
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
) -> State {
    let mut out = match deck_info {
        DeckInfo::Open => resample_open_split(st, me, rng),
        DeckInfo::Closed => {
            if let Some(p) = prior {
                sample_opponent_cards(st, db, me, p, rng)
            } else {
                let p = OppPrior::from_db(db);
                sample_opponent_cards(st, db, me, &p, rng)
            }
        }
    };

    let mut loc_pool = loc_pool.to_vec();
    for loc in &out.locations {
        if loc.revealed {
            if let Some(i) = loc_pool.iter().position(|&id| id == loc.id) {
                loc_pool.swap_remove(i);
            }
        }
    }
    for loc in &mut out.locations {
        if loc.revealed {
            continue;
        }
        loc.id = if loc_pool.is_empty() {
            0
        } else {
            loc_pool.swap_remove(rng.below(loc_pool.len()))
        };
    }

    out.rng = Rng::new(rng.next_u64());
    out
}
