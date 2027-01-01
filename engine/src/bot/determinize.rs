//! Resample everything `me` cannot see.

use crate::bot::hidden::{resample_open_split, sample_opponent_cards, DeckInfo, OppPrior};
use crate::db::{CardDb, LocId};
use crate::rng::Rng;
use crate::state::State;

/// Copy of `st` in which hidden information is redrawn from `me`'s information
/// set. Public-knowledge hand/deck cards (`st.known_hand` / `st.known_deck`)
/// are pinned. `DeckInfo::Open`: the opponent's remaining unknown cards
/// (unknown hand + unknown deck) are treated as known — the bot knows the
/// remaining multiset but not the split (the pool is sorted so the true split
/// cannot leak). `DeckInfo::Closed`: only the opponent Legendary, seen public
/// cards, and the public-knowledge tracker are known; the rest is sampled from
/// `prior`. Unrevealed locations are redrawn from `loc_pool` minus revealed
/// ids; `st.rng` is reseeded.
pub fn determinize(
    st: &State,
    db: &CardDb,
    me: usize,
    loc_pool: &[LocId],
    rng: &mut Rng,
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
) -> State {
    let hand = sample_hidden_hand(st, db, me, rng, deck_info, prior);
    resample_chance(&hand, db, loc_pool, rng)
}

/// Resample only the opponent's unknown hand and deck. Locations and `st.rng`
/// are left unchanged. Same card-sampling sequence as the first half of
/// `determinize`.
pub fn sample_hidden_hand(
    st: &State,
    db: &CardDb,
    me: usize,
    rng: &mut Rng,
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
) -> State {
    let mut st = st.clone();
    crate::game::resample_own_known_first(&mut st, db, me, rng);
    match deck_info {
        DeckInfo::Open => resample_open_split(&st, db, me, rng),
        DeckInfo::Closed => {
            if let Some(p) = prior {
                sample_opponent_cards(&st, db, me, p, rng)
            } else {
                let p = OppPrior::from_db(db);
                sample_opponent_cards(&st, db, me, &p, rng)
            }
        }
    }
}

/// Keep the opponent's cards; redraw unrevealed locations from `loc_pool`
/// minus revealed ids and reseed `st.rng`. Same chance-sampling sequence as
/// the second half of `determinize`. Location redraws use
/// [`crate::game::draw_location_from_pool`] (A76).
pub fn resample_chance(st: &State, db: &CardDb, loc_pool: &[LocId], rng: &mut Rng) -> State {
    let mut out = st.clone();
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
        loc.id = crate::game::draw_location_from_pool(db, rng, &mut loc_pool);
    }

    out.rng = Rng::new(rng.next_u64());
    out
}
