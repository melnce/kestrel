//! Resample everything `me` cannot see, keeping a legal remaining-card multiset.

use crate::db::{CardDb, CardId, LocId};
use crate::rng::Rng;
use crate::state::State;

/// Copy of `st` in which hidden information is redrawn from `me`'s information
/// set. Approximation: the opponent's remaining cards (unknown hand + deck)
/// are treated as known — i.e. the bot knows the opponent's decklist and the
/// public zones, so it knows the remaining multiset but not the split.
pub fn determinize(st: &State, db: &CardDb, me: usize, loc_pool: &[LocId], rng: &mut Rng) -> State {
    let _ = db;
    let mut out = st.clone();
    let opp = 1 - me;

    let unknown_idx: Vec<usize> = out.players[opp]
        .hand
        .iter()
        .enumerate()
        .filter(|(_, h)| !h.temporary && h.cost_delta == 0)
        .map(|(i, _)| i)
        .collect();
    let mut pool: Vec<CardId> = unknown_idx
        .iter()
        .map(|&i| out.players[opp].hand[i].card)
        .collect();
    pool.extend_from_slice(&out.players[opp].deck);
    // Canonical order so the true hand/deck split cannot leak through Fisher–Yates.
    pool.sort_unstable();
    for i in 0..unknown_idx.len() {
        let j = i + rng.below(pool.len() - i);
        pool.swap(i, j);
        out.players[opp].hand[unknown_idx[i]].card = pool[i];
    }
    out.players[opp].deck = pool[unknown_idx.len()..].to_vec();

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
