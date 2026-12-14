//! Regression for the B3 datagen stack overflow: an unbounded trigger cycle
//! between unit `damaged` and `barrierDamaged`.
//!
//! Datagen `--seed 1 --games 4000` crashed in game **2555** (indices 2000–3999),
//! inside matrix candidate search, not necessarily a position the game played.
//! That game's decks: P0 Dorothy / Boitata / Jill / … ; P1 Wicked Stepmother /
//! Baby Bear / Puck / …
//!
//! Loop (same location):
//!   Jill takes damage
//!     → heals her barrier here
//!     → Puck (`healBecomesDamage`) turns that heal into damage to her barrier
//!     → Boitata redirects that ability damage onto the opponent's barrier
//!     → Baby Bear ("when an enemy damages your barrier here") pings Jill
//!     → Jill is damaged again …
//!
//! `damage_barrier` used to fire `BarrierDamaged` at depth 0, so `MAX_DEPTH`
//! never tripped. Combat / top-level calls still pass 0; nested effect calls
//! must pass `ctx.depth`. Papa Bear is the same ping at 3 damage; Mama Bear
//! destroys instead, so she does not close this loop.

mod common;

use common::*;
use kestrel_engine::state::Phase;

#[test]
fn jill_puck_boitata_baby_bear_does_not_overflow() {
    let db = load_sets();
    for id in ["jill", "puck", "boitata", "baby-bear", "musketeer"] {
        assert!(db.id(id).is_ok(), "{id}");
    }
    let mut st = board(&db);
    // Loc 0: musketeer strikes Jill; Baby Bear sits off-axis so he only
    // contributes the BarrierDamaged ping (and an unblocked combat hit).
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    put_named(&db, &mut st, 0, 0, 1, "baby-bear");
    put_named(&db, &mut st, 0, 2, 0, "puck");
    put_named(&db, &mut st, 1, 0, 0, "jill");
    put_named(&db, &mut st, 1, 1, 0, "boitata");

    // Without the depth guard this `resolve_round` overflows the stack.
    fight(&db, &mut st);

    assert!(
        matches!(st.phase, Phase::Plan | Phase::Over),
        "combat finished, phase={:?}",
        st.phase
    );
    assert!(
        st.board[1][0][0].is_none(),
        "Jill dies once the ping loop is cut off and settle runs"
    );
}
