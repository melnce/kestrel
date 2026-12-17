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

use std::sync::mpsc;
use std::time::Duration;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::plan::Play;
use kestrel_engine::state::{Phase, State};

fn loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    st.locations[l].ruined = false;
}

fn play_unit(hand: kestrel_engine::state::Uid, l: u8, s: u8) -> Play {
    Play::Unit { hand, l, s, targets: vec![], choices: vec![] }
}

/// Two Muffets, Gargoyle + Barry at loc 0. A unit *played* into that location
/// starts Gargoyle at depth 1, Barry at 2, Muffet at 3 — the modulus where
/// `MAX_DEPTH` still lets Barry bounce at the leaves, so both Muffets summon
/// and the tree is ~2^21 work. After-combat Tigger (Muffet at depth 2) is
/// linear: the depth cap leaves a spider on the space and the sibling fizzles.
fn muffet_gargoyle_barry_board(db: &CardDb) -> State {
    let mut st = board(db);
    loc(db, &mut st, 0, "loc-the-nursery");
    put_named(db, &mut st, 0, 0, 0, "gargoyle");
    put_named(db, &mut st, 0, 0, 1, "barry");
    put_named(db, &mut st, 1, 1, 0, "little-miss-muffet");
    put_named(db, &mut st, 1, 1, 1, "little-miss-muffet");
    st.players[1].mana = 10;
    st
}

fn play_p1_into_gargoyle(db: &CardDb, st: &mut State, name: &str) {
    let uid = into_hand(st, 1, db.id(name).expect(name));
    resolve(db, st, &[], &[play_unit(uid, 0, 2)]);
}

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

/// Nursery is a continuous +1 health static (`health_from` adds `v.ov[..].dh`).
/// A printed 1/1 Itsy Bitsy Spider therefore has remaining 2, so Gargoyle's
/// 1 damage is not lethal and Barry's `survivedDamage` fires.
#[test]
fn nursery_gives_spider_the_extra_health_gargoyle_needs() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 1, 0, 0, "itsy-bitsy-spider");
    assert_eq!(health(&db, &st, 1, 0, 0), 1, "printed 1/1");
    loc(&db, &mut st, 0, "loc-the-nursery");
    assert_eq!(health(&db, &st, 1, 0, 0), 2, "Nursery static +1 health");
}

/// Lethal 1 damage on an unbuffed 1/1 does **not** fire `survivedDamage`.
/// `damage_unit` sets `survived = (before - amount) > 0 && !doomed`. Without
/// The Nursery the spider dies to Gargoyle and Barry must not bounce it, so
/// this board finishes without a loop.
#[test]
fn lethal_gargoyle_ping_does_not_fire_survived_damage() {
    let db = load_sets();
    for id in ["little-miss-muffet", "gargoyle", "barry", "itsy-bitsy-spider"] {
        assert!(db.id(id).is_ok(), "{id}");
    }
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "gargoyle");
    put_named(&db, &mut st, 0, 0, 1, "barry");
    put_named(&db, &mut st, 1, 1, 0, "little-miss-muffet");
    put_named(&db, &mut st, 1, 1, 1, "little-miss-muffet");
    st.players[1].mana = 10;
    play_p1_into_gargoyle(&db, &mut st, "itsy-bitsy-spider");

    assert!(
        matches!(st.phase, Phase::Plan | Phase::Over),
        "unbuffed spider dies to Gargoyle; round finished, phase={:?}",
        st.phase
    );
    assert_eq!(
        st.triggers.hits, 0,
        "no trigger-budget hit when the spider cannot survive 1 damage"
    );
}

/// Exponential Muffet → Gargoyle → Barry loop (datagen seed 207, game 6720).
/// `MAX_DEPTH` bounds each chain, not total work: two Muffets branch ≥2 per
/// bounce. Without a per-round trigger budget this `resolve_round` does not
/// finish. Timeout so a missing guard fails the test instead of hanging CI.
#[test]
fn muffet_gargoyle_barry_loop_is_bounded() {
    let db = load_sets();
    for id in ["little-miss-muffet", "gargoyle", "barry", "itsy-bitsy-spider", "piglet"] {
        assert!(db.id(id).is_ok(), "{id}");
    }
    assert!(db.loc_id("loc-the-nursery").is_ok());
    // Card data does not mark the spider as a token (and some meta decks list
    // it); a return therefore puts it in hand. Muffet still fires either way.
    assert!(
        !db.card(db.id("itsy-bitsy-spider").unwrap()).token,
        "itsy-bitsy-spider is not token:true in card data"
    );

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut st = muffet_gargoyle_barry_board(&db);
        // Piglet is 2/1; Nursery makes it 2/2 so Gargoyle's 1 is not lethal.
        play_p1_into_gargoyle(&db, &mut st, "piglet");
        let _ = tx.send(st);
    });
    let st = match rx.recv_timeout(Duration::from_secs(3)) {
        Ok(st) => st,
        Err(_) => {
            eprintln!("resolve_round hung in Muffet/Gargoyle/Barry loop");
            std::process::exit(1);
        }
    };

    assert!(
        matches!(st.phase, Phase::Plan | Phase::Over),
        "combat finished, phase={:?}",
        st.phase
    );
    assert!(
        st.triggers.hits >= 1,
        "loop must exhaust the per-round trigger budget, hits={}",
        st.triggers.hits
    );
}
