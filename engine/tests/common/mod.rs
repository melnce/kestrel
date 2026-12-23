//! Shared board-building helpers for card tests. `rules.rs` does not use this
//! module so those tests stay unchanged.

use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::Play;
use kestrel_engine::state::*;

pub fn load_sets() -> CardDb {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
    CardDb::load_dir(&dir).expect("cards/sets")
}

/// Round 1, planning, empty hands, priority P0, inert locations.
pub fn board(db: &CardDb) -> State {
    let leg = db.id("king-arthur").unwrap();
    let v = db.id("musketeer").unwrap();
    let deck: Vec<u16> = std::iter::once(leg)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    // The Well only does something when a character is played here.
    let blank = db.loc_id("loc-the-well").unwrap();
    let mut st = game::new_game(
        db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: vec![blank; 3],
            seed: 7,
        },
    );
    game::mulligan(db, &mut st, 0, 0);
    game::mulligan(db, &mut st, 1, 0);
    for p in 0..2 {
        st.players[p].hand.clear();
        st.players[p].graveyard.clear();
        st.gy_delta[p].clear();
        st.gy_muted[p].clear();
    }
    st.priority = 0;
    for l in st.locations.iter_mut() {
        l.id = blank;
        l.revealed = true;
    }
    st
}

pub fn put_named(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, name: &str) -> Uid {
    let id = db.id(name).expect(name);
    let c = db.card(id);
    let uid = st.alloc_uid();
    st.board[p][l][s] = Some(Unit {
        uid,
        card: id,
        owner: p as u8,
        power: c.power,
        health: c.health,
        damage: 0,
        traits: c.traits.clone(),
        moved_this_round: false,
        move_used: false,
        played_this_round: false,
        doomed: false,
        muted: false,
        eor_power: 0,
        eor_health: 0,
        eor_grant: Default::default(),
    });
    uid
}

pub fn into_hand(st: &mut State, p: usize, card: kestrel_engine::db::CardId) -> Uid {
    let uid = st.alloc_uid();
    st.players[p].hand.push(HandCard {
        uid,
        card,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    uid
}

pub fn fight(db: &CardDb, st: &mut State) {
    game::resolve_round(db, st, [&vec![], &vec![]]);
}

pub fn resolve(db: &CardDb, st: &mut State, p0: &[Play], p1: &[Play]) {
    game::resolve_round(db, st, [&p0.to_vec(), &p1.to_vec()]);
}

pub fn unit<'a>(st: &'a State, p: usize, l: usize, s: usize) -> &'a Unit {
    st.board[p][l][s].as_ref().expect("unit present")
}

pub fn hp(st: &State, p: usize, l: usize) -> i32 {
    st.players[p].barriers[l].hp
}

/// Fill the opponent's board with stunned Paul Bunyans so combat does not
/// hit barriers or kill the units under test.
pub fn stun_blockers(db: &CardDb, st: &mut State) {
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if st.board[1][l][s].is_none() {
                put_named(db, st, 1, l, s, "paul-bunyan");
            }
            if let Some(u) = st.board[1][l][s].as_mut() {
                u.traits.stun = true;
            }
        }
    }
}

pub fn power(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> i32 {
    kestrel_engine::game::unit_power(db, st, p, l, s)
}

pub fn health(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> i32 {
    kestrel_engine::game::unit_health(db, st, p, l, s)
}

pub fn traits(
    db: &CardDb,
    st: &State,
    p: usize,
    l: usize,
    s: usize,
) -> kestrel_engine::card::Traits {
    kestrel_engine::game::unit_traits(db, st, p, l, s)
}

pub fn count_named(db: &CardDb, st: &State, p: usize, name: &str) -> usize {
    let id = db.id(name).unwrap();
    let mut n = 0;
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if st.board[p][l][s].as_ref().is_some_and(|u| u.card == id) {
                n += 1;
            }
        }
    }
    n
}
