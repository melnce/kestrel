//! Conveyor Belt `rightCrossing` move and Magic Carpet `right` (no crossing).

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::plan::Play;
use kestrel_engine::state::*;

fn assert_supported(db: &CardDb, id: &str) {
    if let Ok(cid) = db.id(id) {
        assert!(db.unsupported.get(&cid).is_none(), "{id} unsupported: {:?}", db.unsupported.get(&cid));
    } else {
        let loc = db.loc_id(id).expect(id);
        assert!(db.location(loc).unsupported().is_none(), "{id} unsupported: {:?}", db.location(loc).unsupported());
    }
}

fn loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    st.locations[l].ruined = false;
}

#[test]
fn conveyor_belt_rightmost_crosses_into_next_location() {
    let db = load_sets();
    assert_supported(&db, "loc-conveyor-belt");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-conveyor-belt");
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    put_named(&db, &mut st, 0, 0, 1, "shield-maiden");
    put_named(&db, &mut st, 0, 0, 2, "king-arthur");
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none());
    assert_eq!(unit(&st, 0, 0, 1).card, db.id("musketeer").unwrap());
    assert_eq!(unit(&st, 0, 0, 2).card, db.id("shield-maiden").unwrap());
    assert_eq!(unit(&st, 0, 1, 0).card, db.id("king-arthur").unwrap());
}

#[test]
fn conveyor_belt_blocked_when_next_location_entry_occupied() {
    let db = load_sets();
    assert_supported(&db, "loc-conveyor-belt");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-conveyor-belt");
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    put_named(&db, &mut st, 0, 0, 1, "shield-maiden");
    put_named(&db, &mut st, 0, 0, 2, "king-arthur");
    put_named(&db, &mut st, 0, 1, 0, "paul-bunyan");
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).card, db.id("musketeer").unwrap());
    assert_eq!(unit(&st, 0, 0, 1).card, db.id("shield-maiden").unwrap());
    assert_eq!(unit(&st, 0, 0, 2).card, db.id("king-arthur").unwrap());
    assert_eq!(unit(&st, 0, 1, 0).card, db.id("paul-bunyan").unwrap());
}

#[test]
fn conveyor_belt_at_last_location_does_not_cross() {
    let db = load_sets();
    assert_supported(&db, "loc-conveyor-belt");
    let mut st = board(&db);
    loc(&db, &mut st, 2, "loc-conveyor-belt");
    let arthur = put_named(&db, &mut st, 0, 2, 2, "king-arthur");
    for s in 0..SPACES {
        st.board[1][2][s] = None;
    }
    stun_blockers(&db, &mut st);
    for s in 0..SPACES {
        st.board[1][2][s] = None;
    }
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 2, 2).uid, arthur, "rightmost on last location does not leave the lane");
}

#[test]
fn magic_carpet_right_does_not_cross_locations() {
    let db = load_sets();
    assert_supported(&db, "magic-carpet");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let carpet = into_hand(&mut st, 0, db.id("magic-carpet").unwrap());
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    let at_right = put_named(&db, &mut st, 0, 0, 2, "shield-maiden");
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[Play::Unit {
            hand: carpet,
            l: 1,
            s: 0,
            targets: vec![],
            choices: vec![1],
        }],
        &[],
    );
    assert_eq!(unit(&st, 0, 0, 1).card, db.id("musketeer").unwrap());
    assert_eq!(unit(&st, 0, 0, 2).uid, at_right);
    assert_eq!(unit(&st, 0, 1, 0).card, db.id("magic-carpet").unwrap());
    assert!(st.board[0][1][1].is_none() && st.board[0][1][2].is_none(), "no ally crossed into location 1");
}