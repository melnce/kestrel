//! Thread-local `view_is_empty` / statics caches must not mix CardDbs.

use kestrel_engine::card::Traits;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::state::*;

const SHARED: &str = r#"[
 {"id":"plain","name":"Plain","abilities":[]},
 {"id":"leg","name":"Leg","kind":"unit","legendary":true,"cost":9,"power":1,"health":1,"alignment":"neutral"}
]"#;

const BUFF_VANILLA: &str = r#"
 {"id":"buff","name":"Buff","kind":"unit","cost":1,"power":1,"health":1,"alignment":"neutral"}
"#;

const BUFF_PLUS2: &str = r#"
 {"id":"buff","name":"Buff","kind":"unit","cost":1,"power":1,"health":1,"alignment":"neutral",
  "abilities":[{"static":{"mod":"stats","target":{"pick":"self"},"power":2},"printed":"+2 power"}]}
"#;

const BUFF_PLUS5: &str = r#"
 {"id":"buff","name":"Buff","kind":"unit","cost":1,"power":1,"health":1,"alignment":"neutral",
  "abilities":[{"static":{"mod":"stats","target":{"pick":"self"},"power":5},"printed":"+5 power"}]}
"#;

fn db_with(buff: &str) -> CardDb {
    let mut db = CardDb::default();
    db.add_json(SHARED).unwrap();
    db.add_json(buff).unwrap();
    db.finish();
    db
}

fn board_with_buff(db: &CardDb) -> State {
    let v = db.id("buff").unwrap();
    let leg = db.id("leg").unwrap();
    let deck: Vec<u16> = std::iter::once(leg)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    let plain = db.loc_id("plain").unwrap();
    let mut st = game::new_game(
        db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: vec![plain; 3],
            seed: 7,
        },
    );
    game::mulligan(db, &mut st, 0, 0);
    game::mulligan(db, &mut st, 1, 0);
    for p in 0..2 {
        st.players[p].hand.clear();
    }
    st.priority = 0;
    for l in st.locations.iter_mut() {
        l.id = plain;
        l.revealed = true;
    }
    let c = db.card(v);
    st.board[0][0][0] = Some(Unit {
        uid: st.alloc_uid(),
        card: v,
        owner: 0,
        power: c.power,
        health: c.health,
        damage: 0,
        traits: Traits::default(),
        moved_this_round: false,
        move_used: false,
        played_this_round: false,
        doomed: false,
        muted: false,
        eor_power: 0,
        eor_health: 0,
        eor_grant: Default::default(),
    });
    st
}

#[test]
fn two_dbs_same_card_id_do_not_share_view_memos() {
    let db_static = db_with(BUFF_PLUS2);
    let db_vanilla = db_with(BUFF_VANILLA);
    assert_eq!(db_static.id("buff").unwrap(), db_vanilla.id("buff").unwrap());
    assert_ne!(db_static.instance_id(), db_vanilla.instance_id());

    // Same State: printed 1/1, card id `buff`. Query both dbs on this thread.
    let st = board_with_buff(&db_vanilla);
    assert_eq!(st.board[0][0][0].as_ref().unwrap().card, db_static.id("buff").unwrap());

    for _ in 0..3 {
        assert_eq!(game::unit_power(&db_static, &st, 0, 0, 0), 3, "view statics +2");
        assert_eq!(game::unit_power(&db_vanilla, &st, 0, 0, 0), 1, "no view statics");
    }

    // Both dbs have view statics: STATICS_CACHE must not reuse the overlay.
    let db_plus5 = db_with(BUFF_PLUS5);
    assert_eq!(db_static.id("buff").unwrap(), db_plus5.id("buff").unwrap());
    for _ in 0..3 {
        assert_eq!(game::unit_power(&db_static, &st, 0, 0, 0), 3);
        assert_eq!(game::unit_power(&db_plus5, &st, 0, 0, 0), 6);
    }
}
