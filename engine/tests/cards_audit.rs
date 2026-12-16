//! Behaviour tests for previously untested cards against `cards/sets`.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::{Play, Target};
use kestrel_engine::state::*;

fn assert_supported(db: &CardDb, id: &str) {
    if let Ok(cid) = db.id(id) {
        assert!(
            db.unsupported.get(&cid).is_none(),
            "{id} unsupported: {:?}",
            db.unsupported.get(&cid)
        );
    } else {
        let loc = db.loc_id(id).expect(id);
        assert!(
            db.location(loc).unsupported().is_none(),
            "{id} unsupported: {:?}",
            db.location(loc).unsupported()
        );
    }
}

fn play_unit(hand: Uid, l: u8, s: u8) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets: vec![],
        choices: vec![],
    }
}

fn play_unit_t(hand: Uid, l: u8, s: u8, targets: Vec<Target>, choices: Vec<u8>) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets,
        choices,
    }
}

fn play_spell(hand: Uid, targets: Vec<Target>, choices: Vec<u8>) -> Play {
    Play::Spell {
        hand,
        targets,
        choices,
    }
}

fn hand_has(st: &State, p: usize, card: kestrel_engine::db::CardId) -> bool {
    st.players[p].hand.iter().any(|h| h.card == card)
}

fn hand_cost(db: &CardDb, st: &State, p: usize, name: &str) -> i32 {
    let id = db.id(name).unwrap();
    let h = st.players[p]
        .hand
        .iter()
        .find(|h| h.card == id)
        .expect(name);
    game::card_cost(st, db, p, h)
}

/// Game Start of `legend` has already run; hands are not cleared.
fn board_legend(db: &CardDb, legend: &str) -> State {
    let leg = db.id(legend).unwrap();
    let other = db.id("king-arthur").unwrap();
    let v = db.id("musketeer").unwrap();
    let d0: Vec<u16> = std::iter::once(leg)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    let d1: Vec<u16> = std::iter::once(other)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    let blank = db.loc_id("loc-the-well").unwrap();
    let mut st = game::new_game(
        db,
        &Setup {
            decks: [d0, d1],
            location_pool: vec![blank; 3],
            seed: 7,
        },
    );
    game::mulligan(db, &mut st, 0, 0);
    game::mulligan(db, &mut st, 1, 0);
    st.priority = 0;
    for l in st.locations.iter_mut() {
        l.id = blank;
        l.revealed = true;
    }
    st
}

fn is_spell(db: &CardDb, card: kestrel_engine::db::CardId) -> bool {
    db.card(card).kind == kestrel_engine::card::Kind::Spell
}

#[test]
fn deal_n_to_any_character_or_barrier() {
    let db = load_sets();
    for (id, n) in [
        ("silver-bullet", 1),
        ("lightning-strike", 3),
        ("obliterate", 10),
    ] {
        assert_supported(&db, id);
        let mut st = board(&db);
        st.players[0].mana = 10;
        put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
        let h = into_hand(&mut st, 0, db.id(id).unwrap());
        stun_blockers(&db, &mut st);
        resolve(
            &db,
            &mut st,
            &[play_spell(
                h,
                vec![Target::Char { p: 1, l: 0, s: 0 }],
                vec![],
            )],
            &[],
        );
        if n >= 10 {
            assert!(st.board[1][0][0].is_none(), "{id} killed Paul Bunyan");
        } else {
            assert_eq!(unit(&st, 1, 0, 0).damage, n, "{id} to character");
        }
        let mut st = board(&db);
        st.players[0].mana = 10;
        let h = into_hand(&mut st, 0, db.id(id).unwrap());
        stun_blockers(&db, &mut st);
        resolve(
            &db,
            &mut st,
            &[play_spell(h, vec![Target::Barrier { p: 1, l: 0 }], vec![])],
            &[],
        );
        assert_eq!(hp(&st, 1, 0), 20 - n, "{id} to barrier");
    }
    assert_supported(&db, "bullseye");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    let h = into_hand(&mut st, 0, db.id("bullseye").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 1, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert_eq!(unit(&st, 1, 0, 0).damage, 3, "bullseye to character");
}

#[test]
fn aoe_damage_spells() {
    let db = load_sets();
    for id in ["burning-oil", "rain-of-arrows", "forbidden-knowledge"] {
        assert_supported(&db, id);
    }
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 1, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("burning-oil").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(h, vec![], vec![])], &[]);
    assert_eq!(unit(&st, 0, 0, 0).damage, 1);
    assert_eq!(unit(&st, 1, 1, 0).damage, 1);

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 1, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("rain-of-arrows").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(h, vec![], vec![])], &[]);
    assert_eq!(unit(&st, 0, 0, 0).damage, 0, "allies are not enemies");
    assert_eq!(unit(&st, 1, 1, 0).damage, 2);

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 2, 0, "paul-bunyan");
    let h = into_hand(&mut st, 0, db.id("forbidden-knowledge").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(h, vec![], vec![])], &[]);
    for p in 0..2 {
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                assert!(st.board[p][l][s].is_none(), "all characters destroyed");
            }
        }
    }
}

#[test]
fn targeted_destroy_return_stun_heal_shield() {
    let db = load_sets();
    for id in [
        "dark-omen",
        "wooden-stake",
        "stroke-of-midnight",
        "white-queen",
        "freeze",
        "first-aid",
        "defense-matrix",
        "trash-for-treasure",
    ] {
        assert_supported(&db, id);
    }

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("dark-omen").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 1, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert!(st.board[1][0][0].is_none());

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "roo");
    st.board[1][0][0].as_mut().unwrap().damage = 1;
    let h = into_hand(&mut st, 0, db.id("wooden-stake").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 1, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert!(st.board[1][0][0].is_none(), "damaged character destroyed");

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("wooden-stake").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 1, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert!(
        st.board[1][0][0].is_some(),
        "undamaged character is not destroyed"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("stroke-of-midnight").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 1, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert!(st.board[1][0][0].is_none());
    assert!(hand_has(&st, 1, db.id("roo").unwrap()));

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("white-queen").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            h,
            0,
            0,
            vec![Target::Char { p: 1, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert!(st.board[1][0][0].is_none());
    assert!(hand_has(&st, 1, db.id("roo").unwrap()));

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    let h = into_hand(&mut st, 0, db.id("freeze").unwrap());
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 0, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert_eq!(hp(&st, 1, 0), 20, "stunned musketeer did not attack");

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "roo");
    st.board[0][0][0].as_mut().unwrap().damage = 6;
    st.players[0].barriers[1].hp = 10;
    let h = into_hand(&mut st, 0, db.id("first-aid").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 0, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert_eq!(unit(&st, 0, 0, 0).damage, 0, "healed 6");

    let mut st = board(&db);
    st.players[0].mana = 10;
    st.players[0].barriers[0].hp = 10;
    let h = into_hand(&mut st, 0, db.id("first-aid").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![Target::Barrier { p: 0, l: 0 }], vec![])],
        &[],
    );
    assert_eq!(hp(&st, 0, 0), 16);

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("defense-matrix").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 0, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert!(traits(&db, &st, 0, 0, 0).shield);

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "roo");
    let deck0 = st.players[0].deck.len();
    let h = into_hand(&mut st, 0, db.id("trash-for-treasure").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 0, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert!(st.board[0][0][0].is_none());
    assert_eq!(
        st.players[0].deck.len(),
        deck0 - 3,
        "drew 2 plus the round-2 draw"
    );
}

#[test]
fn eeyores_tail_searing_light_dragons_breath_piggy_reinforcements() {
    let db = load_sets();
    for id in [
        "eeyores-tail",
        "searing-light",
        "dragons-breath",
        "piggy-bank",
        "reinforcements",
    ] {
        assert_supported(&db, id);
    }

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    let h = into_hand(&mut st, 0, db.id("eeyores-tail").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 1, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert_eq!(unit(&st, 1, 0, 0).damage, 1);
    assert!(
        hand_has(&st, 0, db.id("eeyores-tail").unwrap()),
        "survived: return to hand"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    let h = into_hand(&mut st, 0, db.id("eeyores-tail").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 1, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert!(st.board[1][0][0].is_none());
    assert!(
        !hand_has(&st, 0, db.id("eeyores-tail").unwrap()),
        "kill: stays gone"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "roo");
    st.players[0].barriers[0].hp = 10;
    let h = into_hand(&mut st, 0, db.id("searing-light").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 1, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert!(st.board[1][0][0].is_none(), "4 damage kills Roo");
    assert_eq!(hp(&st, 0, 0), 14, "healed 4 on the barrier there");

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 0, 0, "roo");
    st.board[0][0][0].as_mut().unwrap().traits.stun = true;
    let h = into_hand(&mut st, 0, db.id("dragons-breath").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 0, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert_eq!(unit(&st, 0, 0, 0).damage, 1);
    assert_eq!(
        unit(&st, 1, 0, 0).damage,
        2,
        "ally's power to the enemy across"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("piggy-bank").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(h, vec![], vec![])], &[]);
    assert_eq!(
        st.players[0].max_mana, 4,
        "permanent +1 then round-2 increment"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("reinforcements").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(h, vec![], vec![])], &[]);
    assert_eq!(count_named(&db, &st, 0, "merry-man"), 2);
}

#[test]
fn on_reveal_units() {
    let db = load_sets();
    for id in [
        "black-knight",
        "captain-ahab",
        "jack",
        "bagheera",
        "frog-prince",
        "genie",
        "galahad",
        "fairy-godmother",
        "baba-yaga",
        "mowgli",
        "quasimodo",
        "scarecrow",
        "three-musketeers",
        "tin-woodman",
        "morgan-le-fay",
        "robin-hood",
        "wicked-stepmother",
        "lancelot",
        "flying-monkey",
    ] {
        assert_supported(&db, id);
    }

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    let h = into_hand(&mut st, 0, db.id("black-knight").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(unit(&st, 1, 0, 0).damage, 4, "on reveal 2 plus combat 2");

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    let _ = into_hand(&mut st, 0, db.id("ellen-trechend").unwrap()); // cost 8, discarded
    let h = into_hand(&mut st, 0, db.id("captain-ahab").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            h,
            0,
            0,
            vec![Target::Char { p: 1, l: 1, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert_eq!(unit(&st, 1, 1, 0).damage, 8);
    assert!(!hand_has(&st, 0, db.id("ellen-trechend").unwrap()));

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan"); // 10 power, off Jack's lane
    let h = into_hand(&mut st, 0, db.id("jack").unwrap());
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(count_named(&db, &st, 1, "paul-bunyan"), 0);

    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("bagheera").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 1)], &[]);
    assert_eq!(unit(&st, 0, 0, 1).power, 3);
    assert_eq!(unit(&st, 0, 0, 1).health, 3);
    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("bagheera").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(unit(&st, 0, 0, 0).power, 1);
    assert_eq!(unit(&st, 0, 0, 0).health, 1);

    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("frog-prince").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit_t(h, 0, 0, vec![], vec![0])], &[]);
    assert_eq!(unit(&st, 0, 0, 0).power, 5);
    assert_eq!(unit(&st, 0, 0, 0).health, 2);
    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("frog-prince").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit_t(h, 0, 0, vec![], vec![1])], &[]);
    assert_eq!(unit(&st, 0, 0, 0).power, 2);
    assert_eq!(unit(&st, 0, 0, 0).health, 5);

    let mut st = board(&db);
    st.players[0].mana = 10;
    let _ = into_hand(&mut st, 0, db.id("roo").unwrap());
    let _ = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    let h = into_hand(&mut st, 0, db.id("genie").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    let spells = st.players[0]
        .hand
        .iter()
        .filter(|h| is_spell(&db, h.card))
        .count();
    assert_eq!(spells, 3, "discarded hand, added 3 spells");
    assert_eq!(
        st.players[0].hand.len(),
        4,
        "3 spells plus the round-2 draw"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 1, 0, "musketeer");
    put_named(&db, &mut st, 0, 2, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("galahad").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(unit(&st, 0, 1, 0).power, 3);
    assert_eq!(unit(&st, 0, 1, 0).health, 2);
    assert_eq!(unit(&st, 0, 2, 0).power, 3);
    assert_eq!(unit(&st, 0, 2, 0).health, 5);
    assert_eq!(
        unit(&st, 0, 0, 0).power,
        4,
        "galahad himself is not 'other'"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 1, 0, "musketeer");
    let h = into_hand(&mut st, 0, db.id("fairy-godmother").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            h,
            0,
            0,
            vec![Target::Char { p: 0, l: 1, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert_eq!(unit(&st, 0, 1, 0).power, 5);
    assert_eq!(unit(&st, 0, 1, 0).health, 4);

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("baba-yaga").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            h,
            0,
            0,
            vec![Target::Char { p: 1, l: 1, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert_eq!(unit(&st, 1, 1, 0).damage, 1);
    assert_eq!(unit(&st, 1, 1, 0).power, 5);

    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("mowgli").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(count_named(&db, &st, 0, "baloo"), 1);
    assert!(st.board[0][0]
        .iter()
        .all(|u| u.as_ref().map(|u| db.card(u.card).id.as_str()) != Some("baloo")));
    let mut found = false;
    for l in 1..LOCATIONS {
        for s in 0..SPACES {
            if st.board[0][l][s]
                .as_ref()
                .is_some_and(|u| u.card == db.id("baloo").unwrap())
            {
                found = true;
                assert_eq!(unit(&st, 0, l, s).power, 6);
                assert_eq!(unit(&st, 0, l, s).health, 6);
            }
        }
    }
    assert!(found);

    let mut st = board(&db);
    st.players[0].mana = 10;
    let _ = into_hand(&mut st, 0, db.id("freeze").unwrap()); // cost 1, discarded
    let _ = into_hand(&mut st, 0, db.id("ellen-trechend").unwrap());
    let deck0 = st.players[0].deck.len();
    let h = into_hand(&mut st, 0, db.id("quasimodo").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert!(!hand_has(&st, 0, db.id("freeze").unwrap()));
    assert_eq!(
        st.players[0].deck.len(),
        deck0 - 2,
        "discarded lowest, drew 1, plus the round-2 draw"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    let deck0 = st.players[0].deck.len();
    let h = into_hand(&mut st, 0, db.id("scarecrow").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(
        st.players[0].deck.len(),
        deck0 - 2,
        "on-reveal draw plus the round-2 draw"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("three-musketeers").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(count_named(&db, &st, 0, "three-musketeers"), 1);
    assert_eq!(count_named(&db, &st, 0, "musketeer"), 2);
    assert!(traits(&db, &st, 0, 0, 0).first_strike);
    assert!(traits(&db, &st, 0, 0, 1).first_strike);
    assert!(traits(&db, &st, 0, 0, 2).first_strike);

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 1, "roo");
    st.board[0][0][1].as_mut().unwrap().damage = 8;
    let h = into_hand(&mut st, 0, db.id("tin-woodman").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            h,
            0,
            0,
            vec![Target::Char { p: 0, l: 0, s: 1 }],
            vec![],
        )],
        &[],
    );
    assert_eq!(unit(&st, 0, 0, 1).damage, 0);

    let mut st = board(&db);
    st.players[0].mana = 10;
    let _ = into_hand(&mut st, 0, db.id("roo").unwrap());
    let h = into_hand(&mut st, 0, db.id("morgan-le-fay").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert!(
        !hand_has(&st, 0, db.id("roo").unwrap()),
        "right-most discarded"
    );
    let spell = st.players[0]
        .hand
        .iter()
        .find(|h| is_spell(&db, h.card) && h.cost_delta == -2)
        .expect("added spell costs 2 less");
    assert_eq!(
        game::card_cost(&st, &db, 0, spell),
        (db.card(spell.card).cost - 2).max(0)
    );
    assert_eq!(
        st.players[0].hand.len(),
        2,
        "reduced spell plus the round-2 draw"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "roo");
    put_named(&db, &mut st, 1, 2, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("robin-hood").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 1, 0)], &[]);
    assert_eq!(unit(&st, 1, 0, 0).damage, 2);
    assert_eq!(unit(&st, 1, 2, 0).damage, 2);

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 1, 0, "billy"); // evil
    let h = into_hand(&mut st, 0, db.id("wicked-stepmother").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert!(traits(&db, &st, 0, 1, 0).deathtouch);
    assert!(traits(&db, &st, 0, 0, 0).deathtouch);

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "lancelot");
    let h = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 1)], &[]);
    assert_eq!(unit(&st, 0, 0, 1).power, 4);
    assert_eq!(unit(&st, 0, 0, 1).health, 3);

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 2, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("flying-monkey").unwrap());
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            h,
            0,
            0,
            vec![Target::Char { p: 1, l: 2, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert!(st.board[1][2][0].is_none());
    assert_eq!(count_named(&db, &st, 1, "roo"), 1);
    assert!(st.board[1][0]
        .iter()
        .any(|u| u.as_ref().is_some_and(|u| u.card == db.id("roo").unwrap())));
}

#[test]
fn death_survive_attack_and_statics() {
    let db = load_sets();
    for id in [
        "davy-crockett",
        "golden-egg",
        "the-green-knight",
        "three-blind-mice",
        "wicked-witch-of-the-west",
        "ali-baba",
        "impundulu",
        "beowulf",
        "billy",
        "cockatrice",
        "humpty",
        "imhotep",
        "jack-in-the-box",
        "slime",
        "boitata",
        "shahrazad",
        "spellbook",
        "three-not-so-little-pigs",
        "legion-of-the-dead",
    ] {
        assert_supported(&db, id);
    }

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 2, "davy-crockett");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    st.players[0].deck.clear();
    st.deck_delta[0].clear();
    st.players[0].deck.push(db.id("roo").unwrap());
    fight(&db, &mut st);
    assert!(st.board[0][0][2].is_none());
    assert_eq!(hp(&st, 0, 0), 20, "defender ate the unblocked attack");
    let roo = db.id("roo").unwrap();
    let uid = st.players[0]
        .hand
        .iter()
        .find(|h| h.card == roo)
        .expect("buffed top character was drawn")
        .uid;
    assert!(st
        .hand_deltas
        .iter()
        .any(|(u, p, h)| *u == uid && *p == 2 && *h == 2));

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "golden-egg");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).card, db.id("golden-goose").unwrap());
    assert_eq!(unit(&st, 0, 0, 0).power, 5);
    assert_eq!(unit(&st, 0, 0, 0).health, 5);

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "the-green-knight");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    stun_blockers(&db, &mut st);
    st.board[1][0][0].as_mut().unwrap().traits.stun = false;
    fight(&db, &mut st);
    assert_eq!(
        unit(&st, 0, 0, 0).damage,
        0,
        "healed all damage after combat"
    );

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "three-blind-mice");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    fight(&db, &mut st);
    assert_eq!(count_named(&db, &st, 0, "mouse"), 2);

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 1, "wicked-witch-of-the-west");
    put_named(&db, &mut st, 1, 0, 1, "scarecrow"); // 1 power
    stun_blockers(&db, &mut st);
    st.board[1][0][1].as_mut().unwrap().traits.stun = false;
    fight(&db, &mut st);
    assert!(st.board[0][0][1].is_none());
    assert_eq!(
        unit(&st, 0, 0, 0).card,
        db.id("wicked-witch-of-the-west").unwrap()
    );
    assert!(hand_has(&st, 0, db.id("flying-monkey").unwrap()));

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "ali-baba");
    let deck0 = st.players[0].deck.len();
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 18);
    assert_eq!(
        st.players[0].deck.len(),
        deck0 - 2,
        "barrier hit draws 1, plus round-2 draw"
    );

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "impundulu");
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    let ls = db.id("lightning-strike").unwrap();
    assert!(hand_has(&st, 0, ls));
    assert_eq!(
        st.players[0]
            .hand
            .iter()
            .find(|h| h.card == ls)
            .unwrap()
            .discard_before_combat,
        Some(2)
    );
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.traits.stun = true;
    }
    fight(&db, &mut st);
    assert!(!hand_has(&st, 0, ls), "discarded before combat next round");

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "beowulf");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    stun_blockers(&db, &mut st);
    st.board[1][0][0].as_mut().unwrap().traits.stun = false;
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).power, 4);
    assert_eq!(hp(&st, 1, 0), 18);

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "billy");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none());
    assert_eq!(unit(&st, 1, 0, 0).damage, 4, "combat 2 + on-death 2");

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "cockatrice");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    fight(&db, &mut st);
    assert!(
        st.board[1][0][0].is_none(),
        "deathtouch: 6 damage kills 10-health Bunyan"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "cockatrice");
    put_named(&db, &mut st, 1, 0, 1, "roo");
    let h = into_hand(&mut st, 0, db.id("obliterate").unwrap());
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 0, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert!(st.board[0][0][0].is_none());
    assert_eq!(
        count_named(&db, &st, 1, "roo"),
        0,
        "on death destroyed the other enemy"
    );

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "humpty");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    let hand0 = st.players[0].hand.len();
    fight(&db, &mut st);
    assert!(
        st.players[0].hand.len() > hand0,
        "on death added a card, plus round-2 draw"
    );

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "imhotep");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    put_named(&db, &mut st, 1, 0, 1, "roo");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 1, 0, 0).damage, 4, "combat 2 + on-death 2");
    assert_eq!(unit(&st, 1, 0, 1).damage, 2);

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "jack-in-the-box");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 18);

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "slime");
    let h = into_hand(&mut st, 0, db.id("silver-bullet").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            h,
            vec![Target::Char { p: 0, l: 0, s: 0 }],
            vec![],
        )],
        &[],
    );
    assert_eq!(count_named(&db, &st, 0, "slime"), 2);
    assert_eq!(unit(&st, 0, 0, 0).damage, 1);

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "boitata");
    let h = into_hand(&mut st, 0, db.id("silver-bullet").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![Target::Barrier { p: 0, l: 1 }], vec![])],
        &[],
    );
    assert_eq!(hp(&st, 0, 1), 20);
    assert_eq!(
        hp(&st, 1, 1),
        19,
        "redirected to the opponent's barrier there"
    );

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "shahrazad");
    st.players[0].barriers[0].hp = 10;
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert_eq!(hp(&st, 0, 0), 11, "round-2 draw healed 1 here");

    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("spellbook").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(h, vec![], vec![])], &[]);
    assert!(
        st.players[0].hand.iter().any(|h| h.temporary),
        "round-start temporary spell"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("three-not-so-little-pigs").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(count_named(&db, &st, 0, "three-not-so-little-pigs"), 1);
    assert_eq!(count_named(&db, &st, 0, "not-so-little-pig"), 2);
    assert!(traits(&db, &st, 0, 0, 0).trample);

    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("legion-of-the-dead").unwrap());
    stun_blockers(&db, &mut st);
    // Clear P0 so fill can land; leave P1 stunned.
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            st.board[0][l][s] = None;
        }
    }
    resolve(&db, &mut st, &[play_spell(h, vec![], vec![])], &[]);
    assert_eq!(count_named(&db, &st, 0, "zombie"), 9);
}

#[test]
fn game_start_legendaries() {
    let db = load_sets();
    for id in [
        "legion-of-the-dead",
        "three-not-so-little-pigs",
        "beowulf",
        "robin-hood",
        "wicked-stepmother",
    ] {
        assert_supported(&db, id);
    }

    let st = board_legend(&db, "legion-of-the-dead");
    assert_eq!(count_named(&db, &st, 0, "zombie"), 1);

    let st = board_legend(&db, "three-not-so-little-pigs");
    assert_eq!(count_named(&db, &st, 0, "little-pig"), 3);
    for l in 0..LOCATIONS {
        assert_eq!(count_named_at(&st, &db, 0, l, "little-pig"), 1);
    }

    let st = board_legend(&db, "beowulf");
    assert!(hand_has(&st, 0, db.id("dragons-breath").unwrap()));

    let st = board_legend(&db, "robin-hood");
    assert!(hand_has(&st, 0, db.id("bullseye").unwrap()));
    assert_eq!(hand_cost(&db, &st, 0, "bullseye"), 0);

    let st = board_legend(&db, "wicked-stepmother");
    assert!(hand_has(&st, 0, db.id("poison-apple").unwrap()));
    assert_eq!(hand_cost(&db, &st, 0, "poison-apple"), 0);
}

fn count_named_at(st: &State, db: &CardDb, p: usize, l: usize, name: &str) -> usize {
    let id = db.id(name).unwrap();
    st.board[p][l]
        .iter()
        .filter(|u| u.as_ref().is_some_and(|u| u.card == id))
        .count()
}

#[test]
fn chosen_character_targets_follow_uid() {
    let db = load_sets();
    let omen = db.id("dark-omen").unwrap();
    let monkey = db.id("flying-monkey").unwrap();

    // (a) P1 (priority) Flying Monkey moves the Witch first; P0 Dark Omen still destroys her.
    let mut st = board(&db);
    st.priority = 1;
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let uid = put_named(&db, &mut st, 1, 2, 0, "wicked-witch-of-the-west");
    let omen_h = into_hand(&mut st, 0, omen);
    let monkey_h = into_hand(&mut st, 1, monkey);
    resolve(
        &db,
        &mut st,
        &[play_spell(omen_h, vec![Target::Char { p: 1, l: 2, s: 0 }], vec![])],
        &[play_unit_t(monkey_h, 0, 0, vec![Target::Char { p: 1, l: 2, s: 0 }], vec![])],
    );
    assert!(st.find_uid(uid).is_none(), "Dark Omen followed the Witch after she moved");
    assert_eq!(count_named(&db, &st, 1, "wicked-witch-of-the-west"), 0);

    // (b) another character occupies the original space: that one is not hit.
    // Witch leaves L2S0; Bunyan is then moved onto L2S0 (only empty space there).
    let mut st = board(&db);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    put_named(&db, &mut st, 1, 2, 0, "wicked-witch-of-the-west");
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    put_named(&db, &mut st, 1, 2, 1, "roo");
    put_named(&db, &mut st, 1, 2, 2, "roo");
    let omen_h = into_hand(&mut st, 0, omen);
    let m1 = into_hand(&mut st, 0, monkey);
    let m2 = into_hand(&mut st, 0, monkey);
    resolve(
        &db,
        &mut st,
        &[
            play_unit_t(m1, 0, 0, vec![Target::Char { p: 1, l: 2, s: 0 }], vec![]),
            play_unit_t(m2, 2, 0, vec![Target::Char { p: 1, l: 1, s: 0 }], vec![]),
            play_spell(omen_h, vec![Target::Char { p: 1, l: 2, s: 0 }], vec![]),
        ],
        &[],
    );
    assert_eq!(count_named(&db, &st, 1, "wicked-witch-of-the-west"), 0);
    assert_eq!(unit(&st, 1, 2, 0).card, db.id("paul-bunyan").unwrap(), "occupant of the old space is not the target");

    // (c) target already destroyed: omen fizzles, mana spent (spell leaves hand to GY).
    let mut st = board(&db);
    st.priority = 1;
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "wicked-witch-of-the-west");
    let omen0 = into_hand(&mut st, 0, omen);
    let omen1 = into_hand(&mut st, 1, omen);
    resolve(
        &db,
        &mut st,
        &[play_spell(omen0, vec![Target::Char { p: 1, l: 0, s: 0 }], vec![])],
        &[play_spell(omen1, vec![Target::Char { p: 1, l: 0, s: 0 }], vec![])],
    );
    assert_eq!(count_named(&db, &st, 1, "wicked-witch-of-the-west"), 0);
    assert!(!hand_has(&st, 0, omen), "P0 spent Dark Omen");
    assert!(st.players[0].graveyard.contains(&omen));
}

#[test]
fn move_one_space_does_not_skip_occupied() {
    let db = load_sets();
    // Adjacent occupied: Witch survives 1 damage and tries to move left onto Roo.
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "roo");
    let w = put_named(&db, &mut st, 0, 0, 1, "wicked-witch-of-the-west");
    let h = into_hand(&mut st, 0, db.id("silver-bullet").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(h, vec![Target::Char { p: 0, l: 0, s: 1 }], vec![])], &[]);
    assert_eq!(st.find_uid(w), Some((0, 0, 1)), "occupied destination: stays (A16)");
    assert_eq!(count_named(&db, &st, 0, "roo"), 1);

    // Location boundary occupied: Witch on L1 S0, Roo on L0 S2.
    let mut st = board(&db);
    st.players[0].mana = 10;
    let roo = put_named(&db, &mut st, 0, 0, 2, "roo");
    let w = put_named(&db, &mut st, 0, 1, 0, "wicked-witch-of-the-west");
    let h = into_hand(&mut st, 0, db.id("silver-bullet").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(h, vec![Target::Char { p: 0, l: 1, s: 0 }], vec![])], &[]);
    assert_eq!(st.find_uid(w), Some((0, 1, 0)), "occupied entry space: does not cross");
    assert_eq!(st.find_uid(roo), Some((0, 0, 2)));
}

fn mark_temporary(st: &mut State, p: usize, uid: Uid) {
    st.players[p].hand.iter_mut().find(|h| h.uid == uid).expect("hand uid").temporary = true;
}

fn first_combat(steps: &[game::Step]) -> &game::Step {
    steps.iter().find(|s| s.label.starts_with("combat")).expect("combat step")
}

/// A40: an unplayed Temporary card is discarded before combat, not deleted at
/// end of round. Musketeer is a non-token, so `discard_card` puts it in the GY.
#[test]
fn temporary_unplayed_is_discarded_before_combat() {
    let db = load_sets();
    let musk = db.id("musketeer").unwrap();
    assert!(!db.card(musk).token, "non-token so discard_card pushes GY");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "beast");
    let uid = into_hand(&mut st, 0, musk);
    mark_temporary(&mut st, 0, uid);
    let empty: Vec<Play> = vec![];
    let (_, steps) = game::resolve_round_steps(&db, &mut st, [&empty, &empty]);
    let combat = first_combat(&steps);
    assert!(
        !combat.state.players[0].hand.iter().any(|h| h.uid == uid),
        "gone from hand before combat"
    );
    assert!(
        combat.state.players[0].graveyard.contains(&musk),
        "discarded into GY, not silently deleted"
    );
    assert!(!st.players[0].hand.iter().any(|h| h.uid == uid));
    assert!(st.players[0].graveyard.contains(&musk));
}

/// A40: discarding a Temporary Esmeralda before combat fires "When I'm discarded".
#[test]
fn temporary_esmeralda_grants_shield_during_combat() {
    let db = load_sets();
    assert_supported(&db, "esmeralda");
    let esm = db.id("esmeralda").unwrap();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "beast");
    let uid = into_hand(&mut st, 0, esm);
    mark_temporary(&mut st, 0, uid);
    let empty: Vec<Play> = vec![];
    let (_, steps) = game::resolve_round_steps(&db, &mut st, [&empty, &empty]);
    let combat = first_combat(&steps);
    let shielded = combat.state.board[0][0][0].as_ref().is_some_and(|u| u.traits.shield);
    assert!(shielded, "ally has Shield during combat from Esmeralda discard");
    assert!(combat.state.players[0].graveyard.contains(&esm));
}

/// A40: a Temporary card that is played is not discarded unused.
#[test]
fn played_temporary_card_resolves_normally() {
    let db = load_sets();
    let musk = db.id("musketeer").unwrap();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let uid = into_hand(&mut st, 0, musk);
    mark_temporary(&mut st, 0, uid);
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(uid, 0, 0)], &[]);
    assert_eq!(
        st.board[0][0][0].as_ref().map(|u| u.card),
        Some(musk),
        "played Temporary unit entered the board"
    );
    assert!(!st.players[0].hand.iter().any(|h| h.uid == uid));
}
