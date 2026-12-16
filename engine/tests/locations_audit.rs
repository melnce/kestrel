//! Behaviour tests for previously untested locations against `cards/sets`.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
use kestrel_engine::plan::Play;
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

fn loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    st.locations[l].ruined = false;
}

#[test]
fn loc_berserkers_ring_buffs_survivor_here_only() {
    let db = load_sets();
    assert_supported(&db, "loc-berserkers-ring");

    // Roo 2/4 survives 2 combat damage here → permanent +2 power.
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-berserkers-ring");
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 0, 0, "musketeer"); // 2/1 First Strike; Roo lives
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).damage, 2);
    assert_eq!(
        unit(&st, 0, 0, 0).power,
        4,
        "survived damage here: +2 power"
    );
    assert_eq!(power(&db, &st, 0, 0, 0), 4, "buff is permanent");

    // Same fight at another location: no buff.
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-berserkers-ring");
    put_named(&db, &mut st, 0, 1, 0, "roo");
    put_named(&db, &mut st, 1, 1, 0, "musketeer");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 1, 0).damage, 2);
    assert_eq!(unit(&st, 0, 1, 0).power, 2, "other location is not buffed");

    // Lethal damage does not fire survivedDamage: Franken Bride 4/4 Rebirth
    // vs Paul Bunyan 10/10. If the ring incorrectly buffed on a kill, rebirth
    // would keep the +2 power (rule 6.6).
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-berserkers-ring");
    put_named(&db, &mut st, 0, 0, 0, "franken-bride");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).card, db.id("franken-bride").unwrap());
    assert_eq!(
        unit(&st, 0, 0, 0).power,
        4,
        "lethal damage must not grant the +2"
    );
    assert_eq!(unit(&st, 0, 0, 0).health - unit(&st, 0, 0, 0).damage, 1);
}

#[test]
fn location_unfired_event_is_unsupported() {
    let mut db = CardDb::default();
    db.add_json(
        r#"{"id":"loc-bogus-draw","name":"Bogus","text":"x","rarity":"unknown",
         "abilities":[{"on":{"event":"wouldBeDrawn"},"printed":"x","do":[{"op":"mana","amount":1,"when":"now"}]}]}"#,
    )
    .unwrap();
    db.finish();
    let loc = db.loc_id("loc-bogus-draw").unwrap();
    assert_eq!(
        db.location(loc).unsupported().as_deref(),
        Some("unfired:wouldBeDrawn")
    );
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

/// Static and after-combat locations that are already live on L0.
#[test]
fn loc_amplifying_amphitheatre_doubles_damage_here() {
    let db = load_sets();
    assert_supported(&db, "loc-amplifying-amphitheatre");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-amplifying-amphitheatre");
    put_named(&db, &mut st, 0, 0, 0, "musketeer"); // 2, unblocked
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 16, "2 damage doubled to 4");
    assert_eq!(hp(&st, 1, 1), 20, "other locations are not doubled");
}

#[test]
fn loc_broken_gate_respawns_at_10() {
    let db = load_sets();
    assert_supported(&db, "loc-broken-gate");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-broken-gate");
    st.players[1].barriers[0].hp = 1;
    put_named(&db, &mut st, 0, 0, 0, "paul-bunyan");
    fight(&db, &mut st);
    assert_eq!(st.players[1].barriers[0].max, 10);
    assert_eq!(hp(&st, 1, 0), 10);
    assert!(st.players[1].barriers[0].respawned);
    assert_eq!(st.players[1].destroyed, 1);
}

#[test]
fn loc_mana_battery_keeps_leftover_mana() {
    let db = load_sets();
    assert_supported(&db, "loc-mana-battery");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-mana-battery");
    assert_eq!(st.players[0].mana, 2);
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert_eq!(st.players[0].mana, 5, "round-2 max 3 + leftover 2");
    assert_eq!(st.players[1].mana, 5);
}

#[test]
fn loc_london_bridge_burnturn_dojo_ballroom_after_combat() {
    let db = load_sets();
    for id in [
        "loc-london-bridge",
        "loc-burnturn-arena",
        "loc-training-dojo",
        "loc-ballroom",
    ] {
        assert_supported(&db, id);
    }

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-london-bridge");
    fight(&db, &mut st);
    assert_eq!(hp(&st, 0, 0), 19);
    assert_eq!(hp(&st, 1, 0), 19);
    assert_eq!(hp(&st, 0, 1), 20, "other locations untouched");

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-burnturn-arena");
    put_named(&db, &mut st, 0, 0, 0, "cowardly-lion");
    put_named(&db, &mut st, 1, 0, 0, "cowardly-lion");
    fight(&db, &mut st);
    // Combat 2, then after-combat 1 more.
    assert_eq!(unit(&st, 0, 0, 0).damage, 3);
    assert_eq!(unit(&st, 1, 0, 0).damage, 3);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-training-dojo");
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 0, 0, "roo");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).power, 3);
    assert_eq!(unit(&st, 1, 0, 0).power, 3);
    assert_eq!(unit(&st, 0, 0, 0).damage, 2, "combat damage only");

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-ballroom");
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 0, 0, "roo");
    let r = db.id("roo").unwrap();
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none());
    assert!(st.board[1][0][0].is_none());
    assert!(hand_has(&st, 0, r));
    assert!(hand_has(&st, 1, r));
}

#[test]
fn loc_camelot_field_of_mice_open_meadow_gallows_enters_play() {
    let db = load_sets();
    for id in [
        "loc-camelot-courtyard",
        "loc-field-of-mice",
        "loc-open-meadow",
        "loc-the-gallows",
    ] {
        assert_supported(&db, id);
    }

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-camelot-courtyard");
    st.players[0].mana = 10;
    let m = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(m, 0, 0)], &[]);
    assert_eq!(unit(&st, 0, 0, 0).power, 3);
    assert_eq!(unit(&st, 0, 0, 0).health, 2);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-field-of-mice");
    st.players[0].mana = 10;
    let m = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    resolve(&db, &mut st, &[play_unit(m, 0, 0)], &[]);
    assert_eq!(hp(&st, 1, 0), 20, "stunned on enter, did not attack");

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-open-meadow");
    st.players[0].mana = 10;
    let m = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(m, 0, 0)], &[]);
    assert!(traits(&db, &st, 0, 0, 0).movable);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-gallows");
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 1, "roo");
    let m = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    resolve(&db, &mut st, &[play_unit(m, 0, 0)], &[]);
    assert_eq!(
        count_named(&db, &st, 1, "roo"),
        0,
        "ally enter destroyed the enemy here"
    );
}

#[test]
fn loc_soul_artillery_damages_both_barriers_on_death_here() {
    let db = load_sets();
    assert_supported(&db, "loc-soul-artillery");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-soul-artillery");
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none());
    assert_eq!(hp(&st, 0, 0), 19);
    assert_eq!(hp(&st, 1, 0), 19);
    assert_eq!(hp(&st, 0, 1), 20, "other locations untouched");
}

#[test]
fn loc_reveal_leyline_beacon_woods_junkyard_robbers_toolbox() {
    let db = load_sets();
    for id in [
        "loc-arcane-leyline",
        "loc-giants-beacon",
        "loc-hundred-acre-woods",
        "loc-junkyard",
        "loc-the-robbers-den",
        "loc-tinkerers-toolbox",
    ] {
        assert_supported(&db, id);
    }

    let mut st = board(&db);
    loc(&db, &mut st, 1, "loc-arcane-leyline");
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert_eq!(st.players[0].mana, 5, "round-2 max 3 + leyline 2");
    assert_eq!(st.players[1].mana, 5);

    let mut st = board(&db);
    loc(&db, &mut st, 1, "loc-giants-beacon");
    let ellen = db.id("ellen-trechend").unwrap();
    st.players[0].deck.push(ellen);
    st.players[1].deck.push(ellen);
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert!(hand_has(&st, 0, ellen));
    assert!(hand_has(&st, 1, ellen));
    assert_eq!(hand_cost(&db, &st, 0, "ellen-trechend"), 5);
    assert_eq!(hand_cost(&db, &st, 1, "ellen-trechend"), 5);

    let mut st = board(&db);
    loc(&db, &mut st, 1, "loc-hundred-acre-woods");
    fight(&db, &mut st);
    assert_eq!(count_named(&db, &st, 0, "christopher-robin"), 1);
    assert_eq!(count_named(&db, &st, 1, "christopher-robin"), 1);
    let cr = db.id("christopher-robin").unwrap();
    let s = (0..SPACES)
        .find(|&s| st.board[0][1][s].as_ref().is_some_and(|u| u.card == cr))
        .unwrap();
    assert_eq!(unit(&st, 0, 1, s).power, 5);
    assert_eq!(unit(&st, 0, 1, s).health, 4);

    let mut st = board(&db);
    loc(&db, &mut st, 1, "loc-junkyard");
    let a = into_hand(&mut st, 0, db.id("roo").unwrap());
    let b = into_hand(&mut st, 1, db.id("roo").unwrap());
    let _ = (a, b);
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    let roo = db.id("roo").unwrap();
    assert!(!hand_has(&st, 0, roo), "p0 discarded");
    assert!(!hand_has(&st, 1, roo), "p1 discarded");

    let mut st = board(&db);
    loc(&db, &mut st, 1, "loc-the-robbers-den");
    let d0 = st.players[0].deck.len();
    let d1 = st.players[1].deck.len();
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    // Reveal: each draws 2 from the opponent, then the round-2 draw from own deck.
    assert_eq!(st.players[0].hand.len(), 3);
    assert_eq!(st.players[1].hand.len(), 3);
    assert_eq!(st.players[0].deck.len(), d0 - 3);
    assert_eq!(st.players[1].deck.len(), d1 - 3);

    let mut st = board(&db);
    loc(&db, &mut st, 1, "loc-tinkerers-toolbox");
    let freeze = db.id("freeze").unwrap();
    st.players[0].deck.retain(|&c| db.card(c).cost != 1);
    st.players[1].deck.retain(|&c| db.card(c).cost != 1);
    st.players[0].deck.push(freeze);
    st.players[1].deck.push(freeze);
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert!(hand_has(&st, 0, freeze));
    assert!(hand_has(&st, 1, freeze));
}

#[test]
fn loc_old_womans_shoe_keywords_are_abilities() {
    let db = load_sets();
    assert_supported(&db, "loc-the-old-womans-shoe");

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-old-womans-shoe");
    put_named(&db, &mut st, 0, 0, 0, "huck-finn");
    put_named(&db, &mut st, 0, 0, 1, "musketeer");
    put_named(&db, &mut st, 0, 0, 2, "roo");
    put_named(&db, &mut st, 1, 0, 0, "basilisk");

    assert_eq!(power(&db, &st, 0, 0, 0), 6, "no keyword: +3 power");
    assert_eq!(power(&db, &st, 0, 0, 1), 2, "First Strike is an ability");
    assert_eq!(power(&db, &st, 0, 0, 2), 2, "Move is an ability");
    assert_eq!(power(&db, &st, 1, 0, 0), 1, "Deathtouch is an ability");
}

#[test]
fn loc_sherwood_forest_summons_merry_man_each_round() {
    let db = load_sets();
    assert_supported(&db, "loc-sherwood-forest");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-sherwood-forest");
    fight(&db, &mut st);
    // Priority passes at end of round 1, so round-2 roundStart acts as P1.
    let n0 = count_named(&db, &st, 0, "merry-man");
    let n1 = count_named(&db, &st, 1, "merry-man");
    assert_eq!(n0 + n1, 1, "one Merry Man for the start-of-round actor");
}
