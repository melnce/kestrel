//! Trigger, ability-condition and zone tests against the real `cards/sets` pool.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::plan::{Play, Target};
use kestrel_engine::state::*;

fn assert_supported(db: &CardDb, id: &str) {
    if let Ok(cid) = db.id(id) {
        assert!(db.unsupported.get(&cid).is_none(), "{id} unsupported: {:?}", db.unsupported.get(&cid));
    } else {
        let loc = db.loc_id(id).expect(id);
        assert!(db.location(loc).unsupported().is_none(), "{id} unsupported: {:?}", db.location(loc).unsupported());
    }
}

#[test]
fn baby_mama_papa_bear_barrier_damaged() {
    let db = load_sets();
    for id in ["baby-bear", "mama-bear", "papa-bear"] {
        assert_supported(&db, id);
    }
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 1, "baby-bear");
    put_named(&db, &mut st, 0, 1, 1, "papa-bear");
    put_named(&db, &mut st, 0, 2, 1, "mama-bear");
    put_named(&db, &mut st, 1, 0, 0, "roo"); // 2/3, unblocked into barrier
    put_named(&db, &mut st, 1, 1, 0, "shahrazad"); // 1/5 so Papa's 3 does not kill
    put_named(&db, &mut st, 1, 2, 0, "roo");
    fight(&db, &mut st);
    // Baby deals 1 to the attacker at loc 0.
    assert_eq!(unit(&st, 1, 0, 0).damage, 1);
    // Papa deals 3.
    assert_eq!(unit(&st, 1, 1, 0).damage, 3);
    // Mama destroys the attacker at loc 2.
    assert!(st.board[1][2][0].is_none());
}

#[test]
fn beast_beauty_lady_toto_played() {
    let db = load_sets();
    for id in ["beast", "beauty", "lady-of-the-lake", "toto"] {
        assert_supported(&db, id);
    }
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "beast");
    put_named(&db, &mut st, 0, 1, 0, "beauty");
    put_named(&db, &mut st, 0, 2, 0, "lady-of-the-lake");
    put_named(&db, &mut st, 1, 0, 1, "toto");
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let ally = into_hand(&mut st, 0, db.id("shield-maiden").unwrap()); // Good 3/1
    let enemy = into_hand(&mut st, 1, db.id("musketeer").unwrap());
    let deck0 = st.players[0].deck.len();
    resolve(
        &db,
        &mut st,
        &[Play::Unit { hand: ally, l: 0, s: 1, targets: vec![], choices: vec![] }],
        &[Play::Unit { hand: enemy, l: 0, s: 0, targets: vec![], choices: vec![] }],
    );
    let beast = unit(&st, 0, 0, 0);
    assert_eq!(beast.power, 3);
    assert_eq!(beast.health, 4);
    assert!(st.players[0].deck.len() < deck0, "beauty drew");
    assert!(unit(&st, 0, 0, 1).traits.defender, "lady of the lake grants Defender");
    // Toto was at loc 0; an enemy was played here, so he moved away.
    assert!(st.board[1][0][1].is_none(), "toto left the location");
    assert_eq!(st.moves_this_game[1], 1);
}

#[test]
fn brides_and_dracula_on_discard() {
    let db = load_sets();
    assert_supported(&db, "brides-of-dracula");
    assert_supported(&db, "dracula");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "brides-of-dracula");
    st.players[0].graveyard.push(db.id("dracula").unwrap());
    st.gy_delta[0].push((0, 0));
    st.players[0].mana = 10;
    let necro = into_hand(&mut st, 0, db.id("necromancer").unwrap());
    let junk = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    let _ = junk;
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Unit { hand: necro, l: 1, s: 0, targets: vec![], choices: vec![] }], &[]);
    // Necromancer discards the remaining hand card.
    assert_eq!(unit(&st, 0, 0, 0).health, 3, "brides +1 health");
    assert_eq!(hp(&st, 1, 0), 19, "brides 1 damage to enemy barrier here");
    assert!(st.players[0].hand.iter().any(|h| h.card == db.id("dracula").unwrap()), "dracula returned from GY");
}

#[test]
fn spell_played_broomstick_glinda_queen_apprentice_closet() {
    let db = load_sets();
    for id in ["broomstick", "glinda", "queen-of-the-night", "sorcerers-apprentice", "loc-broom-closet"] {
        assert_supported(&db, id);
    }
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-broom-closet").unwrap();
    put_named(&db, &mut st, 0, 0, 0, "broomstick");
    put_named(&db, &mut st, 0, 1, 0, "glinda");
    put_named(&db, &mut st, 0, 0, 1, "queen-of-the-night");
    put_named(&db, &mut st, 0, 2, 0, "sorcerers-apprentice");
    st.players[0].mana = 10;
    let bolt = into_hand(&mut st, 0, db.id("mind-palace").unwrap()); // draw 2, no target
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Spell { hand: bolt, targets: vec![], choices: vec![] }], &[]);
    // Own +1, Glinda +1, Broom Closet +1.
    assert_eq!(unit(&st, 0, 0, 0).power, 4, "broomstick stacked spellPlayed buffs");
    assert_eq!(unit(&st, 0, 1, 0).power, 3, "glinda +1 to allies");
    assert_eq!(hp(&st, 1, 0), 18, "queen 2 to enemy barrier here");
    assert!(count_named(&db, &st, 0, "broomstick") >= 2, "apprentice summoned a broomstick");
    assert_eq!(unit(&st, 0, 0, 1).power, 5, "closet +1/+1 here plus glinda");
}

#[test]
fn damaged_eeyore_jill_sinbad_magic_lamp_and_lethal() {
    let db = load_sets();
    for id in ["eeyore", "jill", "sinbad", "magic-lamp"] {
        assert_supported(&db, id);
    }
    // Sinbad survives a 2-damage hit → next round max mana +1.
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "sinbad");
    put_named(&db, &mut st, 1, 0, 0, "musketeer"); // 2 power
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).damage, 2);
    assert_eq!(st.players[0].mana, 3 + 1, "round 2 mana 3 + sinbad's +1");

    // Eeyore +3 attack when damaged; Jill heals barrier; lamp adds a spell.
    let mut st = board(&db);
    st.players[0].barriers[0].hp = 10;
    put_named(&db, &mut st, 0, 0, 0, "eeyore");
    put_named(&db, &mut st, 0, 0, 1, "jill");
    put_named(&db, &mut st, 0, 1, 0, "magic-lamp");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    put_named(&db, &mut st, 1, 0, 1, "musketeer");
    put_named(&db, &mut st, 1, 1, 0, "musketeer");
    let hand = st.players[0].hand.len();
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).power, 6, "eeyore +3 attack");
    assert_eq!(hp(&st, 0, 0), 12, "jill healed 2");
    assert!(st.players[0].hand.len() > hand, "magic lamp added a spell");

    // A21: damaged fires even if the hit kills. Magic lamp 0/3 vs 4 power dies but still adds a spell.
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "magic-lamp");
    put_named(&db, &mut st, 1, 0, 0, "shield-maiden"); // 3 power, kills the 3-health lamp
    let hand = st.players[0].hand.len();
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none());
    assert!(st.players[0].hand.len() > hand, "lamp still triggered on lethal damage");
}

#[test]
fn esmeralda_and_underworld_flare_when_discarded() {
    let db = load_sets();
    assert_supported(&db, "esmeralda");
    assert_supported(&db, "underworld-flare");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "beast"); // ally to receive shield
    put_named(&db, &mut st, 1, 1, 0, "roo"); // 2/4 so 6 damage doesn't always kill from random
    st.players[0].mana = 10;
    let necro = into_hand(&mut st, 0, db.id("necromancer").unwrap());
    into_hand(&mut st, 0, db.id("esmeralda").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Unit { hand: necro, l: 2, s: 0, targets: vec![], choices: vec![] }], &[]);
    let shielded = (0..3).any(|l| (0..3).any(|s| st.board[0][l][s].as_ref().is_some_and(|u| u.traits.shield)));
    assert!(shielded, "esmeralda granted shield to a random ally");

    let mut st = board(&db);
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    st.players[0].mana = 10;
    let necro = into_hand(&mut st, 0, db.id("necromancer").unwrap());
    into_hand(&mut st, 0, db.id("underworld-flare").unwrap());
    resolve(&db, &mut st, &[Play::Unit { hand: necro, l: 2, s: 0, targets: vec![], choices: vec![] }], &[]);
    assert_eq!(unit(&st, 1, 0, 0).damage, 6, "flare dealt 6 to the only enemy");
}

#[test]
fn franken_bride_and_franks_monster_enter_from_graveyard() {
    let db = load_sets();
    assert_supported(&db, "franken-bride");
    assert_supported(&db, "franks-monster");
    let mut st = board(&db);
    st.players[0].barriers[0].hp = 10;
    put_named(&db, &mut st, 0, 0, 0, "franken-bride"); // 4/4 rebirth
    put_named(&db, &mut st, 1, 0, 0, "ellen-trechend"); // 3 power, not enough... use a 4+ power
    // ellen is 3. Put a bigger hitter: paul bunyan 10/10 if present, else two hits.
    if db.id("paul-bunyan").is_ok() {
        st.board[1][0][0] = None;
        put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    }
    fight(&db, &mut st);
    let b = unit(&st, 0, 0, 0);
    assert_eq!(b.health - b.damage, 1, "back at 1 health (as damage)");
    assert!(!b.traits.rebirth);
    assert_eq!(hp(&st, 0, 0), 14, "bride healed 4 from barrier on rebirth");

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "franks-monster"); // 5/4
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).power, 10, "monster doubled power on rebirth");
}

#[test]
fn huntsman_on_kill() {
    let db = load_sets();
    assert_supported(&db, "huntsman");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "huntsman"); // 4/4
    put_named(&db, &mut st, 1, 0, 0, "musketeer"); // 2/1, dies
    fight(&db, &mut st);
    let h = unit(&st, 0, 0, 0);
    assert_eq!(h.power, 5);
    assert_eq!(h.health, 5);
}

#[test]
fn kanga_and_van_helsing_before_combat() {
    let db = load_sets();
    assert_supported(&db, "kanga");
    assert_supported(&db, "van-helsing");
    let mut st = board(&db);
    let k = put_named(&db, &mut st, 0, 0, 0, "kanga");
    let r = put_named(&db, &mut st, 0, 1, 0, "roo");
    put_named(&db, &mut st, 0, 2, 0, "van-helsing");
    st.players[0].mana = 10;
    resolve(&db, &mut st, &[Play::Move { unit: r, l: 1, s: 1 }], &[]);
    // Roo moved then got +1/+1 from kanga before combat.
    let roo = st.find_uid(r).unwrap();
    let u = st.board[roo.0][roo.1][roo.2].as_ref().unwrap();
    assert_eq!(u.power, 3);
    assert_eq!(u.health, 4);
    let _ = k;
    assert!(
        st.players[0].hand.iter().any(|h| db.card(h.card).id == "van-helsings-tools"),
        "van helsing added tools"
    );
}

#[test]
fn koschei_returns_from_death_with_buff() {
    let db = load_sets();
    assert_supported(&db, "koschei");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "koschei"); // 3/3
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none());
    let k = db.id("koschei").unwrap();
    assert!(st.players[0].hand.iter().any(|h| h.card == k));
    let kh = st.players[0].hand.iter().find(|h| h.card == k).unwrap();
    assert!(
        st.known_hand[0].iter().any(|&(u, c)| u == kh.uid && c == k),
        "Koschei returned to hand is public knowledge"
    );
    // Replay: should be 5/5.
    st.players[0].mana = 10;
    let hand = st.players[0].hand.iter().find(|h| h.card == k).unwrap().uid;
    resolve(&db, &mut st, &[Play::Unit { hand, l: 2, s: 0, targets: vec![], choices: vec![] }], &[]);
    let u = unit(&st, 0, 2, 0);
    assert_eq!(u.power, 5);
    assert_eq!(u.health, 5);
}

#[test]
fn genie_discards_koschei_hand_view_and_step_label() {
    let db = load_sets();
    assert_supported(&db, "genie");
    assert_supported(&db, "koschei");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let koschei = db.id("koschei").unwrap();
    let axe = db.id("axe-throw").unwrap();
    let _ = into_hand(&mut st, 0, koschei);
    let _ = into_hand(&mut st, 0, axe);
    let genie = into_hand(&mut st, 0, db.id("genie").unwrap());
    stun_blockers(&db, &mut st);
    let p0 = vec![Play::Unit { hand: genie, l: 0, s: 0, targets: vec![], choices: vec![] }];
    let p1: Vec<Play> = vec![];
    let (_, steps) = kestrel_engine::game::resolve_round_steps(&db, &mut st, [&p0, &p1]);

    let h = st.players[0].hand.iter().find(|h| h.card == koschei).expect("Koschei returned to hand");
    let v = kestrel_engine::view::hand_card(&db, &st, 0, h.card, Some(h.uid), Some(h), h.cost_delta, h.temporary, "");
    assert_eq!(v["power"], 5, "hand view includes Koschei +2/+2");
    assert_eq!(v["health"], 5);
    assert_eq!(v["basePower"], 3);
    assert_eq!(v["baseHealth"], 3);

    let genie_step = steps.iter().find(|s| s.label.contains("Genie")).expect("Genie play step");
    assert!(
        genie_step.label.contains("A discarded: Koschei, Axe Throw"),
        "discard names in label: {}",
        genie_step.label
    );
    assert!(
        genie_step.label.contains("Koschei returned to A's hand +2/+2"),
        "return in label: {}",
        genie_step.label
    );
}

fn hand_view_koschei(db: &CardDb, st: &State) -> serde_json::Value {
    let koschei = db.id("koschei").unwrap();
    let h = st.players[0].hand.iter().find(|h| h.card == koschei).expect("Koschei in hand");
    kestrel_engine::view::hand_card(&db, st, 0, h.card, Some(h.uid), Some(h), h.cost_delta, h.temporary, "")
}

#[test]
fn koschei_discarded_twice_is_7_7_in_hand_then_board() {
    let db = load_sets();
    assert_supported(&db, "genie");
    assert_supported(&db, "koschei");
    assert_supported(&db, "quasimodo");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let koschei = db.id("koschei").unwrap();
    let _ = into_hand(&mut st, 0, koschei);
    let _ = into_hand(&mut st, 0, db.id("axe-throw").unwrap());
    let genie = into_hand(&mut st, 0, db.id("genie").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Unit { hand: genie, l: 0, s: 0, targets: vec![], choices: vec![] }], &[]);

    let v = hand_view_koschei(&db, &st);
    assert_eq!(v["power"], 5, "first discard is +2/+2");
    assert_eq!(v["health"], 5);

    st.players[0].hand.retain(|h| h.card == koschei);
    st.players[0].mana = 10;
    let quasi = into_hand(&mut st, 0, db.id("quasimodo").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Unit { hand: quasi, l: 1, s: 0, targets: vec![], choices: vec![] }], &[]);

    let v = hand_view_koschei(&db, &st);
    assert_eq!(v["power"], 7, "second discard stacks to +4/+4");
    assert_eq!(v["health"], 7);
    assert_eq!(v["basePower"], 3);
    assert_eq!(v["baseHealth"], 3);
    let hand = st.players[0].hand.iter().find(|h| h.card == koschei).unwrap().uid;
    assert!(
        st.hand_deltas.iter().any(|&(u, p, d)| u == hand && p == 4 && d == 4),
        "engine stacks both discards on the current uid: {:?}",
        st.hand_deltas
    );

    st.players[0].mana = 10;
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Unit { hand, l: 2, s: 0, targets: vec![], choices: vec![] }], &[]);
    let u = unit(&st, 0, 2, 0);
    assert_eq!(u.power, 7);
    assert_eq!(u.health, 7);
}

#[test]
fn buffed_unit_bounced_to_hand_shows_buffed_stats() {
    let db = load_sets();
    assert_supported(&db, "stroke-of-midnight");
    assert_supported(&db, "musketeer");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    {
        let u = st.board[0][0][0].as_mut().unwrap();
        u.power = 4;
        u.health = 4;
    }
    // Opening decks are Musketeers; don't draw a printed 2/1 over the bounce.
    for p in 0..2 {
        st.players[p].deck.clear();
        st.deck_delta[p].clear();
    }
    let spell = into_hand(&mut st, 0, db.id("stroke-of-midnight").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[Play::Spell { hand: spell, targets: vec![Target::Char { p: 0, l: 0, s: 0 }], choices: vec![] }],
        &[],
    );

    let musk = db.id("musketeer").unwrap();
    let h = st.players[0].hand.iter().find(|h| h.card == musk).expect("Musketeer bounced to hand");
    let v = kestrel_engine::view::hand_card(&db, &st, 0, h.card, Some(h.uid), Some(h), h.cost_delta, h.temporary, "");
    assert_eq!(v["power"], 4, "bounced 4/4 keeps current power");
    assert_eq!(v["health"], 4, "bounced 4/4 keeps current health");
    assert_eq!(v["basePower"], 2);
    assert_eq!(v["baseHealth"], 1);
}

#[test]
fn little_john_enemy_played_here_this_round() {
    let db = load_sets();
    assert_supported(&db, "little-john");
    // Enemy (priority) plays here first, then Little John: buff applies.
    let mut st = board(&db);
    st.priority = 1;
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let john = into_hand(&mut st, 0, db.id("little-john").unwrap());
    let enemy = into_hand(&mut st, 1, db.id("musketeer").unwrap());
    resolve(
        &db,
        &mut st,
        &[Play::Unit { hand: john, l: 0, s: 0, targets: vec![], choices: vec![] }],
        &[Play::Unit { hand: enemy, l: 0, s: 1, targets: vec![], choices: vec![] }],
    );
    assert_eq!(unit(&st, 0, 0, 0).power, 6);
    assert_eq!(unit(&st, 0, 0, 0).health, 6);

    // Little John has priority: enemy has not played yet, no buff.
    let mut st = board(&db);
    st.players[0].mana = 10;
    let john = into_hand(&mut st, 0, db.id("little-john").unwrap());
    resolve(&db, &mut st, &[Play::Unit { hand: john, l: 0, s: 0, targets: vec![], choices: vec![] }], &[]);
    assert_eq!(unit(&st, 0, 0, 0).power, 4);
}

#[test]
fn location_played_first_only_grants() {
    let db = load_sets();
    let cases: &[(&str, fn(&Unit) -> bool)] = &[
        ("loc-breadcrumb-trail", |u| u.traits.double_attack),
        ("loc-castle-frankenstein", |u| u.traits.rebirth),
        ("loc-godmothers-cottage", |u| u.power == 1 + 3 && u.health == 1 + 3), // musketeer 2/1 → wait we play musketeer 2/1 +3/+3 = 5/4
        ("loc-lake-sanctuary", |u| u.traits.shield),
        ("loc-musketeer-manor", |u| u.traits.first_strike),
        ("loc-poison-apple-orchard", |u| u.traits.deathtouch),
        ("loc-troll-bridge", |u| u.traits.defender),
        ("loc-wild-boar-woods", |u| u.traits.trample),
        ("loc-yellow-brick-road", |u| u.traits.movable),
        ("loc-wall-of-dumpty", |_| true),
    ];
    for (loc, _) in cases {
        assert_supported(&db, loc);
    }
    for &(loc, check) in cases {
        let mut st = board(&db);
        st.locations[0].id = db.loc_id(loc).unwrap();
        st.players[0].mana = 10;
        let a = into_hand(&mut st, 0, db.id("roo").unwrap()); // 2/4
        let b = into_hand(&mut st, 0, db.id("cowardly-lion").unwrap()); // 2/5
        resolve(
            &db,
            &mut st,
            &[
                Play::Unit { hand: a, l: 0, s: 0, targets: vec![], choices: vec![] },
                Play::Unit { hand: b, l: 0, s: 1, targets: vec![], choices: vec![] },
            ],
            &[],
        );
        if loc == "loc-wall-of-dumpty" {
            assert!(st.board[0][0][0].is_none(), "wall destroys the first");
            assert!(st.board[0][0][1].is_some(), "second survives");
        } else if loc == "loc-godmothers-cottage" {
            let u = unit(&st, 0, 0, 0);
            assert_eq!(u.power, 5);
            assert_eq!(u.health, 6);
            let v = unit(&st, 0, 0, 1);
            assert_eq!(v.power, 2);
            assert_eq!(v.health, 5);
        } else {
            assert!(check(unit(&st, 0, 0, 0)), "{loc} first play");
            let second = unit(&st, 0, 0, 1);
            if loc == "loc-breadcrumb-trail" {
                assert!(!second.traits.double_attack);
            }
            if loc == "loc-castle-frankenstein" {
                assert!(!second.traits.rebirth);
            }
        }
    }
}

#[test]
fn first_only_is_per_player_on_played() {
    let db = load_sets();
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-wall-of-dumpty").unwrap();
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let a = into_hand(&mut st, 0, db.id("roo").unwrap());
    let b = into_hand(&mut st, 0, db.id("roo").unwrap());
    let c = into_hand(&mut st, 1, db.id("roo").unwrap());
    resolve(
        &db,
        &mut st,
        &[
            Play::Unit { hand: a, l: 0, s: 0, targets: vec![], choices: vec![] },
            Play::Unit { hand: b, l: 0, s: 1, targets: vec![], choices: vec![] },
        ],
        &[Play::Unit { hand: c, l: 0, s: 0, targets: vec![], choices: vec![] }],
    );
    assert!(st.board[0][0][0].is_none(), "P0 first destroyed");
    assert!(st.board[0][0][1].is_some(), "P0 second lives");
    assert!(st.board[1][0][0].is_none(), "P1 first also destroyed");
}

#[test]
fn ashen_grove_blessed_darkwood_human_cannon_spikestone_well() {
    let db = load_sets();
    for id in [
        "loc-ashen-grove",
        "loc-blessed-grounds",
        "loc-darkwood-trail",
        "loc-human-cannon",
        "loc-spikestone-ridge",
        "loc-the-well",
    ] {
        assert_supported(&db, id);
    }

    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-ashen-grove").unwrap();
    st.players[0].mana = 10;
    let oldest = into_hand(&mut st, 0, db.id("axe-throw").unwrap());
    let newest = into_hand(&mut st, 0, db.id("mind-palace").unwrap());
    let u = into_hand(&mut st, 0, db.id("roo").unwrap());
    let _ = (oldest, newest);
    let deck = st.players[0].deck.len();
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Unit { hand: u, l: 0, s: 0, targets: vec![], choices: vec![] }], &[]);
    assert!(!st.players[0].hand.iter().any(|h| h.card == db.id("axe-throw").unwrap()), "oldest (rightmost) discarded");
    assert!(st.players[0].hand.iter().any(|h| h.card == db.id("mind-palace").unwrap()), "newest remains");
    // Ashen Grove draws 1; resolve_round then draws the round-2 card.
    assert_eq!(st.players[0].deck.len(), deck - 2, "ashen draw plus round-2 draw");

    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-blessed-grounds").unwrap();
    st.players[0].mana = 10;
    let u = into_hand(&mut st, 0, db.id("shield-maiden").unwrap()); // Good
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Unit { hand: u, l: 0, s: 0, targets: vec![], choices: vec![] }], &[]);
    assert!(unit(&st, 0, 0, 0).traits.shield);

    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-darkwood-trail").unwrap();
    put_named(&db, &mut st, 1, 0, 1, "roo");
    st.players[0].mana = 10;
    let u = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    resolve(&db, &mut st, &[Play::Unit { hand: u, l: 0, s: 0, targets: vec![], choices: vec![] }], &[]);
    assert!(st.board[1][0][1].is_none(), "enemy moved off this location");

    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-human-cannon").unwrap();
    st.players[0].mana = 10;
    let u = into_hand(&mut st, 0, db.id("roo").unwrap()); // 2 power
    resolve(&db, &mut st, &[Play::Unit { hand: u, l: 0, s: 0, targets: vec![], choices: vec![] }], &[]);
    assert!(st.board[0][0][0].is_none());
    assert_eq!(hp(&st, 1, 0), 18);

    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-spikestone-ridge").unwrap();
    st.players[0].mana = 10;
    let u = into_hand(&mut st, 0, db.id("roo").unwrap());
    resolve(&db, &mut st, &[Play::Unit { hand: u, l: 0, s: 0, targets: vec![], choices: vec![] }], &[]);
    assert_eq!(unit(&st, 0, 0, 0).damage, 1);

    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-the-well").unwrap();
    st.players[0].barriers[0].hp = 10;
    st.players[0].mana = 10;
    let u = into_hand(&mut st, 0, db.id("roo").unwrap());
    resolve(&db, &mut st, &[Play::Unit { hand: u, l: 0, s: 0, targets: vec![], choices: vec![] }], &[]);
    assert_eq!(hp(&st, 0, 0), 11);
}

#[test]
fn grendels_mere_exists_and_hero_emerges() {
    let db = load_sets();
    assert_supported(&db, "loc-grendels-mere");
    assert_supported(&db, "loc-hero-emerges");
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-grendels-mere").unwrap();
    let u = put_named(&db, &mut st, 0, 0, 0, "roo");
    st.board[0][0][0].as_mut().unwrap().damage = 1;
    let _ = u;
    let hand = st.players[0].hand.len();
    fight(&db, &mut st);
    assert!(st.players[0].hand.len() > hand, "grendel drew for a damaged ally here");

    let mut st = board(&db);
    st.locations[1].id = db.loc_id("loc-hero-emerges").unwrap();
    st.locations[1].revealed = false;
    let leg = db.id("king-arthur").unwrap();
    st.players[0].deck.clear();
    st.players[0].deck.push(leg);
    st.players[1].deck.clear();
    st.players[1].deck.push(leg);
    fight(&db, &mut st); // reveals location 1 at round 2
    assert!(st.locations[1].revealed);
    assert!(st.players[0].hand.iter().any(|h| h.card == leg), "drew the legendary");
    assert!(st.players[1].hand.iter().any(|h| h.card == leg), "opponent also drew theirs");
}

#[test]
fn filled_knowledge_vault_and_overloaded_circuit() {
    let db = load_sets();
    assert_supported(&db, "loc-knowledge-vault");
    assert_supported(&db, "loc-overloaded-circuit");
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-knowledge-vault").unwrap();
    st.players[0].mana = 10;
    let a = into_hand(&mut st, 0, db.id("roo").unwrap());
    let b = into_hand(&mut st, 0, db.id("roo").unwrap());
    let c = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[
            Play::Unit { hand: a, l: 0, s: 0, targets: vec![], choices: vec![] },
            Play::Unit { hand: b, l: 0, s: 1, targets: vec![], choices: vec![] },
            Play::Unit { hand: c, l: 0, s: 2, targets: vec![], choices: vec![] },
        ],
        &[],
    );
    assert_eq!(st.players[0].hand.len(), 2, "fill-draw plus the round-2 draw");

    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-overloaded-circuit").unwrap();
    st.players[0].mana = 10;
    let a = into_hand(&mut st, 0, db.id("roo").unwrap());
    let b = into_hand(&mut st, 0, db.id("roo").unwrap());
    let c = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[
            Play::Unit { hand: a, l: 0, s: 0, targets: vec![], choices: vec![] },
            Play::Unit { hand: b, l: 0, s: 1, targets: vec![], choices: vec![] },
            Play::Unit { hand: c, l: 0, s: 2, targets: vec![], choices: vec![] },
        ],
        &[],
    );
    assert_eq!(hp(&st, 1, 0), 15);
}

#[test]
fn treasure_cave_at_round_7_winning_here() {
    let db = load_sets();
    assert_supported(&db, "loc-treasure-cave");
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-treasure-cave").unwrap();
    // p1 has more Power (Paul 10 vs Musketeer 2); p0 has the healthier barrier.
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    st.board[0][0][0].as_mut().unwrap().traits.stun = true;
    st.board[1][0][0].as_mut().unwrap().traits.stun = true;
    st.players[0].barriers[0].hp = 20;
    st.players[1].barriers[0].hp = 6;
    st.round = 6;
    st.players[0].max_mana = 7;
    st.players[1].max_mana = 7;
    fight(&db, &mut st);
    assert_eq!(st.round, 7);
    // begin_round: max_mana 8, refill 8, then +7 now for the healthier barrier.
    assert_eq!(st.players[0].mana, 15, "healthier barrier got +7 mana now");
    assert_eq!(st.players[1].mana, 8, "more Power but weaker barrier: only the round-7 refill");
}

/// Owner ruling 2026-12-16: winningHere is the healthier barrier, not more Power.
/// Stun so round-6 combat cannot change which side is healthier (or the tie).
#[test]
fn treasure_cave_winning_here_is_healthier_barrier_not_power() {
    let db = load_sets();
    assert_supported(&db, "loc-treasure-cave");

    // p0 has more Power here (Paul 10 vs Musketeer 2) but a weaker barrier.
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-treasure-cave").unwrap();
    put_named(&db, &mut st, 0, 0, 0, "paul-bunyan");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    st.board[0][0][0].as_mut().unwrap().traits.stun = true;
    st.board[1][0][0].as_mut().unwrap().traits.stun = true;
    st.players[0].barriers[0].hp = 6;
    st.players[1].barriers[0].hp = 20;
    st.round = 6;
    st.players[0].max_mana = 7;
    st.players[1].max_mana = 7;
    fight(&db, &mut st);
    assert_eq!(st.round, 7);
    assert_eq!(hp(&st, 0, 0), 6, "combat must not flip barrier health");
    assert_eq!(hp(&st, 1, 0), 20, "combat must not flip barrier health");
    assert_eq!(st.players[1].mana, 15, "healthier barrier gets +7");
    assert_eq!(st.players[0].mana, 8, "more Power but weaker barrier: no +7");

    // Tie: equal barrier HP, p0 still has more Power → nobody gets +7.
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-treasure-cave").unwrap();
    put_named(&db, &mut st, 0, 0, 0, "paul-bunyan");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    st.board[0][0][0].as_mut().unwrap().traits.stun = true;
    st.board[1][0][0].as_mut().unwrap().traits.stun = true;
    st.players[0].barriers[0].hp = 20;
    st.players[1].barriers[0].hp = 20;
    st.round = 6;
    st.players[0].max_mana = 7;
    st.players[1].max_mana = 7;
    fight(&db, &mut st);
    assert_eq!(st.round, 7);
    assert_eq!(hp(&st, 0, 0), 20);
    assert_eq!(hp(&st, 1, 0), 20);
    assert_eq!(st.players[0].mana, 8, "tie: neither gets +7");
    assert_eq!(st.players[1].mana, 8, "tie: neither gets +7");
}

/// Owner ruling 2026-12-16: a broken original barrier (respawned) is losing
/// against an intact original, whatever the HP numbers say.
#[test]
fn treasure_cave_winning_here_original_beats_respawned() {
    let db = load_sets();
    assert_supported(&db, "loc-treasure-cave");

    // p0 original 5/20 vs p1 respawned 40/40 → p0 is winning here.
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-treasure-cave").unwrap();
    put_named(&db, &mut st, 0, 0, 0, "paul-bunyan");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    st.board[0][0][0].as_mut().unwrap().traits.stun = true;
    st.board[1][0][0].as_mut().unwrap().traits.stun = true;
    st.players[0].barriers[0] = Barrier { hp: 5, max: 20, respawned: false, shield: false };
    st.players[1].barriers[0] = Barrier { hp: 40, max: 40, respawned: true, shield: false };
    st.round = 6;
    st.players[0].max_mana = 7;
    st.players[1].max_mana = 7;
    fight(&db, &mut st);
    assert_eq!(st.round, 7);
    assert_eq!(hp(&st, 0, 0), 5, "combat must not flip barrier health");
    assert_eq!(hp(&st, 1, 0), 40, "combat must not flip barrier health");
    assert_eq!(st.players[0].mana, 15, "original barrier gets +7 even at 5 HP");
    assert_eq!(st.players[1].mana, 8, "respawned 40 HP is losing here");

    // Both respawned: p0 30/40 vs p1 40/40 → p1 is winning here (higher HP).
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-treasure-cave").unwrap();
    put_named(&db, &mut st, 0, 0, 0, "paul-bunyan");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    st.board[0][0][0].as_mut().unwrap().traits.stun = true;
    st.board[1][0][0].as_mut().unwrap().traits.stun = true;
    st.players[0].barriers[0] = Barrier { hp: 30, max: 40, respawned: true, shield: false };
    st.players[1].barriers[0] = Barrier { hp: 40, max: 40, respawned: true, shield: false };
    st.round = 6;
    st.players[0].max_mana = 7;
    st.players[1].max_mana = 7;
    fight(&db, &mut st);
    assert_eq!(st.round, 7);
    assert_eq!(hp(&st, 0, 0), 30);
    assert_eq!(hp(&st, 1, 0), 40);
    assert_eq!(st.players[1].mana, 15, "same state, healthier barrier gets +7");
    assert_eq!(st.players[0].mana, 8, "same state, lower HP: no +7");
}

#[test]
fn necromancer_bound_matches() {
    let db = load_sets();
    assert_supported(&db, "necromancer");
    // Discard an Evil card → summon zombies.
    let mut st = board(&db);
    st.players[0].mana = 10;
    let n = into_hand(&mut st, 0, db.id("necromancer").unwrap());
    into_hand(&mut st, 0, db.id("rumple").unwrap()); // evil
    resolve(&db, &mut st, &[Play::Unit { hand: n, l: 0, s: 0, targets: vec![], choices: vec![] }], &[]);
    assert_eq!(count_named(&db, &st, 0, "zombie"), 2);

    let mut st = board(&db);
    st.players[0].mana = 10;
    let n = into_hand(&mut st, 0, db.id("necromancer").unwrap());
    into_hand(&mut st, 0, db.id("musketeer").unwrap()); // good
    resolve(&db, &mut st, &[Play::Unit { hand: n, l: 0, s: 0, targets: vec![], choices: vec![] }], &[]);
    let zombies: Vec<_> = st.players[0].hand.iter().filter(|h| db.card(h.card).id == "zombie").collect();
    assert_eq!(zombies.len(), 2);
    for z in &zombies {
        assert!(
            st.known_hand[0].iter().any(|&(u, c)| u == z.uid && c == z.card),
            "named addToHand Zombies are public knowledge"
        );
    }
}

#[test]
fn pegasus_moved_and_phuong_healed() {
    let db = load_sets();
    assert_supported(&db, "pegasus");
    assert_supported(&db, "phuong-hoang");
    let mut st = board(&db);
    let p = put_named(&db, &mut st, 0, 0, 0, "pegasus");
    st.board[0][0][0].as_mut().unwrap().traits.movable = true;
    st.players[0].mana = 10;
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Move { unit: p, l: 1, s: 0 }], &[]);
    let pos = st.find_uid(p).unwrap();
    assert_eq!(st.board[pos.0][pos.1][pos.2].as_ref().unwrap().power, 4);

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "phuong-hoang");
    st.players[0].barriers[0].hp = 10;
    st.locations[0].id = db.loc_id("loc-the-well").unwrap();
    st.players[0].mana = 10;
    let u = into_hand(&mut st, 0, db.id("roo").unwrap());
    resolve(&db, &mut st, &[Play::Unit { hand: u, l: 0, s: 1, targets: vec![], choices: vec![] }], &[]);
    let ph = unit(&st, 0, 0, 0);
    assert_eq!(ph.power, 3);
    assert_eq!(ph.health, 3);
}

#[test]
fn pumpkin_would_be_drawn() {
    let db = load_sets();
    assert_supported(&db, "pumpkin");
    let mut st = board(&db);
    let pumpkin = db.id("pumpkin").unwrap();
    st.players[0].deck.clear();
    st.players[0].deck.push(pumpkin);
    fight(&db, &mut st);
    assert!(!st.players[0].hand.iter().any(|h| h.card == pumpkin), "pumpkin was burned");
    assert!(!st.players[0].graveyard.contains(&pumpkin));
    let barriers = [hp(&st, 0, 0), hp(&st, 0, 1), hp(&st, 0, 2)];
    // 5 from pumpkin, then fatigue 1 to every barrier.
    assert!(barriers.iter().filter(|&&h| h == 14).count() == 1, "5+fatigue on one barrier: {:?}", barriers);
    assert!(barriers.iter().filter(|&&h| h == 19).count() == 2, "fatigue only on the others: {:?}", barriers);
}

#[test]
fn once_per_round_inline_card() {
    let mut db = load_sets();
    db.add_json(
        r#"{"id":"once-guy","name":"Once","kind":"unit","cost":1,"power":1,"health":3,"alignment":"neutral","text":"x",
         "abilities":[{"on":{"event":"played","side":"ally","filter":{"kind":"character","other":true}},
           "oncePerRound":true,"printed":"once","do":[{"op":"buff","target":{"pick":"self"},"power":1,"until":"permanent"}]}]}"#,
    )
    .unwrap();
    db.finish();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "once-guy");
    st.players[0].mana = 10;
    let a = into_hand(&mut st, 0, db.id("roo").unwrap());
    let b = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    resolve(
        &db,
        &mut st,
        &[
            Play::Unit { hand: a, l: 1, s: 0, targets: vec![], choices: vec![] },
            Play::Unit { hand: b, l: 2, s: 0, targets: vec![], choices: vec![] },
        ],
        &[],
    );
    assert_eq!(unit(&st, 0, 0, 0).power, 2, "oncePerRound: only +1");
}

#[test]
fn overdraw_is_not_a_discard() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "brides-of-dracula");
    let v = db.id("musketeer").unwrap();
    for _ in 0..HAND_LIMIT {
        into_hand(&mut st, 0, v);
    }
    st.players[0].deck.push(v);
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).health, 2, "no +1 health: overdraw is not a discard");
    assert!(st.players[0].graveyard.is_empty() || !st.players[0].graveyard.contains(&v) || st.players[0].hand.len() == HAND_LIMIT);
}

#[test]
fn unhandled_field_is_unsupported() {
    let mut db = CardDb::default();
    db.add_json(
        r#"{"id":"bogus","name":"Bogus","kind":"unit","cost":1,"power":1,"health":1,"alignment":"neutral","text":"x",
         "abilities":[{"on":{"event":"reveal"},"printed":"x","do":[{"op":"buff","target":{"pick":"self"},"power":1,"until":"permanent","frobnicate":1}]}]}"#,
    )
    .unwrap();
    db.finish();
    let id = db.id("bogus").unwrap();
    assert_eq!(db.unsupported.get(&id).map(String::as_str), Some("field:frobnicate"));
}
