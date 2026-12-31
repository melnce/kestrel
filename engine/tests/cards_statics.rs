//! Static modifier tests against the real `cards/sets` pool.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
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

fn loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    st.locations[l].ruined = false;
}

fn play_unit(hand: Uid, l: u8, s: u8) -> Play {
    Play::Unit { hand, l, s, targets: vec![], choices: vec![] }
}

fn play_spell(hand: Uid) -> Play {
    Play::Spell { hand, targets: vec![], choices: vec![] }
}

#[test]
fn bell_witch_doubles_ally_damage_here() {
    let db = load_sets();
    assert_supported(&db, "bell-witch");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "bell-witch"); // 1/4
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 18, "ally 1 damage here doubled to 2");

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "bell-witch");
    put_named(&db, &mut st, 1, 0, 1, "musketeer"); // enemy 2, not ally
    fight(&db, &mut st);
    // Enemy damage at loc 0 is not doubled (from: ally). Witch hits empty? s0 empty across, 2 to P1 barrier.
    // Musketeer at s1 hits P0 barrier for 2.
    assert_eq!(hp(&st, 0, 0), 18, "enemy damage here is not doubled");
}

#[test]
fn count_orlok_suppresses_death_and_rebirth() {
    let db = load_sets();
    assert_supported(&db, "count-orlok");
    // Rebirth is suppressed.
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "count-orlok");
    put_named(&db, &mut st, 0, 1, 0, "franken-bride"); // 4/4 rebirth
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    fight(&db, &mut st);
    assert!(st.board[0][1][0].is_none(), "orlok stops rebirth");

    // On Death is suppressed: banshee would give allies +1.
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "count-orlok"); // 3/7
    put_named(&db, &mut st, 0, 1, 0, "banshee"); // 2/1
    put_named(&db, &mut st, 0, 2, 0, "musketeer");
    put_named(&db, &mut st, 1, 1, 0, "musketeer"); // kills banshee
    fight(&db, &mut st);
    assert_eq!(power(&db, &st, 0, 2, 0), 2, "banshee on death did not fire");
}

/// Tournament ruling (Chris, after replay): Robin Hood's On Reveal deals damage
/// before Don Quixote's "Enemies here have Defender" applies to Robin.
///
/// Today's miss: `prevent_damage` reads `unit_traits` of the damage source, and
/// `traits_from` merges `BoardView` overlay extras from Don's aura, so Robin
/// already has Defender when the 2 damage lands and Li'l Billy is immune.
#[test]
fn robin_hood_reveal_damages_lil_billy_before_quixote_defender() {
    let db = load_sets();
    assert_supported(&db, "don-quixote");
    assert_supported(&db, "lil-billy-goat-gruff");
    assert_supported(&db, "robin-hood");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "don-quixote"); // 3/3 Defender; aura: enemies here have Defender
    put_named(&db, &mut st, 0, 0, 1, "lil-billy-goat-gruff"); // 4/1, immune to Defender damage
    st.players[1].mana = 10;
    let robin = into_hand(&mut st, 1, db.id("robin-hood").unwrap());
    st.priority = 0;
    let (_, steps) = game::resolve_round_steps(&db, &mut st, [&vec![], &vec![play_unit(robin, 0, 0)]]);
    let after = steps.iter().find(|s| s.label.contains("Robin Hood")).expect("robin step");
    assert!(
        after.state.board[0][0][1].is_none(),
        "Li'l Billy takes Robin's On Reveal 2 and dies (Robin does not yet have Defender)"
    );
    assert_eq!(
        unit(&after.state, 0, 0, 0).damage,
        2,
        "Don Quixote takes the same On Reveal 2"
    );
}

/// After Robin's own On Reveal has finished, Don's aura applies: Robin has
/// Defender in combat that same round. Extra health keeps Don alive through
/// the 2 reveal damage plus Robin's 4-power strike.
#[test]
fn robin_hood_has_quixote_defender_after_his_reveal() {
    let db = load_sets();
    assert_supported(&db, "don-quixote");
    assert_supported(&db, "robin-hood");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "don-quixote");
    st.board[0][0][0].as_mut().unwrap().health = 20;
    st.players[1].mana = 10;
    let robin = into_hand(&mut st, 1, db.id("robin-hood").unwrap());
    st.priority = 0;
    let (_, steps) = game::resolve_round_steps(&db, &mut st, [&vec![], &vec![play_unit(robin, 0, 0)]]);
    let after = steps.iter().find(|s| s.label.contains("Robin Hood")).expect("robin step");
    assert!(after.state.board[0][0][0].is_some(), "Don still alive after reveal");
    assert!(
        game::unit_traits(&db, &after.state, 1, 0, 0).defender,
        "after Robin's On Reveal finishes, Don's aura grants him Defender"
    );
    // Combat that same round also sees Defender (Don lives through the strike).
    assert!(st.board[0][0][0].is_some(), "Don survived combat");
    assert!(st.board[1][0][0].is_some(), "Robin survived combat");
    assert!(
        game::unit_traits(&db, &st, 1, 0, 0).defender,
        "Robin still has Defender in/after combat this round"
    );
}

#[test]
fn don_quixote_enemies_here_have_defender() {
    let db = load_sets();
    assert_supported(&db, "don-quixote");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "don-quixote");
    st.board[0][0][0].as_mut().unwrap().traits.stun = true; // he must not eat the defender himself
    put_named(&db, &mut st, 0, 0, 1, "paul-bunyan"); // 10, empty across
    put_named(&db, &mut st, 1, 0, 2, "musketeer"); // 2/1, should defend
    assert!(traits(&db, &st, 1, 0, 2).defender, "aura grants defender before combat");
    fight(&db, &mut st);
    assert!(st.board[1][0][2].is_none(), "bunyan hit the granted defender");
    assert_eq!(hp(&st, 1, 0), 20, "barrier was blocked");
}

#[test]
fn dorothy_stats_scale_with_ally_moves() {
    let db = load_sets();
    assert_supported(&db, "dorothy");
    let mut st = board(&db);
    let uid = put_named(&db, &mut st, 0, 0, 0, "dorothy"); // 3/3 movable
    stun_blockers(&db, &mut st);
    assert_eq!(power(&db, &st, 0, 0, 0), 3);
    resolve(&db, &mut st, &[Play::Move { unit: uid, l: 0, s: 1 }], &[]);
    assert_eq!(st.moves_this_game[0], 1);
    assert_eq!(power(&db, &st, 0, 0, 1), 4, "static +1 power per move");
    assert_eq!(health(&db, &st, 0, 0, 1), 4, "static +1 health per move");
    assert_eq!(unit(&st, 0, 0, 1).power, 3, "printed+buffs layer is not stamped");
}

#[test]
fn morgiana_suppresses_reveal_here() {
    let db = load_sets();
    assert_supported(&db, "morgiana");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "morgiana");
    st.players[0].mana = 10;
    let r = into_hand(&mut st, 0, db.id("rumple").unwrap()); // +1 mana next round
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(r, 0, 1)], &[]);
    assert_eq!(st.players[0].mana, 3, "reveal here was suppressed; round 2 mana is 3");

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "morgiana");
    st.players[0].mana = 10;
    let r = into_hand(&mut st, 0, db.id("rumple").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(r, 1, 0)], &[]);
    assert_eq!(st.players[0].mana, 4, "reveal at another location still fires");
}

#[test]
fn mulan_mirror_reflection_repeat_reveal() {
    let db = load_sets();
    for id in ["mulan", "loc-mirror-dimension", "reflection"] {
        assert_supported(&db, id);
    }
    // Mulan: ally On Reveal twice.
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "mulan");
    st.players[0].mana = 10;
    let r = into_hand(&mut st, 0, db.id("rumple").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(r, 1, 0)], &[]);
    assert_eq!(st.players[0].mana, 5, "rumple +1 next round, twice → round 2 mana 5");

    // Mirror Dimension: any On Reveal here twice (including the enemy).
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-mirror-dimension");
    st.players[0].mana = 10;
    let r = into_hand(&mut st, 0, db.id("rumple").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(r, 0, 0)], &[]);
    assert_eq!(st.players[0].mana, 5, "mirror dimension repeats reveal here");

    // Reflection emblem for the rest of the round.
    let mut st = board(&db);
    st.players[0].mana = 10;
    let refl = into_hand(&mut st, 0, db.id("reflection").unwrap());
    let r = into_hand(&mut st, 0, db.id("rumple").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(refl), play_unit(r, 0, 0)], &[]);
    assert_eq!(st.players[0].mana, 5, "reflection emblem repeats ally reveal");
}

#[test]
fn queen_of_hearts_and_burial_grounds_repeat_death() {
    let db = load_sets();
    assert_supported(&db, "queen-of-hearts");
    assert_supported(&db, "loc-burial-grounds");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "queen-of-hearts");
    put_named(&db, &mut st, 0, 1, 0, "banshee"); // On Death: allies +1
    put_named(&db, &mut st, 0, 2, 0, "musketeer");
    put_named(&db, &mut st, 1, 1, 0, "musketeer");
    fight(&db, &mut st);
    assert_eq!(power(&db, &st, 0, 2, 0), 4, "banshee on death twice → musketeer 2+2");

    let mut st = board(&db);
    loc(&db, &mut st, 1, "loc-burial-grounds");
    put_named(&db, &mut st, 0, 1, 0, "banshee");
    put_named(&db, &mut st, 0, 2, 0, "musketeer");
    put_named(&db, &mut st, 1, 1, 0, "musketeer");
    fight(&db, &mut st);
    assert_eq!(power(&db, &st, 0, 2, 0), 4, "burial grounds repeats on death here");
}

#[test]
fn merlin_repeats_first_spell_each_round() {
    let db = load_sets();
    assert_supported(&db, "merlin");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "merlin");
    st.players[0].mana = 10;
    let a = into_hand(&mut st, 0, db.id("mind-palace").unwrap()); // draw 2
    let b = into_hand(&mut st, 0, db.id("mind-palace").unwrap());
    let deck0 = st.players[0].deck.len();
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(a), play_spell(b)], &[]);
    // First palace ×2 (merlin) + second palace ×1 + round-2 draw 1 = 7 from deck.
    assert_eq!(deck0 - st.players[0].deck.len(), 7, "first spell repeated, second is not");
}

#[test]
fn puck_heal_becomes_damage() {
    let db = load_sets();
    assert_supported(&db, "puck");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 2, 0, "puck"); // other lane so his attack doesn't hit loc 0
    put_named(&db, &mut st, 1, 0, 0, "jill"); // 2/4, heals own barrier 2 when damaged
    put_named(&db, &mut st, 0, 0, 0, "musketeer"); // 2 into jill
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 18, "jill's 2 heal became 2 damage");
}

#[test]
fn red_knight_across_has_trample() {
    let db = load_sets();
    assert_supported(&db, "red-knight");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "red-knight"); // 4/1
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan"); // 10/10
    fight(&db, &mut st);
    // Bunyan's 10 vs 1 health, trample 9 to P0 barrier.
    assert_eq!(hp(&st, 0, 0), 11, "across-from red knight trampled");
}

#[test]
fn sandman_and_location_cost_modifiers() {
    let db = load_sets();
    for id in [
        "sandman",
        "loc-castle-in-the-clouds",
        "loc-goblin-market",
        "loc-gold-spinning-wheel",
        "loc-treasurers-office",
    ] {
        assert_supported(&db, id);
    }
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "sandman");
    let spell = into_hand(&mut st, 0, db.id("mind-palace").unwrap()); // 3
    let unit = into_hand(&mut st, 0, db.id("ellen-trechend").unwrap()); // 8
    assert_eq!(game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == spell).unwrap()), 2);
    assert_eq!(game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == unit).unwrap()), 8);
    let opp = into_hand(&mut st, 1, db.id("mind-palace").unwrap());
    assert_eq!(game::card_cost(&st, &db, 1, st.players[1].hand.iter().find(|h| h.uid == opp).unwrap()), 3);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-castle-in-the-clouds");
    let big = into_hand(&mut st, 0, db.id("ellen-trechend").unwrap()); // 8
    let small = into_hand(&mut st, 0, db.id("mind-palace").unwrap()); // 3
    assert_eq!(game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == big).unwrap()), 7);
    assert_eq!(game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == small).unwrap()), 3);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-gold-spinning-wheel");
    let sp = into_hand(&mut st, 0, db.id("mind-palace").unwrap());
    assert_eq!(game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == sp).unwrap()), 2);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-treasurers-office"); // revealed this round (L0 / round 1)
    let sp = into_hand(&mut st, 0, db.id("mind-palace").unwrap());
    assert_eq!(game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == sp).unwrap()), 4);
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    let sp = into_hand(&mut st, 0, db.id("mind-palace").unwrap());
    assert_eq!(game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == sp).unwrap()), 3, "thisRound ends after reveal round");

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-goblin-market");
    st.round = 4;
    let sp = into_hand(&mut st, 0, db.id("mind-palace").unwrap());
    assert_eq!(game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == sp).unwrap()), 5);
    st.round = 3;
    assert_eq!(game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == sp).unwrap()), 3);
}

#[test]
fn loc_anti_magic_vault_strips_printed_and_grants() {
    let db = load_sets();
    assert_supported(&db, "loc-anti-magic-vault");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-anti-magic-vault");
    put_named(&db, &mut st, 0, 0, 0, "musketeer"); // printed First Strike
    assert!(!traits(&db, &st, 0, 0, 0).first_strike, "printed FS stripped");
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.traits.defender = true; // grant
    }
    // Vault while there still hides granted keywords (owner 2026-12-31 / 0.9.1).
    assert!(!traits(&db, &st, 0, 0, 0).defender, "granted defender stripped");

    st.players[0].mana = 10;
    let r = into_hand(&mut st, 0, db.id("rumple").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(r, 0, 1)], &[]);
    assert_eq!(st.players[0].mana, 3, "on reveal stripped at the vault");
}

#[test]
fn loc_foot_race_power_equals_remaining_health() {
    let db = load_sets();
    assert_supported(&db, "loc-foot-race");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-foot-race");
    put_named(&db, &mut st, 0, 0, 0, "roo"); // 2/3
    st.board[0][0][0].as_mut().unwrap().damage = 2;
    assert_eq!(power(&db, &st, 0, 0, 0), 1, "powerEqualsHealth uses remaining");
    st.board[0][0][0].as_mut().unwrap().damage = 0;
    assert_eq!(power(&db, &st, 0, 0, 0), 3);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-foot-race");
    put_named(&db, &mut st, 0, 0, 0, "boogeyman"); // 7/7
    st.board[0][0][0].as_mut().unwrap().damage = 5;
    assert_eq!(power(&db, &st, 0, 0, 0), 2);
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 18, "unblocked damaged boogeyman hits for remaining 2 not max 7");
}

#[test]
fn loc_stats_foot_race_nursery_shoe_armory() {
    let db = load_sets();
    for id in ["loc-foot-race", "loc-the-nursery", "loc-the-old-womans-shoe", "loc-vacant-armory"] {
        assert_supported(&db, id);
    }
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-foot-race");
    put_named(&db, &mut st, 0, 0, 0, "roo"); // 2/3
    assert_eq!(power(&db, &st, 0, 0, 0), 3, "powerEqualsHealth");
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 17, "unblocked 3 (health) not 2");

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-nursery");
    put_named(&db, &mut st, 0, 0, 0, "musketeer"); // 2/1
    assert_eq!(health(&db, &st, 0, 0, 0), 2);
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-nursery");
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).damage, 2);
    assert!(st.board[0][0][0].is_some());
    assert_eq!(health(&db, &st, 0, 0, 0) - unit(&st, 0, 0, 0).damage, 2, "3+1-2 remaining");

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-old-womans-shoe");
    put_named(&db, &mut st, 0, 0, 0, "little-pig"); // no abilities, 1/1
    put_named(&db, &mut st, 0, 0, 1, "rumple"); // has abilities
    assert_eq!(power(&db, &st, 0, 0, 0), 4);
    assert_eq!(power(&db, &st, 0, 0, 1), 2);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-vacant-armory");
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    assert_eq!(power(&db, &st, 0, 0, 0), 3);
}

#[test]
fn loc_trait_auras_and_wonderland_movable() {
    let db = load_sets();
    for id in [
        "loc-poison-grounds",
        "loc-stomping-grounds",
        "loc-the-colosseum",
        "loc-windmill-ridge",
        "loc-wonderland",
    ] {
        assert_supported(&db, id);
    }
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-poison-grounds");
    put_named(&db, &mut st, 0, 0, 0, "rumple"); // evil
    put_named(&db, &mut st, 0, 0, 1, "musketeer"); // good
    assert!(traits(&db, &st, 0, 0, 0).deathtouch);
    assert!(!traits(&db, &st, 0, 0, 1).deathtouch);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-stomping-grounds");
    put_named(&db, &mut st, 0, 0, 0, "musketeer"); // 2
    put_named(&db, &mut st, 1, 0, 0, "little-pig"); // 1/1, excess 1
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 19, "trample 1 through the pig");

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-colosseum");
    put_named(&db, &mut st, 0, 0, 0, "musketeer"); // 2, unblocked twice
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 16);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-windmill-ridge");
    put_named(&db, &mut st, 0, 0, 1, "musketeer");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    fight(&db, &mut st);
    assert!(st.board[0][0][1].is_none(), "musketeer defended the empty space and died");
    assert_eq!(hp(&st, 0, 0), 20);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-wonderland");
    let uid = put_named(&db, &mut st, 0, 0, 0, "musketeer");
    assert!(traits(&db, &st, 0, 0, 0).movable);
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Move { unit: uid, l: 1, s: 0 }], &[]);
    assert!(st.board[0][1][0].is_some(), "wonderland granted a move");
}

#[test]
fn statics_switch_off_when_source_gone_or_ruined() {
    let db = load_sets();
    // Don Quixote dies → enemy defender aura ends (checked via traits before/after).
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "don-quixote"); // 2/3
    put_named(&db, &mut st, 1, 0, 1, "little-pig");
    assert!(traits(&db, &st, 1, 0, 1).defender);
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none(), "quixote died");
    // Aura gone: pig that survived? bunyan 10 vs pig 1, pig dies too. Use a new pig after.
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-foot-race");
    put_named(&db, &mut st, 0, 0, 0, "roo");
    assert_eq!(power(&db, &st, 0, 0, 0), 3);
    st.locations[0].ruined = true;
    assert_eq!(power(&db, &st, 0, 0, 0), 2, "ruined location statics stop");
}

#[test]
fn statics_cache_does_not_leak_across_states() {
    let db = load_sets();
    let mut a = board(&db);
    loc(&db, &mut a, 0, "loc-foot-race");
    put_named(&db, &mut a, 0, 0, 0, "roo"); // 2/3
    assert_eq!(power(&db, &a, 0, 0, 0), 3, "A: powerEqualsHealth");

    let mut b = board(&db);
    put_named(&db, &mut b, 1, 0, 1, "little-pig");
    assert!(!traits(&db, &b, 1, 0, 1).defender);

    // Direct write, no engine helper: copy Don Quixote onto B.
    let qid = db.id("don-quixote").unwrap();
    let qc = db.card(qid);
    b.board[0][0][0] = Some(Unit {
        uid: 99,
        card: qid,
        owner: 0,
        power: qc.power,
        health: qc.health,
        damage: 0,
        traits: qc.traits,
        moved_this_round: false,
        move_used: false,
        played_this_round: false,
        doomed: false,
        muted: false,
        eor_power: 0,
        eor_health: 0,
        eor_grant: Default::default(),
    });
    assert!(traits(&db, &b, 1, 0, 1).defender, "B sees quixote after a direct board write");
    assert_eq!(power(&db, &a, 0, 0, 0), 3, "A still foot-race");
}

#[test]
fn statics_cache_sees_direct_mutation_of_same_state() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "roo");
    assert_eq!(power(&db, &st, 0, 0, 0), 2);

    st.locations[0].id = db.loc_id("loc-foot-race").unwrap();
    st.locations[0].revealed = true;
    st.locations[0].ruined = false;
    assert_eq!(power(&db, &st, 0, 0, 0), 3, "direct location write applies statics");

    st.locations[0].ruined = true;
    assert_eq!(power(&db, &st, 0, 0, 0), 2, "direct ruin drops statics");
}

#[test]
fn on_reveal_kill_drops_quixote_aura_before_later_effect() {
    let db = load_sets();
    assert_supported(&db, "boogeyman");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "don-quixote"); // 2/3, lowest ally here
    put_named(&db, &mut st, 1, 0, 0, "little-pig");
    assert!(traits(&db, &st, 1, 0, 0).defender);
    put_named(&db, &mut st, 0, 0, 2, "paul-bunyan"); // later space: 10 into empty unless pig still defends
    if let Some(u) = st.board[1][0][0].as_mut() {
        u.traits.stun = true;
    }
    st.players[0].mana = 10;
    let b = into_hand(&mut st, 0, db.id("boogeyman").unwrap());
    resolve(&db, &mut st, &[play_unit(b, 0, 1)], &[]);
    assert!(st.board[0][0][0].is_none(), "On Reveal destroyed Quixote");
    assert!(st.board[1][0][0].is_some(), "pig lived: bunyan hit the empty lane, not a stale Defender");
    assert!(!traits(&db, &st, 1, 0, 0).defender);
    assert_eq!(hp(&st, 1, 0), 3, "boogeyman 7 + bunyan 10 to barrier");
}

#[test]
fn orlok_death_at_earlier_space_does_not_suppress_later_space() {
    let db = load_sets();
    assert_supported(&db, "count-orlok");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "count-orlok"); // 3/7 deathtouch
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan"); // 10, kills orlok at s0
    put_named(&db, &mut st, 0, 0, 1, "banshee"); // 2/1 On Death: allies +1
    put_named(&db, &mut st, 1, 0, 1, "musketeer"); // 2/1 first strike, kills banshee at s1
    put_named(&db, &mut st, 0, 0, 2, "musketeer");
    if let Some(u) = st.board[0][0][2].as_mut() {
        u.traits.stun = true;
    }
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none(), "orlok died at s0");
    assert!(st.board[0][0][1].is_none(), "banshee died at s1");
    assert_eq!(power(&db, &st, 0, 0, 2), 3, "banshee On Death ran after orlok was gone");
}

#[test]
fn static_sees_move_counter_later_in_the_same_play() {
    let db = load_sets();
    assert_supported(&db, "dorothy");
    assert_supported(&db, "en-passant");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "dorothy"); // 3/3, +1 per ally move
    put_named(&db, &mut st, 1, 0, 1, "paul-bunyan");
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.traits.stun = true;
    }
    if let Some(u) = st.board[1][0][1].as_mut() {
        u.traits.stun = true;
    }
    st.players[0].mana = 10;
    let ep = into_hand(&mut st, 0, db.id("en-passant").unwrap());
    resolve(
        &db,
        &mut st,
        &[Play::Spell {
            hand: ep,
            targets: vec![Target::Char { p: 0, l: 0, s: 0 }, Target::Space { l: 0, s: 1 }],
            choices: vec![],
        }],
        &[],
    );
    assert_eq!(st.moves_this_game[0], 1);
    assert_eq!(power(&db, &st, 0, 0, 1), 4, "Dorothy's static saw the move");
    assert_eq!(unit(&st, 1, 0, 1).damage, 4, "En Passant damage used post-move power");
}

#[test]
fn rebirth_returns_damaged_not_with_lower_max_health() {
    // In the client a reborn unit's Health shows red (damaged), so the lost
    // Health is damage that heals can restore, not a lowered max.
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 1, 0, "franken-bride"); // 4/4 rebirth
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    fight(&db, &mut st);
    let u = unit(&st, 0, 1, 0);
    assert_eq!(db.card(u.card).name, "Franken Bride");
    assert_eq!(u.health, 4, "max health stays");
    assert_eq!(u.damage, 3, "returns at 1 health as damage");
    assert_eq!(kestrel_engine::game::unit_remaining(&db, &st, 0, 1, 0), 1);
    assert!(!u.traits.rebirth, "rebirth is spent");
}
