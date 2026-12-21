//! Effect tests (transform, copies, graveyard, chance, cast, repeat) against `cards/sets`.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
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

fn play_spell(hand: Uid, targets: Vec<Target>, choices: Vec<u8>) -> Play {
    Play::Spell { hand, targets, choices }
}

#[test]
fn aladdin_summons_from_graveyard_when_discarded() {
    let db = load_sets();
    assert_supported(&db, "aladdin");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let necro = into_hand(&mut st, 0, db.id("necromancer").unwrap());
    let _ = into_hand(&mut st, 0, db.id("aladdin").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(necro, 1, 0)], &[]);
    assert_eq!(count_named(&db, &st, 0, "aladdin"), 1, "aladdin left the graveyard onto a space");
    assert!(!st.players[0].graveyard.iter().any(|&c| c == db.id("aladdin").unwrap()));
}

#[test]
fn card_soldier_copies_self_on_previous_space() {
    let db = load_sets();
    assert_supported(&db, "card-soldier");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let uid = put_named(&db, &mut st, 0, 0, 0, "card-soldier");
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.power = 7;
        u.health = 5;
    }
    let toss = into_hand(&mut st, 0, db.id("twister-toss").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            toss,
            vec![Target::Char { p: 0, l: 0, s: 0 }, Target::Space { l: 0, s: 1 }],
            vec![],
        )],
        &[],
    );
    let copy = unit(&st, 0, 0, 0);
    assert_eq!(copy.card, db.id("card-soldier").unwrap());
    assert_eq!(copy.power, 7, "copy keeps current power");
    assert_eq!(copy.health, 5);
    assert_eq!(copy.damage, 0);
    assert_ne!(copy.uid, uid);
    assert_eq!(unit(&st, 0, 0, 1).card, db.id("card-soldier").unwrap());
    assert_eq!(unit(&st, 0, 0, 1).uid, uid);
}

#[test]
fn doppelganger_transforms_into_discarded_character() {
    let db = load_sets();
    assert_supported(&db, "doppelganger");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "doppelganger");
    st.players[0].mana = 10;
    let necro = into_hand(&mut st, 0, db.id("necromancer").unwrap());
    let _ = into_hand(&mut st, 0, db.id("shield-maiden").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(necro, 1, 0)], &[]);
    let d = unit(&st, 0, 0, 0);
    assert_eq!(d.card, db.id("shield-maiden").unwrap());
    assert_eq!(d.power, 3);
    assert_eq!(d.health, 1);
    assert_eq!(d.damage, 0);
}

#[test]
fn dr_frank_and_its_alive_summon_from_graveyard() {
    let db = load_sets();
    assert_supported(&db, "dr-frank");
    assert_supported(&db, "its-alive");
    let bun = db.id("paul-bunyan").unwrap();

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "dr-frank");
    st.players[0].graveyard.push(bun);
    st.gy_delta[0].push((0, 0));
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert_eq!(count_named(&db, &st, 0, "paul-bunyan"), 1);
    assert!(!st.players[0].graveyard.contains(&bun));

    let mut st = board(&db);
    st.players[0].mana = 10;
    st.players[0].graveyard.push(bun);
    st.gy_delta[0].push((0, 0));
    let spell = into_hand(&mut st, 0, db.id("its-alive").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(spell, vec![], vec![])], &[]);
    assert_eq!(count_named(&db, &st, 0, "paul-bunyan"), 1);
    assert!(!st.players[0].graveyard.contains(&bun));
}

#[test]
fn holy_water_removes_abilities() {
    let db = load_sets();
    assert_supported(&db, "holy-water");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "baby-bear");
    put_named(&db, &mut st, 1, 0, 0, "musketeer"); // 2 power, kills 1-health baby
    let hw = into_hand(&mut st, 0, db.id("holy-water").unwrap());
    resolve(
        &db,
        &mut st,
        &[play_spell(hw, vec![Target::Char { p: 0, l: 0, s: 0 }], vec![])],
        &[],
    );
    assert!(st.board[0][0][0].is_none(), "baby-bear died");
    assert!(
        !st.players[0].hand.iter().any(|h| h.card == db.id("papa-bear").unwrap()),
        "muted On Death did not add Papa Bear"
    );
}

#[test]
fn jekyll_and_hyde_transform_in_hand_after_combat() {
    let db = load_sets();
    assert_supported(&db, "jekyll");
    assert_supported(&db, "hyde");
    let mut st = board(&db);
    into_hand(&mut st, 0, db.id("jekyll").unwrap());
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert!(st.players[0].hand.iter().any(|h| h.card == db.id("hyde").unwrap()));
    assert!(!st.players[0].hand.iter().any(|h| h.card == db.id("jekyll").unwrap()));

    let mut st = board(&db);
    into_hand(&mut st, 0, db.id("hyde").unwrap());
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert!(st.players[0].hand.iter().any(|h| h.card == db.id("jekyll").unwrap()));
}

#[test]
fn loc_bandersnatch_burrow_chance_transform() {
    let db = load_sets();
    assert_supported(&db, "loc-bandersnatch-burrow");
    let well = db.loc_id("loc-the-well").unwrap();
    let burrow = db.loc_id("loc-bandersnatch-burrow").unwrap();
    let musk = db.id("musketeer").unwrap();
    let band = db.id("bandersnatch").unwrap();
    let mut hits = 0;
    for seed in 0..120u64 {
        let deck: Vec<u16> = std::iter::once(db.id("king-arthur").unwrap()).chain(std::iter::repeat(musk).take(24)).collect();
        let mut st = game::new_game(
            &db,
            &Setup { decks: [deck.clone(), deck], location_pool: vec![well; 3], seed },
        );
        game::mulligan(&db, &mut st, 0, 0);
        game::mulligan(&db, &mut st, 1, 0);
        for p in 0..2 {
            st.players[p].hand.clear();
            st.players[p].graveyard.clear();
            st.gy_delta[p].clear();
        }
        st.priority = 0;
        for l in st.locations.iter_mut() {
            l.id = well;
            l.revealed = true;
        }
        loc(&db, &mut st, 0, "loc-bandersnatch-burrow");
        assert_eq!(st.locations[0].id, burrow);
        st.players[0].mana = 10;
        let h = into_hand(&mut st, 0, musk);
        stun_blockers(&db, &mut st);
        resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
        if st.board[0][0][0].as_ref().is_some_and(|u| u.card == band) {
            hits += 1;
        }
    }
    assert!(hits >= 1 && hits <= 50, "10% chance: got {hits}/120 transforms");
}

#[test]
fn loc_cloning_lab_echo_cavern_reflecting_pool_copy_of() {
    let db = load_sets();
    for id in ["loc-cloning-lab", "loc-echo-cavern", "loc-reflecting-pool"] {
        assert_supported(&db, id);
    }
    let musk = db.id("musketeer").unwrap();

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-cloning-lab");
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, musk);
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(count_named(&db, &st, 0, "musketeer"), 3, "fill remaining spaces here");

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-echo-cavern");
    st.players[0].mana = 10;
    let a = into_hand(&mut st, 0, musk);
    let b = into_hand(&mut st, 0, musk);
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(a, 0, 0), play_unit(b, 0, 1)], &[]);
    assert_eq!(count_named(&db, &st, 0, "musketeer"), 3, "firstOnly: one extra copy");

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-reflecting-pool");
    st.players[0].mana = 10;
    let a = into_hand(&mut st, 0, musk);
    let b = into_hand(&mut st, 0, musk);
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(a, 0, 0), play_unit(b, 0, 1)], &[]);
    assert_eq!(count_named(&db, &st, 0, "musketeer"), 4, "a copy after every play");
}

#[test]
fn loc_nostradamus_call_destroys_both_decks_at_round_6() {
    let db = load_sets();
    assert_supported(&db, "loc-nostradamus-call");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-nostradamus-call");
    st.round = 5;
    for l in 0..LOCATIONS {
        st.locations[l].revealed = true;
    }
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert_eq!(st.round, 6);
    assert!(st.players[0].deck.is_empty());
    assert!(st.players[1].deck.is_empty());
}

#[test]
fn merlins_prophecy_repeats_next_spell() {
    let db = load_sets();
    assert_supported(&db, "merlins-prophecy");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let deck0 = st.players[0].deck.len();
    let prop = into_hand(&mut st, 0, db.id("merlins-prophecy").unwrap());
    let mind = into_hand(&mut st, 0, db.id("mind-palace").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(prop, vec![], vec![]), play_spell(mind, vec![], vec![])],
        &[],
    );
    // Mind Palace draws 2; repeated once → 4, plus the round-2 draw.
    assert_eq!(st.players[0].deck.len(), deck0 - 5);
}

#[test]
fn mothman_ruins_this_location() {
    let db = load_sets();
    assert_supported(&db, "mothman");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-well");
    st.players[0].mana = 10;
    let moth = into_hand(&mut st, 0, db.id("mothman").unwrap());
    stun_blockers(&db, &mut st);
    let hp0 = hp(&st, 0, 0);
    resolve(&db, &mut st, &[play_unit(moth, 0, 0)], &[]);
    assert!(st.locations[0].ruined);
    assert_eq!(hp(&st, 0, 0), hp0, "ruined Well does not heal on the play that ruined it");
}

#[test]
fn off_with_your_head_base_copies_at_other_locations() {
    let db = load_sets();
    assert_supported(&db, "off-with-your-head");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "paul-bunyan");
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.power = 20;
        u.health = 20;
    }
    let spell = into_hand(&mut st, 0, db.id("off-with-your-head").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(spell, vec![Target::Char { p: 0, l: 0, s: 0 }], vec![])],
        &[],
    );
    assert!(st.board[0][0][0].is_none(), "destroyed the chosen ally");
    let bun = db.id("paul-bunyan").unwrap();
    let mut copies = 0;
    for l in 1..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = &st.board[0][l][s] {
                if u.card == bun {
                    copies += 1;
                    assert_eq!(u.power, 10, "base copy, not the 20-power buff");
                    assert_eq!(u.health, 10);
                    assert_eq!(u.damage, 0);
                }
            }
        }
    }
    assert_eq!(copies, 2);
}

#[test]
fn old_macdonald_shuffles_pumpkins_on_first_discard() {
    let db = load_sets();
    assert_supported(&db, "old-macdonald");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "old-macdonald");
    st.players[0].mana = 10;
    let deck1 = st.players[1].deck.len();
    let asa = into_hand(&mut st, 0, db.id("asanbosam").unwrap());
    let _ = into_hand(&mut st, 0, db.id("musketeer").unwrap()); // even-cost discard
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(asa, 1, 0)], &[]);
    let pumpkin = db.id("pumpkin").unwrap();
    let extra = st.players[1].deck.iter().chain(st.players[1].hand.iter().map(|h| &h.card)).filter(|&&c| c == pumpkin).count();
    assert_eq!(extra, 3, "three Pumpkins, one of which may have been the round-2 draw");
    let in_deck = st.players[1].deck.iter().filter(|&&c| c == pumpkin).count();
    assert_eq!(
        st.known_deck[1].iter().filter(|&&c| c == pumpkin).count(),
        in_deck,
        "Pumpkins still in the deck are public knowledge"
    );
    assert!(in_deck >= 2, "at least the unburned Pumpkins remain");
    let _ = deck1;
}

#[test]
fn stroke_of_midnight_bounced_unit_is_known_hand() {
    let db = load_sets();
    assert_supported(&db, "stroke-of-midnight");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "roo");
    let h = into_hand(&mut st, 0, db.id("stroke-of-midnight").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![Target::Char { p: 1, l: 0, s: 0 }], vec![])],
        &[],
    );
    let roo = db.id("roo").unwrap();
    assert!(st.board[1][0][0].is_none());
    let bounced = st.players[1].hand.iter().find(|c| c.card == roo).expect("bounced Roo in hand");
    assert!(
        st.known_hand[1].iter().any(|&(u, c)| u == bounced.uid && c == roo),
        "bounced unit is public knowledge"
    );
    for c in &st.players[1].hand {
        if c.card != roo {
            assert!(
                !st.known_hand[1].iter().any(|&(u, _)| u == c.uid),
                "unseen draws stay unknown"
            );
        }
    }
}

#[test]
fn tweedledum_summons_tweedledee_copy() {
    let db = load_sets();
    assert_supported(&db, "tweedledum");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("tweedledum").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(count_named(&db, &st, 0, "tweedledee"), 1);
    let mut found = false;
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = &st.board[0][l][s] {
                if u.card == db.id("tweedledee").unwrap() {
                    found = true;
                    assert_eq!(u.power, 2);
                    assert_eq!(u.health, 2);
                    assert_ne!(l, 0, "another location");
                }
            }
        }
    }
    assert!(found);
}

/// Tweedledum's On Reveal copies his effective traits. Windmill Ridge's
/// Defender is a foreign location static, so it is not stamped onto Tweedledee
/// (seed 94 of `statics_exactness`). After the reveal, Tweedledum himself has it.
#[test]
fn tweedledum_reveal_at_windmill_does_not_copy_location_defender() {
    let db = load_sets();
    assert_supported(&db, "tweedledum");
    assert_supported(&db, "loc-windmill-ridge");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-windmill-ridge");
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("tweedledum").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert!(
        game::unit_traits(&db, &st, 0, 0, 0).defender,
        "after On Reveal, Windmill Defender applies to Tweedledum"
    );
    let dee = db.id("tweedledee").unwrap();
    let mut found = false;
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = &st.board[0][l][s] {
                if u.card == dee {
                    found = true;
                    assert!(
                        !u.traits.defender,
                        "copy stamps traits_from during On Reveal, without Windmill Defender"
                    );
                    assert_ne!(l, 0, "another location");
                }
            }
        }
    }
    assert!(found);
}

#[test]
fn ugly_duckling_transforms_on_discard() {
    let db = load_sets();
    assert_supported(&db, "ugly-duckling");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "ugly-duckling");
    st.players[0].mana = 10;
    let necro = into_hand(&mut st, 0, db.id("necromancer").unwrap());
    let _ = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(necro, 1, 0)], &[]);
    let u = unit(&st, 0, 0, 0);
    assert_eq!(u.card, db.id("beautiful-swan").unwrap());
    assert_eq!(u.power, 4);
    assert_eq!(u.health, 4);
    assert_eq!(u.damage, 0);
}

#[test]
fn van_helsings_tools_cast_without_playing() {
    let db = load_sets();
    assert_supported(&db, "van-helsings-tools");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "queen-of-the-night");
    put_named(&db, &mut st, 0, 1, 0, "sorcerers-apprentice");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    let tools = into_hand(&mut st, 0, db.id("van-helsings-tools").unwrap());
    // Choose Garlic (index 2). Tools is played (queen pings once); Garlic is
    // cast, so it is not a second spellPlayed (one broomstick, not two).
    resolve(
        &db,
        &mut st,
        &[play_spell(tools, vec![Target::Char { p: 1, l: 0, s: 0 }], vec![2])],
        &[],
    );
    assert_eq!(hp(&st, 1, 0), 18, "playing Tools is spellPlayed once");
    assert_eq!(count_named(&db, &st, 0, "broomstick"), 1, "cast garlic is not a second spellPlayed");
    assert!(st.board[0][0][0].is_some(), "queen lived: garlic stunned the bunyan");
}

#[test]
fn blow_the_house_down_source_deals_its_power() {
    let db = load_sets();
    assert_supported(&db, "blow-the-house-down");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 1, "musketeer"); // 2 power
    if let Some(u) = st.board[0][0][1].as_mut() {
        u.traits.stun = true; // don't add combat damage on top of the spell
    }
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    put_named(&db, &mut st, 1, 0, 1, "paul-bunyan");
    put_named(&db, &mut st, 1, 0, 2, "paul-bunyan");
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan"); // other location: not "there"
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = st.board[1][l][s].as_mut() {
                u.traits.stun = true;
            }
        }
    }
    let spell = into_hand(&mut st, 0, db.id("blow-the-house-down").unwrap());
    resolve(
        &db,
        &mut st,
        &[play_spell(spell, vec![Target::Char { p: 0, l: 0, s: 1 }], vec![])],
        &[],
    );
    assert_eq!(unit(&st, 1, 0, 0).damage, 2);
    assert_eq!(unit(&st, 1, 0, 1).damage, 2);
    assert_eq!(unit(&st, 1, 0, 2).damage, 2);
    assert_eq!(unit(&st, 1, 1, 0).damage, 0, "only enemies at the ally's location");
}

#[test]
fn heroic_charge_until_end_of_round() {
    let db = load_sets();
    assert_supported(&db, "heroic-charge");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    let hc = into_hand(&mut st, 0, db.id("heroic-charge").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(hc, vec![], vec![])], &[]);
    let u = unit(&st, 0, 0, 0);
    assert_eq!(u.power, 2, "end-of-round +2 wore off");
    assert!(!u.traits.trample, "end-of-round trample wore off");
    assert_eq!(unit(&st, 1, 0, 0).damage, 4, "musketeer hit for 2+2 during the round");
}

#[test]
fn mary_buffs_lambs_in_every_zone() {
    let db = load_sets();
    assert_supported(&db, "mary");
    let lamb = db.id("little-lamb").unwrap();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 1, 0, "little-lamb");
    into_hand(&mut st, 0, lamb);
    st.players[0].deck.push(lamb);
    st.deck_delta[0].push((0, 0));
    st.players[0].graveyard.push(lamb);
    st.gy_delta[0].push((0, 0));
    put_named(&db, &mut st, 1, 0, 0, "musketeer"); // kills 1/1 Mary
    let mary = into_hand(&mut st, 0, db.id("mary").unwrap());
    resolve(&db, &mut st, &[play_unit(mary, 0, 0)], &[]); // no stun_blockers: Mary must die
    // On Reveal added a lamb to hand; On Death buffed every lamb.
    assert_eq!(unit(&st, 0, 1, 0).power, 4);
    assert_eq!(unit(&st, 0, 1, 0).health, 4);
    let hand_n = st.players[0].hand.iter().filter(|h| h.card == lamb).count();
    assert!(hand_n >= 1);
    assert!(st.hand_deltas.iter().any(|&(_, p, h)| p == 3 && h == 3));
    assert!(st.gy_delta[0].iter().any(|&(p, h)| p == 3 && h == 3));
    assert!(st.deck_delta[0].iter().any(|&(p, h)| p == 3 && h == 3));
}

#[test]
fn animate_object_chosen_space_and_twister_swap() {
    let db = load_sets();
    assert_supported(&db, "animate-object");
    assert_supported(&db, "twister-toss");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let anim = into_hand(&mut st, 0, db.id("animate-object").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(anim, vec![Target::Space { l: 2, s: 1 }], vec![])], &[]);
    assert_eq!(unit(&st, 0, 2, 1).card, db.id("broomstick").unwrap());

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    put_named(&db, &mut st, 0, 2, 2, "shield-maiden");
    let toss = into_hand(&mut st, 0, db.id("twister-toss").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            toss,
            vec![Target::Char { p: 0, l: 0, s: 0 }, Target::Space { l: 2, s: 2 }],
            vec![],
        )],
        &[],
    );
    assert_eq!(unit(&st, 0, 2, 2).card, db.id("musketeer").unwrap());
    assert_eq!(unit(&st, 0, 0, 0).card, db.id("shield-maiden").unwrap());
}

#[test]
fn loc_the_hill_all_except_highest_and_delayed_before_combat() {
    let db = load_sets();
    assert_supported(&db, "loc-the-hill");
    assert_supported(&db, "king-shahryar");
    assert_supported(&db, "loc-the-sultans-court");

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-hill");
    put_named(&db, &mut st, 0, 0, 0, "musketeer"); // 2 power
    put_named(&db, &mut st, 0, 0, 1, "shield-maiden"); // 3
    put_named(&db, &mut st, 1, 0, 0, "shield-maiden"); // 3
    if let Some(u) = st.board[1][0][0].as_mut() {
        u.traits.stun = true;
    }
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none(), "lowest power died");
    assert!(st.board[0][0][1].is_some());
    assert!(st.board[1][0][0].is_some());

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "king-shahryar");
    stun_blockers(&db, &mut st);
    let deck0 = st.players[0].deck.len();
    fight(&db, &mut st);
    // Round-start draw is scheduled to discard before this round's combat; the
    // discard itself runs on the next resolve. After this fight we are in round 2
    // with both the extra card and the round-2 draw still in hand.
    assert_eq!(st.players[0].deck.len(), deck0 - 2);
    assert_eq!(st.players[0].hand.len(), 2);
    assert_eq!(st.players[0].hand.iter().filter(|h| h.discard_before_combat == Some(2)).count(), 1);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-sultans-court");
    stun_blockers(&db, &mut st);
    let d0 = st.players[0].deck.len();
    let d1 = st.players[1].deck.len();
    fight(&db, &mut st);
    assert_eq!(st.players[0].deck.len(), d0 - 2);
    assert_eq!(st.players[1].deck.len(), d1 - 2);
    assert_eq!(st.players[0].hand.len(), 2);
    assert_eq!(st.players[1].hand.len(), 2);
    assert_eq!(st.players[0].hand.iter().filter(|h| h.discard_before_combat == Some(2)).count(), 1);
    assert_eq!(st.players[1].hand.iter().filter(|h| h.discard_before_combat == Some(2)).count(), 1);
}
