//! Card and location rules matched to game data 0.9.1 (batch B).
//! One commit per item; tests in this file accrue.

mod common;

use common::*;
use kestrel_engine::bot::features::{location_features, nonzero_features, FeatureLayout};
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
use kestrel_engine::plan::{self, PlanState, Play, Target};
use kestrel_engine::state::*;

fn assert_supported(db: &CardDb, id: &str) {
    let cid = db.id(id).expect(id);
    assert!(
        db.unsupported.get(&cid).is_none(),
        "{id} unsupported: {:?}",
        db.unsupported.get(&cid)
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

fn play_unit_t(hand: Uid, l: u8, s: u8, targets: Vec<Target>) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets,
        choices: vec![],
    }
}

fn play_spell(hand: Uid, targets: Vec<Target>) -> Play {
    Play::Spell {
        hand,
        targets,
        choices: vec![],
    }
}

fn cid(db: &CardDb, name: &str) -> kestrel_engine::db::CardId {
    db.id(name).expect(name)
}

fn set_cost_delta(st: &mut State, p: usize, uid: Uid, delta: i32) {
    let h = st.players[p]
        .hand
        .iter_mut()
        .find(|h| h.uid == uid)
        .expect("hand card");
    h.cost_delta = delta;
}

/// Item 1: Ahab deals the discarded card's current cost, not printed.
#[test]
fn ahab_deals_current_cost_not_printed() {
    let db = load_sets();
    assert_supported(&db, "captain-ahab");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    let ellen = into_hand(&mut st, 0, cid(&db, "ellen-trechend")); // printed 8
    set_cost_delta(&mut st, 0, ellen, -3); // current 5
    let ahab = into_hand(&mut st, 0, cid(&db, "captain-ahab"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            ahab,
            0,
            0,
            vec![Target::Char { p: 1, l: 1, s: 0 }],
        )],
        &[],
    );
    assert_eq!(
        unit(&st, 1, 1, 0).damage,
        5,
        "Ahab deals Ellen's current cost 5, not printed 8"
    );
}

/// Item 1: a vanished token still deals the current cost it had in hand.
#[test]
fn ahab_vanished_token_deals_current_hand_cost() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    let billy = into_hand(&mut st, 0, cid(&db, "big-billy-goat-gruff")); // printed 7
    set_cost_delta(&mut st, 0, billy, -2); // current 5
    let ahab = into_hand(&mut st, 0, cid(&db, "captain-ahab"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            ahab,
            0,
            0,
            vec![Target::Char { p: 1, l: 1, s: 0 }],
        )],
        &[],
    );
    assert_eq!(
        unit(&st, 1, 1, 0).damage,
        5,
        "vanished token deals the cost it had in hand"
    );
    assert!(
        st.players[0]
            .graveyard
            .iter()
            .all(|&c| c != cid(&db, "big-billy-goat-gruff")),
        "token vanished"
    );
}

/// Item 1: Quasimodo discards the lowest current cost, not printed.
#[test]
fn quasimodo_discards_lowest_current_cost() {
    let db = load_sets();
    assert_supported(&db, "quasimodo");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let mouse = into_hand(&mut st, 0, cid(&db, "mouse")); // printed 1
    set_cost_delta(&mut st, 0, mouse, 5); // current 6
    let musk = into_hand(&mut st, 0, cid(&db, "musketeer")); // printed 3, current 3
    let q = into_hand(&mut st, 0, cid(&db, "quasimodo"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(q, 0, 0)], &[]);
    assert!(
        st.players[0]
            .hand
            .iter()
            .any(|h| h.uid == mouse),
        "Mouse current 6 stays"
    );
    assert!(
        !st.players[0].hand.iter().any(|h| h.uid == musk),
        "Musketeer current 3 is discarded"
    );
}

/// Item 1: Asanbosam even-cost uses current cost.
#[test]
fn asanbosam_even_cost_is_current() {
    let db = load_sets();
    assert_supported(&db, "asanbosam");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let mouse = into_hand(&mut st, 0, cid(&db, "mouse")); // printed 1, odd
    set_cost_delta(&mut st, 0, mouse, 1); // current 2, even
    let asa = into_hand(&mut st, 0, cid(&db, "asanbosam"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(asa, 0, 0)], &[]);
    assert!(
        !st.players[0].hand.iter().any(|h| h.uid == mouse),
        "Mouse current 2 is even, so Asanbosam discards him"
    );
}

fn pumpkin_count(db: &CardDb, st: &State, p: usize) -> usize {
    let pumpkin = cid(db, "pumpkin");
    st.players[p]
        .deck
        .iter()
        .chain(st.players[p].hand.iter().map(|h| &h.card))
        .filter(|&&c| c == pumpkin)
        .count()
}

/// Item 2: Merlin that enters after the first spell of the round still
/// repeats the next spell (first since he has been in play this round).
#[test]
fn merlin_enters_after_first_spell_still_repeats_next() {
    let db = load_sets();
    assert_supported(&db, "merlin");
    let mut st = board(&db);
    st.players[0].mana = 20;
    let first = into_hand(&mut st, 0, cid(&db, "mind-palace"));
    let merlin = into_hand(&mut st, 0, cid(&db, "merlin"));
    let second = into_hand(&mut st, 0, cid(&db, "mind-palace"));
    let deck0 = st.players[0].deck.len();
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[
            play_spell(first, vec![]),
            play_unit(merlin, 0, 0),
            play_spell(second, vec![]),
        ],
        &[],
    );
    // palace 1×2 + palace 2×2 (Merlin) + round-2 draw 1 = 7
    assert_eq!(
        deck0 - st.players[0].deck.len(),
        7,
        "Merlin that entered after the first spell still repeats the next"
    );
}

/// Item 2: Old MacDonald that enters after the first discard of the round
/// still shuffles Pumpkins on the next discard.
#[test]
fn old_macdonald_enters_after_first_discard_still_fires() {
    let db = load_sets();
    assert_supported(&db, "old-macdonald");
    let mut st = board(&db);
    st.players[0].mana = 20;
    let asa1 = into_hand(&mut st, 0, cid(&db, "asanbosam"));
    let _musk1 = into_hand(&mut st, 0, cid(&db, "musketeer"));
    let mac = into_hand(&mut st, 0, cid(&db, "old-macdonald"));
    let asa2 = into_hand(&mut st, 0, cid(&db, "asanbosam"));
    let _musk2 = into_hand(&mut st, 0, cid(&db, "musketeer"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[
            play_unit(asa1, 1, 0),
            play_unit(mac, 0, 0),
            play_unit(asa2, 1, 1),
        ],
        &[],
    );
    assert_eq!(
        pumpkin_count(&db, &st, 1),
        3,
        "Old MacDonald that entered after the first discard still fires on the next"
    );
}

/// Item 2: still only the first discard since he has been in play.
#[test]
fn old_macdonald_second_discard_since_in_play_does_not_fire() {
    let db = load_sets();
    assert_supported(&db, "old-macdonald");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "old-macdonald");
    st.players[0].mana = 20;
    let asa1 = into_hand(&mut st, 0, cid(&db, "asanbosam"));
    let _musk1 = into_hand(&mut st, 0, cid(&db, "musketeer"));
    let asa2 = into_hand(&mut st, 0, cid(&db, "asanbosam"));
    let _musk2 = into_hand(&mut st, 0, cid(&db, "musketeer"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit(asa1, 1, 0), play_unit(asa2, 1, 1)],
        &[],
    );
    assert_eq!(
        pumpkin_count(&db, &st, 1),
        3,
        "Old MacDonald fires only on the first discard since he has been in play"
    );
}

fn hand_zombies(db: &CardDb, st: &State, p: usize) -> usize {
    let z = cid(db, "zombie");
    st.players[p].hand.iter().filter(|h| h.card == z).count()
}

/// Item 3: empty hand — discard fails, nothing happens (no Zombies).
#[test]
fn necromancer_empty_hand_does_nothing() {
    let db = load_sets();
    assert_supported(&db, "necromancer");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let n = into_hand(&mut st, 0, cid(&db, "necromancer"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(n, 0, 0)], &[]);
    assert_eq!(count_named(&db, &st, 0, "zombie"), 0, "no Zombies summoned");
    assert_eq!(hand_zombies(&db, &st, 0), 0, "no Zombies added to hand");
}

/// Item 3: Evil discard, no empty space — both Zombies go to hand.
#[test]
fn necromancer_full_board_zombies_to_hand() {
    let db = load_sets();
    assert_supported(&db, "necromancer");
    let mut st = board(&db);
    st.players[0].mana = 10;
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if (l, s) != (0, 0) {
                put_named(&db, &mut st, 0, l, s, "musketeer");
            }
        }
    }
    let n = into_hand(&mut st, 0, cid(&db, "necromancer"));
    let _ = into_hand(&mut st, 0, cid(&db, "rumple"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(n, 0, 0)], &[]);
    assert_eq!(count_named(&db, &st, 0, "zombie"), 0, "no space to summon");
    assert_eq!(hand_zombies(&db, &st, 0), 2, "both Zombies go to hand");
}

/// Item 3: one empty space — one Zombie summoned, one to hand.
#[test]
fn necromancer_one_space_overflow_to_hand() {
    let db = load_sets();
    assert_supported(&db, "necromancer");
    let mut st = board(&db);
    st.players[0].mana = 10;
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if (l, s) != (0, 0) && (l, s) != (2, 2) {
                put_named(&db, &mut st, 0, l, s, "musketeer");
            }
        }
    }
    let n = into_hand(&mut st, 0, cid(&db, "necromancer"));
    let _ = into_hand(&mut st, 0, cid(&db, "rumple"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(n, 0, 0)], &[]);
    assert_eq!(count_named(&db, &st, 0, "zombie"), 1, "one Zombie on the last space");
    assert_eq!(hand_zombies(&db, &st, 0), 1, "the other Zombie goes to hand");
}

/// Item 3: overflow Zombie vanishes when the hand is already full.
#[test]
fn necromancer_overflow_vanishes_if_hand_full() {
    let db = load_sets();
    assert_supported(&db, "necromancer");
    let mut st = board(&db);
    st.players[0].mana = 10;
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if (l, s) != (0, 0) {
                put_named(&db, &mut st, 0, l, s, "musketeer");
            }
        }
    }
    let n = into_hand(&mut st, 0, cid(&db, "necromancer"));
    // 10 Evil cards so the random discard is always Evil; after set-aside
    // and the discard, 9 remain (one short of HAND_LIMIT).
    for _ in 0..10 {
        into_hand(&mut st, 0, cid(&db, "rumple"));
    }
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(n, 0, 0)], &[]);
    assert_eq!(count_named(&db, &st, 0, "zombie"), 0);
    assert_eq!(
        hand_zombies(&db, &st, 0),
        1,
        "first overflow Zombie fills the hand; the second vanishes"
    );
}

/// Item 4: Boitata redirects Snipe, not only spell/ability barrier hits.
#[test]
fn boitata_redirects_snipe() {
    let db = load_sets();
    assert_supported(&db, "boitata");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "buffalo-bill"); // Snipe 1, 4/5
    put_named(&db, &mut st, 1, 0, 0, "musketeer"); // blocks the Power hit
    put_named(&db, &mut st, 1, 1, 0, "boitata");
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 20, "Snipe does not hit Boitata's barrier");
    assert_eq!(hp(&st, 0, 0), 19, "Snipe is redirected to the attacker's barrier");
}

/// Item 4: Boitata redirects Trample overflow.
#[test]
fn boitata_redirects_trample_overflow() {
    let db = load_sets();
    assert_supported(&db, "boitata");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "red-knight"); // 4/1 Trample
    put_named(&db, &mut st, 1, 0, 0, "mouse"); // 1/1
    put_named(&db, &mut st, 1, 1, 0, "boitata");
    fight(&db, &mut st);
    assert_eq!(hp(&st, 1, 0), 20, "Trample overflow does not hit Boitata's barrier");
    assert_eq!(hp(&st, 0, 0), 17, "overflow 3 is redirected to the attacker's barrier");
}

/// Item 5: a Broomstick the spell itself summoned does not react to that spell.
#[test]
fn animate_object_broomstick_does_not_buff_from_that_spell() {
    let db = load_sets();
    assert_supported(&db, "animate-object");
    assert_supported(&db, "broomstick");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let anim = into_hand(&mut st, 0, cid(&db, "animate-object"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(anim, vec![Target::Space { l: 0, s: 0 }])],
        &[],
    );
    let b = unit(&st, 0, 0, 0);
    assert_eq!(b.card, cid(&db, "broomstick"));
    assert_eq!(b.power, 1, "summoned Broomstick does not get +1 from Animate Object");
    assert_eq!(b.health, 1);
}

/// Item 5: Apprentice's Broomstick summoned on spellPlayed also skips that spell.
#[test]
fn apprentice_broomstick_does_not_buff_from_the_spell_that_summoned_it() {
    let db = load_sets();
    assert_supported(&db, "sorcerers-apprentice");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "sorcerers-apprentice");
    st.players[0].mana = 10;
    let spell = into_hand(&mut st, 0, cid(&db, "mind-palace"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(spell, vec![])], &[]);
    let broom = cid(&db, "broomstick");
    let mut found = false;
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = st.board[0][l][s].as_ref() {
                if u.card == broom {
                    found = true;
                    assert_eq!(u.power, 1, "Apprentice's Broomstick does not react to that spell");
                    assert_eq!(u.health, 1);
                }
            }
        }
    }
    assert!(found, "Apprentice summoned a Broomstick");
}

/// Item 5: a Broomstick that was already in play still buffs.
#[test]
fn existing_broomstick_still_buffs_on_spell() {
    let db = load_sets();
    assert_supported(&db, "broomstick");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "broomstick");
    st.players[0].mana = 10;
    let spell = into_hand(&mut st, 0, cid(&db, "mind-palace"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(spell, vec![])], &[]);
    assert_eq!(unit(&st, 0, 0, 0).power, 2, "in-play Broomstick still gets +1");
}

/// Item 6: Eeyore +3 only if he survives the damage.
#[test]
fn eeyore_lethal_damage_does_not_buff() {
    let db = load_sets();
    assert_supported(&db, "eeyore");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "eeyore"); // 3/5
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan"); // 10/10
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none(), "Eeyore dies");
    let eeyore = cid(&db, "eeyore");
    assert!(
        st.players[0].graveyard.iter().any(|&c| c == eeyore),
        "Eeyore in graveyard"
    );
    let idx = st.players[0]
        .graveyard
        .iter()
        .position(|&c| c == eeyore)
        .unwrap();
    assert_eq!(
        st.gy_delta[0].get(idx).copied().unwrap_or((0, 0)).0,
        0,
        "lethal damage does not grant +3 that would persist in the GY"
    );
}

/// Item 6: surviving damage still grants +3.
#[test]
fn eeyore_surviving_damage_still_buffs() {
    let db = load_sets();
    assert_supported(&db, "eeyore");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "eeyore");
    put_named(&db, &mut st, 1, 0, 0, "musketeer"); // 2 power
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).power, 6, "surviving damage still +3");
}

/// Item 7: Humpty's random add never copies Humpty.
#[test]
fn humpty_random_add_never_self() {
    let db = load_sets();
    assert_supported(&db, "humpty");
    let humpty = cid(&db, "humpty");
    for seed in 0..400u64 {
        let mut st = board(&db);
        st.rng = kestrel_engine::rng::Rng::new(seed);
        put_named(&db, &mut st, 0, 0, 0, "humpty");
        put_named(&db, &mut st, 1, 0, 0, "musketeer");
        fight(&db, &mut st);
        assert!(
            !st.players[0].hand.iter().any(|h| h.card == humpty),
            "Humpty death must not add another Humpty (seed {seed})"
        );
    }
}

/// Item 7: Spellbook's random spell is never Spellbook.
#[test]
fn spellbook_random_add_never_self() {
    let db = load_sets();
    assert_supported(&db, "spellbook");
    let book = cid(&db, "spellbook");
    for seed in 0..400u64 {
        let mut st = board(&db);
        st.rng = kestrel_engine::rng::Rng::new(seed);
        st.players[0].mana = 10;
        let h = into_hand(&mut st, 0, book);
        stun_blockers(&db, &mut st);
        resolve(&db, &mut st, &[play_spell(h, vec![])], &[]);
        assert!(
            !st.players[0]
                .hand
                .iter()
                .any(|c| c.card == book && c.temporary),
            "Spellbook round-start must not add another Spellbook (seed {seed})"
        );
    }
}

fn loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    st.locations[l].ruined = false;
}

/// Item 8: Pegasus doubles stored/permanent Power, not a location aura.
#[test]
fn pegasus_does_not_double_location_power() {
    let db = load_sets();
    assert_supported(&db, "pegasus");
    let mut st = board(&db);
    loc(&db, &mut st, 1, "loc-vacant-armory"); // +1⚔️ here
    let p = put_named(&db, &mut st, 0, 0, 0, "pegasus"); // 2/4
    st.board[0][0][0].as_mut().unwrap().traits.movable = true;
    st.players[0].mana = 10;
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Move { unit: p, l: 1, s: 0 }], &[]);
    assert_eq!(
        power(&db, &st, 0, 1, 0),
        5,
        "doubled 2 → 4, plus Armory +1, not (2+1)×2"
    );
}

/// Item 8: Pegasus does not double end-of-round Power.
#[test]
fn pegasus_does_not_double_temporary_power() {
    let db = load_sets();
    assert_supported(&db, "pegasus");
    let mut st = board(&db);
    let p = put_named(&db, &mut st, 0, 0, 0, "pegasus");
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.power = 4; // 2 printed + 2 end-of-round
        u.eor_power = 2;
        u.traits.movable = true;
    }
    st.players[0].mana = 10;
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Move { unit: p, l: 1, s: 0 }], &[]);
    let pos = st.find_uid(p).unwrap();
    let u = unit(&st, pos.0, pos.1, pos.2);
    assert_eq!(u.eor_power, 0, "end-of-round bonus expired");
    assert_eq!(
        u.power, 4,
        "doubled the permanent 2, not the +2 that expired; old path left 6"
    );
}

/// Item 9: Pumpkin damages the player who draws it, not who shuffled it in.
#[test]
fn pumpkin_damages_the_drawer_not_the_shuffler() {
    let db = load_sets();
    assert_supported(&db, "pumpkin");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "old-macdonald");
    st.players[0].mana = 10;
    let asa = into_hand(&mut st, 0, cid(&db, "asanbosam"));
    let _ = into_hand(&mut st, 0, cid(&db, "musketeer"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(asa, 1, 0)], &[]);
    let pumpkin = cid(&db, "pumpkin");
    st.players[1].deck.clear();
    st.players[1].deck.push(pumpkin);
    st.players[1].hand.clear();
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    let p0 = [hp(&st, 0, 0), hp(&st, 0, 1), hp(&st, 0, 2)];
    let p1 = [hp(&st, 1, 0), hp(&st, 1, 1), hp(&st, 1, 2)];
    assert!(
        p0.iter().all(|&h| h == 20),
        "shuffler's barriers untouched: {p0:?}"
    );
    assert!(
        p1.iter().filter(|&&h| h == 14).count() == 1,
        "drawer takes 5+fatigue on one barrier: {p1:?}"
    );
    assert!(
        p1.iter().filter(|&&h| h == 19).count() == 2,
        "drawer fatigue-only on the others: {p1:?}"
    );
}

/// Item 10: Billy Goats ignore damage from any Defender source, including an ally.
fn ally_defender_gargoyle_hits_goat(db: &CardDb, goat: &str) {
    assert_supported(db, goat);
    let mut st = board(db);
    st.players[0].mana = 10;
    put_named(db, &mut st, 0, 0, 0, "gargoyle");
    st.board[0][0][0].as_mut().unwrap().traits.defender = true;
    let h = into_hand(&mut st, 0, cid(db, goat));
    stun_blockers(db, &mut st);
    resolve(db, &mut st, &[play_unit(h, 0, 1)], &[]);
    assert!(
        st.board[0][0][1].is_some(),
        "{goat} must survive 1 from an allied Defender Gargoyle"
    );
    assert_eq!(
        unit(&st, 0, 0, 1).damage, 0,
        "{goat} ignores ally Defender damage"
    );
}

#[test]
fn lil_billy_ignores_ally_defender_damage() {
    ally_defender_gargoyle_hits_goat(&load_sets(), "lil-billy-goat-gruff");
}

#[test]
fn billy_ignores_ally_defender_damage() {
    ally_defender_gargoyle_hits_goat(&load_sets(), "billy-goat-gruff");
}

#[test]
fn big_billy_ignores_ally_defender_damage() {
    ally_defender_gargoyle_hits_goat(&load_sets(), "big-billy-goat-gruff");
}

/// Generic `from: enemy` must not prevent ally Defender damage. Billy Goats
/// set `from: any` in JSON so they still ignore an allied Defender.
#[test]
fn billy_goat_prevent_damage_features_ignore_from_side() {
    let db = load_sets();
    let layout = FeatureLayout::from_db(&db);
    let feat = kestrel_engine::bot::features::card_features(&db, cid(&db, "lil-billy-goat-gruff"));
    let nz = nonzero_features(&layout.card_names, &feat);
    // Pinned before `from: enemy` → `from: any`. PreventDamage is `mod_unknown`.
    let want: &[(&str, f32)] = &[
        ("kind_unit", 1.0),
        ("cost", 0.3),
        ("power", 0.4),
        ("health", 0.1),
        ("align_neutral", 1.0),
        ("trig_reveal", 1.0),
        ("op_add_to_hand", 1.0),
        ("mod_unknown", 1.0),
        ("text_2", 1.0),
        ("text_6", 1.0),
        ("text_add", 1.0),
        ("text_be", 1.0),
        ("text_billy", 1.0),
        ("text_by", 1.0),
        ("text_can", 1.0),
        ("text_damaged", 1.0),
        ("text_defender", 1.0),
        ("text_enemies", 1.0),
        ("text_goat", 1.0),
        ("text_gruff", 1.0),
        ("text_hand", 1.0),
        ("text_i", 1.0),
        ("text_on", 1.0),
        ("text_reveal", 1.0),
        ("text_t", 1.0),
        ("text_to", 1.0),
        ("text_with", 1.0),
        ("text_your", 1.0),
    ];
    assert_eq!(
        nz,
        want.iter()
            .map(|(n, v)| ((*n).to_string(), *v))
            .collect::<Vec<_>>(),
        "from:enemy → any must not change net features"
    );
}

#[test]
fn prevent_damage_from_enemy_does_not_block_ally_defender() {
    let mut db = load_sets();
    db.add_json(
        r#"{"id":"from-enemy-goat","name":"From Enemy Goat","kind":"unit","cost":1,"power":1,"health":1,"alignment":"neutral","text":"x",
         "abilities":[{"static":{"mod":"preventDamage","from":"enemy","filter":{"hasTrait":"defender"}},"printed":"x"}]}"#,
    )
    .unwrap();
    db.finish();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "gargoyle");
    st.board[0][0][0].as_mut().unwrap().traits.defender = true;
    let h = into_hand(&mut st, 0, cid(&db, "from-enemy-goat"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(h, 0, 1)], &[]);
    assert!(
        st.board[0][0][1].is_none(),
        "from:enemy must not ignore 1 from an allied Defender"
    );
}

/// Item 11: abilities removed → "without abilities" (+3); granted keyword on a
/// printed-blank character is still an ability (no +3).
#[test]
fn old_womans_shoe_stripped_character_gets_plus_3() {
    let db = load_sets();
    assert!(db.loc_id("loc-the-old-womans-shoe").is_ok());
    assert_supported(&db, "holy-water");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-old-womans-shoe");
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    assert_eq!(power(&db, &st, 0, 0, 0), 2, "First Strike is an ability");
    st.players[0].mana = 10;
    let hw = into_hand(&mut st, 0, cid(&db, "holy-water"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(hw, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    assert!(unit(&st, 0, 0, 0).muted, "Holy Water removes abilities");
    assert_eq!(
        power(&db, &st, 0, 0, 0),
        5,
        "stripped Musketeer counts as without abilities: 2+3"
    );
}

#[test]
fn old_womans_shoe_granted_keyword_is_an_ability() {
    let db = load_sets();
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-old-womans-shoe");
    put_named(&db, &mut st, 0, 0, 0, "huck-finn");
    assert_eq!(power(&db, &st, 0, 0, 0), 6, "no printed abilities: +3");
    st.board[0][0][0].as_mut().unwrap().traits.defender = true;
    assert_eq!(
        power(&db, &st, 0, 0, 0),
        3,
        "granted Defender is an ability: no +3"
    );
}

/// Item 12: Nostradamus' Call moves both decks to their owners' graveyards as
/// destroyed cards (not discarded).
#[test]
fn nostradamus_call_decks_go_to_owners_graveyards() {
    let db = load_sets();
    assert!(db.loc_id("loc-nostradamus-call").is_ok());
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-nostradamus-call");
    st.round = 5;
    for l in 0..LOCATIONS {
        st.locations[l].revealed = true;
    }
    let n0 = st.players[0].deck.len();
    let n1 = st.players[1].deck.len();
    assert!(n0 > 0 && n1 > 0);
    let deck0 = st.players[0].deck.clone();
    let deck1 = st.players[1].deck.clone();
    stun_blockers(&db, &mut st);
    let gy0 = st.players[0].graveyard.len();
    let gy1 = st.players[1].graveyard.len();
    fight(&db, &mut st);
    assert_eq!(st.round, 6);
    assert!(st.players[0].deck.is_empty());
    assert!(st.players[1].deck.is_empty());
    assert_eq!(
        st.players[0].graveyard.len(),
        gy0 + n0,
        "P0 deck cards are in P0 GY"
    );
    assert_eq!(
        st.players[1].graveyard.len(),
        gy1 + n1,
        "P1 deck cards are in P1 GY"
    );
    for c in deck0 {
        assert!(st.players[0].graveyard.contains(&c));
    }
    for c in deck1 {
        assert!(st.players[1].graveyard.contains(&c));
    }
}

#[test]
fn nostradamus_call_does_not_fire_on_discard() {
    let db = load_sets();
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-nostradamus-call");
    st.round = 5;
    for l in 0..LOCATIONS {
        st.locations[l].revealed = true;
    }
    let aladdin = cid(&db, "aladdin");
    st.players[0].deck.clear();
    st.players[0].deck.push(aladdin);
    st.players[1].deck.clear();
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert_eq!(count_named(&db, &st, 0, "aladdin"), 0, "discarded-summon did not fire");
    assert!(
        st.players[0].graveyard.contains(&aladdin),
        "Aladdin still sits in GY as destroyed"
    );
}

#[test]
fn nostradamus_call_gy_is_summonable() {
    let db = load_sets();
    assert_supported(&db, "dr-frank");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-nostradamus-call");
    st.round = 5;
    for l in 0..LOCATIONS {
        st.locations[l].revealed = true;
    }
    put_named(&db, &mut st, 0, 0, 0, "dr-frank");
    let musk = cid(&db, "musketeer");
    st.players[0].deck.clear();
    st.players[0].deck.push(musk);
    st.players[1].deck.clear();
    stun_blockers(&db, &mut st);
    fight(&db, &mut st);
    assert!(
        st.players[0].graveyard.contains(&musk),
        "destroyed deck card is in GY before the next combat"
    );
    fight(&db, &mut st);
    assert_eq!(
        count_named(&db, &st, 0, "musketeer"),
        1,
        "Dr. Frank summons the destroyed-deck Musketeer from GY"
    );
}

/// Item 13: Reflecting Pool / Cloning Lab copies get no Royal Rose Garden bonus.
#[test]
fn rose_garden_does_not_buff_reflecting_pool_copy() {
    let db = load_sets();
    assert!(db.loc_id("loc-reflecting-pool").is_ok());
    assert!(db.loc_id("loc-royal-rose-garden").is_ok());
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-reflecting-pool");
    loc(&db, &mut st, 1, "loc-royal-rose-garden");
    loc(&db, &mut st, 2, "loc-the-well");
    for p in 0..2 {
        for s in 0..SPACES {
            put_named(&db, &mut st, p, 2, s, "paul-bunyan");
        }
    }
    st.players[0].mana = 10;
    let mouse = into_hand(&mut st, 0, cid(&db, "mouse"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(mouse, 0, 0)], &[]);
    let copy = (0..SPACES).find_map(|s| st.board[0][1][s].as_ref());
    let copy = copy.expect("Pool copy lands at Rose Garden (loc 2 is full)");
    assert_eq!(copy.card, cid(&db, "mouse"));
    assert_eq!(copy.power, 1, "Pool copy gets no Garden +2");
    assert_eq!(copy.health, 1);
}

#[test]
fn rose_garden_buffs_other_summons() {
    let db = load_sets();
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-royal-rose-garden");
    st.players[0].mana = 10;
    st.players[0].graveyard.push(cid(&db, "musketeer"));
    st.gy_delta[0].push((0, 0));
    st.gy_muted[0].push(false);
    let alive = into_hand(&mut st, 0, cid(&db, "its-alive"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_spell(alive, vec![])], &[]);
    let musk = cid(&db, "musketeer");
    let found = (0..SPACES).find_map(|s| {
        st.board[0][0][s]
            .as_ref()
            .filter(|u| u.card == musk)
            .map(|u| (u.power, u.health))
    });
    assert_eq!(found, Some((4, 3)), "It's Alive summon still gets +2/+2");
}

/// Item 14: Human Cannon destroys first (On Death included), then deals the
/// Power the character had.
#[test]
fn human_cannon_snapshot_power_after_destroy() {
    let db = load_sets();
    assert!(db.loc_id("loc-human-cannon").is_ok());
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-human-cannon");
    st.players[0].mana = 10;
    let roo = into_hand(&mut st, 0, cid(&db, "roo"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(roo, 0, 0)], &[]);
    assert!(st.board[0][0][0].is_none());
    assert_eq!(hp(&st, 1, 0), 18, "Roo's 2 Power still hits after it is gone");
}

#[test]
fn human_cannon_on_death_runs_before_damage() {
    let db = load_sets();
    assert_supported(&db, "baby-bear");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-human-cannon");
    st.players[0].mana = 10;
    let baby = into_hand(&mut st, 0, cid(&db, "baby-bear"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(baby, 0, 0)], &[]);
    assert!(
        st.players[0].hand.iter().any(|h| h.card == cid(&db, "papa-bear")),
        "On Death adds Papa Bear"
    );
    assert_eq!(hp(&st, 1, 0), 19, "then 1 damage from the Power Baby Bear had");
}

/// A character standing at Human Cannon keeps its own printed effect order.
/// `run()` must not hoist every Destroy just because `ctx.loc` is the Cannon.
#[test]
fn human_cannon_does_not_reorder_a_characters_effect_list() {
    let mut db = load_sets();
    db.add_json(
        r#"{"id":"cannon-bystander","name":"Cannon Bystander","kind":"unit","cost":1,"power":1,"health":1,"alignment":"neutral","text":"x",
         "abilities":[{"on":{"event":"death"},"printed":"Deal damage equal to another character here, then destroy it.",
           "do":[
             {"op":"damage","target":{"pick":"all","side":"enemy","of":"barrier","scope":"here"},
               "amount":{"stat":"power","of":{"pick":"all","side":"ally","of":"character","scope":"here","filter":{"other":true}}}},
             {"op":"destroy","target":{"pick":"all","side":"ally","of":"character","scope":"here","filter":{"other":true}}}
           ]}]}"#,
    )
    .unwrap();
    db.finish();
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-human-cannon");
    put_named(&db, &mut st, 0, 0, 0, "cannon-bystander");
    put_named(&db, &mut st, 0, 0, 1, "paul-bunyan"); // 10 Power
    st.board[0][0][1].as_mut().unwrap().traits.stun = true;
    st.players[0].mana = 10;
    let axe = into_hand(&mut st, 0, cid(&db, "axe-throw"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(axe, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    assert!(
        st.board[0][0][1].is_none(),
        "On Death still destroys the other character here"
    );
    assert_eq!(
        hp(&st, 1, 0),
        10,
        "printed order deals the ally's live 10 Power, then destroys; \
         hoisting Destroy would deal 0"
    );
}

/// Net features of Human Cannon are op-flags, independent of do-list order.
#[test]
fn human_cannon_location_features_unchanged_by_do_order() {
    let db = load_sets();
    let layout = FeatureLayout::from_db(&db);
    let lid = db.loc_id("loc-human-cannon").unwrap();
    let feat = location_features(&db, lid);
    let nz = nonzero_features(&layout.loc_names, &feat);
    // Pinned before moving Destroy in front of Damage in the JSON `do` list.
    // Ops are independent flags, so order must not change the net vector.
    let want: &[(&str, f32)] = &[
        ("trig_played", 1.0),
        ("op_damage", 1.0),
        ("op_destroy", 1.0),
        ("tgt_enemy", 1.0),
        ("tgt_here", 1.0),
        ("tgt_all", 1.0),
        ("amt_stat", 1.0),
        ("text_a", 1.0),
        ("text_and", 1.0),
        ("text_barrier", 1.0),
        ("text_character", 1.0),
        ("text_damage", 1.0),
        ("text_deal", 1.0),
        ("text_destroy", 1.0),
        ("text_equal", 1.0),
        ("text_here", 1.0),
        ("text_it", 1.0),
        ("text_its", 1.0),
        ("text_opponent", 1.0),
        ("text_play", 1.0),
        ("text_power", 1.0),
        ("text_s", 1.0),
        ("text_the", 1.0),
        ("text_to", 1.0),
        ("text_when", 1.0),
        ("text_you", 1.0),
    ];
    assert_eq!(
        nz,
        want.iter()
            .map(|(n, v)| ((*n).to_string(), *v))
            .collect::<Vec<_>>(),
        "Human Cannon net features must not change with do-list order"
    );
}

/// Item 15: Mirror Dimension does not repeat On Reveal if the character left
/// play during that On Reveal. Already gated by find_uid on the extras loop.
#[test]
fn mirror_dimension_no_repeat_if_left_during_reveal() {
    let db = load_sets();
    assert!(db.loc_id("loc-mirror-dimension").is_ok());
    assert_supported(&db, "white-queen");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-mirror-dimension");
    st.players[0].mana = 10;
    let q = into_hand(&mut st, 0, cid(&db, "white-queen"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            q,
            0,
            0,
            vec![Target::Char { p: 0, l: 0, s: 0 }],
        )],
        &[],
    );
    assert_eq!(
        st.players[0]
            .hand
            .iter()
            .filter(|h| h.card == cid(&db, "white-queen"))
            .count(),
        1,
        "self-return once; a second On Reveal would still find no body"
    );
    assert!(st.board[0][0][0].is_none());
}

/// Item 16: Rebirth counts as entering play for entersPlay listeners.
#[test]
fn rebirth_counts_as_entering_play_courtyard() {
    let db = load_sets();
    assert!(db.loc_id("loc-camelot-courtyard").is_ok());
    assert_supported(&db, "dr-frank");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-camelot-courtyard");
    put_named(&db, &mut st, 0, 0, 0, "dr-frank");
    put_named(&db, &mut st, 1, 0, 0, "roo");
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_some(), "Frank reborn");
    assert_eq!(
        unit(&st, 0, 0, 0).power,
        3,
        "Courtyard +1 on the Rebirth enter (put_named skipped the first)"
    );
    assert!(!unit(&st, 0, 0, 0).traits.rebirth, "Rebirth is spent");
}

#[test]
fn rebirth_counts_as_entering_play_gargoyle() {
    let db = load_sets();
    assert_supported(&db, "gargoyle");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "gargoyle");
    put_named(&db, &mut st, 0, 0, 1, "dr-frank");
    put_named(&db, &mut st, 1, 0, 1, "paul-bunyan");
    fight(&db, &mut st);
    assert!(
        st.board[0][0][1].is_none(),
        "Gargoyle's 1 on the Rebirth enter kills the 1-health body"
    );
}

#[test]
fn rebirth_gallows_gargoyle_does_not_loop() {
    let db = load_sets();
    assert!(db.loc_id("loc-the-gallows").is_ok());
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-the-gallows");
    put_named(&db, &mut st, 0, 0, 0, "gargoyle");
    put_named(&db, &mut st, 0, 0, 1, "dr-frank");
    put_named(&db, &mut st, 1, 0, 1, "paul-bunyan");
    fight(&db, &mut st);
    assert!(
        st.triggers.remaining > 0,
        "Rebirth is spent; no endless Gargoyle/Gallows loop"
    );
}

/// Item 17: Nottingham Battlements Snipe adds (Snipe 1 becomes 3).
#[test]
fn nottingham_snipe_adds() {
    let db = load_sets();
    assert!(db.loc_id("loc-nottingham-battlements").is_ok());
    assert_supported(&db, "guy-of-gisborne");
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-nottingham-battlements");
    st.players[0].mana = 10;
    let guy = into_hand(&mut st, 0, cid(&db, "guy-of-gisborne"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(guy, 0, 0)], &[]);
    assert_eq!(
        traits(&db, &st, 0, 0, 0).snipe,
        Some(3),
        "printed Snipe 1 + Battlements 2 = 3, not max(1,2)=2"
    );
}

#[test]
fn nottingham_snipe_on_plain_character_is_2() {
    let db = load_sets();
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-nottingham-battlements");
    st.players[0].mana = 10;
    let mouse = into_hand(&mut st, 0, cid(&db, "mouse"));
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(mouse, 0, 0)], &[]);
    assert_eq!(traits(&db, &st, 0, 0, 0).snipe, Some(2));
}

/// Permanent `grant` with snipe adds for every such grant, not only Battlements.
/// Catalog users: loc-nottingham-battlements (`traits.snipe: 2`); loc-enchanted-forest
/// (`randomOf` includes `"snipe"` with `amongMissing`, so it never stacks).
#[test]
fn permanent_snipe_grant_adds_outside_nottingham() {
    let mut db = load_sets();
    db.add_json(
        r#"{"id":"grant-snipe-1","name":"Grant Snipe","kind":"spell","cost":0,"alignment":"neutral","text":"x",
         "spell":{"printed":"x","do":[{"op":"grant","target":{"pick":"chosen","side":"any","of":"character","scope":"everywhere"},"traits":{"snipe":1}}]}}"#,
    )
    .unwrap();
    db.finish();
    assert_supported(&db, "guy-of-gisborne");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "guy-of-gisborne"); // printed Snipe 1
    let g = into_hand(&mut st, 0, cid(&db, "grant-snipe-1"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(g, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    assert_eq!(
        traits(&db, &st, 0, 0, 0).snipe,
        Some(2),
        "any permanent grant with snipe adds: 1+1=2, not max(1,1)=1"
    );
}

/// Enchanted Forest only grants a missing keyword, so Snipe 1 stays 1.
#[test]
fn enchanted_forest_does_not_add_snipe_when_already_present() {
    let db = load_sets();
    assert_supported(&db, "guy-of-gisborne");
    for seed in 1u64..41 {
        let mut st = board(&db);
        loc(&db, &mut st, 0, "loc-enchanted-forest");
        st.rng = kestrel_engine::rng::Rng::new(seed);
        st.players[0].mana = 10;
        let guy = into_hand(&mut st, 0, cid(&db, "guy-of-gisborne"));
        stun_blockers(&db, &mut st);
        resolve(&db, &mut st, &[play_unit(guy, 0, 0)], &[]);
        assert_eq!(
            traits(&db, &st, 0, 0, 0).snipe,
            Some(1),
            "seed {seed}: Forest amongMissing must not stack Snipe"
        );
    }
}

/// Item 18: a face-down Jabberwock pull counts as a card that moved this round.
#[test]
fn moriarty_counts_face_down_jabberwock_pull() {
    let db = load_sets();
    assert_supported(&db, "moriarty");
    assert_supported(&db, "jabberwock");
    let mut st = board(&db);
    st.priority = 0;
    put_named(&db, &mut st, 0, 1, 0, "moriarty");
    st.players[0].mana = 10;
    st.players[0].max_mana = 10;
    st.players[1].mana = 10;
    let jab = into_hand(&mut st, 0, cid(&db, "jabberwock"));
    let bunyan = into_hand(&mut st, 1, cid(&db, "paul-bunyan"));
    for s in 0..SPACES {
        if st.board[1][1][s].is_none() {
            put_named(&db, &mut st, 1, 1, s, "paul-bunyan");
        }
        st.board[1][1][s].as_mut().unwrap().traits.stun = true;
    }
    resolve(
        &db,
        &mut st,
        &[play_unit(jab, 0, 0)],
        &[play_unit(bunyan, 2, 0)],
    );
    assert_eq!(
        st.board[0][0][0].as_ref().map(|u| u.card),
        Some(cid(&db, "jabberwock")),
        "Jabberwock entered"
    );
    let pulled = (0..SPACES).any(|s| {
        st.board[1][0][s]
            .as_ref()
            .is_some_and(|u| u.card == cid(&db, "paul-bunyan"))
    });
    assert!(pulled, "face-down Bunyan was pulled to Jabberwock's location");
    assert_eq!(
        power(&db, &st, 0, 1, 0),
        4,
        "face-down pull is a card that moved this round (A49)"
    );
}

fn stun_at(st: &mut State, p: usize, l: usize, s: usize) {
    if let Some(u) = st.board[p][l][s].as_mut() {
        u.traits.stun = true;
    }
}

fn set_loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    st.locations[l].ruined = false;
}

/// Item 19: occupied En Passant dest — ally stays, still deals Power from
/// where it stands. [A16] [game data 0.9.1; owner 2026-12-31]
#[test]
fn en_passant_occupied_dest_still_damages_from_standing() {
    let db = load_sets();
    assert_supported(&db, "en-passant");
    let mut st = board(&db);
    put_named(&db, &mut st, 1, 0, 1, "three-not-so-little-pigs");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    put_named(&db, &mut st, 0, 0, 0, "paul-bunyan");
    put_named(&db, &mut st, 0, 0, 1, "paul-bunyan");
    stun_at(&mut st, 1, 0, 1);
    stun_at(&mut st, 1, 0, 0);
    stun_at(&mut st, 0, 0, 0);
    stun_at(&mut st, 0, 0, 1);
    st.players[1].mana = 10;
    st.priority = 1;
    let ep = into_hand(&mut st, 1, cid(&db, "en-passant"));
    let spell = play_spell(
        ep,
        vec![
            Target::Char { p: 1, l: 0, s: 1 },
            Target::Space { l: 0, s: 0 },
        ],
    );
    let (_, steps) = game::resolve_round_steps(&db, &mut st, [&vec![], &vec![spell]]);
    let after = &steps
        .iter()
        .find(|s| s.label.contains("En Passant"))
        .expect("En Passant step")
        .state;
    assert_eq!(
        after.board[1][0][1].as_ref().map(|u| u.card),
        Some(cid(&db, "three-not-so-little-pigs")),
        "Pigs stayed; dest was occupied"
    );
    assert_eq!(
        after.board[1][0][0].as_ref().map(|u| u.card),
        Some(cid(&db, "musketeer")),
        "occupant of dest unharmed"
    );
    assert_eq!(
        after.board[0][0][0].as_ref().map(|u| u.damage),
        Some(0),
        "enemy across the dest took no spell damage"
    );
    assert_eq!(
        after.board[0][0][1].as_ref().map(|u| u.damage),
        Some(3),
        "enemy across from where Pigs stand took their Power"
    );
}

/// Face-down occupant of dest is occupied too: Jabberwock pulls a planned
/// mouse onto dest before En Passant, still face-down.
#[test]
fn en_passant_face_down_dest_still_damages_from_standing() {
    let db = load_sets();
    let mut st = board(&db);
    st.priority = 0;
    put_named(&db, &mut st, 0, 0, 1, "paul-bunyan");
    put_named(&db, &mut st, 1, 0, 1, "three-not-so-little-pigs");
    put_named(&db, &mut st, 1, 0, 2, "paul-bunyan");
    stun_at(&mut st, 0, 0, 0);
    stun_at(&mut st, 0, 0, 1);
    stun_at(&mut st, 1, 0, 1);
    stun_at(&mut st, 1, 0, 2);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let jab = into_hand(&mut st, 0, cid(&db, "jabberwock"));
    let mouse = into_hand(&mut st, 1, cid(&db, "mouse"));
    let ep = into_hand(&mut st, 1, cid(&db, "en-passant"));
    let spell = play_spell(
        ep,
        vec![
            Target::Char { p: 1, l: 0, s: 1 },
            Target::Space { l: 0, s: 0 },
        ],
    );
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [
            &vec![play_unit(jab, 0, 0)],
            &vec![spell, play_unit(mouse, 2, 0)],
        ],
    );
    let after = &steps
        .iter()
        .find(|s| s.label.contains("En Passant"))
        .expect("En Passant step")
        .state;
    assert_eq!(
        after.board[1][0][1].as_ref().map(|u| u.card),
        Some(cid(&db, "three-not-so-little-pigs")),
        "Pigs stayed; dest was face-down occupied"
    );
    assert!(
        after.face_down[1][0][0]
            || after.board[1][0][0]
                .as_ref()
                .is_some_and(|u| u.card == cid(&db, "mouse")),
        "dest held the pulled mouse (face-down or just revealed)"
    );
    assert_eq!(
        after.board[0][0][1].as_ref().map(|u| u.damage),
        Some(3),
        "enemy across from standing Pigs took their Power"
    );
}

/// Ally already gone: En Passant does nothing.
#[test]
fn en_passant_gone_ally_does_nothing() {
    let db = load_sets();
    let mut st = board(&db);
    st.priority = 0;
    put_named(&db, &mut st, 1, 0, 1, "three-not-so-little-pigs");
    put_named(&db, &mut st, 0, 0, 1, "paul-bunyan");
    stun_at(&mut st, 1, 0, 1);
    stun_at(&mut st, 0, 0, 1);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let axe = into_hand(&mut st, 0, cid(&db, "axe-throw"));
    let ep = into_hand(&mut st, 1, cid(&db, "en-passant"));
    let kill = play_spell(axe, vec![Target::Char { p: 1, l: 0, s: 1 }]);
    let spell = play_spell(
        ep,
        vec![
            Target::Char { p: 1, l: 0, s: 1 },
            Target::Space { l: 0, s: 0 },
        ],
    );
    let (_, steps) = game::resolve_round_steps(&db, &mut st, [&vec![kill], &vec![spell]]);
    let after = &steps
        .iter()
        .find(|s| s.label.contains("En Passant"))
        .expect("En Passant step")
        .state;
    assert!(
        after.board[1][0][1].is_none(),
        "Pigs already destroyed"
    );
    assert_eq!(
        after.board[0][0][1].as_ref().map(|u| u.damage),
        Some(0),
        "no damage when the ally is gone"
    );
}

/// Item 20: Twister Toss may swap with a face-down planned ally. The partner
/// stays face-down, slides, and reveals there. [A38]
/// [game data 0.9.1; owner 2026-12-31]
#[test]
fn twister_toss_swaps_with_face_down_planned_ally() {
    let db = load_sets();
    assert_supported(&db, "twister-toss");
    let mut st = board(&db);
    st.priority = 1;
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    stun_at(&mut st, 1, 0, 0);
    st.players[1].mana = 10;
    let toss = into_hand(&mut st, 1, cid(&db, "twister-toss"));
    let mouse = into_hand(&mut st, 1, cid(&db, "mouse"));
    let spell = play_spell(
        toss,
        vec![
            Target::Char { p: 1, l: 0, s: 0 },
            Target::Space { l: 2, s: 0 },
        ],
    );
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![], &vec![spell, play_unit(mouse, 2, 0)]],
    );
    let after_toss = &steps
        .iter()
        .find(|s| s.label.contains("Twister Toss"))
        .expect("Twister Toss step")
        .state;
    assert_eq!(
        after_toss.board[1][2][0].as_ref().map(|u| u.card),
        Some(cid(&db, "musketeer")),
        "musketeer swapped onto the planned dest"
    );
    assert!(
        after_toss.face_down[1][0][0],
        "mouse stayed face-down and slid to the musketeer's old space"
    );
    assert!(!after_toss.face_down[1][2][0], "dest face-down mark lifted");
    let after = steps.last().map(|s| &s.state).unwrap_or(&st);
    assert_eq!(
        after.board[1][0][0].as_ref().map(|u| u.card),
        Some(cid(&db, "mouse")),
        "mouse revealed at the space it was swapped to"
    );
}

/// "Played here" (batch A item 1) still uses the planned location, not the
/// reveal-after-swap location.
#[test]
fn twister_toss_face_down_played_here_is_planned_location() {
    let db = load_sets();
    assert_supported(&db, "watson");
    let mut st = board(&db);
    st.priority = 1;
    put_named(&db, &mut st, 0, 2, 0, "watson");
    put_named(&db, &mut st, 0, 0, 0, "watson");
    put_named(&db, &mut st, 1, 0, 1, "musketeer");
    stun_at(&mut st, 0, 2, 0);
    stun_at(&mut st, 0, 0, 0);
    stun_at(&mut st, 1, 0, 1);
    st.players[1].mana = 10;
    let toss = into_hand(&mut st, 1, cid(&db, "twister-toss"));
    let mouse = into_hand(&mut st, 1, cid(&db, "mouse"));
    let hand0 = st.players[0].hand.len();
    resolve(
        &db,
        &mut st,
        &[],
        &[
            play_spell(
                toss,
                vec![
                    Target::Char { p: 1, l: 0, s: 1 },
                    Target::Space { l: 2, s: 0 },
                ],
            ),
            play_unit(mouse, 2, 0),
        ],
    );
    assert_eq!(
        st.board[1][0][1].as_ref().map(|u| u.card),
        Some(cid(&db, "mouse")),
        "mouse revealed where the musketeer was, not where it was planned"
    );
    // Round-2 draw always +1. Watson at loc 2 must NOT draw (enemy planned
    // there). Watson at loc 0 MUST draw (enemy was not planned there).
    assert_eq!(
        st.players[0].hand.len(),
        hand0 + 1 + 1,
        "Watson loc 0 draws; Watson loc 2 does not (planned-here snapshot)"
    );
}

/// Bot/UI dest lists are legal_plays: own spaces, including a dest this plan
/// later occupies. No opponent information.
#[test]
fn twister_toss_legal_dests_are_own_cards_only() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    st.players[1].mana = 10;
    let toss = into_hand(&mut st, 1, cid(&db, "twister-toss"));
    let mouse = into_hand(&mut st, 1, cid(&db, "mouse"));
    let spell = play_spell(
        toss,
        vec![
            Target::Char { p: 1, l: 0, s: 0 },
            Target::Space { l: 2, s: 0 },
        ],
    );
    let mut ps = PlanState::new(&st, 1);
    assert!(
        plan::legal_plays(&st, &db, 1, &ps)
            .iter()
            .any(|p| p == &spell),
        "Twister Toss dest loc 2 is offered from own board"
    );
    ps.apply(&st, &db, 1, &spell);
    let legal = plan::legal_plays(&st, &db, 1, &ps);
    assert!(
        legal
            .iter()
            .any(|p| matches!(p, Play::Unit { hand, l: 2, s: 0, .. } if *hand == mouse)),
        "later own unit on that dest is legal (known own face-down partner)"
    );
}

/// Other effects still cannot land on or target a face-down card.
#[test]
fn flying_monkey_does_not_move_onto_face_down() {
    let db = load_sets();
    assert_supported(&db, "flying-monkey");
    let mut st = board(&db);
    st.priority = 0;
    put_named(&db, &mut st, 1, 1, 0, "musketeer");
    put_named(&db, &mut st, 1, 0, 1, "paul-bunyan");
    put_named(&db, &mut st, 1, 0, 2, "paul-bunyan");
    stun_at(&mut st, 1, 1, 0);
    stun_at(&mut st, 1, 0, 1);
    stun_at(&mut st, 1, 0, 2);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let monkey = into_hand(&mut st, 0, cid(&db, "flying-monkey"));
    let mouse = into_hand(&mut st, 1, cid(&db, "mouse"));
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            monkey,
            0,
            0,
            vec![Target::Char { p: 1, l: 1, s: 0 }],
        )],
        &[play_unit(mouse, 0, 0)],
    );
    assert_eq!(
        st.board[1][1][0].as_ref().map(|u| u.card),
        Some(cid(&db, "musketeer")),
        "Flying Monkey does not move onto the face-down dest"
    );
}

/// Axe Throw targeting a space that is only face-down finds no character.
#[test]
fn axe_throw_does_not_target_face_down() {
    let db = load_sets();
    let mut st = board(&db);
    st.priority = 0;
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let axe = into_hand(&mut st, 0, cid(&db, "axe-throw"));
    let mouse = into_hand(&mut st, 1, cid(&db, "mouse"));
    resolve(
        &db,
        &mut st,
        &[play_spell(axe, vec![Target::Char { p: 1, l: 2, s: 0 }])],
        &[play_unit(mouse, 2, 0)],
    );
    assert_eq!(
        st.board[1][2][0].as_ref().map(|u| u.card),
        Some(cid(&db, "mouse")),
        "face-down mouse was not a legal Axe Throw target"
    );
    assert_eq!(
        st.board[1][2][0].as_ref().map(|u| u.damage),
        Some(0)
    );
}

/// Item 21: Holy Water strips own abilities and keywords granted so far.
/// [A33] [game data 0.9.1; owner 2026-12-31]
#[test]
fn holy_water_strips_own_and_granted_so_far() {
    let db = load_sets();
    assert_supported(&db, "holy-water");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.traits.defender = true;
    }
    let hw = into_hand(&mut st, 0, cid(&db, "holy-water"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(hw, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    assert!(unit(&st, 0, 0, 0).muted);
    assert!(!traits(&db, &st, 0, 0, 0).first_strike, "printed First Strike gone");
    assert!(!traits(&db, &st, 0, 0, 0).defender, "granted-so-far Defender gone");
}

/// Ongoing location keywords still apply after Holy Water.
#[test]
fn holy_water_keeps_ongoing_location_keywords() {
    let db = load_sets();
    let mut st = board(&db);
    set_loc(&db, &mut st, 0, "loc-stomping-grounds");
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    let hw = into_hand(&mut st, 0, cid(&db, "holy-water"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(hw, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    assert!(unit(&st, 0, 0, 0).muted);
    assert!(!traits(&db, &st, 0, 0, 0).first_strike);
    assert!(
        traits(&db, &st, 0, 0, 0).trample,
        "Stomping Grounds Trample is an ongoing location effect"
    );
}

/// Keywords granted after Holy Water / Prince Charming work.
#[test]
fn holy_water_and_prince_charming_later_grants_work() {
    let db = load_sets();
    assert_supported(&db, "defense-matrix");
    assert_supported(&db, "prince-charming");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    let hw = into_hand(&mut st, 0, cid(&db, "holy-water"));
    let dm = into_hand(&mut st, 0, cid(&db, "defense-matrix"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[
            play_spell(hw, vec![Target::Char { p: 0, l: 0, s: 0 }]),
            play_spell(dm, vec![Target::Char { p: 0, l: 0, s: 0 }]),
        ],
        &[],
    );
    assert!(unit(&st, 0, 0, 0).muted);
    assert!(
        traits(&db, &st, 0, 0, 0).shield,
        "Shield granted after Holy Water applies"
    );

    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 1, 0, "musketeer");
    stun_at(&mut st, 0, 1, 0);
    let prince = into_hand(&mut st, 0, cid(&db, "prince-charming"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_unit_t(
            prince,
            0,
            0,
            vec![Target::Char { p: 0, l: 1, s: 0 }],
        )],
        &[],
    );
    assert!(unit(&st, 0, 1, 0).muted);
    st.players[0].mana = 10;
    for s in 0..SPACES {
        stun_at(&mut st, 1, 1, s);
    }
    let dm2 = into_hand(&mut st, 0, cid(&db, "defense-matrix"));
    resolve(
        &db,
        &mut st,
        &[play_spell(dm2, vec![Target::Char { p: 0, l: 1, s: 0 }])],
        &[],
    );
    assert!(
        traits(&db, &st, 0, 1, 0).shield,
        "Shield granted after Prince Charming applies"
    );
}

fn db_with_later_grants() -> CardDb {
    let mut db = load_sets();
    db.add_json(
        r#"[
          {"id":"grant-move","name":"Grant Move","kind":"spell","cost":0,"alignment":"neutral","text":"x",
           "spell":{"printed":"x","do":[{"op":"grant","target":{"pick":"chosen","side":"any","of":"character","scope":"everywhere"},"traits":{"movable":true}}]}},
          {"id":"grant-rebirth","name":"Grant Rebirth","kind":"spell","cost":0,"alignment":"neutral","text":"x",
           "spell":{"printed":"x","do":[{"op":"grant","target":{"pick":"chosen","side":"any","of":"character","scope":"everywhere"},"traits":{"rebirth":true}}]}}
        ]"#,
    )
    .unwrap();
    db.finish();
    db
}

fn holy_water_then_shield(db: &CardDb, st: &mut State, l: usize, s: usize) {
    st.players[0].mana = 10;
    put_named(db, st, 0, l, s, "musketeer");
    let hw = into_hand(st, 0, cid(db, "holy-water"));
    let dm = into_hand(st, 0, cid(db, "defense-matrix"));
    stun_blockers(db, st);
    resolve(
        db,
        st,
        &[
            play_spell(hw, vec![Target::Char { p: 0, l: l as u8, s: s as u8 }]),
            play_spell(dm, vec![Target::Char { p: 0, l: l as u8, s: s as u8 }]),
        ],
        &[],
    );
    assert!(unit(st, 0, l, s).muted);
    assert!(traits(db, st, 0, l, s).shield, "Shield granted after Holy Water");
    assert!(!traits(db, st, 0, l, s).first_strike);
}

/// A muted character keeps keywords granted after Holy Water when it Moves.
#[test]
fn muted_keeps_later_keywords_on_planned_move() {
    let db = db_with_later_grants();
    let mut st = board(&db);
    set_loc(&db, &mut st, 1, "loc-the-well");
    holy_water_then_shield(&db, &mut st, 0, 0);
    let uid = unit(&st, 0, 0, 0).uid;
    st.players[0].mana = 10;
    let mv = into_hand(&mut st, 0, cid(&db, "grant-move"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(mv, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    assert!(traits(&db, &st, 0, 0, 0).movable);
    st.players[0].mana = 10;
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Move { unit: uid, l: 1, s: 0 }], &[]);
    assert_eq!(unit(&st, 0, 1, 0).uid, uid);
    assert!(unit(&st, 0, 1, 0).muted);
    assert!(
        traits(&db, &st, 0, 1, 0).shield,
        "Shield granted after mute must survive a planned Move"
    );
    assert!(!traits(&db, &st, 0, 1, 0).first_strike);
}

/// Twister Toss swap must not strip keywords granted after mute.
#[test]
fn muted_keeps_later_keywords_on_twister_toss() {
    let db = load_sets();
    let mut st = board(&db);
    set_loc(&db, &mut st, 1, "loc-the-well");
    holy_water_then_shield(&db, &mut st, 0, 0);
    put_named(&db, &mut st, 0, 1, 0, "mouse");
    st.players[0].mana = 10;
    let toss = into_hand(&mut st, 0, cid(&db, "twister-toss"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            toss,
            vec![Target::Char { p: 0, l: 0, s: 0 }, Target::Space { l: 1, s: 0 }],
        )],
        &[],
    );
    assert_eq!(unit(&st, 0, 1, 0).card, cid(&db, "musketeer"));
    assert!(unit(&st, 0, 1, 0).muted);
    assert!(
        traits(&db, &st, 0, 1, 0).shield,
        "Shield granted after mute must survive Twister Toss"
    );
}

/// Rebirth granted after mute stays until it is actually used.
#[test]
fn muted_keeps_rebirth_granted_later() {
    let db = db_with_later_grants();
    let mut st = board(&db);
    set_loc(&db, &mut st, 1, "loc-the-well");
    holy_water_then_shield(&db, &mut st, 0, 0);
    let uid = unit(&st, 0, 0, 0).uid;
    st.players[0].mana = 10;
    let rb = into_hand(&mut st, 0, cid(&db, "grant-rebirth"));
    let mv = into_hand(&mut st, 0, cid(&db, "grant-move"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[
            play_spell(rb, vec![Target::Char { p: 0, l: 0, s: 0 }]),
            play_spell(mv, vec![Target::Char { p: 0, l: 0, s: 0 }]),
        ],
        &[],
    );
    assert!(traits(&db, &st, 0, 0, 0).rebirth);
    st.players[0].mana = 10;
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Move { unit: uid, l: 1, s: 0 }], &[]);
    assert!(
        traits(&db, &st, 0, 1, 0).rebirth,
        "Rebirth granted after mute survives Move"
    );
    assert!(traits(&db, &st, 0, 1, 0).shield);
}

/// A muted card replayed from hand still has no printed keywords.
#[test]
fn muted_replay_from_hand_has_no_printed_keywords() {
    let db = load_sets();
    assert_supported(&db, "stroke-of-midnight");
    let mut st = board(&db);
    holy_water_then_shield(&db, &mut st, 0, 0);
    st.players[0].mana = 10;
    let bounce = into_hand(&mut st, 0, cid(&db, "stroke-of-midnight"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(bounce, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    let musk = cid(&db, "musketeer");
    let bounced = st
        .players[0]
        .hand
        .iter()
        .find(|h| h.card == musk && h.muted)
        .expect("muted musketeer bounced");
    assert!(bounced.muted);
    let hand_uid = bounced.uid;
    st.players[0].mana = 10;
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[play_unit(hand_uid, 0, 0)], &[]);
    assert!(unit(&st, 0, 0, 0).muted);
    assert!(
        !traits(&db, &st, 0, 0, 0).first_strike,
        "printed First Strike stays gone on replay"
    );
    assert!(
        !traits(&db, &st, 0, 0, 0).shield,
        "bounces do not keep a granted Shield"
    );
}

/// Anti-Magic Vault while there: no printed, granted, or ongoing keywords.
#[test]
fn anti_magic_vault_strips_everything_while_there() {
    let db = load_sets();
    let mut st = board(&db);
    set_loc(&db, &mut st, 0, "loc-anti-magic-vault");
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.traits.defender = true;
    }
    assert!(!traits(&db, &st, 0, 0, 0).first_strike);
    assert!(!traits(&db, &st, 0, 0, 0).defender, "granted Defender hidden at Vault");
}

/// Leaving the Vault does not restore lost abilities (Roo's Move).
#[test]
fn anti_magic_vault_leave_does_not_restore() {
    let db = load_sets();
    let mut st = board(&db);
    set_loc(&db, &mut st, 0, "loc-anti-magic-vault");
    set_loc(&db, &mut st, 1, "loc-the-well");
    put_named(&db, &mut st, 0, 0, 0, "roo");
    st.players[0].mana = 10;
    let toss = into_hand(&mut st, 0, cid(&db, "twister-toss"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(
            toss,
            vec![Target::Char { p: 0, l: 0, s: 0 }, Target::Space { l: 1, s: 0 }],
        )],
        &[],
    );
    assert_eq!(unit(&st, 0, 1, 0).card, cid(&db, "roo"));
    assert!(unit(&st, 0, 1, 0).muted, "own abilities: permanent mark");
    assert!(!traits(&db, &st, 0, 1, 0).movable, "Move stays gone");
}

/// A character without own abilities is not marked; it can receive keywords
/// after leaving the Vault.
#[test]
fn anti_magic_vault_blank_character_can_gain_keywords_after_leaving() {
    let db = load_sets();
    let mut st = board(&db);
    set_loc(&db, &mut st, 0, "loc-anti-magic-vault");
    set_loc(&db, &mut st, 1, "loc-the-well");
    put_named(&db, &mut st, 0, 0, 0, "mouse");
    st.players[0].mana = 10;
    let toss = into_hand(&mut st, 0, cid(&db, "twister-toss"));
    let dm = into_hand(&mut st, 0, cid(&db, "defense-matrix"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[
            play_spell(
                toss,
                vec![Target::Char { p: 0, l: 0, s: 0 }, Target::Space { l: 1, s: 0 }],
            ),
            play_spell(dm, vec![Target::Char { p: 0, l: 0, s: 0 }]),
        ],
        &[],
    );
    assert_eq!(unit(&st, 0, 1, 0).card, cid(&db, "mouse"));
    assert!(
        !unit(&st, 0, 1, 0).muted,
        "no own abilities: no permanent Vault mark"
    );
    assert!(
        traits(&db, &st, 0, 1, 0).shield,
        "Defense Matrix after leaving applies"
    );
}

/// Item 22: Temporary cards discard after beforeCombat, so Dr. Frank does
/// not see them in the GY yet. [A40] [game data 0.9.1; owner 2026-12-31]
#[test]
fn temporary_discarded_after_before_combat() {
    let db = load_sets();
    assert_supported(&db, "dr-frank");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "dr-frank");
    let uid = into_hand(&mut st, 0, cid(&db, "musketeer"));
    st.players[0]
        .hand
        .iter_mut()
        .find(|h| h.uid == uid)
        .unwrap()
        .temporary = true;
    stun_blockers(&db, &mut st);
    stun_at(&mut st, 0, 0, 0);
    resolve(&db, &mut st, &[], &[]);
    assert_eq!(
        count_named(&db, &st, 0, "musketeer"),
        0,
        "Temporary musketeer was not in GY during Dr. Frank's beforeCombat"
    );
    assert!(
        st.players[0].graveyard.contains(&cid(&db, "musketeer")),
        "Temporary still discarded before combat (on-discard path)"
    );
}

/// Impundulu-style discard_before_combat still runs before beforeCombat.
#[test]
fn discard_before_combat_still_before_before_combat() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "dr-frank");
    let uid = into_hand(&mut st, 0, cid(&db, "musketeer"));
    let round = st.round;
    st.players[0]
        .hand
        .iter_mut()
        .find(|h| h.uid == uid)
        .unwrap()
        .discard_before_combat = Some(round);
    stun_blockers(&db, &mut st);
    stun_at(&mut st, 0, 0, 0);
    resolve(&db, &mut st, &[], &[]);
    assert_eq!(
        count_named(&db, &st, 0, "musketeer"),
        1,
        "discard_before_combat hits GY before Dr. Frank summons"
    );
}

fn zone_buff(st: &State, p: usize, card: kestrel_engine::db::CardId) -> (i32, i32) {
    let mut pd = 0;
    let mut hd = 0;
    for (i, &c) in st.players[p].deck.iter().enumerate() {
        if c == card {
            let d = st.deck_delta[p].get(i).copied().unwrap_or((0, 0));
            pd += d.0;
            hd += d.1;
        }
    }
    for h in &st.players[p].hand {
        if h.card == card {
            if let Some((_, a, b)) = st.hand_deltas.iter().find(|(u, _, _)| *u == h.uid) {
                pd += *a;
                hd += *b;
            }
        }
    }
    (pd, hd)
}

/// Item 23: a second Davy trigger buffs the same marked character.
#[test]
fn davy_second_trigger_buffs_the_same_card() {
    let db = load_sets();
    assert_supported(&db, "davy-crockett");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "davy-crockett");
    put_named(&db, &mut st, 0, 0, 1, "davy-crockett");
    let mouse = cid(&db, "mouse");
    let musk = cid(&db, "musketeer");
    st.players[0].deck = vec![mouse, musk, cid(&db, "axe-throw"), cid(&db, "mind-palace")];
    st.deck_delta[0] = vec![(0, 0); 4];
    st.deck_muted[0] = vec![false; 4];
    st.known_first_char[0] = None;
    let a1 = into_hand(&mut st, 0, cid(&db, "axe-throw"));
    let a2 = into_hand(&mut st, 0, cid(&db, "axe-throw"));
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[
            play_spell(a1, vec![Target::Char { p: 0, l: 0, s: 0 }]),
            play_spell(a2, vec![Target::Char { p: 0, l: 0, s: 1 }]),
        ],
        &[],
    );
    let m = zone_buff(&st, 0, mouse);
    let k = zone_buff(&st, 0, musk);
    let fours = [m, k].iter().filter(|d| **d == (4, 4)).count();
    let zeros = [m, k].iter().filter(|d| **d == (0, 0)).count();
    assert_eq!(fours, 1, "exactly one character has two Davy buffs: mouse={m:?} musk={k:?}");
    assert_eq!(zeros, 1, "the other character is unbuffed: mouse={m:?} musk={k:?}");
}

/// Item 23: shuffling cards into the deck clears the mark.
#[test]
fn davy_shuffle_into_deck_clears_the_mark() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "davy-crockett");
    st.players[0].deck = vec![
        cid(&db, "mouse"),
        cid(&db, "musketeer"),
        cid(&db, "axe-throw"),
        cid(&db, "mind-palace"),
    ];
    st.deck_delta[0] = vec![(0, 0); 4];
    st.deck_muted[0] = vec![false; 4];
    let axe = into_hand(&mut st, 0, cid(&db, "axe-throw"));
    let asa = into_hand(&mut st, 0, cid(&db, "asanbosam"));
    let _even = into_hand(&mut st, 0, cid(&db, "musketeer"));
    stun_blockers(&db, &mut st);
    put_named(&db, &mut st, 1, 1, 0, "old-macdonald");
    resolve(
        &db,
        &mut st,
        &[
            play_spell(axe, vec![Target::Char { p: 0, l: 0, s: 0 }]),
            play_unit(asa, 2, 0),
        ],
        &[],
    );
    assert!(
        st.known_first_char[0].is_none(),
        "shuffleIntoDeck of Pumpkins clears P0's known first character"
    );
}

/// Item 23: without a mark, a top draw is `rng.below(n)` as today.
#[test]
fn draw_without_mark_rng_matches_today() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].deck = vec![
        cid(&db, "mouse"),
        cid(&db, "musketeer"),
        cid(&db, "axe-throw"),
        cid(&db, "mind-palace"),
    ];
    st.deck_delta[0] = vec![(0, 0); 4];
    st.deck_muted[0] = vec![false; 4];
    st.known_first_char[0] = None;
    st.players[0].hand.clear();
    let n = st.players[0].deck.len();
    let mut expect_rng = st.rng.clone();
    let i = expect_rng.below(n);
    let expect = st.players[0].deck[i];
    let uid = game::draw_one(&db, &mut st, 0).expect("drew");
    assert_eq!(st.players[0].hand.iter().find(|h| h.uid == uid).unwrap().card, expect);
    assert_eq!(st.rng, expect_rng);
}

fn card_perms(cards: &[kestrel_engine::db::CardId]) -> Vec<Vec<kestrel_engine::db::CardId>> {
    if cards.len() <= 1 {
        return vec![cards.to_vec()];
    }
    let mut out = Vec::new();
    for i in 0..cards.len() {
        let mut rest = cards.to_vec();
        let v = rest.remove(i);
        for mut p in card_perms(&rest) {
            p.insert(0, v);
            out.push(p);
        }
    }
    out
}

/// Item 23: first two top-draws match a brute-force shuffled deck given
/// a uniformly chosen first character.
#[test]
fn davy_first_two_draws_match_shuffled_deck() {
    let db = load_sets();
    let a = cid(&db, "mouse");
    let b = cid(&db, "piglet");
    let s = cid(&db, "axe-throw");
    let t = cid(&db, "mind-palace");
    let cards = [a, b, s, t];
    let is_char = |c: kestrel_engine::db::CardId| c == a || c == b;
    let mut expected: std::collections::HashMap<(u16, bool, u16, bool), u64> =
        std::collections::HashMap::new();
    for perm in card_perms(&cards) {
        let first = *perm.iter().find(|&&c| is_char(c)).unwrap();
        let d0 = perm[0];
        let d1 = perm[1];
        *expected
            .entry((d0, d0 == first, d1, d1 == first))
            .or_insert(0) += 1;
    }
    let n_perm = 24u64;
    let trials = 24_000u64;
    let mut observed: std::collections::HashMap<(u16, bool, u16, bool), u64> =
        std::collections::HashMap::new();
    for seed in 1..=trials {
        let mut st = board(&db);
        st.rng = kestrel_engine::rng::Rng::new(seed);
        st.players[0].deck = cards.to_vec();
        st.deck_delta[0] = vec![(0, 0); 4];
        st.deck_muted[0] = vec![false; 4];
        st.known_first_char[0] = None;
        st.players[0].hand.clear();
        let chars: Vec<usize> = st.players[0]
            .deck
            .iter()
            .enumerate()
            .filter(|(_, &c)| is_char(c))
            .map(|(i, _)| i)
            .collect();
        let i = chars[st.rng.below(chars.len())];
        st.known_first_char[0] = Some(i as u16);
        st.deck_delta[0][i] = (2, 2);
        let u0 = game::draw_one(&db, &mut st, 0).expect("d0");
        let u1 = game::draw_one(&db, &mut st, 0).expect("d1");
        let h0 = st.players[0].hand.iter().find(|h| h.uid == u0).unwrap();
        let h1 = st.players[0].hand.iter().find(|h| h.uid == u1).unwrap();
        let b0 = st
            .hand_deltas
            .iter()
            .any(|(u, p, h)| *u == u0 && *p == 2 && *h == 2);
        let b1 = st
            .hand_deltas
            .iter()
            .any(|(u, p, h)| *u == u1 && *p == 2 && *h == 2);
        *observed
            .entry((h0.card, b0, h1.card, b1))
            .or_insert(0) += 1;
    }
    for (k, &exp_n) in &expected {
        let exp = trials as f64 * exp_n as f64 / n_perm as f64;
        let obs = *observed.get(k).unwrap_or(&0) as f64;
        let se = exp.sqrt();
        assert!(
            (obs - exp).abs() < 5.0 * se + 8.0,
            "outcome {k:?}: obs={obs} exp={exp:.1}"
        );
    }
}

/// Item 23: the bot sees that some character is on top and buffed, not which.
/// Resampling with the same seed from two different marked indices lands on
/// the same public view.
#[test]
fn davy_resample_hides_which_character() {
    let db = load_sets();
    let mouse = cid(&db, "mouse");
    let musk = cid(&db, "musketeer");
    let spell = cid(&db, "axe-throw");
    let deck = vec![mouse, musk, spell];
    let make = |mark: usize| {
        let mut st = board(&db);
        st.players[0].deck = deck.clone();
        st.deck_delta[0] = vec![(0, 0), (0, 0), (0, 0)];
        st.deck_muted[0] = vec![false; 3];
        st.known_first_char[0] = Some(mark as u16);
        st.deck_delta[0][mark] = (2, 2);
        st
    };
    let a = make(0);
    let b = make(1);
    assert_ne!(a.known_first_char[0], b.known_first_char[0]);
    for seed in 1u64..=40 {
        let mut ra = kestrel_engine::rng::Rng::new(seed);
        let mut rb = kestrel_engine::rng::Rng::new(seed);
        let mut sa = a.clone();
        let mut sb = b.clone();
        game::resample_own_known_first(&mut sa, &db, 0, &mut ra);
        game::resample_own_known_first(&mut sb, &db, 0, &mut rb);
        assert_eq!(
            sa.known_first_char[0], sb.known_first_char[0],
            "seed {seed}: mark index"
        );
        assert_eq!(sa.deck_delta[0], sb.deck_delta[0], "seed {seed}: buff slot");
        assert_eq!(sa.players[0].deck, sb.players[0].deck, "seed {seed}: order");
        let m = sa.known_first_char[0].unwrap() as usize;
        assert_eq!(sa.deck_delta[0][m], (2, 2), "seed {seed}: buff on mark");
    }
}

/// Closed determinize of a Davy mark uses one extra rng.below only when the
/// mark exists, and does not leak which character was originally marked.
#[test]
fn davy_determinize_closed_hides_which_character() {
    use kestrel_engine::bot::{sample_hidden_hand, DeckInfo};
    let db = load_sets();
    let mouse = cid(&db, "mouse");
    let musk = cid(&db, "musketeer");
    let spell = cid(&db, "axe-throw");
    let make = |mark: usize| {
        let mut st = board(&db);
        st.players[0].deck = vec![mouse, musk, spell];
        st.deck_delta[0] = vec![(0, 0), (0, 0), (0, 0)];
        st.deck_muted[0] = vec![false; 3];
        st.known_first_char[0] = Some(mark as u16);
        st.deck_delta[0][mark] = (2, 2);
        st
    };
    let a = make(0);
    let b = make(1);
    for seed in 1u64..=20 {
        let mut ra = kestrel_engine::rng::Rng::new(seed);
        let mut rb = kestrel_engine::rng::Rng::new(seed);
        let sa = sample_hidden_hand(&a, &db, 0, &mut ra, DeckInfo::Closed, None);
        let sb = sample_hidden_hand(&b, &db, 0, &mut rb, DeckInfo::Closed, None);
        assert_eq!(
            sa.known_first_char[0], sb.known_first_char[0],
            "seed {seed}: own mark"
        );
        assert_eq!(sa.deck_delta[0], sb.deck_delta[0], "seed {seed}: own buff");
    }
}

fn assert_mark_on_buff_or_none(st: &State, p: usize) {
    match st.known_first_char[p] {
        None => {}
        Some(i) => {
            let i = i as usize;
            assert!(
                i < st.players[p].deck.len(),
                "known_first_char {i} is past deck {}",
                st.players[p].deck.len()
            );
            let d = st.deck_delta[p].get(i).copied().unwrap_or((0, 0));
            assert_eq!(
                d, (2, 2),
                "mark must sit on the buffed character, got {d:?} at {i}"
            );
        }
    }
}

/// Rebuilding the opponent deck in a puzzle reply must not leave a stale mark.
#[test]
fn puzzle_reply_world_clears_known_first_char() {
    let db = load_sets();
    let mouse = cid(&db, "mouse");
    let musk = cid(&db, "musketeer");
    let axe = cid(&db, "axe-throw");
    let palace = cid(&db, "mind-palace");
    let mut st = board(&db);
    st.players[1].hand.clear();
    into_hand(&mut st, 1, mouse);
    into_hand(&mut st, 1, musk);
    st.players[1].deck = vec![axe, palace];
    st.deck_delta[1] = vec![(2, 2), (0, 0)];
    st.deck_muted[1] = vec![false, false];
    st.known_first_char[1] = Some(0);
    let reply = kestrel_engine::puzzle::Reply {
        hand: vec!["axe-throw".into(), "mind-palace".into()],
        seed: 7,
        plan: vec![],
    };
    let out = kestrel_engine::puzzle::reply_world(&db, &st, 0, &reply).expect("reply");
    assert!(
        out.known_first_char[1].is_none(),
        "new pool: mark must clear with the per-index deltas"
    );
    assert!(out.deck_delta[1].is_empty());
    assert_mark_on_buff_or_none(&out, 1);
}
