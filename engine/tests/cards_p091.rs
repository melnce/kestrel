//! v0.9.1 Chaos/Bounce cards. One or more tests per card; exact values.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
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
    Play::Unit { hand, l, s, targets: vec![], choices: vec![] }
}

fn play_unit_t(hand: Uid, l: u8, s: u8, targets: Vec<Target>) -> Play {
    Play::Unit { hand, l, s, targets, choices: vec![] }
}

fn play_spell(hand: Uid, targets: Vec<Target>) -> Play {
    Play::Spell { hand, targets, choices: vec![] }
}

fn cid(db: &CardDb, name: &str) -> kestrel_engine::db::CardId {
    db.id(name).expect(name)
}

fn hand_has(st: &State, p: usize, card: kestrel_engine::db::CardId) -> bool {
    st.players[p].hand.iter().any(|h| h.card == card)
}

fn hand_power(db: &CardDb, st: &State, p: usize, card: kestrel_engine::db::CardId) -> i32 {
    let h = st.players[p].hand.iter().find(|h| h.card == card).expect("hand card");
    let printed = db.card(h.card).power;
    let d = st.hand_deltas.iter().find(|(u, _, _)| *u == h.uid).map(|(_, p, _)| *p).unwrap_or(0);
    printed + d
}

fn hand_health(db: &CardDb, st: &State, p: usize, card: kestrel_engine::db::CardId) -> i32 {
    let h = st.players[p].hand.iter().find(|h| h.card == card).expect("hand card");
    let printed = db.card(h.card).health;
    let d = st.hand_deltas.iter().find(|(u, _, _)| *u == h.uid).map(|(_, _, h)| *h).unwrap_or(0);
    printed + d
}

fn name_at(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> String {
    st.board[p][l][s].as_ref().map(|u| db.card(u.card).id.clone()).unwrap_or_else(|| "-".into())
}

#[test]
fn phantom_survives_and_moves_right_including_edge_cross() {
    let db = load_sets();
    assert_supported(&db, "phantom-of-the-opera");
    assert_supported(&db, "phantoms-mask");

    let mut st = board(&db);
    st.players[0].mana = 10;
    let uid = put_named(&db, &mut st, 0, 0, 0, "phantom-of-the-opera");
    let h = into_hand(&mut st, 0, cid(&db, "silver-bullet"));
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    assert_eq!(st.find_uid(uid), Some((0, 0, 1)), "survives 1 damage and steps right");
    assert_eq!(unit(&st, 0, 0, 1).damage, 1);

    let mut st = board(&db);
    st.players[0].mana = 10;
    let uid = put_named(&db, &mut st, 0, 0, 2, "phantom-of-the-opera");
    let h = into_hand(&mut st, 0, cid(&db, "silver-bullet"));
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![Target::Char { p: 0, l: 0, s: 2 }])],
        &[],
    );
    assert_eq!(st.find_uid(uid), Some((0, 1, 0)), "space 2 crosses into the next location");
    assert_eq!(unit(&st, 0, 1, 0).damage, 1);
}

#[test]
fn balor_damages_enemy_moved_by_phantoms_mask() {
    let db = load_sets();
    assert_supported(&db, "balor");
    assert_supported(&db, "phantoms-mask");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "balor");
    let enemy = put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    let h = into_hand(&mut st, 0, cid(&db, "phantoms-mask"));
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![Target::Char { p: 1, l: 1, s: 0 }])],
        &[],
    );
    let Some((q, l, s)) = st.find_uid(enemy) else { panic!("enemy left play") };
    assert_eq!(q, 1);
    assert_ne!((l, s), (1, 0), "mask must move the target");
    assert!(
        unit(&st, q, l, s).damage >= 3,
        "Balor deals current ⚔️ after the move (combat may add more), got {}",
        unit(&st, q, l, s).damage
    );
}

#[test]
fn jabberwock_pulls_two_enemies_played_this_round() {
    let db = load_sets();
    assert_supported(&db, "jabberwock");
    let mut st = board(&db);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    st.priority = 1;
    let a = into_hand(&mut st, 1, cid(&db, "roo"));
    let b = into_hand(&mut st, 1, cid(&db, "musketeer"));
    let j = into_hand(&mut st, 0, cid(&db, "jabberwock"));
    let (acc, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![play_unit(j, 0, 2)], &vec![play_unit(a, 1, 0), play_unit(b, 1, 1)]],
    );
    assert_eq!(acc, [1, 2]);
    let after = steps
        .iter()
        .find(|s| s.label.contains("Jabberwock"))
        .expect("jabberwock step");
    assert_eq!(name_at(&db, &after.state, 0, 0, 2), "jabberwock");
    let at_here: Vec<String> = (0..SPACES)
        .map(|s| name_at(&db, &after.state, 1, 0, s))
        .collect();
    assert!(
        at_here.contains(&"roo".into()) && at_here.contains(&"musketeer".into()),
        "both enemies pulled here before combat: {at_here:?}"
    );
}

#[test]
fn sherlock_on_reveal_ends_at_4_4_after_drawing_2() {
    let db = load_sets();
    assert_supported(&db, "sherlock");
    let mut st = board(&db);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    st.priority = 1;
    let enemy = into_hand(&mut st, 1, cid(&db, "musketeer"));
    let sh = into_hand(&mut st, 0, cid(&db, "sherlock"));
    let hand0 = st.players[0].hand.len();
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![play_unit(sh, 0, 0)], &vec![play_unit(enemy, 0, 1)]],
    );
    let after_combat = steps.iter().find(|s| s.label == "combat").expect("combat");
    assert_eq!(
        after_combat.state.players[0].hand.len(),
        hand0 - 1 + 2,
        "drew 2 from On Reveal"
    );
    assert_eq!(power(&db, &after_combat.state, 0, 0, 0), 4);
    assert_eq!(health(&db, &after_combat.state, 0, 0, 0), 4);
}

#[test]
fn cinderella_counts_glass_slipper_return_of_both_units() {
    let db = load_sets();
    assert_supported(&db, "cinderella");
    assert_supported(&db, "glass-slipper");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 1, 0, "cinderella");
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    assert_eq!(power(&db, &st, 0, 1, 0), 2);
    let h = into_hand(&mut st, 0, cid(&db, "glass-slipper"));
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    assert_eq!(st.returned_to_hand_this_game, 2);
    assert_eq!(power(&db, &st, 0, 1, 0), 4, "+1/+1 per return");
    assert_eq!(health(&db, &st, 0, 1, 0), 4);
    assert!(hand_has(&st, 0, cid(&db, "roo")));
    assert!(hand_has(&st, 1, cid(&db, "musketeer")));
}

#[test]
fn el_charro_negro_plus_2_mana_next_round_and_minus_2_on_death() {
    let db = load_sets();
    assert_supported(&db, "el-charro-negro");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, cid(&db, "el-charro-negro"));
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(st.players[0].mana_perm, 2);
    assert_eq!(st.round, 2);
    assert_eq!(st.players[0].max_mana, 3);
    assert_eq!(st.players[0].mana, 5, "+2 permanent on the round-2 increment");
    assert_eq!(name_at(&db, &st, 0, 0, 0), "el-charro-negro");

    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none(), "El Charro died");
    assert_eq!(st.players[0].mana_perm, 0);
    assert_eq!(st.round, 3);
    assert_eq!(st.players[0].mana, 4, "round-3 increment with mana_perm back at 0");
}

#[test]
fn queen_guinevere_shield_absorbs_one_barrier_hit() {
    let db = load_sets();
    assert_supported(&db, "queen-guinevere");
    let mut st = board(&db);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let g = into_hand(&mut st, 0, cid(&db, "queen-guinevere"));
    let a = into_hand(&mut st, 1, cid(&db, "musketeer"));
    let b = into_hand(&mut st, 1, cid(&db, "roo"));
    resolve(&db, &mut st, &[play_unit(g, 1, 0)], &[play_unit(a, 0, 0), play_unit(b, 0, 1)]);
    // Two unblocked enemy hits at loc 0: first instance absorbed, Roo's 2 lands.
    assert_eq!(hp(&st, 0, 0), 18);
    assert!(!st.players[0].barriers[0].shield);
    assert!(st.players[0].barriers[2].shield, "untouched barrier keeps its shield");
}

#[test]
fn tigger_returns_with_2_then_4() {
    let db = load_sets();
    assert_supported(&db, "tigger");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let t = into_hand(&mut st, 0, cid(&db, "tigger"));
    resolve(&db, &mut st, &[play_unit(t, 0, 0)], &[]);
    assert!(st.board[0][0][0].is_none());
    assert!(hand_has(&st, 0, cid(&db, "tigger")));
    assert_eq!(hand_power(&db, &st, 0, cid(&db, "tigger")), 2);
    assert_eq!(st.returned_to_hand_this_game, 1);

    st.players[0].mana = 10;
    let t2 = st.players[0].hand.iter().find(|h| h.card == cid(&db, "tigger")).unwrap().uid;
    resolve(&db, &mut st, &[play_unit(t2, 0, 0)], &[]);
    assert_eq!(hand_power(&db, &st, 0, cid(&db, "tigger")), 4);
}

/// Live client 0.9.1 (2026-12-23): Fairy Godmother +3/+3 on Tigger, return,
/// replay as 8/6, return, replay as 16/6. Health buffs stick; only ⚔️ doubles.
#[test]
fn tigger_buffed_returns_as_8_6_then_16_6() {
    let db = load_sets();
    assert_supported(&db, "tigger");
    assert_supported(&db, "fairy-godmother");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let t = into_hand(&mut st, 0, cid(&db, "tigger"));
    let fg = into_hand(&mut st, 0, cid(&db, "fairy-godmother"));
    resolve(
        &db,
        &mut st,
        &[
            play_unit(t, 0, 0),
            play_unit_t(fg, 0, 1, vec![Target::Char { p: 0, l: 0, s: 0 }]),
        ],
        &[],
    );
    assert!(st.board[0][0][0].is_none());
    assert!(hand_has(&st, 0, cid(&db, "tigger")));
    assert_eq!(hand_power(&db, &st, 0, cid(&db, "tigger")), 8);
    assert_eq!(hand_health(&db, &st, 0, cid(&db, "tigger")), 6);

    st.players[0].mana = 10;
    let t2 = st.players[0].hand.iter().find(|h| h.card == cid(&db, "tigger")).unwrap().uid;
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![play_unit(t2, 0, 0)], &vec![]],
    );
    let after_play = steps.iter().find(|s| s.label.contains("Tigger")).expect("tigger play");
    assert_eq!(power(&db, &after_play.state, 0, 0, 0), 8, "replayed unit is 8/6");
    assert_eq!(health(&db, &after_play.state, 0, 0, 0), 6);
    assert_eq!(hand_power(&db, &st, 0, cid(&db, "tigger")), 16);
    assert_eq!(hand_health(&db, &st, 0, cid(&db, "tigger")), 6);

    st.players[0].mana = 10;
    let t3 = st.players[0].hand.iter().find(|h| h.card == cid(&db, "tigger")).unwrap().uid;
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![play_unit(t3, 0, 0)], &vec![]],
    );
    let after_play = steps.iter().find(|s| s.label.contains("Tigger")).expect("tigger play");
    assert_eq!(power(&db, &after_play.state, 0, 0, 0), 16, "next round 16/6");
    assert_eq!(health(&db, &after_play.state, 0, 0, 0), 6);
}

/// Buffed Tigger that takes damage and lives returns with the ❤️ buff intact
/// and no leftover damage on the replayed unit.
#[test]
fn tigger_buffed_and_damaged_replays_full_health_no_damage() {
    let db = load_sets();
    assert_supported(&db, "tigger");
    assert_supported(&db, "fairy-godmother");
    assert_supported(&db, "musketeer");
    let mut st = board(&db);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    let t = into_hand(&mut st, 0, cid(&db, "tigger"));
    let fg = into_hand(&mut st, 0, cid(&db, "fairy-godmother"));
    let musk = into_hand(&mut st, 1, cid(&db, "musketeer"));
    resolve(
        &db,
        &mut st,
        &[
            play_unit(t, 0, 0),
            play_unit_t(fg, 0, 1, vec![Target::Char { p: 0, l: 0, s: 0 }]),
        ],
        &[play_unit(musk, 0, 0)],
    );
    assert!(st.board[0][0][0].is_none(), "Tigger returned after surviving combat");
    assert!(hand_has(&st, 0, cid(&db, "tigger")));
    assert_eq!(hand_power(&db, &st, 0, cid(&db, "tigger")), 8);
    assert_eq!(hand_health(&db, &st, 0, cid(&db, "tigger")), 6);

    st.players[0].mana = 10;
    let t2 = st.players[0].hand.iter().find(|h| h.card == cid(&db, "tigger")).unwrap().uid;
    let (_, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![play_unit(t2, 0, 0)], &vec![]],
    );
    let after_play = steps.iter().find(|s| s.label.contains("Tigger")).expect("tigger play");
    assert_eq!(power(&db, &after_play.state, 0, 0, 0), 8);
    assert_eq!(health(&db, &after_play.state, 0, 0, 0), 6, "full buffed health");
    assert_eq!(unit(&after_play.state, 0, 0, 0).damage, 0, "damage cleared");
}

#[test]
fn little_miss_muffet_summons_spider_when_tigger_returns() {
    let db = load_sets();
    assert_supported(&db, "little-miss-muffet");
    assert_supported(&db, "tigger");
    assert_supported(&db, "itsy-bitsy-spider");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 1, "little-miss-muffet");
    let t = into_hand(&mut st, 0, cid(&db, "tigger"));
    resolve(&db, &mut st, &[play_unit(t, 0, 0)], &[]);
    assert_eq!(name_at(&db, &st, 0, 0, 0), "itsy-bitsy-spider");
    assert!(hand_has(&st, 0, cid(&db, "tigger")));
}

#[test]
fn barry_returns_a_damaged_survivor() {
    let db = load_sets();
    assert_supported(&db, "barry");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 1, "barry");
    put_named(&db, &mut st, 0, 0, 0, "roo"); // 2/4
    put_named(&db, &mut st, 1, 0, 0, "musketeer"); // 2, first strike
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none(), "Roo returned after surviving 2");
    assert!(hand_has(&st, 0, cid(&db, "roo")));
    assert_eq!(name_at(&db, &st, 0, 0, 1), "barry");
}

#[test]
fn butch_returns_when_an_ally_is_played_here() {
    let db = load_sets();
    assert_supported(&db, "butch-cassidy");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "butch-cassidy");
    let ally = into_hand(&mut st, 0, cid(&db, "musketeer"));
    resolve(&db, &mut st, &[play_unit(ally, 0, 1)], &[]);
    assert!(st.board[0][0][0].is_none());
    assert!(hand_has(&st, 0, cid(&db, "butch-cassidy")));
    assert_eq!(name_at(&db, &st, 0, 0, 1), "musketeer");
}

#[test]
fn buffalo_bill_deals_1_to_barrier_per_ally_played() {
    let db = load_sets();
    assert_supported(&db, "buffalo-bill");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "buffalo-bill");
    stun_blockers(&db, &mut st);
    let a = into_hand(&mut st, 0, cid(&db, "roo"));
    let b = into_hand(&mut st, 0, cid(&db, "musketeer"));
    let before1 = hp(&st, 1, 1);
    let before2 = hp(&st, 1, 2);
    resolve(&db, &mut st, &[play_unit(a, 1, 0), play_unit(b, 2, 0)], &[]);
    assert_eq!(hp(&st, 1, 1), before1 - 1);
    assert_eq!(hp(&st, 1, 2), before2 - 1);
}

#[test]
fn lil_billy_goat_gruff_ignores_defender_damage() {
    let db = load_sets();
    assert_supported(&db, "lil-billy-goat-gruff");
    assert_supported(&db, "billy-goat-gruff");

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "lil-billy-goat-gruff");
    put_named(&db, &mut st, 1, 0, 0, "cowardly-lion");
    fight(&db, &mut st);
    assert_eq!(unit(&st, 0, 0, 0).damage, 0, "Defender combat damage prevented");
    assert_eq!(unit(&st, 1, 0, 0).damage, 4);

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "lil-billy-goat-gruff");
    put_named(&db, &mut st, 1, 0, 0, "roo"); // 2, not Defender
    fight(&db, &mut st);
    assert!(st.board[0][0][0].is_none(), "non-Defender 2 damage kills the 1-health goat");
}

#[test]
fn pied_piper_takes_a_card_out_of_the_opponents_deck() {
    let db = load_sets();
    assert_supported(&db, "pied-piper");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let before = st.players[1].deck.len();
    let h = into_hand(&mut st, 0, cid(&db, "pied-piper"));
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert!(
        st.players[1].deck.len() < before,
        "opponent deck lost the summoned character (and then the round-2 draw)"
    );
    assert_eq!(count_named(&db, &st, 0, "musketeer"), 1, "summoned onto our side");
    assert_eq!(name_at(&db, &st, 0, 0, 0), "pied-piper");
}

#[test]
fn gargoyle_damages_characters_that_enter_here() {
    let db = load_sets();
    assert_supported(&db, "gargoyle");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "gargoyle");
    let ally = into_hand(&mut st, 0, cid(&db, "roo"));
    resolve(&db, &mut st, &[play_unit(ally, 0, 1)], &[]);
    assert_eq!(unit(&st, 0, 0, 1).damage, 1);
}

/// A46: entering play is played / summoned / put from another zone. Moving in
/// from another location does not count.
#[test]
fn gargoyle_does_not_damage_a_character_that_moves_in() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "gargoyle");
    let roo = put_named(&db, &mut st, 0, 1, 0, "roo");
    resolve(&db, &mut st, &[Play::Move { unit: roo, l: 0, s: 1 }], &[]);
    assert_eq!(st.find_uid(roo), Some((0, 0, 1)), "Roo moved into Gargoyle's location");
    assert_eq!(unit(&st, 0, 0, 1).damage, 0, "moving in is not entering play");
}

#[test]
fn gargoyle_damages_a_summoned_character() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "gargoyle");
    let anim = into_hand(&mut st, 0, cid(&db, "animate-object"));
    resolve(
        &db,
        &mut st,
        &[play_spell(anim, vec![Target::Space { l: 0, s: 1 }])],
        &[],
    );
    let broom = cid(&db, "broomstick");
    let on_board = st.board[0][0][1].as_ref().filter(|u| u.card == broom);
    let in_gy = st.players[0].graveyard.contains(&broom);
    // Item 5: Broomstick does not buff from the spell that summoned it, so it
    // stays 1/1. Gargoyle's 1 then kills the token (tokens skip the graveyard).
    assert!(
        on_board.is_none() && !in_gy,
        "summoned Broomstick dies to Gargoyle's 1 and the token vanishes (on board dmg={:?}, gy={in_gy})",
        on_board.map(|u| u.damage)
    );
}

#[test]
fn phantom_of_the_opera_is_evil() {
    let db = load_sets();
    let c = db.card(cid(&db, "phantom-of-the-opera"));
    assert_eq!(c.alignment, kestrel_engine::card::Alignment::Evil);
}

#[test]
fn blue_knight_is_neutral() {
    let db = load_sets();
    let c = db.card(cid(&db, "blue-knight"));
    assert_eq!(c.alignment, kestrel_engine::card::Alignment::Neutral);
}

#[test]
fn blue_knight_buffs_when_losing_here() {
    let db = load_sets();
    assert_supported(&db, "blue-knight");
    let mut st = board(&db);
    st.players[0].barriers[0].hp = 10;
    st.players[1].barriers[0].hp = 20;
    put_named(&db, &mut st, 0, 0, 0, "blue-knight");
    fight(&db, &mut st);
    assert_eq!(power(&db, &st, 0, 0, 0), 6);
    assert_eq!(health(&db, &st, 0, 0, 0), 6);
}

/// Owner ruling 2026-12-16: losingHere is the exact mirror of winningHere,
/// so a respawned barrier is losing to an intact original regardless of HP.
#[test]
fn blue_knight_losing_here_original_beats_respawned() {
    let db = load_sets();
    assert_supported(&db, "blue-knight");

    // p0 original 20/20 vs p1 respawned 40/40 → p0 is winning, no +2/+2.
    let mut st = board(&db);
    st.players[0].barriers[0] = Barrier { hp: 20, max: 20, respawned: false, shield: false };
    st.players[1].barriers[0] = Barrier { hp: 40, max: 40, respawned: true, shield: false };
    put_named(&db, &mut st, 0, 0, 0, "blue-knight");
    fight(&db, &mut st);
    assert_eq!(power(&db, &st, 0, 0, 0), 4, "original vs respawned: not losing here");
    assert_eq!(health(&db, &st, 0, 0, 0), 4, "original vs respawned: not losing here");

    // Mirror: p0 respawned 40/40 vs p1 original 5/20 → p0 is losing, +2/+2.
    let mut st = board(&db);
    st.players[0].barriers[0] = Barrier { hp: 40, max: 40, respawned: true, shield: false };
    st.players[1].barriers[0] = Barrier { hp: 5, max: 20, respawned: false, shield: false };
    put_named(&db, &mut st, 0, 0, 0, "blue-knight");
    fight(&db, &mut st);
    assert_eq!(power(&db, &st, 0, 0, 0), 6, "respawned vs original: losing here");
    assert_eq!(health(&db, &st, 0, 0, 0), 6, "respawned vs original: losing here");
}

#[test]
fn moriarty_buffs_if_any_card_moved_this_round() {
    let db = load_sets();
    assert_supported(&db, "moriarty");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 1, 0, "moriarty");
    let g = put_named(&db, &mut st, 0, 0, 0, "roo");
    resolve(&db, &mut st, &[Play::Move { unit: g, l: 0, s: 1 }], &[]);
    assert_eq!(power(&db, &st, 0, 1, 0), 4);
    assert_eq!(health(&db, &st, 0, 1, 0), 4);
}

#[test]
fn watson_draws_if_no_enemy_played_here() {
    let db = load_sets();
    assert_supported(&db, "watson");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "watson");
    fight(&db, &mut st);
    assert_eq!(st.players[0].hand.len(), 2, "after-combat draw plus the round-2 draw");
}

#[test]
fn bass_reeves_taxes_opponent_spells() {
    let db = load_sets();
    assert_supported(&db, "bass-reeves");
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "bass-reeves");
    into_hand(&mut st, 1, cid(&db, "axe-throw"));
    let h = st.players[1].hand.iter().find(|h| h.card == cid(&db, "axe-throw")).unwrap();
    assert_eq!(game::card_cost(&st, &db, 1, h), db.card(cid(&db, "axe-throw")).cost + 2);
}

#[test]
fn prince_charming_removes_abilities() {
    let db = load_sets();
    assert_supported(&db, "prince-charming");
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 1, 0, "rumple");
    let h = into_hand(&mut st, 0, cid(&db, "prince-charming"));
    resolve(
        &db,
        &mut st,
        &[play_unit_t(h, 0, 0, vec![Target::Char { p: 1, l: 1, s: 0 }])],
        &[],
    );
    assert!(unit(&st, 1, 1, 0).muted);
}

#[test]
fn prince_charming_mute_survives_glass_slipper_return_and_replay() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 0, 0, "humpty");
    let prince = into_hand(&mut st, 0, cid(&db, "prince-charming"));
    let slip = into_hand(&mut st, 0, cid(&db, "glass-slipper"));
    resolve(
        &db,
        &mut st,
        &[
            play_unit_t(prince, 0, 1, vec![Target::Char { p: 1, l: 0, s: 0 }]),
            play_spell(slip, vec![Target::Char { p: 0, l: 0, s: 0 }]),
        ],
        &[],
    );
    let humpty = cid(&db, "humpty");
    let bounced = st.players[1]
        .hand
        .iter()
        .find(|h| h.card == humpty)
        .expect("Humpty returned to hand");
    assert!(bounced.muted, "permanent mute follows Humpty into hand");
    let hand_uid = bounced.uid;
    let hand_len = st.players[1].hand.len();
    st.players[1].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    resolve(&db, &mut st, &[], &[play_unit(hand_uid, 0, 0)]);
    assert!(st.board[1][0][0].is_none(), "Humpty died to Musketeer");
    assert_eq!(
        st.players[1].hand.len(),
        hand_len,
        "muted On Death did not add a card (play −1, round draw +1)"
    );
}

fn board_legend(db: &CardDb, legend: &str) -> State {
    let leg = db.id(legend).unwrap();
    let other = db.id("king-arthur").unwrap();
    let v = db.id("musketeer").unwrap();
    let d0: Vec<u16> = std::iter::once(leg).chain(std::iter::repeat(v).take(24)).collect();
    let d1: Vec<u16> = std::iter::once(other).chain(std::iter::repeat(v).take(24)).collect();
    let blank = db.loc_id("loc-the-well").unwrap();
    let mut st = game::new_game(db, &Setup { decks: [d0, d1], location_pool: vec![blank; 3], seed: 7 });
    game::mulligan(db, &mut st, 0, 0);
    game::mulligan(db, &mut st, 1, 0);
    st.priority = 0;
    for l in st.locations.iter_mut() {
        l.id = blank;
        l.revealed = true;
    }
    st
}

#[test]
fn game_start_adds_mask_and_slipper() {
    let db = load_sets();
    let st = board_legend(&db, "phantom-of-the-opera");
    assert!(hand_has(&st, 0, cid(&db, "phantoms-mask")));
    let st = board_legend(&db, "cinderella");
    assert!(hand_has(&st, 0, cid(&db, "glass-slipper")));
}

#[test]
fn targeted_spells_and_prince_are_legal_plays() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "roo");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    let mask = into_hand(&mut st, 0, cid(&db, "phantoms-mask"));
    let slip = into_hand(&mut st, 0, cid(&db, "glass-slipper"));
    let prince = into_hand(&mut st, 0, cid(&db, "prince-charming"));
    let legal = plan::legal_plays(&st, &db, 0, &PlanState::new(&st, 0));
    assert!(legal.iter().any(|p| matches!(
        p,
        Play::Spell { hand, targets, .. }
            if *hand == mask && targets.iter().any(|t| matches!(t, Target::Char { .. }))
    )));
    assert!(legal.iter().any(|p| matches!(
        p,
        Play::Spell { hand, targets, .. }
            if *hand == slip && targets.iter().any(|t| matches!(t, Target::Char { p: 0, .. }))
    )));
    assert!(legal.iter().any(|p| matches!(
        p,
        Play::Unit { hand, targets, .. }
            if *hand == prince && targets.iter().any(|t| matches!(t, Target::Char { .. }))
    )));
}

fn hand_card_cost(db: &CardDb, st: &State, p: usize, name: &str) -> i32 {
    let id = cid(db, name);
    let h = st.players[p].hand.iter().find(|h| h.card == id).expect(name);
    game::card_cost(st, db, p, h)
}

#[test]
fn billy_goat_gruff_is_a_token() {
    let db = load_sets();
    assert_supported(&db, "billy-goat-gruff");
    assert!(db.card(cid(&db, "billy-goat-gruff")).token);
    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, cid(&db, "lil-billy-goat-gruff"));
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert!(hand_has(&st, 0, cid(&db, "billy-goat-gruff")));
}

#[test]
fn lil_billy_reveal_adds_billy_goat_gruff_cost_5() {
    let db = load_sets();
    assert_supported(&db, "lil-billy-goat-gruff");
    assert_supported(&db, "billy-goat-gruff");
    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, cid(&db, "lil-billy-goat-gruff"));
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert!(hand_has(&st, 0, cid(&db, "billy-goat-gruff")));
    assert_eq!(db.card(cid(&db, "billy-goat-gruff")).cost, 5);
    assert_eq!(hand_card_cost(&db, &st, 0, "billy-goat-gruff"), 5);
}

#[test]
fn billy_goat_gruff_reveal_adds_big_billy_cost_7() {
    let db = load_sets();
    assert_supported(&db, "billy-goat-gruff");
    assert_supported(&db, "big-billy-goat-gruff");
    let big = db.card(cid(&db, "big-billy-goat-gruff"));
    assert!(big.token);
    assert_eq!(big.cost, 7);
    assert_eq!(big.power, 8);
    assert_eq!(big.health, 3);

    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, cid(&db, "billy-goat-gruff"));
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert!(hand_has(&st, 0, cid(&db, "big-billy-goat-gruff")));
    assert_eq!(hand_card_cost(&db, &st, 0, "big-billy-goat-gruff"), 7);
}

/// Combat hit: Defender damage is prevented; a non-Defender still connects.
#[test]
fn billy_and_big_billy_ignore_defender_damage() {
    let db = load_sets();
    assert_supported(&db, "billy-goat-gruff");
    assert_supported(&db, "big-billy-goat-gruff");

    for goat in ["billy-goat-gruff", "big-billy-goat-gruff"] {
        let mut st = board(&db);
        put_named(&db, &mut st, 0, 0, 0, goat);
        put_named(&db, &mut st, 1, 0, 0, "cowardly-lion");
        fight(&db, &mut st);
        assert_eq!(
            unit(&st, 0, 0, 0).damage,
            0,
            "{goat} takes no combat damage from Defender"
        );

        let mut st = board(&db);
        put_named(&db, &mut st, 0, 0, 0, goat);
        put_named(&db, &mut st, 1, 0, 0, "roo");
        fight(&db, &mut st);
        let got = st.board[0][0][0].as_ref().map(|u| u.damage).unwrap_or(i32::MAX);
        assert!(got > 0, "{goat} takes combat damage from a non-Defender (damage={got})");
    }
}

fn stun_at(st: &mut State, p: usize, l: usize, s: usize) {
    st.board[p][l][s].as_mut().unwrap().traits.stun = true;
}

/// On Reveal destroys enemies with Defender in its own lane only: printed
/// Defender, Defender granted by our Don Quixote, not allies, not other lanes.
/// Combat is stunned so deaths are from destroy, not from 8-power hits.
#[test]
fn big_billy_destroys_defenders_here_including_granted() {
    let db = load_sets();
    assert_supported(&db, "big-billy-goat-gruff");
    assert_supported(&db, "don-quixote");

    let mut st = board(&db);
    st.players[0].mana = 10;
    // Lane 0: our Don Quixote grants Defender to every enemy here.
    put_named(&db, &mut st, 0, 0, 1, "don-quixote");
    put_named(&db, &mut st, 0, 0, 2, "cowardly-lion"); // ally Defender, must live
    stun_at(&mut st, 0, 0, 1);
    stun_at(&mut st, 0, 0, 2);
    // Stunned bunyan across from Big Billy so the 8-power hit is not a barrier
    // attack a leftover Defender could intercept.
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    stun_at(&mut st, 1, 0, 0);
    put_named(&db, &mut st, 1, 0, 1, "musketeer"); // Defender only from our Quixote
    put_named(&db, &mut st, 1, 0, 2, "don-quixote"); // printed Defender
    // Lane 1: printed Defender and a vanilla, both out of "here".
    put_named(&db, &mut st, 1, 1, 0, "don-quixote");
    put_named(&db, &mut st, 1, 1, 1, "roo");
    assert!(traits(&db, &st, 1, 0, 0).defender, "Quixote aura grants Defender to bunyan");
    assert!(traits(&db, &st, 1, 0, 1).defender, "Quixote aura grants Defender to musketeer");
    assert!(!traits(&db, &st, 1, 1, 1).defender);

    let h = into_hand(&mut st, 0, cid(&db, "big-billy-goat-gruff"));
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);

    assert_eq!(name_at(&db, &st, 0, 0, 0), "big-billy-goat-gruff");
    assert_eq!(name_at(&db, &st, 0, 0, 1), "don-quixote", "ally Defender lives");
    assert_eq!(name_at(&db, &st, 0, 0, 2), "cowardly-lion", "ally Defender lives");
    assert_eq!(name_at(&db, &st, 1, 0, 0), "-", "granted Defender (bunyan) here dies");
    assert_eq!(name_at(&db, &st, 1, 0, 1), "-", "granted Defender (musketeer) here dies");
    assert_eq!(name_at(&db, &st, 1, 0, 2), "-", "printed Defender here dies");
    assert_eq!(name_at(&db, &st, 1, 1, 0), "don-quixote", "Defender in another lane lives");
    assert_eq!(name_at(&db, &st, 1, 1, 1), "roo", "non-Defender in another lane lives");

    // Same lane, no aura: a unit without Defender is not destroyed.
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    stun_at(&mut st, 1, 0, 0);
    put_named(&db, &mut st, 1, 0, 1, "don-quixote");
    put_named(&db, &mut st, 1, 0, 2, "roo");
    let h = into_hand(&mut st, 0, cid(&db, "big-billy-goat-gruff"));
    resolve(&db, &mut st, &[play_unit(h, 0, 0)], &[]);
    assert_eq!(name_at(&db, &st, 1, 0, 0), "paul-bunyan", "same-lane non-Defender across lives");
    assert_eq!(name_at(&db, &st, 1, 0, 1), "-", "printed Defender here dies");
    assert_eq!(name_at(&db, &st, 1, 0, 2), "roo", "same-lane non-Defender lives");
}
