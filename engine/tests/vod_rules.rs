//! Live-client 0.9.1 rule corrections (2026-12-23). Full `resolve_round`
//! against real `cards/sets` data.
//!
//! 1. Echo Cavern copies do not trigger On Reveal.
//! 2. Jabberwock pulls to a uniform random free space at its location.
//! 3. Jabberwock also pulls enemy face-down planned characters.
//! 4. New cards enter the hand on the left; "rightmost" is the oldest.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::{Play, Target};
use kestrel_engine::rng::Rng;
use kestrel_engine::state::*;

fn h(db: &CardDb, st: &mut State, p: usize, name: &str) -> Uid {
    into_hand(st, p, db.id(name).expect(name))
}

fn pu(hand: Uid, l: u8, s: u8) -> Play {
    Play::Unit {
        hand,
        l,
        s,
        targets: vec![],
        choices: vec![],
    }
}

fn ps(hand: Uid, t: Vec<Target>) -> Play {
    Play::Spell {
        hand,
        targets: t,
        choices: vec![],
    }
}

fn step_named<'a>(steps: &'a [game::Step], needle: &str) -> &'a game::Step {
    steps
        .iter()
        .find(|s| s.label.contains(needle))
        .unwrap_or_else(|| {
            panic!(
                "missing step containing {needle:?}; have {:?}",
                steps.iter().map(|s| s.label.as_str()).collect::<Vec<_>>()
            )
        })
}

fn after_last_play<'a>(steps: &'a [game::Step]) -> &'a State {
    steps
        .iter()
        .rev()
        .find(|s| {
            !s.label.starts_with("combat")
                && !s.label.starts_with("round")
                && s.label != "game over"
        })
        .map(|s| &s.state)
        .expect("a play step")
}

fn hand_named(db: &CardDb, st: &State, p: usize, id: &str) -> usize {
    let cid = db.id(id).expect(id);
    st.players[p].hand.iter().filter(|h| h.card == cid).count()
}

fn name_at(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> String {
    st.board[p][l][s]
        .as_ref()
        .map(|u| db.card(u.card).id.clone())
        .unwrap_or_else(|| "-".into())
}

fn loc_of(db: &CardDb, st: &State, p: usize, name: &str) -> Option<(usize, usize)> {
    let id = db.id(name).expect(name);
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if st.board[p][l][s].as_ref().is_some_and(|u| u.card == id) {
                return Some((l, s));
            }
        }
    }
    None
}

fn jab_setup(db: &CardDb) -> State {
    let mut st = board(db);
    st.players[0].mana = 10;
    st.players[1].mana = 10;
    st
}

/// Echo Cavern + Li'l Billy: copy does not On Reveal. Original adds one Billy
/// Goat Gruff; the copy is a second Li'l Billy on the board.
#[test]
fn echo_cavern_lil_billy_copy_does_not_on_reveal() {
    let db = load_sets();
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-echo-cavern").expect("echo");
    st.locations[0].revealed = true;
    st.players[0].mana = 10;
    let a = h(&db, &mut st, 0, "lil-billy-goat-gruff");
    let acc = game::resolve_round(&db, &mut st, [&vec![pu(a, 0, 0)], &vec![]]);
    assert_eq!(acc, [1, 0]);
    assert_eq!(
        hand_named(&db, &st, 0, "billy-goat-gruff"),
        1,
        "only the original On Reveal adds a Billy; the Echo Cavern copy does not"
    );
    assert_eq!(
        count_named(&db, &st, 0, "lil-billy-goat-gruff"),
        2,
        "original plus the copy on the board"
    );
}

/// Jabberwock, one already-revealed enemy played elsewhere, 3 free spaces:
/// each space is hit 60–140 times over 300 seeds (not always space 0).
#[test]
fn jabberwock_pulls_revealed_enemy_to_random_free_space() {
    let db = load_sets();
    let mut hits = [0u32; SPACES];
    for seed in 0..300u64 {
        let mut st = jab_setup(&db);
        st.priority = 1;
        st.rng = Rng::new(seed);
        let en = h(&db, &mut st, 1, "mouse");
        let jab = h(&db, &mut st, 0, "jabberwock");
        let (acc, steps) =
            game::resolve_round_steps(&db, &mut st, [&vec![pu(jab, 0, 0)], &vec![pu(en, 1, 0)]]);
        assert_eq!(acc, [1, 1], "seed {seed}");
        let after = step_named(&steps, "plays Jabberwock");
        let s = (0..SPACES)
            .find(|&s| after.state.board[1][0][s].is_some())
            .expect("pulled enemy at Jabberwock's location");
        hits[s] += 1;
    }
    for s in 0..SPACES {
        assert!(
            hits[s] >= 60 && hits[s] <= 140,
            "space {s} hit {} times (want 60..=140); {hits:?}",
            hits[s]
        );
    }
}

#[test]
fn jabberwock_does_not_move_enemy_already_at_its_location() {
    let db = load_sets();
    let mut st = jab_setup(&db);
    st.priority = 1;
    let en = h(&db, &mut st, 1, "mouse");
    let jab = h(&db, &mut st, 0, "jabberwock");
    let (acc, steps) =
        game::resolve_round_steps(&db, &mut st, [&vec![pu(jab, 0, 0)], &vec![pu(en, 0, 1)]]);
    assert_eq!(acc, [1, 1]);
    let after = step_named(&steps, "plays Jabberwock");
    assert_eq!(
        name_at(&db, &after.state, 1, 0, 1),
        "mouse",
        "enemy played at Jabberwock's location stays"
    );
}

#[test]
fn jabberwock_does_not_move_enemy_from_an_earlier_round() {
    let db = load_sets();
    let mut st = jab_setup(&db);
    put_named(&db, &mut st, 1, 1, 0, "mouse");
    let jab = h(&db, &mut st, 0, "jabberwock");
    let (acc, steps) =
        game::resolve_round_steps(&db, &mut st, [&vec![pu(jab, 0, 0)], &vec![]]);
    assert_eq!(acc, [1, 0]);
    let after = step_named(&steps, "plays Jabberwock");
    assert_eq!(
        name_at(&db, &after.state, 1, 1, 0),
        "mouse",
        "earlier-round enemy is not played this round"
    );
}

/// Owner has priority; enemy plans two characters at another location.
/// Both end at Jabberwock's location; On Reveal (Sherlock) runs there.
#[test]
fn jabberwock_pulls_face_down_enemies_and_they_reveal_there() {
    let db = load_sets();
    let mut st = jab_setup(&db);
    st.priority = 0;
    let sh = h(&db, &mut st, 1, "sherlock");
    let musk = h(&db, &mut st, 1, "musketeer");
    let jab = h(&db, &mut st, 0, "jabberwock");
    let (acc, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![pu(jab, 0, 0)], &vec![pu(sh, 2, 0), pu(musk, 2, 1)]],
    );
    assert_eq!(acc, [1, 2]);
    let after_jab = step_named(&steps, "plays Jabberwock");
    assert!(
        after_jab.state.face_down[1][0].iter().any(|&x| x),
        "face-down enemies have moved to Jabberwock's location"
    );
    assert!(
        !after_jab.state.face_down[1][2].iter().any(|&x| x),
        "old spaces are empty after the pull (no ghost marks)"
    );
    let after = after_last_play(&steps);
    assert_eq!(
        loc_of(&db, after, 1, "sherlock").map(|(l, _)| l),
        Some(0),
        "Sherlock revealed at Jabberwock's location"
    );
    assert_eq!(
        loc_of(&db, after, 1, "musketeer").map(|(l, _)| l),
        Some(0),
        "Musketeer revealed at Jabberwock's location"
    );
    assert_eq!(
        after.players[1].hand.len(),
        2,
        "Sherlock's On Reveal drew 2 because an enemy (Jabberwock) was played at the new location"
    );
}

#[test]
fn jabberwock_face_down_pull_one_free_space_second_stays() {
    let db = load_sets();
    let mut st = jab_setup(&db);
    st.priority = 0;
    put_named(&db, &mut st, 1, 0, 1, "roo");
    put_named(&db, &mut st, 1, 0, 2, "roo");
    let first = h(&db, &mut st, 1, "sherlock");
    let second = h(&db, &mut st, 1, "musketeer");
    let jab = h(&db, &mut st, 0, "jabberwock");
    let (acc, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![pu(jab, 0, 0)], &vec![pu(first, 2, 0), pu(second, 2, 1)]],
    );
    assert_eq!(acc, [1, 2]);
    let after = after_last_play(&steps);
    assert_eq!(
        loc_of(&db, after, 1, "sherlock"),
        Some((0, 0)),
        "first in play order is pulled to the only free space"
    );
    assert_eq!(
        loc_of(&db, after, 1, "musketeer"),
        Some((2, 1)),
        "second stays where it was planned"
    );
}

/// Later spell of the pulled card's owner targeting the originally planned
/// space still hits (A39).
#[test]
fn jabberwock_face_down_pull_a39_spell_hits_original_planned_space() {
    let db = load_sets();
    let mut st = jab_setup(&db);
    st.priority = 0;
    let bunyan = h(&db, &mut st, 1, "paul-bunyan");
    let axe = h(&db, &mut st, 1, "axe-throw");
    let jab = h(&db, &mut st, 0, "jabberwock");
    let p1 = vec![
        pu(bunyan, 2, 0),
        ps(axe, vec![Target::Char { p: 1, l: 2, s: 0 }]),
    ];
    let (acc, steps) =
        game::resolve_round_steps(&db, &mut st, [&vec![pu(jab, 0, 0)], &p1]);
    assert_eq!(acc, [1, 2]);
    let after = after_last_play(&steps);
    let (l, s) = loc_of(&db, after, 1, "paul-bunyan").expect("Paul still on the board");
    assert_eq!(l, 0, "pulled to Jabberwock's location");
    assert_eq!(
        after.board[1][l][s].as_ref().unwrap().damage,
        4,
        "Axe Throw targeting the originally planned space still hits"
    );
}

#[test]
fn jabberwock_face_down_pull_completes_first_player_to_fill() {
    let db = load_sets();
    let mut st = jab_setup(&db);
    st.locations[0].id = db.loc_id("loc-overloaded-circuit").expect("circuit");
    st.locations[0].revealed = true;
    st.priority = 0;
    put_named(&db, &mut st, 1, 0, 1, "mouse");
    put_named(&db, &mut st, 1, 0, 2, "mouse");
    let away = h(&db, &mut st, 1, "mouse");
    let jab = h(&db, &mut st, 0, "jabberwock");
    let (acc, steps) =
        game::resolve_round_steps(&db, &mut st, [&vec![pu(jab, 0, 0)], &vec![pu(away, 2, 0)]]);
    assert_eq!(acc, [1, 1]);
    let after_jab = step_named(&steps, "plays Jabberwock");
    assert_eq!(
        after_jab.state.players[0].barriers[0].hp, 15,
        "circuit fires for P1 when the face-down pull fills P1's side"
    );
    assert!(
        after_jab.state.board[1][0].iter().all(|u| u.is_some())
            || after_jab.state.face_down[1][0].iter().any(|&x| x),
        "P1's circuit side is occupied after the pull"
    );
}

#[test]
fn jabberwock_face_down_pull_vacated_space_can_be_summoned_onto() {
    let db = load_sets();
    let mut st = jab_setup(&db);
    st.priority = 0;
    let mouse = h(&db, &mut st, 1, "mouse");
    let legion = h(&db, &mut st, 1, "legion-of-the-dead");
    let jab = h(&db, &mut st, 0, "jabberwock");
    let (acc, steps) = game::resolve_round_steps(
        &db,
        &mut st,
        [&vec![pu(jab, 0, 0)], &vec![pu(mouse, 2, 0), ps(legion, vec![])]],
    );
    assert_eq!(acc, [1, 2]);
    let after = after_last_play(&steps);
    assert_eq!(
        name_at(&db, after, 1, 2, 0),
        "zombie",
        "Legion summons onto the space the face-down pull vacated"
    );
    assert_eq!(
        loc_of(&db, after, 1, "mouse").map(|(l, _)| l),
        Some(0),
        "the pulled mouse is at Jabberwock's location, not the vacated space"
    );
}

/// Hand [A drawn first, B, C drawn last]: rightmost is A (oldest).
#[test]
fn morgan_discards_oldest_card_in_hand() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let a = h(&db, &mut st, 0, "axe-throw");
    let _b = h(&db, &mut st, 0, "musketeer");
    let _c = h(&db, &mut st, 0, "mind-palace");
    let m = h(&db, &mut st, 0, "morgan-le-fay");
    let axe = db.id("axe-throw").unwrap();
    let mind = db.id("mind-palace").unwrap();
    resolve(&db, &mut st, &[pu(m, 0, 0)], &[]);
    assert!(
        !st.players[0].hand.iter().any(|h| h.uid == a),
        "A (drawn first, oldest, rightmost) is discarded"
    );
    assert!(
        st.players[0].graveyard.contains(&axe),
        "Axe Throw went to the graveyard"
    );
    assert!(
        st.players[0].hand.iter().any(|h| h.card == mind),
        "C (drawn last, newest, leftmost) remains"
    );
}

#[test]
fn ashen_grove_discards_oldest_card_in_hand() {
    let db = load_sets();
    let mut st = board(&db);
    st.locations[0].id = db.loc_id("loc-ashen-grove").unwrap();
    st.locations[0].revealed = true;
    st.players[0].mana = 10;
    let a = h(&db, &mut st, 0, "axe-throw");
    let _b = h(&db, &mut st, 0, "musketeer");
    let _c = h(&db, &mut st, 0, "mind-palace");
    let u = h(&db, &mut st, 0, "roo");
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[pu(u, 0, 0)], &[]);
    let axe = db.id("axe-throw").unwrap();
    let mind = db.id("mind-palace").unwrap();
    assert!(
        !st.players[0].hand.iter().any(|h| h.uid == a),
        "A (oldest) is discarded"
    );
    assert!(st.players[0].graveyard.contains(&axe));
    assert!(
        st.players[0].hand.iter().any(|h| h.card == mind),
        "C (newest) remains"
    );
}

/// After a mulligan that kept K and replaced the rest, K is oldest and is
/// discarded before any replacement.
#[test]
fn mulligan_kept_card_is_oldest_morgan_discards_it() {
    let db = load_sets();
    let leg = db.id("king-arthur").unwrap();
    let v = db.id("musketeer").unwrap();
    let deck: Vec<u16> = std::iter::once(leg)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    let blank = db.loc_id("loc-the-well").unwrap();
    let mut st = game::new_game(
        &db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: vec![blank; 3],
            seed: 7,
        },
    );
    let k_uid = st.players[0].hand[0].uid;
    let k_card = st.players[0].hand[0].card;
    // bit i set = replace that opening card. Keep index 0 (K), replace 1,2,3.
    game::mulligan(&db, &mut st, 0, 0b1110);
    game::mulligan(&db, &mut st, 1, 0);
    assert_eq!(
        st.players[0].hand[0].uid, k_uid,
        "kept card stays at index 0 (oldest / rightmost)"
    );
    st.players[0].mana = 10;
    let m = h(&db, &mut st, 0, "morgan-le-fay");
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[pu(m, 0, 0)], &[]);
    assert!(
        !st.players[0].hand.iter().any(|h| h.uid == k_uid),
        "K (kept through mulligan, oldest remaining) is discarded"
    );
    assert!(
        st.players[0].graveyard.contains(&k_card),
        "K went to the graveyard before any replacement"
    );
}
