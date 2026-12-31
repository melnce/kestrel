//! A destroyed cost dies before the rest of its effect list (live client
//! 0.9.1, 2026-12-23). On Death, Rebirth, and location death triggers finish
//! before later ops in the same list; later ops keep the destroyed card and
//! its original location, not a Rebirth replacement.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::plan::{Play, Target};
use kestrel_engine::rng::Rng;
use kestrel_engine::state::*;

fn play_spell(hand: Uid, targets: Vec<Target>) -> Play {
    Play::Spell {
        hand,
        targets,
        choices: vec![],
    }
}

fn own_slots(db: &CardDb, st: &State) -> Vec<(usize, usize, String)> {
    let mut v = Vec::new();
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = &st.board[0][l][s] {
                v.push((l, s, db.card(u.card).id.clone()));
            }
        }
    }
    v
}

/// Off With Your Head! on Banshee: the other ally gets +1⚔️; the two base
/// copies do not (On Death resolves before the summons).
#[test]
fn owyh_banshee_buffs_ally_not_copies() {
    let db = load_sets();
    assert!(db.id("off-with-your-head").is_ok());
    assert!(db.id("banshee").is_ok());
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "banshee");
    put_named(&db, &mut st, 0, 0, 1, "musketeer");
    let spell = into_hand(&mut st, 0, db.id("off-with-your-head").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(spell, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    assert!(st.board[0][0][0].is_none(), "Banshee left play");
    assert_eq!(
        power(&db, &st, 0, 0, 1),
        3,
        "the other ally gets On Death +1⚔️"
    );
    let banshee = db.id("banshee").unwrap();
    let mut copies = 0;
    for l in 1..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = &st.board[0][l][s] {
                if u.card == banshee {
                    copies += 1;
                    assert_eq!(u.power, 2, "base copy, not On Death +1");
                    assert_eq!(u.health, 1);
                    assert_eq!(
                        power(&db, &st, 0, l, s),
                        2,
                        "copy at loc {l} space {s} must not have the +1⚔️"
                    );
                }
            }
        }
    }
    assert_eq!(copies, 2, "a base copy at each other location");
}

/// Off With Your Head! on Three Blind Mice with one free space at each other
/// location (and only the dying mice's space free at their location): the
/// On Death mice occupy first, then the copies take whatever is left.
#[test]
fn owyh_three_blind_mice_tokens_before_copies() {
    let db = load_sets();
    assert!(db.id("off-with-your-head").is_ok());
    assert!(db.id("three-blind-mice").is_ok());
    // Exact own-side occupancy after `resolve_round`, keyed by the RNG seed
    // set just before it. Fillers are musketeers; tokens are `mouse`.
    // Seeds 7/17/23/29 remapped after uniform empty-space draws (item 5).
    let expected: &[(u64, &[(usize, usize, &str)])] = &[
        (
            7,
            &[
                (0, 1, "musketeer"),
                (0, 2, "musketeer"),
                (1, 0, "musketeer"),
                (1, 1, "musketeer"),
                (1, 2, "mouse"),
                (2, 0, "musketeer"),
                (2, 1, "musketeer"),
                (2, 2, "mouse"),
            ],
        ),
        (
            11,
            &[
                (0, 0, "mouse"),
                (0, 1, "musketeer"),
                (0, 2, "musketeer"),
                (1, 0, "musketeer"),
                (1, 1, "musketeer"),
                (1, 2, "mouse"),
                (2, 0, "musketeer"),
                (2, 1, "musketeer"),
                (2, 2, "three-blind-mice"),
            ],
        ),
        (
            13,
            &[
                (0, 0, "mouse"),
                (0, 1, "musketeer"),
                (0, 2, "musketeer"),
                (1, 0, "musketeer"),
                (1, 1, "musketeer"),
                (1, 2, "three-blind-mice"),
                (2, 0, "musketeer"),
                (2, 1, "musketeer"),
                (2, 2, "mouse"),
            ],
        ),
        (
            17,
            &[
                (0, 0, "mouse"),
                (0, 1, "musketeer"),
                (0, 2, "musketeer"),
                (1, 0, "musketeer"),
                (1, 1, "musketeer"),
                (1, 2, "mouse"),
                (2, 0, "musketeer"),
                (2, 1, "musketeer"),
                (2, 2, "three-blind-mice"),
            ],
        ),
        (
            19,
            &[
                (0, 1, "musketeer"),
                (0, 2, "musketeer"),
                (1, 0, "musketeer"),
                (1, 1, "musketeer"),
                (1, 2, "mouse"),
                (2, 0, "musketeer"),
                (2, 1, "musketeer"),
                (2, 2, "mouse"),
            ],
        ),
        (
            23,
            &[
                (0, 0, "mouse"),
                (0, 1, "musketeer"),
                (0, 2, "musketeer"),
                (1, 0, "musketeer"),
                (1, 1, "musketeer"),
                (1, 2, "mouse"),
                (2, 0, "musketeer"),
                (2, 1, "musketeer"),
                (2, 2, "three-blind-mice"),
            ],
        ),
        (
            29,
            &[
                (0, 1, "musketeer"),
                (0, 2, "musketeer"),
                (1, 0, "musketeer"),
                (1, 1, "musketeer"),
                (1, 2, "mouse"),
                (2, 0, "musketeer"),
                (2, 1, "musketeer"),
                (2, 2, "mouse"),
            ],
        ),
        (
            31,
            &[
                (0, 0, "mouse"),
                (0, 1, "musketeer"),
                (0, 2, "musketeer"),
                (1, 0, "musketeer"),
                (1, 1, "musketeer"),
                (1, 2, "three-blind-mice"),
                (2, 0, "musketeer"),
                (2, 1, "musketeer"),
                (2, 2, "mouse"),
            ],
        ),
    ];
    for &(seed, want) in expected {
        let mut st = mice_board(&db);
        st.rng = Rng::new(seed);
        let spell = into_hand(&mut st, 0, db.id("off-with-your-head").unwrap());
        resolve(
            &db,
            &mut st,
            &[play_spell(spell, vec![Target::Char { p: 0, l: 0, s: 0 }])],
            &[],
        );
        let got = own_slots(&db, &st);
        let want: Vec<(usize, usize, String)> = want
            .iter()
            .map(|(l, s, id)| (*l, *s, (*id).to_string()))
            .collect();
        assert_eq!(got, want, "seed {seed}");
        assert_eq!(
            count_named(&db, &st, 0, "mouse"),
            2,
            "seed {seed}: On Death mice occupy before the copies"
        );
        assert!(
            count_named(&db, &st, 0, "three-blind-mice") <= 1,
            "seed {seed}: copies only take leftover other-location spaces"
        );
    }
}

fn mice_board(db: &CardDb) -> State {
    let mut st = board(db);
    st.players[0].mana = 10;
    put_named(db, &mut st, 0, 0, 0, "three-blind-mice");
    put_named(db, &mut st, 0, 0, 1, "musketeer");
    put_named(db, &mut st, 0, 0, 2, "musketeer");
    put_named(db, &mut st, 0, 1, 0, "musketeer");
    put_named(db, &mut st, 0, 1, 1, "musketeer");
    put_named(db, &mut st, 0, 2, 0, "musketeer");
    put_named(db, &mut st, 0, 2, 1, "musketeer");
    stun_blockers(db, &mut st);
    st
}

/// Off With Your Head! on Frank's Monster: Rebirth returns the original,
/// then base copies appear (printed 5/4, not the doubled reborn ⚔️).
#[test]
fn owyh_franks_monster_reborn_plus_base_copies() {
    let db = load_sets();
    assert!(db.id("off-with-your-head").is_ok());
    assert!(db.id("franks-monster").is_ok());
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "franks-monster");
    let spell = into_hand(&mut st, 0, db.id("off-with-your-head").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(spell, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    let frank = db.id("franks-monster").unwrap();
    let orig = unit(&st, 0, 0, 0);
    assert_eq!(orig.card, frank);
    assert_eq!(
        orig.power, 10,
        "reborn original doubled ⚔️ on enter-from-GY"
    );
    assert_eq!(orig.health, 4);
    assert_eq!(
        orig.health - orig.damage,
        1,
        "Rebirth at 1 Health as damage"
    );
    assert!(!orig.traits.rebirth, "Rebirth spent");
    let mut copies = 0;
    for l in 1..LOCATIONS {
        for s in 0..SPACES {
            if let Some(u) = &st.board[0][l][s] {
                if u.card == frank {
                    copies += 1;
                    assert_eq!(u.power, 5, "base copy, not the reborn 10⚔️");
                    assert_eq!(u.health, 4);
                    assert_eq!(u.damage, 0);
                    assert!(u.traits.rebirth, "base copy still has printed Rebirth");
                }
            }
        }
    }
    assert_eq!(copies, 2);
}

/// Trash for Treasure on Golden Egg: the Goose arrives (On Death), then the
/// two cards are drawn.
#[test]
fn trash_for_treasure_golden_egg_goose_then_draw() {
    let db = load_sets();
    assert!(db.id("trash-for-treasure").is_ok());
    assert!(db.id("golden-egg").is_ok());
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "golden-egg");
    let deck0 = st.players[0].deck.len();
    let h = into_hand(&mut st, 0, db.id("trash-for-treasure").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[play_spell(h, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    assert_eq!(
        unit(&st, 0, 0, 0).card,
        db.id("golden-goose").unwrap(),
        "Golden Goose in the egg's space before the draws"
    );
    assert_eq!(unit(&st, 0, 0, 0).power, 5);
    assert_eq!(unit(&st, 0, 0, 0).health, 5);
    assert_eq!(
        st.players[0].deck.len(),
        deck0 - 3,
        "drew 2 plus the round-2 draw"
    );
}
