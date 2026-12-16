//! Step log and whole-game record: identical to live `resolve_round`.

use kestrel_engine::card::Traits;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::Play;
use kestrel_engine::record::{self, Record};
use kestrel_engine::rng::Rng;
use kestrel_engine::sim;
use kestrel_engine::snapshot;
use kestrel_engine::state::*;

const CARDS: &str = r#"[
 {"id":"vanilla","name":"Vanilla","kind":"unit","cost":1,"power":1,"health":1,"alignment":"neutral"},
 {"id":"leg","name":"Leg","kind":"unit","legendary":true,"cost":9,"power":1,"health":1,"alignment":"neutral"},
 {"id":"plain","name":"Plain","abilities":[]}
]"#;

fn mini_db() -> CardDb {
    let mut db = CardDb::default();
    db.add_json(CARDS).unwrap();
    db.finish();
    db
}

fn mini_board(db: &CardDb) -> State {
    let v = db.id("vanilla").unwrap();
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
    st
}

fn live_db() -> CardDb {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
    CardDb::load_dir(&dir).unwrap()
}

fn starter_decks(db: &CardDb) -> ([Vec<u16>; 2], Vec<u16>) {
    let deck = |f: &str| {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../decks")
            .join(f);
        db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
            .unwrap()
    };
    (
        [deck("three-pigs.json"), deck("king-arthur.json")],
        db.supported_locations(),
    )
}

#[test]
fn steps_match_resolve_round_on_random_games() {
    let db = live_db();
    let (decks, pool) = starter_decks(&db);
    for seed in 0..300u64 {
        let mut st = game::new_game(
            &db,
            &Setup {
                decks: decks.clone(),
                location_pool: pool.clone(),
                seed,
            },
        );
        let mut rng = Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 1);
        for p in 0..2 {
            game::mulligan(&db, &mut st, p, rng.below(16) as u8);
        }
        let mut stepped = st.clone();
        while st.phase == Phase::Plan && st.round <= 200 {
            let a = sim::random_plan(&st, &db, 0, &mut rng);
            let b = sim::random_plan(&st, &db, 1, &mut rng);
            let acc = game::resolve_round(&db, &mut st, [&a, &b]);
            let (acc2, steps) = game::resolve_round_steps(&db, &mut stepped, [&a, &b]);
            assert_eq!(acc, acc2, "seed {seed} round {}", st.round);
            assert_eq!(st, stepped, "seed {seed} round {}", st.round);
            let last = steps
                .last()
                .unwrap_or_else(|| panic!("seed {seed}: no steps"));
            assert_eq!(last.state, st, "seed {seed} last step");
        }
    }
}

#[test]
fn hand_built_round_has_eight_steps() {
    let db = mini_db();
    let mut st = mini_board(&db);
    let v = db.id("vanilla").unwrap();
    let mk = |st: &mut State| {
        let uid = st.alloc_uid();
        st.players[0].hand.push(HandCard {
            uid,
            card: v,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
        });
        uid
    };
    // two plays for P0, one for P1
    let h0a = mk(&mut st);
    let h0b = {
        let uid = st.alloc_uid();
        st.players[0].hand.push(HandCard {
            uid,
            card: v,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
        });
        uid
    };
    let h1 = {
        let uid = st.alloc_uid();
        st.players[1].hand.push(HandCard {
            uid,
            card: v,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
        });
        uid
    };
    let _ = Traits::default();
    let p0 = vec![
        Play::Unit {
            hand: h0a,
            l: 0,
            s: 0,
            targets: vec![],
            choices: vec![],
        },
        Play::Unit {
            hand: h0b,
            l: 0,
            s: 1,
            targets: vec![],
            choices: vec![],
        },
    ];
    let p1 = vec![Play::Unit {
        hand: h1,
        l: 1,
        s: 0,
        targets: vec![],
        choices: vec![],
    }];
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&p0, &p1]);
    assert_eq!(acc, [2, 1]);
    // 3 plays + 3 combat space-pairs (L0S0, L0S1, L1S0) + final combat + round begins = 8
    assert_eq!(
        steps.len(),
        8,
        "{:?}",
        steps.iter().map(|s| &s.label).collect::<Vec<_>>()
    );
    assert_eq!(steps[0].label, "A plays Vanilla at L0 S0");
    assert_eq!(steps[1].label, "A plays Vanilla at L0 S1");
    assert_eq!(steps[2].label, "B plays Vanilla at L1 S0");
    assert_eq!(steps[3].label, "combat L0 S0: Vanilla (A) hits B's barrier for 1");
    assert_eq!(steps[4].label, "combat L0 S1: Vanilla (A) hits B's barrier for 1");
    assert_eq!(steps[5].label, "combat L1 S0: Vanilla (B) hits A's barrier for 1");
    assert_eq!(steps[6].label, "combat");
    assert_eq!(steps[7].label, "round 2 begins");
}

#[test]
fn before_combat_discard_is_named_in_steps() {
    let db = mini_db();
    let mut st = mini_board(&db);
    let v = db.id("vanilla").unwrap();
    let uid = st.alloc_uid();
    st.players[0].hand.push(HandCard {
        uid,
        card: v,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: Some(st.round),
    });
    let empty: Vec<Play> = vec![];
    let (_, steps) = game::resolve_round_steps(&db, &mut st, [&empty, &empty]);
    let labels: Vec<&str> = steps.iter().map(|s| s.label.as_str()).collect();
    assert!(
        labels.iter().any(|l| l.contains("A discarded: Vanilla")),
        "before-combat discard named: {labels:?}"
    );
}

fn put_named(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, id: &str) {
    let card = db.id(id).expect(id);
    let c = db.card(card);
    let uid = st.alloc_uid();
    st.board[p][l][s] = Some(Unit {
        uid,
        card,
        owner: p as u8,
        power: c.power,
        health: c.health,
        damage: 0,
        traits: c.traits.clone(),
        moved_this_round: false,
        doomed: false,
        muted: false,
        eor_power: 0,
        eor_health: 0,
        eor_grant: Default::default(),
    });
}

fn live_blank_board(db: &CardDb) -> State {
    let leg = db.id("king-arthur").unwrap();
    let v = db.id("musketeer").unwrap();
    let deck: Vec<u16> = std::iter::once(leg).chain(std::iter::repeat(v).take(24)).collect();
    let blank = db.loc_id("loc-the-well").unwrap();
    let mut st = game::new_game(
        db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: vec![blank; 3],
            seed: 7,
        },
    );
    game::mulligan(db, &mut st, 0, 0);
    game::mulligan(db, &mut st, 1, 0);
    for p in 0..2 {
        st.players[p].hand.clear();
    }
    st.priority = 0;
    for loc in st.locations.iter_mut() {
        loc.id = blank;
        loc.revealed = true;
    }
    st
}

#[test]
fn combat_substeps_two_v_one_labels() {
    let db = live_db();
    let mut st = live_blank_board(&db);
    // 2v1 at location 0: Piglet across from Big Bad Wolf, Musketeer into an empty space.
    put_named(&db, &mut st, 0, 0, 0, "piglet");
    put_named(&db, &mut st, 0, 0, 1, "musketeer");
    put_named(&db, &mut st, 1, 0, 0, "big-bad-wolf");
    let empty: Vec<Play> = vec![];
    let (_, steps) = game::resolve_round_steps(&db, &mut st, [&empty, &empty]);
    let labels: Vec<&str> = steps.iter().map(|s| s.label.as_str()).collect();
    assert_eq!(
        labels,
        [
            "combat L0 S0: Piglet (A) hits Big Bad Wolf (B) for 2; Big Bad Wolf (B) destroys Piglet (A)",
            "combat L0 S1: Musketeer (A) hits B's barrier for 2",
            "combat",
            "round 2 begins",
        ],
        "{labels:?}"
    );
}

#[test]
fn records_replay_identically() {
    let db = live_db();
    let (decks, pool) = starter_decks(&db);
    for seed in 0..200u64 {
        let mut st = game::new_game(
            &db,
            &Setup {
                decks: decks.clone(),
                location_pool: pool.clone(),
                seed,
            },
        );
        let mut rec = Record {
            version: record::VERSION,
            start: snapshot::save(&db, &st),
            mulligans: [0, 0],
            rounds: Vec::new(),
            meta: serde_json::json!({ "seed": seed }),
        };
        let mut rng = Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 1);
        for p in 0..2 {
            rec.mulligans[p] = rng.below(16) as u8;
            game::mulligan(&db, &mut st, p, rec.mulligans[p]);
        }
        while st.phase == Phase::Plan && st.round <= 200 {
            let a = sim::random_plan(&st, &db, 0, &mut rng);
            let b = sim::random_plan(&st, &db, 1, &mut rng);
            rec.rounds.push([a.clone(), b.clone()]);
            game::resolve_round(&db, &mut st, [&a, &b]);
        }
        let full = record::replay(&db, &rec, rec.rounds.len()).unwrap();
        assert_eq!(full, st, "seed {seed} full replay");
        let k = (seed as usize) % (rec.rounds.len() + 1);
        let mut mid = record::replay(&db, &rec, k).unwrap();
        for i in k..rec.rounds.len() {
            if mid.phase != Phase::Plan {
                break;
            }
            game::resolve_round(&db, &mut mid, [&rec.rounds[i][0], &rec.rounds[i][1]]);
        }
        assert_eq!(mid, st, "seed {seed} replay to {k} then continue");
    }
}
