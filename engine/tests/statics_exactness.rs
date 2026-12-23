//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::game;
use kestrel_engine::game::Setup;
use kestrel_engine::rng::Rng;
use kestrel_engine::sim::{random_game, random_plan};
use kestrel_engine::snapshot;
use kestrel_engine::state::{Phase, State};

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated after planned prices are fixed at planning (live client
/// 2026-12-23). Dump: `tests/statics_exactness.expected`. Drift vs Tigger:
/// 18 of 300 seeds; each has a mid-reveal cost change or leftover-mana
/// (see `planned_cost_hash_drift_seeds_have_cost_change`).
const EXPECTED: [u64; 300] = [
    0x49746641aaa27aca,
    0x05fcb90da8f5fc95,
    0x5fdd27ca9e320393,
    0xca510a20c1b80127,
    0x09d977506171ff65,
    0xa8491e70f738218e,
    0x4c4f7574f23b386e,
    0x1ab096df9f377892,
    0xce358da13052a76f,
    0x90e11b049efb915d,
    0xd8f719b61088f4c2,
    0x23c7108060caf1ab,
    0x65a9cd0c5965a074,
    0xa3ca31172205f59a,
    0x33334b3dec1968e2,
    0x58e95894af3628f1,
    0x073459636f7d45a1,
    0xcf3abc20074a05b8,
    0x9f263bc48db15672,
    0xcdd09eb2ac6430a1,
    0x175f60ee869fec01,
    0x9e83b960645bfc76,
    0x141eaca7b6bb990f,
    0x8bd6d526bde6b027,
    0x05b0b6258609e213,
    0xb899112ac39c3a5b,
    0xb6740523ac3b151d,
    0x8f30c4894a9ef614,
    0x8b52428f8134ead7,
    0x19921e2b912630e7,
    0x85f1644b4c3ef8ec,
    0x07130bd32d97e8d3,
    0xf177291ec325aef4,
    0x069a6b2f8764e4cc,
    0xdeb49beecd8ce415,
    0x93f92cd9deaca5b9,
    0xb3b89c4120024c34,
    0x8619439347b8b81b,
    0x6705ec9616c0b279,
    0x74286b6e2ee9a6f2,
    0xb39ce86feaf46909,
    0x02e81a2de9872ba8,
    0x1d709408f8303648,
    0x9cbe936e63207de4,
    0xa05aa056aa7f106b,
    0xe5a6479b98e31b7f,
    0xe8ae6a0c6ed828ba,
    0x1e4a014aa48c35ef,
    0x0dc5ab7e0e8bcdf9,
    0xd365468caef1c53b,
    0xb1120bcda0d75db8,
    0xfc2d8e7a7797d01d,
    0x2d9207a9ef495dce,
    0xac6d0bbed9367cbb,
    0xaebfbc486c4741be,
    0xca30b1e0eb66e3e9,
    0x12af69378a441afc,
    0x0d0e3eba239c6c8f,
    0xe865f38f7ffdf161,
    0x36bfc6fbd2d0a800,
    0x1c090952c805925e,
    0x36b492fd8076a304,
    0x01a675e8288151ac,
    0xe353fcb2e0654250,
    0xa6f2ec9828eb33ff,
    0x1acb38d9580e1582,
    0x2014f7a459c913b4,
    0x277f6696ea7d536d,
    0xfe35dd92a9347017,
    0x6a4ecc471d669d47,
    0x59642c341efb07e2,
    0x0db7c103b7c808f1,
    0x212b1f20e15f9116,
    0xf3e9b6431ded7807,
    0xc7b99249c1a1bbe8,
    0x2abd072c1397a218,
    0x52cad4ba05179630,
    0xe512c97afac97ced,
    0x02543cbac3300b82,
    0xcb239d83d5685e4d,
    0xfc3652cb11206e7c,
    0xb3d78156084b1003,
    0x23c8cc91a1a5987b,
    0xf4f2dcf7245870c9,
    0xd94d7a65f4307957,
    0xe9ba9ea5bc550065,
    0xccdac77d14920d2e,
    0xdd6c86bbb141bfe9,
    0x7f02287f68f4ed0d,
    0xe3f40b4354178f31,
    0xadd0b4e2d354afe0,
    0x618a352c933c4856,
    0xed61f1369baa7263,
    0x6f57252cda8e06e8,
    0x650d2757108e4542,
    0x00ab437ffaae7553,
    0x627b60e4a0216ca6,
    0xb822b5dd35b7f682,
    0x263ba7b4ea9ed8c9,
    0x2b1110b6849c587b,
    0xc2eda99cc50e3ebc,
    0x97eead0f352019a6,
    0xe11b205d9b912da3,
    0x98312145b0e0d162,
    0x3e12369f204180a3,
    0xe5c89a1ac9593321,
    0x422e5674c3e85687,
    0xc2b2c5ef9ae8f735,
    0x873a33f18c3abca8,
    0x6b86118a25b669a5,
    0x8cce98dca86fd814,
    0x3d04f75320e3622b,
    0x4702c9a4caf7da7f,
    0x320ec8db1bd84d12,
    0xf1d42a19e004bfd5,
    0xc319ff4b4f7b8fa6,
    0x1602635a5bd1d90a,
    0xdb1eccb93773ca7a,
    0x1f368b8fb2f9d99b,
    0x5d2fb1f7f6eed669,
    0x3f379959338eae6b,
    0xace3a325cfdb81cc,
    0x7d5e1d32e8a5e1a2,
    0x0fd9254e222fcc40,
    0x57255b5628f6b1cb,
    0x748cca75f9fb52f4,
    0xd53ca7462b904a76,
    0x9f7552f46c20e0bf,
    0x2d48d74032c4b7e6,
    0xeb045978174e102f,
    0xc672b4e12d19aab5,
    0xc9aad61c63cb37c0,
    0x7d2a3fa6b94a5dee,
    0x351015aa1ec8ec30,
    0xe3ed4bf363253911,
    0xe3dadb8537c63709,
    0x469ef5d86cd5c7ca,
    0xa89ef468c1e74b72,
    0x328eef4937f7553b,
    0x29453ed49287c9ef,
    0x7f2af5c6e68bbdc9,
    0xa6127bb4908b9c51,
    0x8fc760bd8ba7dee1,
    0x0eb160ed5445358c,
    0x2f30ef936743320d,
    0xee21b4f08e7ec867,
    0x75fa5ca70e79369a,
    0x2ae478aa06f739a8,
    0xbe4f5f0a03ecfe30,
    0xb9e38ea67466131a,
    0xf709b461520a006b,
    0x52f34eb9d3774788,
    0xf10a2ef0525e2269,
    0x4ae86a011a8a0dc0,
    0xdd5ffcd9e6b36929,
    0xb17b123d7965d797,
    0x23d3198440693f83,
    0x27fe51b2f2bb084f,
    0x6c7127587880f9da,
    0x8ee305080af23e97,
    0x323c2e8bf61b39d5,
    0x84f161466c063d2e,
    0x0c5fb0f9cfc55c66,
    0x43c41cc38ac113f7,
    0xf0886af8277426b8,
    0xf00bf333379c1392,
    0xcd7368286a56d977,
    0x6438934192e6e1fe,
    0x1d2af44509d4add3,
    0x6a7c079290c25838,
    0xd50602a460affac9,
    0x59af5240ad9b818f,
    0xa591495dd673ab26,
    0xd66884fad006ab4b,
    0x885dac183a43f493,
    0x8f2feabe8f476368,
    0x390663f9aaaf9d67,
    0xebce3abc2a8e1720,
    0xda75bd022cd1e204,
    0xee58b71986b70cec,
    0xb98508d28a6a7416,
    0x64f310eb9f68b124,
    0x6c36c599dfe6c159,
    0x0cbb5b7d5fc07138,
    0x1b6189c65fbb4e2a,
    0xb5813990eee2936d,
    0x3fa6a580c29c95f9,
    0xf4b096e43eb4f682,
    0xd0f8c18016876d79,
    0x56d7dd97d94f3e59,
    0x339ef2d026473170,
    0x3c71c4dbeabdd976,
    0x0a6d996386e8e820,
    0x520359695fecf6ba,
    0xc71004d834cea3a3,
    0x7b3d558651e7a97a,
    0xc09147366e8eca3b,
    0x4b577454b91fbf50,
    0x16820593b82f7489,
    0x416a9556212aa002,
    0x40b1cb52e65d4a24,
    0x796db9d6c9d14cfa,
    0x397f9477f24a4162,
    0xf53ce528d0117f6c,
    0x82ae4c0d6fe087da,
    0x94711d2031dcbc57,
    0xdecc1eaa0b8e4457,
    0x380765bca7880bc7,
    0xa1e9613f6609ef71,
    0xc1f0480978e37921,
    0x1749cdf6adc37ec5,
    0x761fba7e192bc522,
    0x59002dade0bab113,
    0xcaeeb7875cc3fe04,
    0x20f579a7864e308c,
    0xa46eab3152439fc5,
    0xf845eb24fdacda14,
    0xee9382ec255fd634,
    0x3389856d014f427d,
    0x9e5b984fc446e732,
    0xc59ca103117787f9,
    0x2cfc3d33f8c3969b,
    0xbb07c4d1db08845e,
    0x081dc8bafb56dcb3,
    0x7572e98c1abac5d9,
    0xda394464d962a9fd,
    0x562f302de09404d6,
    0x0a0bb8d9874246d1,
    0xf83e8758163189ac,
    0xf196a0018e141acf,
    0x96cc81448b21d445,
    0xf9eb1e35fb63911d,
    0xff858f7de6be2e2d,
    0x0f252c7230f3a538,
    0x72ef37753fe3121a,
    0x121989893fd82e36,
    0xde4c5bb91d99edb4,
    0xf683840e57eb8ee3,
    0x2e9fe6db8c45c07a,
    0x10ca05673d22f05a,
    0x5d994b787b53f84c,
    0x65264667163eaac1,
    0xeaf378b7970b7cc6,
    0x91aba1a5107bc3fc,
    0xc037fca4b4300f13,
    0xbc2dc261ae23f339,
    0x863d882209fabe59,
    0x70b77863ef39b58d,
    0x7b692dc9cb1a02cf,
    0xba2766e3ce567a07,
    0xdb8d15fdad2714f5,
    0x08d04f3fecda624d,
    0xb8bde0fdfc85f250,
    0x0869ba20998dba6b,
    0x344e2346bb8d8d00,
    0xa4e1a5dcada02ee9,
    0xb3258ddbcaf1fe9f,
    0x91f6d2dd7736ec0b,
    0xb0b863ebfcd6cdda,
    0xc29d2b70740b7a4c,
    0x54adf576b0bb8b70,
    0x327754b6fa5fe541,
    0x9f22380c6bdae425,
    0x2ad61382ce3645fe,
    0xec0202340e46674a,
    0xe1cbadf8ad4b92aa,
    0xd1fffafee5b32af0,
    0xb056cc193fa59868,
    0x4a4deedc2ee9fb77,
    0x50a9ec61dc33401c,
    0x5d7cd12421fb9edd,
    0xb2e86ba0bff95c3b,
    0x221e9b27cd12d8c3,
    0xdfdb48cef33a9d5e,
    0x634bb7e009837a0e,
    0x5b56997011015356,
    0x703d133cb5ddfb82,
    0x0865577851d2c85a,
    0xe48ca5aab1b0c619,
    0xd6a02fe3cb309dc7,
    0x6d9f58f740727487,
    0x0e3b1e96efbb0d31,
    0x8112986bb7c0afa6,
    0x75d37ec17d5e6d90,
    0xf80b62b8702b5894,
    0xfd2f6e91aee27942,
    0x366722b56a6ea190,
    0x10e46cf4187a5eba,
    0xc0b83e9afa847a84,
    0x25b3c3aa837c157a,
    0x6afb34c42b792d6d,
    0x1ecf08b87cb880d1,
    0xa52eec44b3e34192,
    0x9833f4c90028d37d,
    0x73674bd19a2eb8d8,
    0x63203458e9206612,
    0x325d057d23992569,
    0xd2d9079550888721,
    0x0c421973920460b4,
    0x751911750522df92,
];

fn load_sets() -> CardDb {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
    CardDb::load_dir(&dir).expect("cards/sets")
}

/// Every non-token card, legendary first so `new_game` can treat `[0]` as the
/// commander. Both players get the same full pool.
fn all_collectible_deck(db: &CardDb) -> Vec<CardId> {
    let mut legs = Vec::new();
    let mut rest = Vec::new();
    for i in 0..db.cards.len() as CardId {
        let c = db.card(i);
        if c.token {
            continue;
        }
        if c.legendary {
            legs.push(i);
        } else if c.kind == Kind::Unit || c.kind == Kind::Spell {
            rest.push(i);
        }
    }
    assert!(!legs.is_empty(), "need a legendary");
    let mut deck = vec![legs[0]];
    deck.extend(rest);
    deck.extend(legs.into_iter().skip(1));
    deck
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn state_hash(db: &CardDb, st: &State) -> u64 {
    fnv1a64(snapshot::save(db, st).as_bytes())
}

/// Seeds whose `EXPECTED` hash drifted vs previous main (copy-reveal goldens).
/// Each must contain Jabberwock, Echo Cavern, Morgan le Fay, or Ashen Grove
/// (board / graveyard / hand for the cards; the three location slots for the
/// locations). Unplayed copies left in the deck do not count.
#[test]
fn vod_rules_hash_drift_seeds_contain_the_four() {
    let db = load_sets();
    let deck = all_collectible_deck(&db);
    let pool: Vec<LocId> = db.supported_locations();
    let loc_hit: Vec<LocId> = ["loc-echo-cavern", "loc-ashen-grove"]
        .iter()
        .map(|id| db.loc_id(id).expect(id))
        .collect();
    let card_hit: Vec<CardId> = ["jabberwock", "morgan-le-fay"]
        .iter()
        .map(|id| db.id(id).expect(id))
        .collect();
    let seeds: [u64; 65] = [
        1, 10, 13, 18, 28, 36, 38, 40, 45, 53, 55, 56, 60, 68, 69, 78, 81, 110, 118, 121, 123, 127,
        129, 132, 136, 140, 141, 144, 151, 157, 164, 165, 176, 179, 180, 181, 187, 189, 191, 193,
        199, 200, 207, 210, 211, 217, 224, 225, 230, 232, 239, 245, 249, 250, 253, 256, 258, 260,
        268, 275, 277, 279, 280, 281, 294,
    ];
    for seed in seeds {
        let (st, _) = random_game(
            &db,
            [deck.clone(), deck.clone()],
            pool.clone(),
            seed,
            200,
            None,
        );
        let loc_names: Vec<String> = st
            .locations
            .iter()
            .map(|l| db.location(l.id).id.clone())
            .collect();
        let loc_ok = st.locations.iter().any(|l| loc_hit.contains(&l.id));
        let mut card_ok = false;
        for p in 0..2 {
            for h in &st.players[p].hand {
                if card_hit.contains(&h.card) {
                    card_ok = true;
                }
            }
            for &c in &st.players[p].graveyard {
                if card_hit.contains(&c) {
                    card_ok = true;
                }
            }
            for l in 0..3 {
                for s in 0..3 {
                    if let Some(u) = &st.board[p][l][s] {
                        if card_hit.contains(&u.card) {
                            card_ok = true;
                        }
                    }
                }
            }
        }
        assert!(
            loc_ok || card_ok,
            "seed {seed} changed but has none of Jabberwock / Echo Cavern / Morgan le Fay / Ashen Grove; locs {loc_names:?}"
        );
    }
}

/// Seeds whose hash drifted because planned prices are now fixed (A73).
const PLANNED_COST_DRIFT_SEEDS: [u64; 18] = [
    16, 38, 44, 73, 91, 99, 113, 117, 128, 133, 151, 155, 171, 216, 228, 251, 281, 285,
];

fn cost_loc(id: &str) -> bool {
    matches!(
        id,
        "loc-castle-in-the-clouds"
            | "loc-goblin-market"
            | "loc-gold-spinning-wheel"
            | "loc-treasurers-office"
            | "loc-mana-battery"
    )
}

/// Replay a statics seed the same way `random_game` does, and note every time
/// a still-planned card's live `card_cost` disagrees with its prepaid price,
/// plus Mana Battery leftover. That is the A73 observable.
fn planned_cost_drift_causes(db: &CardDb, seed: u64) -> Vec<String> {
    let deck = all_collectible_deck(db);
    let pool: Vec<LocId> = db.supported_locations();
    let mut st = game::new_game(
        db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: pool,
            seed,
        },
    );
    let mut rng = Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 1);
    for p in 0..2 {
        let mask = rng.below(16) as u8;
        game::mulligan(db, &mut st, p, mask);
    }
    let mut causes = Vec::new();
    let mut debug = Vec::new();
    debug.push(format!(
        "locs {:?}",
        st.locations
            .iter()
            .map(|l| db.location(l.id).id.clone())
            .collect::<Vec<_>>()
    ));
    while st.phase == Phase::Plan && st.round <= 200 {
        let a = random_plan(&st, db, 0, &mut rng);
        let b = random_plan(&st, db, 1, &mut rng);
        let locs: Vec<String> = st
            .locations
            .iter()
            .map(|l| db.location(l.id).id.clone())
            .collect();
        let battery = locs.iter().any(|id| id == "loc-mana-battery")
            && st
                .locations
                .iter()
                .any(|l| db.location(l.id).id == "loc-mana-battery" && l.revealed && !l.ruined);
        let before_mana = [st.players[0].mana, st.players[1].mana];
        let (_, steps) = game::resolve_round_steps(db, &mut st, [&a, &b]);
        for step in &steps {
            debug.push(format!(
                "r{} {} aside={},{} mana={},{}",
                step.state.round,
                step.label,
                step.state.planned_aside[0].len(),
                step.state.planned_aside[1].len(),
                step.state.players[0].mana,
                step.state.players[1].mana
            ));
            for p in 0..2 {
                for h in &step.state.planned_aside[p] {
                    let live = game::card_cost(&step.state, db, p, h);
                    if live != h.paid_cost {
                        let card = db.card(h.card).id.clone();
                        causes.push(format!(
                            "r{} {} planned {} live {} paid {} after [{}]",
                            step.state.round, p, card, live, h.paid_cost, step.label
                        ));
                    }
                }
            }
            let lab = step.label.to_lowercase();
            if lab.contains("bass reeves") {
                causes.push(format!(
                    "r{} Bass Reeves [{}]",
                    step.state.round, step.label
                ));
            }
            if lab.contains("sandman") {
                causes.push(format!("r{} Sandman [{}]", step.state.round, step.label));
            }
            if step.state.is_over()
                && (step.state.planned_aside[0].len() + step.state.planned_aside[1].len() > 0)
            {
                causes.push(format!(
                    "r{} mid-reveal game over with {} set-aside cards still prepaid [{}]",
                    step.state.round,
                    step.state.planned_aside[0].len() + step.state.planned_aside[1].len(),
                    step.label
                ));
            }
            if battery && step.label.contains("round") && step.label.contains("begins") {
                let leftover = [
                    step.state.players[0].mana - step.state.players[0].max_mana,
                    step.state.players[1].mana - step.state.players[1].max_mana,
                ];
                if leftover[0] > 0 || leftover[1] > 0 {
                    causes.push(format!(
                        "r{} mana-battery leftover {:?} (pre-round mana {:?})",
                        step.state.round, leftover, before_mana
                    ));
                }
            }
        }
        for l in &st.locations {
            let id = db.location(l.id).id.as_str();
            if cost_loc(id) && l.ruined {
                causes.push(format!("ruined {id}"));
            }
        }
    }
    if causes.is_empty() {
        eprintln!(
            "  final round={} outcome={:?} mana={:?} destroyed={:?}",
            st.round,
            st.outcome,
            [st.players[0].mana, st.players[1].mana],
            [st.players[0].destroyed, st.players[1].destroyed]
        );
        for p in 0..2 {
            let gy: Vec<_> = st.players[p]
                .graveyard
                .iter()
                .map(|&c| db.card(c).id.clone())
                .collect();
            eprintln!("  gy{p} {gy:?}");
        }
        let n = debug.len();
        let start = n.saturating_sub(16);
        for line in &debug[start..] {
            eprintln!("  {line}");
        }
    }
    causes.sort();
    causes.dedup();
    causes
}

#[test]
fn planned_cost_hash_drift_seeds_have_cost_change() {
    let db = load_sets();
    let mut empty = Vec::new();
    for seed in PLANNED_COST_DRIFT_SEEDS {
        let causes = planned_cost_drift_causes(&db, seed);
        if causes.is_empty() {
            eprintln!("EMPTY seed {seed}");
            empty.push(seed);
        } else {
            eprintln!(
                "seed {seed}: {}",
                causes
                    .iter()
                    .take(6)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" | ")
            );
        }
    }
    assert!(
        empty.is_empty(),
        "seeds drifted without mid-reveal cost change, leftover-mana, or mid-reveal game-over prepaid mana: {empty:?}"
    );
}

#[test]
fn full_pool_games_match_origin_main_hashes() {
    let db = load_sets();
    let deck = all_collectible_deck(&db);
    let pool: Vec<LocId> = db.supported_locations();
    assert_eq!(pool.len(), 71, "all locations");
    let n_cards = deck.len();
    assert!(n_cards > 50, "all collectible cards, got {n_cards}");
    let mut hashes = [0u64; 300];
    let mut mismatches = Vec::new();
    for seed in 0..300u64 {
        let (st, _) = random_game(
            &db,
            [deck.clone(), deck.clone()],
            pool.clone(),
            seed,
            200,
            None,
        );
        let h = state_hash(&db, &st);
        hashes[seed as usize] = h;
        if h != EXPECTED[seed as usize] {
            mismatches.push((seed, h, EXPECTED[seed as usize]));
        }
    }
    if !mismatches.is_empty() {
        let mut out = String::from("const EXPECTED: [u64; 300] = [\n");
        for chunk in hashes.chunks(4) {
            out.push_str("    ");
            out.push_str(
                &chunk
                    .iter()
                    .map(|h| format!("0x{h:016x}"))
                    .collect::<Vec<_>>()
                    .join(", "),
            );
            out.push_str(",\n");
        }
        out.push_str("];\n");
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/statics_exactness.expected");
        std::fs::write(&path, &out).unwrap();
        panic!(
            "{} seed(s) drifted from origin/main, first: {:?}; wrote {}",
            mismatches.len(),
            mismatches.first(),
            path.display()
        );
    }
}
