//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated after copy-reveal on top of A71 (main @ 0297512). Dump:
/// `tests/statics_exactness.expected` (copy the table this test writes on mismatch).
/// Drift vs 0297512: 20 of 300 seeds, each containing Cloning Lab, Reflecting Pool,
/// or Echo Cavern (see `copy_reveal_hash_drift_seeds_contain_the_three_locations`).
const EXPECTED: [u64; 300] = [
    0x49746641aaa27aca, 0x655d424d5233d640, 0x5fdd27ca9e320393, 0xca510a20c1b80127,
    0x09d977506171ff65, 0xa8491e70f738218e, 0x4c4f7574f23b386e, 0x1ab096df9f377892,
    0xce358da13052a76f, 0x90e11b049efb915d, 0xdf0a8a417df09252, 0x23c7108060caf1ab,
    0x65a9cd0c5965a074, 0xd1fe0ebe3ff782e7, 0x33334b3dec1968e2, 0x58e95894af3628f1,
    0x18b313d9764ae5a6, 0xcf3abc20074a05b8, 0x07e4c9723f8b6cdb, 0xcdd09eb2ac6430a1,
    0x175f60ee869fec01, 0x9e83b960645bfc76, 0x141eaca7b6bb990f, 0x8bd6d526bde6b027,
    0x05b0b6258609e213, 0xb899112ac39c3a5b, 0xb6740523ac3b151d, 0x8f30c4894a9ef614,
    0x08e335669fa1a67b, 0x19921e2b912630e7, 0x85f1644b4c3ef8ec, 0x07130bd32d97e8d3,
    0xf177291ec325aef4, 0x069a6b2f8764e4cc, 0xdeb49beecd8ce415, 0x93f92cd9deaca5b9,
    0x08b09d9fd5a495b3, 0x8619439347b8b81b, 0x5edca4d76a5b40de, 0x74286b6e2ee9a6f2,
    0xa48aa9af38078440, 0x02e81a2de9872ba8, 0x1d709408f8303648, 0x9cbe936e63207de4,
    0x844a4b05c239b890, 0x6c6fe598bb57a435, 0xe8ae6a0c6ed828ba, 0x1e4a014aa48c35ef,
    0x0dc5ab7e0e8bcdf9, 0xd365468caef1c53b, 0xb1120bcda0d75db8, 0xfc2d8e7a7797d01d,
    0x2d9207a9ef495dce, 0x049ed85400bcfc7c, 0xaebfbc486c4741be, 0xa840eddb88f519e9,
    0x175dcd345eb267c0, 0x0d0e3eba239c6c8f, 0xe865f38f7ffdf161, 0x36bfc6fbd2d0a800,
    0xd38ef195041cd032, 0x36b492fd8076a304, 0x01a675e8288151ac, 0xe353fcb2e0654250,
    0xa6f2ec9828eb33ff, 0x1acb38d9580e1582, 0x2014f7a459c913b4, 0x277f6696ea7d536d,
    0x730a1fe5d48ce5bf, 0xbd2b52a3a64dc7e1, 0x59642c341efb07e2, 0x0db7c103b7c808f1,
    0x212b1f20e15f9116, 0xa868d16e2e2b5c0b, 0xc7b99249c1a1bbe8, 0x2abd072c1397a218,
    0x52cad4ba05179630, 0xe512c97afac97ced, 0x6c1640fa6ea205ca, 0xcb239d83d5685e4d,
    0xfc3652cb11206e7c, 0xdb20df151dd17f0f, 0x23c8cc91a1a5987b, 0xf4f2dcf7245870c9,
    0xd94d7a65f4307957, 0xe9ba9ea5bc550065, 0xccdac77d14920d2e, 0xdd6c86bbb141bfe9,
    0x7f02287f68f4ed0d, 0xe3f40b4354178f31, 0xadd0b4e2d354afe0, 0x2cdfdbb643df9fe5,
    0xed61f1369baa7263, 0x6f57252cda8e06e8, 0x650d2757108e4542, 0x00ab437ffaae7553,
    0x627b60e4a0216ca6, 0xb822b5dd35b7f682, 0x263ba7b4ea9ed8c9, 0xdbfcdadaeabad712,
    0xc2eda99cc50e3ebc, 0x97eead0f352019a6, 0xe11b205d9b912da3, 0x98312145b0e0d162,
    0x3e12369f204180a3, 0xe5c89a1ac9593321, 0x422e5674c3e85687, 0xc2b2c5ef9ae8f735,
    0x873a33f18c3abca8, 0x6b86118a25b669a5, 0x4c89e79ff9366197, 0x3d04f75320e3622b,
    0x4702c9a4caf7da7f, 0xe8e42602dd86ebb6, 0xf1d42a19e004bfd5, 0xc319ff4b4f7b8fa6,
    0x1602635a5bd1d90a, 0x52f08fea0b7507b1, 0xe3617bd9ca33377d, 0x5d2fb1f7f6eed669,
    0x3f379959338eae6b, 0xd2e10d54a631c933, 0x7d5e1d32e8a5e1a2, 0x274cf52e9302ae66,
    0x57255b5628f6b1cb, 0x748cca75f9fb52f4, 0xd53ca7462b904a76, 0x3b0cdfe455e3659e,
    0xf10fb8b9b7ef2b7c, 0xaec3df2236bfe398, 0xc672b4e12d19aab5, 0xc9aad61c63cb37c0,
    0x62d3613304bf9e7c, 0x89a754c9307dd44e, 0xe3ed4bf363253911, 0xe3dadb8537c63709,
    0x93f422a2e4f70657, 0xa89ef468c1e74b72, 0x328eef4937f7553b, 0x29453ed49287c9ef,
    0x5b0dc1496ff2c248, 0x9d67894bf7bfc78b, 0x8fc760bd8ba7dee1, 0x0eb160ed5445358c,
    0xaa41aa8ec5b04251, 0xee21b4f08e7ec867, 0x75fa5ca70e79369a, 0x2ae478aa06f739a8,
    0xbe4f5f0a03ecfe30, 0xb9e38ea67466131a, 0xf709b461520a006b, 0xce00f601e98d3e37,
    0xf10a2ef0525e2269, 0x4ae86a011a8a0dc0, 0xdd5ffcd9e6b36929, 0x23bcb9ed4875f1ef,
    0x23d3198440693f83, 0xdee66d7451ec7333, 0x6c7127587880f9da, 0x8ee305080af23e97,
    0x323c2e8bf61b39d5, 0x84f161466c063d2e, 0x0c5fb0f9cfc55c66, 0x43c41cc38ac113f7,
    0x5be34790fcf8757c, 0x6d5195b686c0e522, 0xcd7368286a56d977, 0x6438934192e6e1fe,
    0x1d2af44509d4add3, 0x6a7c079290c25838, 0xd50602a460affac9, 0xcb34dbf6386c6de6,
    0xa591495dd673ab26, 0xd66884fad006ab4b, 0x885dac183a43f493, 0x8f2feabe8f476368,
    0x74f11f3bd17acc45, 0xebce3abc2a8e1720, 0xda75bd022cd1e204, 0x88d0635c9c6ed7c7,
    0xbe1432619117b013, 0x3bd20c1886202099, 0x6c36c599dfe6c159, 0x0cbb5b7d5fc07138,
    0x1b6189c65fbb4e2a, 0xb5813990eee2936d, 0x3fa6a580c29c95f9, 0x064829a78bcc02a4,
    0xd0f8c18016876d79, 0x0b0b659eddf82f5d, 0x339ef2d026473170, 0xa0535bc13a774361,
    0x0a6d996386e8e820, 0x2da2f8329b0637c7, 0xc71004d834cea3a3, 0x7b3d558651e7a97a,
    0xc09147366e8eca3b, 0x4b577454b91fbf50, 0x16820593b82f7489, 0x085ab3310d50ae24,
    0xc1a96ba23e4cbf02, 0x796db9d6c9d14cfa, 0x397f9477f24a4162, 0xf53ce528d0117f6c,
    0x82ae4c0d6fe087da, 0x94711d2031dcbc57, 0xdecc1eaa0b8e4457, 0x0becde5750e8ea15,
    0xa1e9613f6609ef71, 0xc1f0480978e37921, 0xe5955d3ef9ba3e62, 0x52c3b140281940fe,
    0x59002dade0bab113, 0xcaeeb7875cc3fe04, 0x20f579a7864e308c, 0xa46eab3152439fc5,
    0x236d987126bb9856, 0x2f1dff460fba2504, 0x3389856d014f427d, 0x9e5b984fc446e732,
    0xc59ca103117787f9, 0x2cfc3d33f8c3969b, 0xbb07c4d1db08845e, 0x081dc8bafb56dcb3,
    0x46060acade0bea48, 0xaf6fde92ef4c4750, 0x562f302de09404d6, 0x0a0bb8d9874246d1,
    0x6a7a437804b1897a, 0xf196a0018e141acf, 0x8d885e9510a7155f, 0xf9eb1e35fb63911d,
    0x77122a2af9ea9b40, 0x0f252c7230f3a538, 0x72ef37753fe3121a, 0x121989893fd82e36,
    0xde4c5bb91d99edb4, 0xf683840e57eb8ee3, 0x2e9fe6db8c45c07a, 0xe24b1bb7e9d9814b,
    0x5d994b787b53f84c, 0x65264667163eaac1, 0xeaf378b7970b7cc6, 0x91aba1a5107bc3fc,
    0xc037fca4b4300f13, 0xd79e066f748d37d5, 0x863d882209fabe59, 0x70b77863ef39b58d,
    0x7b692dc9cb1a02cf, 0xda02003f4dacebef, 0xb55fb2cfd97d0edb, 0x407c10de91a68a33,
    0xb8bde0fdfc85f250, 0x8f2a9caa99032b21, 0x344e2346bb8d8d00, 0xa4e1a5dcada02ee9,
    0xadee3d05f9456dea, 0x91f6d2dd7736ec0b, 0x1df7b31fa2d142de, 0xc29d2b70740b7a4c,
    0xd6dfec3d839ecdb9, 0x327754b6fa5fe541, 0x9f22380c6bdae425, 0x2ad61382ce3645fe,
    0xec0202340e46674a, 0xe1cbadf8ad4b92aa, 0xd1fffafee5b32af0, 0xb056cc193fa59868,
    0x336a3967747b79c2, 0x50a9ec61dc33401c, 0x5d7cd12421fb9edd, 0xb2e86ba0bff95c3b,
    0x221e9b27cd12d8c3, 0xdfdb48cef33a9d5e, 0x634bb7e009837a0e, 0x2675fa625f7970a5,
    0x703d133cb5ddfb82, 0x61dbad5fa2847870, 0xe48ca5aab1b0c619, 0x9c5159fb904d6760,
    0xc482f1e5aa73f8a7, 0x731708353501928f, 0x8112986bb7c0afa6, 0x75d37ec17d5e6d90,
    0xf80b62b8702b5894, 0xde8f3d238d591332, 0x366722b56a6ea190, 0x10e46cf4187a5eba,
    0xc0b83e9afa847a84, 0x25b3c3aa837c157a, 0x6afb34c42b792d6d, 0x1ecf08b87cb880d1,
    0xa52eec44b3e34192, 0x9833f4c90028d37d, 0xcceeda0d6cb473c2, 0x63203458e9206612,
    0x325d057d23992569, 0xd2d9079550888721, 0x0c421973920460b4, 0x751911750522df92,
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

/// Seeds whose `EXPECTED` hash drifted vs main @ 0297512. Each must contain
/// Cloning Lab, Reflecting Pool, or Echo Cavern.
#[test]
fn copy_reveal_hash_drift_seeds_contain_the_three_locations() {
    let db = load_sets();
    let deck = all_collectible_deck(&db);
    let pool: Vec<LocId> = db.supported_locations();
    let copy_locs: Vec<LocId> = ["loc-cloning-lab", "loc-echo-cavern", "loc-reflecting-pool"]
        .iter()
        .map(|id| db.loc_id(id).expect(id))
        .collect();
    let seeds: [u64; 20] = [
        5, 13, 18, 46, 52, 80, 99, 116, 122, 123, 125, 165, 205, 216, 223, 230, 260, 266, 280, 292,
    ];
    for seed in seeds {
        let (st, _) = random_game(&db, [deck.clone(), deck.clone()], pool.clone(), seed, 200, None);
        let names: Vec<String> = st
            .locations
            .iter()
            .map(|l| db.location(l.id).id.clone())
            .collect();
        let hit = st.locations.iter().any(|l| copy_locs.contains(&l.id));
        assert!(
            hit,
            "seed {seed} changed vs 0297512 but has none of the three copy locations: {names:?}"
        );
    }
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
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/statics_exactness.expected");
        std::fs::write(&path, &out).unwrap();
        panic!(
            "{} seed(s) drifted from origin/main, first: {:?}; wrote {}",
            mismatches.len(),
            mismatches.first(),
            path.display()
        );
    }
}
