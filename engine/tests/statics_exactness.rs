//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated vs origin/main @ 26697c5 (#101 billy-chain + #103 vod-g2).
/// Dump: `tests/statics_exactness.expected`.
/// Drift vs main: seed 94 only (Tweedledum `copyOf` self at Windmill Ridge —
/// A69 skips location Defender on the revealing unit, so Tweedledee does not
/// stamp stored defender).
const EXPECTED: [u64; 300] = [
    0x49746641aaa27aca, 0x918b90e35e46e970, 0x51b1082459ad3e2e, 0xf4bf03cd67822d30,
    0x09d977506171ff65, 0xb092a9fd210921c8, 0x4c4f7574f23b386e, 0x1ab096df9f377892,
    0xce358da13052a76f, 0x2870b86071518c0a, 0xdf0a8a417df09252, 0x5509b896fda2dd72,
    0x65a9cd0c5965a074, 0x72a73046e6d584c6, 0x79be5d9186268292, 0x58e95894af3628f1,
    0x18b313d9764ae5a6, 0xcf3abc20074a05b8, 0xb31160a1fb318b20, 0xcdd09eb2ac6430a1,
    0x175f60ee869fec01, 0x2f22f5c3c9973165, 0x141eaca7b6bb990f, 0x8bd6d526bde6b027,
    0xe2ad5c6b764742fc, 0x30ccb7128972b0c8, 0x37840062bf9d3e35, 0xc1ad20d1e376a7ea,
    0x08e335669fa1a67b, 0x19921e2b912630e7, 0x85f1644b4c3ef8ec, 0x07130bd32d97e8d3,
    0xf177291ec325aef4, 0x069a6b2f8764e4cc, 0xdeb49beecd8ce415, 0x93f92cd9deaca5b9,
    0x1157ba4921a6e6e6, 0xcae4123439a85ce0, 0x5edca4d76a5b40de, 0x74286b6e2ee9a6f2,
    0xa48aa9af38078440, 0x0f98599b23e90b07, 0x72467679d1e30769, 0x9cbe936e63207de4,
    0x0e04dffd898c47ee, 0x6c6fe598bb57a435, 0xbe666c9f13a8d76c, 0x1e4a014aa48c35ef,
    0xe8fffd8d9f2b0fcf, 0xd365468caef1c53b, 0xb1120bcda0d75db8, 0xfc2d8e7a7797d01d,
    0xd429750c3c12fb41, 0x80285a813f3387b1, 0xaebfbc486c4741be, 0xa840eddb88f519e9,
    0x42907ee7d1de18ae, 0x2fa8eced6fe1d740, 0xe865f38f7ffdf161, 0x36bfc6fbd2d0a800,
    0xdda7ffbd3efbc15b, 0x1b6cd57a06e35de7, 0xab395001646d7868, 0xe353fcb2e0654250,
    0xa6f2ec9828eb33ff, 0x1acb38d9580e1582, 0x2014f7a459c913b4, 0x277f6696ea7d536d,
    0x730a1fe5d48ce5bf, 0xbd2b52a3a64dc7e1, 0x59642c341efb07e2, 0xd6b37ec43608d742,
    0x212b1f20e15f9116, 0x9c002d96e3e2d0bf, 0xd5dfdc13151033f0, 0xc7c5f53043d231f2,
    0x193e21d26b11a717, 0xe512c97afac97ced, 0x66870a89679dc8f6, 0xcb239d83d5685e4d,
    0xd263d5b049dbbba7, 0xdb20df151dd17f0f, 0x462780bacda2ea26, 0x3586f50f8fbbb72f,
    0xd94d7a65f4307957, 0x8acf581926d94efc, 0xccdac77d14920d2e, 0xdd6c86bbb141bfe9,
    0x7f02287f68f4ed0d, 0xe3f40b4354178f31, 0xadd0b4e2d354afe0, 0x8a1a389fc97e5e14,
    0xed61f1369baa7263, 0x6f57252cda8e06e8, 0x650d2757108e4542, 0x00ab437ffaae7553,
    0xc74a580083d06264, 0xc6a706f0a39c64db, 0x263ba7b4ea9ed8c9, 0x8e298e324ea7f5d3,
    0xa0666e0bf87143fb, 0x97eead0f352019a6, 0xe11b205d9b912da3, 0x98312145b0e0d162,
    0x3c1d809d9c03a0f0, 0xe5c89a1ac9593321, 0xc54a5d09d0ad2191, 0xc2b2c5ef9ae8f735,
    0xc08686ced6fb918a, 0x6b86118a25b669a5, 0x4c89e79ff9366197, 0x3d04f75320e3622b,
    0x4702c9a4caf7da7f, 0x6662584d0ce0afc8, 0xf1d42a19e004bfd5, 0xc31a142062c75463,
    0x30d688ab052c4d12, 0x52f08fea0b7507b1, 0xe28e066ad92da15c, 0x5d2fb1f7f6eed669,
    0x3f379959338eae6b, 0xd2e10d54a631c933, 0xa118416e15a9bfbe, 0x3be41877b37082bd,
    0x57255b5628f6b1cb, 0x16f2e098859f6578, 0xd53ca7462b904a76, 0x3b0cdfe455e3659e,
    0xda5421a7a6c70526, 0xaec3df2236bfe398, 0xc672b4e12d19aab5, 0xc9aad61c63cb37c0,
    0x62d3613304bf9e7c, 0x91cd5aa75b947398, 0xe3ed4bf363253911, 0xe3dadb8537c63709,
    0x93f422a2e4f70657, 0xb996f58526df63ac, 0x328eef4937f7553b, 0xf43ab8b50959d6b7,
    0x5b0dc1496ff2c248, 0x9d67894bf7bfc78b, 0x8fc760bd8ba7dee1, 0x0eb160ed5445358c,
    0xaa41aa8ec5b04251, 0xee21b4f08e7ec867, 0x75fa5ca70e79369a, 0x2ae478aa06f739a8,
    0xbe4f5f0a03ecfe30, 0xb9e38ea67466131a, 0xf709b461520a006b, 0xdefe8d0b9ab85c77,
    0xf10a2ef0525e2269, 0x2930fd3050c654b4, 0xdd5ffcd9e6b36929, 0x754f81e6d98527fc,
    0x9c0dc5e20bc5a8e8, 0xdee66d7451ec7333, 0x6c7127587880f9da, 0x8ee305080af23e97,
    0x323c2e8bf61b39d5, 0x84f161466c063d2e, 0x0c5fb0f9cfc55c66, 0x43c41cc38ac113f7,
    0x76f65bcb39e4a8cb, 0xf00bf333379c1392, 0xcd7368286a56d977, 0x6438934192e6e1fe,
    0x1d2af44509d4add3, 0x6a7c079290c25838, 0xd50602a460affac9, 0x9e22cfa4e7d72682,
    0xa591495dd673ab26, 0xd66884fad006ab4b, 0x885dac183a43f493, 0x8f2feabe8f476368,
    0x74f11f3bd17acc45, 0xebce3abc2a8e1720, 0x028ef5bf81b69447, 0x17a65c627d5dfdb4,
    0xbe1432619117b013, 0x3bd20c1886202099, 0x4a4455d0d6117993, 0x0cbb5b7d5fc07138,
    0x1b6189c65fbb4e2a, 0xb5813990eee2936d, 0xf4e5ef5811869369, 0xdd95c0af033f5186,
    0xd0f8c18016876d79, 0x5249f2133180d2a4, 0x339ef2d026473170, 0xa0535bc13a774361,
    0x0a6d996386e8e820, 0x2da2f8329b0637c7, 0x7127a9e61d567a53, 0x7b3d558651e7a97a,
    0xc09147366e8eca3b, 0xde3ea864edebad59, 0x16820593b82f7489, 0x085ab3310d50ae24,
    0xc1a96ba23e4cbf02, 0x796db9d6c9d14cfa, 0x397f9477f24a4162, 0xdbcca9bbfa7ba457,
    0x82ae4c0d6fe087da, 0x91326bb59e072ec0, 0xdecc1eaa0b8e4457, 0xaae6e14981c44266,
    0xa1e9613f6609ef71, 0x410126a24b6d478d, 0xe5955d3ef9ba3e62, 0x52c3b140281940fe,
    0x8b8b9bac89c95332, 0x87b82eafc9b2e815, 0xab1c1982dea80ce4, 0xa46eab3152439fc5,
    0x12f5e6d3eb150ab4, 0x2f1dff460fba2504, 0x3389856d014f427d, 0x22e96deb32505cae,
    0xc59ca103117787f9, 0x672b9198cd5fcc47, 0xbb07c4d1db08845e, 0xb185e8a25f780170,
    0x113da7b3392d8ee6, 0xaf6fde92ef4c4750, 0x562f302de09404d6, 0x0a0bb8d9874246d1,
    0x5730b1acd307de3d, 0xf196a0018e141acf, 0x79496dc2b5b94249, 0xc04be2b9f5b86b84,
    0x77122a2af9ea9b40, 0x0f252c7230f3a538, 0x1713ff00b3964ab9, 0x121989893fd82e36,
    0xd639d48e8ca0f1a2, 0xf683840e57eb8ee3, 0xdaacffcdf5121444, 0x6995dc71f254457e,
    0x5d994b787b53f84c, 0x0c14ef212cb235fd, 0xeaf378b7970b7cc6, 0x91aba1a5107bc3fc,
    0xc037fca4b4300f13, 0xd79e066f748d37d5, 0x863d882209fabe59, 0x70b77863ef39b58d,
    0x7b692dc9cb1a02cf, 0xda02003f4dacebef, 0x8bc52a5f68faf30c, 0x8e5c820ca0d1e618,
    0x9921f1da8b90610e, 0x3dd959996e18b56b, 0x344e2346bb8d8d00, 0xa4e1a5dcada02ee9,
    0xadee3d05f9456dea, 0x91f6d2dd7736ec0b, 0x7a2f0b62bc884923, 0xc29d2b70740b7a4c,
    0xda988b619686fd25, 0x327754b6fa5fe541, 0x9f22380c6bdae425, 0x2ad61382ce3645fe,
    0xec0202340e46674a, 0xe1cbadf8ad4b92aa, 0x2a2503b8f56fa922, 0xb056cc193fa59868,
    0x336a3967747b79c2, 0x50a9ec61dc33401c, 0x5d7cd12421fb9edd, 0xb2e86ba0bff95c3b,
    0x221e9b27cd12d8c3, 0xdfdb48cef33a9d5e, 0x839ebfd0dbd861da, 0x2675fa625f7970a5,
    0x995a2d3c3ca23909, 0x61dbad5fa2847870, 0x75314b888ab38f99, 0x42a697ec8c0ab3f4,
    0x5e7f5b854f56a82f, 0x731708353501928f, 0x8112986bb7c0afa6, 0x75d37ec17d5e6d90,
    0xf80b62b8702b5894, 0xf0b31269b3fcb2b7, 0x366722b56a6ea190, 0x10e46cf4187a5eba,
    0xc0b83e9afa847a84, 0x25b3c3aa837c157a, 0x6afb34c42b792d6d, 0x2b524ff3c811bcc3,
    0x30bf529010b961f8, 0x9833f4c90028d37d, 0x525a1ace7bf73a75, 0x63203458e9206612,
    0x325d057d23992569, 0xd2d9079550888721, 0x0c421973920460b4, 0xc6263b6efa5b64a9,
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
