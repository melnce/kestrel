//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. Hashes refreshed when `legal_plays` started listing
//! every hand copy (random_plan samples a longer list).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300` after listing every hand copy.
const EXPECTED: [u64; 300] = [
    0xcd13ab869e09eccc, 0xc903dfd8694fa7ef, 0x4b5772d1962714cf, 0xf02a6b43625bc1e9,
    0x32c92536d1b984a5, 0x4735c018b95d105d, 0xba572c1b0965f032, 0x6aa2a449902db7ad,
    0x76f4e9a6e9c3501a, 0x51555f0b59913985, 0x4a59983e593700dc, 0x5b1a958901dda2fb,
    0xa7a69179a005785c, 0x790615e72d8baa2a, 0x0e9c0e202abc8f83, 0xf35124cfe05bca9e,
    0x72ee92ae4decbbe7, 0xe2f5056834eb955a, 0x920060054918126e, 0x5b90017efc0064c0,
    0x7aada5f83ae21098, 0xe39ae4e2261eeebf, 0x9b097e6837e8bf59, 0x8ab72c66a6d5fe3a,
    0xb4839c359de97107, 0x833e4691574323c4, 0xce90d074c46e3082, 0xa774257ebd4b859f,
    0x8c164931cb52dd9b, 0x47bb793470f96f6b, 0x7f9a251c6fec0cc6, 0x496c9f95880d4e21,
    0x52230c517beb68c0, 0x2a4e16c962743cb8, 0xbe75e18b28d0867e, 0x156ba2ce825a662c,
    0x41ec0d1abf343f55, 0x6231add5fb469b5b, 0xb3161137cb6b7256, 0x09d40b0599dd41be,
    0x39472e676c743580, 0x236b9cd7d903bca4, 0xea8529235949d6c2, 0x33d2da774bee2900,
    0x4e0873da6d8052b2, 0xf0f18d975604c0cc, 0xf2018c67ed2a3298, 0x1a468137e8abafaa,
    0xa84f9180bfda0138, 0xda1ca8bb217daf30, 0x38486c96fa87aac7, 0x1f30cea88e9e1663,
    0x0136a98d63652558, 0xdbcd455fb17154fb, 0x76e073dce1e7bf53, 0xef859ea4d2b7c212,
    0x2068192c825ee327, 0xd6813e0d21ac5463, 0x9be39b2858640de2, 0x0c14b24f3068d34a,
    0x7c92f92b453518da, 0xd0bc6639bf07108d, 0x8e971301cf38d873, 0xa46728f481633bb3,
    0x58b130f6661dafd0, 0xa8210521a96c898f, 0xf4a9305934df2707, 0xb980f9195a6ad8e6,
    0x7a257971eefb3298, 0xf7acd5445d214a4b, 0x60d2b6f93ef2e82a, 0x8b62e4f9c61468b7,
    0xf50f136db6058043, 0xdfa20a240e4389b2, 0x8dee1b8250407375, 0xb53e54254fa6cc3e,
    0x68775784d4fd967a, 0x5788c33092c4f946, 0x295b90d24fca9b07, 0x26b2136f711c9347,
    0x696e7bf18a205e76, 0xa5991435d2095ee0, 0xefac7ec13e1a3ae2, 0x367fe57a7a96a75b,
    0x5ddceb8f62bc9f03, 0x3100cc2682fdb2bf, 0x30dc67ad77a9da7e, 0xb46f778d6c2e3de6,
    0x3eb3b277c940e78b, 0x833e479bfa757729, 0xe6d4afed65538217, 0x2f049cf8e2faa586,
    0xf50f85c9b703a308, 0x52f624059ecdab91, 0x33ac78ce76c4f382, 0xc4278d11d59c846c,
    0x6a435056fdb4c3c2, 0x05c2af6f086c8e03, 0x8f68f0ec03c3a6cc, 0x3e5cf28384a7f5a7,
    0x6f58017aa9b8fc30, 0x620ce7261f4649dc, 0x57a10237dac11081, 0xec41521ef8e6b5d3,
    0x0d399e48db48ea9b, 0x7917cc9e47d822a9, 0x0581d307b30cb6b6, 0x6d8279029e79804b,
    0xf3d825605907879e, 0x9679de6cf4f06ae3, 0x7e989f93f70a4961, 0xcb7f63800ce34955,
    0x69741ab5ddf9e41a, 0x70085dea9286a21d, 0x0a3808de6fb375df, 0x60ecf5bde3118a86,
    0x9975713e91b4be69, 0xf7834f96ec92a721, 0xe6ebbae5ee9dda3a, 0x5b490315deb7e596,
    0x3c05aa8ccebfbe95, 0x8896ea943490a9df, 0xb3b97587c66d1ea9, 0xb89691869193413e,
    0xd8f07312e0254d61, 0x58b34938ad77bf2f, 0xdcc536f16596747c, 0x518d73054f60e00f,
    0x7408a7a547ef79ec, 0x7b4d3cdbff60c9fc, 0x690ebe260958eadc, 0x4639c1196109a647,
    0x31db17244d938e71, 0xf278ba159b367806, 0x8c2896828f140145, 0x2212ae209972bcf9,
    0x11d5e6096092f4a7, 0xfd1a7c682ea1d08c, 0x72cd55427aa836b3, 0x2f9bb8dff7999568,
    0xde911e7cae0f7d84, 0xc765195860718a32, 0xd2b6ade01eb41cd0, 0x20ebc57125b1ce77,
    0xb022989d2eeb1789, 0xa35a1a0fde8da6a1, 0xbac2a4347b7a2cef, 0xf31a38ca6e76ef9c,
    0x91b894fa04e6f359, 0x075d527a04674665, 0xd90fbaf88835e9ca, 0x3f5d137bf9ccfb94,
    0xb5a309000ebd04f5, 0x0838e47cc509a1bf, 0x01cc0dc34aedf73b, 0x517f141f095795dc,
    0xe7f6217cd669184f, 0x0fa5c97cfed93cb0, 0xcbbcfa5d493aebaf, 0x9a801ac0c9a885ef,
    0x4e99a12674bced66, 0x3910d1ad6a2aba5c, 0xa1d781b50f4e0317, 0xe0ac6699acf9b4db,
    0x72fb423315e4afea, 0xd49726365b68ab0d, 0x46f2d0a05b59fcaa, 0x58e9f8d200d80bcd,
    0x294579590b2659dd, 0x1f12433a1522be8a, 0xb4569f2faa025e9b, 0x3b9f9984872268d7,
    0xcd2287c795e6155a, 0x54fb1f8b4b857c87, 0x26c1b73195ea62b2, 0x5eac7c4c467f1f04,
    0x642e950228c7696f, 0x1258b330e00b15ed, 0xa874bf220fec5618, 0xb29178df473e2f13,
    0x2a576de630b68344, 0xf80c32512b57b956, 0xaef93428dcdfe5a5, 0xf0cfc2237ecd0fec,
    0x97b4c3b6c2af7b4c, 0x8c2ab785236eb504, 0xcb338e9bd7aa7b91, 0x579d0da5f8a5e081,
    0xe4c2465f2d540cd3, 0x7e7b92cb51bd1de8, 0x9538715545b899e9, 0x5c3688f33594a729,
    0x8bf72609dffd7c9d, 0x7ba7c9cac071c9f2, 0x311d6367edf5e1bf, 0x956096e07891eabe,
    0x2ecb7f0b0c1e2454, 0xb529cf9f7afca0b2, 0xfde9fa2702f1e1b6, 0xa9fb6806f11d568e,
    0x2837eca3b31b6685, 0xf652618721721439, 0x7414a4918002a197, 0x5e080872ff0dfcee,
    0x08251279a351ed1d, 0xbdbb2f2c086c5754, 0xf08f16bc52f64e53, 0x69e1224b6d250c71,
    0x3147833d9c826283, 0xb5718af74024b16a, 0xd9abd789c8368e63, 0x93eee52ae3fc3da2,
    0xcee95ac67842516d, 0x1c8849426dbf88d4, 0xfbb7b0e4c0256b79, 0xb05a8258930f3f10,
    0xe6bcb0de4323f505, 0xdec8bd8093739b94, 0x74a492514ccaa265, 0x5f4cf9db1b51f454,
    0x1eb7632a34e8fede, 0xa0816368a2d00538, 0x602e7d44e3aa5146, 0xe28cedd054ca3af0,
    0xe4d0480f6f144c4b, 0xf5469583692387bc, 0xf8ed5ac311c791f2, 0xdb78d7dfee877508,
    0x8fb564f1902ec374, 0xd15c2847c9f671fb, 0xe69442644261f0ff, 0xa0bff06f778455a9,
    0x1931375bd85e327a, 0xddf0f50fc9dd9a8e, 0xc5be394b435646c6, 0x1412fbeb304bc6e8,
    0xf4794e13420b3dbb, 0xd3b8ec55efb6ef57, 0x2fcc4f0235a2edd3, 0x1e771c6b51281473,
    0x33f6c02875475db0, 0xe1920a8b32556669, 0x0ef5289a77726543, 0x0c9bb8cde76c533b,
    0x2b58df712b60469c, 0x3673cb6b5e38f14e, 0xabcba99999fe964c, 0x2896afa095f1c5aa,
    0x3d7498c8c1c5c606, 0x502b68dc3518fb05, 0xb9312bd9a934d26e, 0x1bbbe25253fe26e0,
    0x04d7b71b6c0db3b6, 0x1fb2f9d7dba66d44, 0xdf91d2555cd12776, 0xf5537eccfe824993,
    0xbbb3320d4dbac64b, 0xbb99a3debbdd845b, 0x5245eadea5fb9858, 0x954e710ec4a788da,
    0x2049e69dfe97b31d, 0x890abb7d1032c730, 0x7d0f5d458cf8c759, 0x5184d2c4e96f8d65,
    0xaded0d3288a656ed, 0x5720d4941e0f827e, 0x3ba99cb75d122378, 0x7cbd6f7cc33232d8,
    0xe347f33c9ecca8fb, 0x556e58d6a5f91b4b, 0x7f4640eb45ef3b30, 0xed928294586cf04e,
    0x07eb52592e5b3ba6, 0x3230d5c41c10a109, 0x1199de8a98db0391, 0x66d7951b68687935,
    0x41bd94b951bf31e2, 0xcdbc9c776d1fdb14, 0x4a1a2578b8b8445a, 0xa6915067491f2e48,
    0xfda4a5864457fcd3, 0x37cd58af1a9b1206, 0x25b28a7b9f9bd94b, 0x6ba4618dc8490b1f,
    0x733be2e00714c698, 0x875698db1eb0c416, 0xe095a3da5115d62f, 0x4aeab211229bd502,
    0x3e1aed630e575254, 0x5e8d8aaac48987f7, 0xa0be38b0ac9b40bb, 0x89dc02bafe25bc0b,
    0xe2fb6937c6835afb, 0x33d96d98605e08fb, 0xd2eafbd9640ff43c, 0x4692dd9a6b0ce7ee,
    0x23771f9128dae41b, 0x60dad46694f3f5c6, 0x15f9ad7cb9c73623, 0x6b517f93b078c909,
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
    assert_eq!(pool.len(), 66, "all locations");
    let n_cards = deck.len();
    assert!(n_cards > 50, "all collectible cards, got {n_cards}");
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
        if h != EXPECTED[seed as usize] {
            mismatches.push((seed, h, EXPECTED[seed as usize]));
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} seed(s) drifted from origin/main, first: {:?}",
        mismatches.len(),
        mismatches.first()
    );
}
