//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. Regenerated after Defender strike-back (125/300
//! seeds differed from origin/main).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated after Old Woman's Shoe noAbilities fix: 4/300 seeds differ from origin/main.
/// Dump: `PRINT_HASHES=1 cargo test --release --test statics_exactness -- --nocapture`.
const EXPECTED: [u64; 300] = [
    0xcd13ab869e09eccc, 0xc903dfd8694fa7ef, 0xaa4cd134f6546a98, 0x8c1bba02041c53ae,
    0xd148ffcdfca5bf0a, 0xf33f8caec63e6711, 0x554063a0dfbc543d, 0xc360eac2473f8d2c,
    0x46b7f946aad2d012, 0x78c08051c88c2b83, 0xd612c7d71a2fb078, 0x1b9d4bdd1a4d7ef4,
    0xca569bd13f367e27, 0x052e0b5ea9bbc4bd, 0xbcb446251bcb5314, 0xf35124cfe05bca9e,
    0x78b1a835f630d8a9, 0xe2f5056834eb955a, 0x3ff0e06a3dda24d6, 0x5e63d876a09ba2ae,
    0x7aada5f83ae21098, 0xca947be8a650df32, 0xb9b328e7d17a3f60, 0x73a98ed6b576b90e,
    0xe3eb9023c52319f1, 0x951c75f3075b2774, 0x530c7f4a90492e58, 0x94e54e751de2b98c,
    0xad411c316146918c, 0xe27dc72039395749, 0x11496ed2d0df1329, 0xbd5662a3383a4ce1,
    0x52230c517beb68c0, 0x1cc0d78e971f266e, 0x395eae63eaf1146f, 0x31116568fe1842b3,
    0x7bd5779e315fcacb, 0x573591deccabea82, 0x666cfa67ee550ed1, 0x09d40b0599dd41be,
    0x0c95634d9fa58b86, 0x236b9cd7d903bca4, 0x9c72e558714ba37a, 0x08393155bab952aa,
    0x03fd242af3f14e69, 0x0dcbf9301619f2d5, 0xb468483ca37a0b94, 0x2dd9343342d96117,
    0x8200f555089fc83a, 0xf5891ae3da6c8979, 0x5d2eb3a8b905d35c, 0x1f30cea88e9e1663,
    0x91a830e2004e7ba2, 0xc0ba388f305c2cc7, 0x8a52dba43d386cba, 0xe2459369c8435b2b,
    0xcc1357f87bd923d9, 0xc16264526705e1ca, 0xb74bed111dca0749, 0x3f5289ef482c01b8,
    0xa5f8e88a2782e0c2, 0xd991b4b9be787315, 0x8e971301cf38d873, 0xf27c75ad32f7f92f,
    0xbccf91f7e63566a1, 0xb3ec60daddae2114, 0x377e71bcaf65c3a6, 0x9a9508386546b872,
    0x7a257971eefb3298, 0xb937a12861371bd0, 0x60d2b6f93ef2e82a, 0x116345f5c01699d6,
    0xeb32c6e548b6e6a7, 0x2d5b0897925fce26, 0x7b63952ea3ea0e95, 0x6d1869dcfcfdd66c,
    0x1712426457bbc5d3, 0x6aa7ceba00cf8ece, 0x295b90d24fca9b07, 0xc1251b5cb14ff4fa,
    0x696e7bf18a205e76, 0x1ae9ab67bf85d2e9, 0x3c9308e38067791b, 0x7cbd92301e3f818b,
    0x1bc609776dc7c94f, 0xfe70b58fbc49d1b7, 0x30dc67ad77a9da7e, 0x8a06e86a1af23857,
    0x90af7568b40cc03e, 0xddeae7feb58e95f4, 0xe46fd456de20fab6, 0x014432601eeaa46b,
    0xb1ed0489c53fb6f0, 0x4510ec7d37e5bd36, 0x54ba287e4f35b4e3, 0xc8eb0ee070a7b5df,
    0x88884563f0469b53, 0x989e09359a0f07ae, 0xe87e0be3821f31b8, 0x4fee9644227d7097,
    0xef3601addd70b0ba, 0x9c43d13ffe222eea, 0x2d22e224812d485f, 0xa2c9b11b114f47e1,
    0xb772a49356833813, 0x0276be9511e09334, 0x0581d307b30cb6b6, 0x68be0fee1d281d19,
    0xf3d825605907879e, 0x8fa0a6b84a620aac, 0x7e989f93f70a4961, 0x1c88a4ccc8a6ba11,
    0x69741ab5ddf9e41a, 0x7ce8597d050b320a, 0xfe3f0ca37361de19, 0x723bd8651b6c5e71,
    0x1b2600d3ef292cb4, 0xb945129c2bc59559, 0xedf6f5b04ea9a7d5, 0x2b2247100616b63e,
    0x6652f238c5ddfba8, 0x8896ea943490a9df, 0x1ea8b7084037d1e8, 0xb89691869193413e,
    0xd8f07312e0254d61, 0x5ab6f76c4a0ae0ce, 0x13a9f7529272d8e8, 0x94a38410b3f44051,
    0x7408a7a547ef79ec, 0x8db1efc786a0a5d7, 0xffcba9456de0e00e, 0x7ba6cbd08125359b,
    0x090bd75ca59041d8, 0x77ddbe1e79e7728d, 0xc1c4d81609a5319d, 0x1fa6f382eb66d5aa,
    0x8b7eea6e4387e5f9, 0x93e92ab543888d68, 0x72cd55427aa836b3, 0x8d4d7cb65714267a,
    0x63b8e5fca0a5c9e4, 0x2c8092ae2ebb0ab8, 0x6d0a217ff64afcee, 0x20ebc57125b1ce77,
    0x0b46c6ec5bc5bd4e, 0x156748412b2e7415, 0xbac2a4347b7a2cef, 0x7fbe85e4ad5ec537,
    0x91b894fa04e6f359, 0x075d527a04674665, 0x6ed0ca81324076d3, 0x04a4c6ac10ead910,
    0x111ed9ca28d53e74, 0x6353f0228c41d8e3, 0x01cc0dc34aedf73b, 0x09337815c1cabb2c,
    0xf46ab9bf46add7a0, 0xd57f2e27ae410e80, 0xc29ed80b58d69d64, 0x95c90b9e9bb933f0,
    0xf9b6a7104783b775, 0xbf06f5b9781e6568, 0x2c99f74b14946b01, 0x3843d5f8569025f6,
    0x1d3ff7eb390843e2, 0xb2aba92b30d2854b, 0x46f2d0a05b59fcaa, 0xa77ce80f719679a9,
    0x294579590b2659dd, 0x714cccff2c5aceb7, 0xa8101abcdefb7661, 0xd469df760b5c3e25,
    0xaacba02bbb76a6f7, 0x1707415f38ab0497, 0x3f5e130df94c5815, 0xf02ac13b987f056b,
    0x642e950228c7696f, 0x31177832e95913c1, 0x7e530eb0778a0943, 0x77b6ef972b2fdf66,
    0x2a576de630b68344, 0xad75f1643cc53b6a, 0xf9129417a12aae71, 0x647b6a3133a6b185,
    0xe77b644c8a1c5fac, 0xf04c8da4a275ac76, 0x1307e1cc45a04fa8, 0x8d7f6bae8cc58380,
    0x48d75279655541ef, 0x306cdc37f5d198c8, 0x9538715545b899e9, 0xafbe718cde0a88ec,
    0xf96c6614790c9199, 0xdfc987933c7f107a, 0xff8cfe6f13fe1a09, 0xeac27f628e2b3841,
    0x778f09e3b8ce98ce, 0x9b628481b3013ef3, 0x36855334b81c2604, 0xdb29ddd1f92c5e0c,
    0x96a16f2e48fcb598, 0x4343d6e66b43ffbf, 0x404aae34cdc2c52b, 0x5e080872ff0dfcee,
    0x7c0e141eb573d0e6, 0xac51fd31e43c3a8e, 0xf08f16bc52f64e53, 0x9863c9eb1dfee6f5,
    0xcaafa4acd0fdc37d, 0x6d433fca6e75cec6, 0xd9abd789c8368e63, 0x39b3244d5e55c2d3,
    0xcee95ac67842516d, 0xc5e04e9c1b006407, 0x5129fc58a777773d, 0xc861f76c1d5426f2,
    0xf6cf255524eb22dc, 0x38deb378a7ec140a, 0x5f9bc0d528f6da79, 0x4ad0c8070450f9fa,
    0xaf05b261280f0647, 0x3be65c6773d1b7fc, 0x2b4a4db20cb0d36a, 0xc02b6ade3ecc6c0b,
    0x8d92839356b79bdc, 0x94722378776ae4ad, 0x66d6e1f3edba68a2, 0x4293065be14414f0,
    0xda55931f730090a8, 0x535df0bc1ab993fe, 0x74a4cbcaa3ad68e2, 0xa0bff06f778455a9,
    0xe794df29c771a07b, 0x6c4b2b0e1d1ea813, 0x81043762990288ff, 0x58a516cb9d15b3df,
    0xf69638540f6c8eec, 0xb0d7ac12bacb32b9, 0xb13b0239e6981748, 0xfc556817d19a1951,
    0x33f6c02875475db0, 0x53f9b32b0c0bd651, 0x66f3e3e543f0d067, 0x1e7bb8a6b9da8765,
    0x6255557b8aa33cb6, 0x3673cb6b5e38f14e, 0xbdc94234268f3146, 0x68d91a663c752dfa,
    0x3d7498c8c1c5c606, 0x6c0be3d7065a0b85, 0x9a77d54b51aaefa1, 0x427785f0b0631bc8,
    0xc0fce0378766c0cf, 0x1fb2f9d7dba66d44, 0xa6b19d0071a7d33b, 0xf5537eccfe824993,
    0x57df2e31f43a19eb, 0xbb99a3debbdd845b, 0xd26962893be2ee74, 0x52f032a9eed88b8a,
    0x5745448b346e8f11, 0xcabb3ee46ec95392, 0x63db0536682901a0, 0x64bc116729a40b81,
    0x38b4f4c0547c6901, 0x46725f3b6ad67aec, 0xd0436c58866cae50, 0x31e0ee7fb1a5a008,
    0x38824ae27128891c, 0xd0c6c9fec4c684b5, 0x80ff3cf0c029e900, 0x4efe86c644ed63ad,
    0x09b4b58cae653a1b, 0x3230d5c41c10a109, 0x50e6210757b4da29, 0x8e16d80e85c33aab,
    0xad8d0eccf23bab6b, 0xfd4a7f5eeff55105, 0xa93f48209c3ca9a2, 0x91d89b58fc1f712b,
    0xfefcec5c69765181, 0x7e4eb7a897d1dc07, 0x3821f5c51af197c1, 0x43f606d1b8bc9a88,
    0xfe72b8cb05d1116d, 0xa6d550391b8109fb, 0xdcd70ae23cd06fc1, 0x2ad7a75b4c0969ef,
    0x797681bd39b1f741, 0x5e8d8aaac48987f7, 0xa0be38b0ac9b40bb, 0x368d0b9b5e141ce1,
    0x91d4557bab4ee328, 0x33d96d98605e08fb, 0x5f81b8814d8fe085, 0x02eb6840d0a300f2,
    0xbbbfac880ead6d20, 0x9a9c25c5065bc00e, 0x9a744f20cdbadbe8, 0xe2d4c63a93998c35,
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
    if std::env::var("PRINT_HASHES").is_ok() {
        eprintln!("{} seed(s) drifted from origin/main", mismatches.len());
        for chunk in hashes.chunks(4) {
            let line: Vec<String> = chunk.iter().map(|h| format!("0x{h:016x}")).collect();
            eprintln!("    {},", line.join(", "));
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} seed(s) drifted from origin/main, first: {:?}",
        mismatches.len(),
        mismatches.first()
    );
}
