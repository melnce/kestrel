//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// 72/300 seeds differed from origin/main after face-down occupancy and counting (A38).
const EXPECTED: [u64; 300] = [
    0xcd13ab869e09eccc, 0x1ac07ddcc7a04535, 0xaa4cd134f6546a98, 0xc2db213a89a432c5,
    0xe8adc03aba94a127, 0x27e663167eb6880d, 0x49e26e49569efcac, 0xc360eac2473f8d2c,
    0xa0e552b7c72d836d, 0x78c08051c88c2b83, 0x84886a25f706ab1c, 0x00cdac6b98c3c1f8,
    0x46875624df2c65cf, 0x10d7e5c345c559da, 0x7d99438a65e83153, 0xf35124cfe05bca9e,
    0x3772c34b6049b862, 0x1af6a8098bf922d3, 0x3ff0e06a3dda24d6, 0xdf829eb52dfbad3b,
    0x7aada5f83ae21098, 0xc6f09e1fe4721cf7, 0x3f94518c35a39124, 0x4e0381c7343c7b7f,
    0xe3eb9023c52319f1, 0x01d6d2f0403df400, 0xd4fcd0de78e493c1, 0x94e54e751de2b98c,
    0xe986fbdc0fd2b1a0, 0xe27dc72039395749, 0x7f9a251c6fec0cc6, 0xbd5662a3383a4ce1,
    0x52230c517beb68c0, 0x1cc0d78e971f266e, 0x395eae63eaf1146f, 0x31116568fe1842b3,
    0xec3a0a05f7fd2422, 0x573591deccabea82, 0x666cfa67ee550ed1, 0x09d40b0599dd41be,
    0x0c95634d9fa58b86, 0x236b9cd7d903bca4, 0xea8529235949d6c2, 0x33d2da774bee2900,
    0x03fd242af3f14e69, 0x0dcbf9301619f2d5, 0x9dc533e7b94e0f46, 0x35bd61b283b76634,
    0x8200f555089fc83a, 0xf5891ae3da6c8979, 0x997d8f28134a52cb, 0x1f30cea88e9e1663,
    0x1cb9a73b34eaba44, 0xc0ba388f305c2cc7, 0x22b47ce7f5bca1b7, 0xe2459369c8435b2b,
    0x4810d71bf6e64b70, 0xc16264526705e1ca, 0x765a5b010615e35d, 0xfe454f42413a9645,
    0xc038fc7e22c1f204, 0xd991b4b9be787315, 0x8e971301cf38d873, 0xf27c75ad32f7f92f,
    0xb741e8feebf2190d, 0xb3ec60daddae2114, 0x601b3e13bbacad37, 0x31ffeda55df13399,
    0xe447b4e0a557bc7a, 0xfd0a31e14efaf5c3, 0x60d2b6f93ef2e82a, 0x116345f5c01699d6,
    0xeb32c6e548b6e6a7, 0x2d5b0897925fce26, 0x7b63952ea3ea0e95, 0x6d1869dcfcfdd66c,
    0xa2a0a0cbefadb547, 0x6aa7ceba00cf8ece, 0x295b90d24fca9b07, 0xba8fd3f242961cc6,
    0xd51033e14f434c9c, 0x1ae9ab67bf85d2e9, 0xd65730764ce98b71, 0x367fe57a7a96a75b,
    0x1bc609776dc7c94f, 0xdf39d821c4c0dcab, 0x30dc67ad77a9da7e, 0xb46f778d6c2e3de6,
    0x85449e165f7c76ad, 0xddeae7feb58e95f4, 0x32f9524e69b27e86, 0x172851318edda36c,
    0xc7d08b5f2dc1bd11, 0x8bcbce9dab4b11e0, 0x54ba287e4f35b4e3, 0x9a739ab196bbb387,
    0xd93ade10fc2670fc, 0x2c0476fdb53a85d2, 0x980eb837794fcc8f, 0x4fee9644227d7097,
    0x5ca41e919dbf44b7, 0x7efdf2091e9a444d, 0x6de79e2f1e0861e7, 0x241ad598cf7d89cd,
    0xea63d03b4ab169c4, 0x0276be9511e09334, 0x0581d307b30cb6b6, 0xb3948b253df9c260,
    0xf3d825605907879e, 0x2b34150bbf231eff, 0xb652aa77e40398f5, 0x1c88a4ccc8a6ba11,
    0x69741ab5ddf9e41a, 0xa6b8a8fa83a544f4, 0xfe3f0ca37361de19, 0x5e289e1bad2b4f37,
    0x924d4ad97001831b, 0xb945129c2bc59559, 0xedf6f5b04ea9a7d5, 0x5b490315deb7e596,
    0x6652f238c5ddfba8, 0x8896ea943490a9df, 0x4522991f68cbc973, 0xb3507fb5d734f363,
    0xd8f07312e0254d61, 0x5ab6f76c4a0ae0ce, 0x66aca16a3b6d53d3, 0xfa14df60383be458,
    0x7408a7a547ef79ec, 0xf46d5a9dbb2a7709, 0x1fd2834b5235c5a1, 0xd0d5e08ea901d8e2,
    0x090bd75ca59041d8, 0x77ddbe1e79e7728d, 0x8d1df132641b8a5a, 0xf6ac710d66c45bff,
    0xc641a78d51289a2f, 0x45281b40175b3f87, 0x72cd55427aa836b3, 0x8d4d7cb65714267a,
    0xdddc8c0d7a6cd6d2, 0x9bab9ef97911b8e9, 0x88e57c4d6b76ff72, 0xbf455ef93425fd1b,
    0x0b46c6ec5bc5bd4e, 0xf52ada4e5048d93c, 0xbac2a4347b7a2cef, 0x7fbe85e4ad5ec537,
    0x20aa940a216274af, 0x075d527a04674665, 0xeafd0c07bb68d2d0, 0x3101c69659e791a6,
    0xb5a309000ebd04f5, 0x6353f0228c41d8e3, 0x01cc0dc34aedf73b, 0x055809b95286497b,
    0xac29cef4daa424dc, 0x2b93385bee23f1e2, 0xc29ed80b58d69d64, 0xa0cefd9ac8e33dd9,
    0xee0e3df7176401ad, 0xbf06f5b9781e6568, 0x2c99f74b14946b01, 0x3843d5f8569025f6,
    0xa1fb1bb471066954, 0xc5cb9395eea2d50d, 0xe80c7524aa8f3d6f, 0x7236a92a5d49b5b2,
    0x294579590b2659dd, 0x1f12433a1522be8a, 0x2c5b502eb4a95162, 0xaf8d074b55c120fc,
    0xe6554be6127415a8, 0x9741f264b8770461, 0x3f5e130df94c5815, 0x47ee8f6a4a41ae62,
    0xd428148704afa7a0, 0x0243c6c19c53c322, 0x7e530eb0778a0943, 0xc55d5f007236549f,
    0x2a576de630b68344, 0xad75f1643cc53b6a, 0xf9129417a12aae71, 0x70334f0242bd244d,
    0xe77b644c8a1c5fac, 0x6361629078f5128b, 0x79cecffd120101e5, 0x9bc56a4a74a928e2,
    0x333e292217290545, 0x306cdc37f5d198c8, 0x9538715545b899e9, 0xda8d959dbfed92b3,
    0x20d2ff026d771b74, 0x7ba7c9cac071c9f2, 0xff8cfe6f13fe1a09, 0xa3cb695b1698c4d7,
    0x778f09e3b8ce98ce, 0x9b628481b3013ef3, 0x37a695ef22ec636f, 0xdb29ddd1f92c5e0c,
    0xf26796ad75e4ef34, 0x06d8d0cd86719b5b, 0x7414a4918002a197, 0x5e080872ff0dfcee,
    0x7c0e141eb573d0e6, 0xc52610067eecb2ef, 0xf08f16bc52f64e53, 0x9863c9eb1dfee6f5,
    0x4915f15383311095, 0x6d433fca6e75cec6, 0xd9abd789c8368e63, 0xc277874535d60af0,
    0xcee95ac67842516d, 0xc5e04e9c1b006407, 0x5129fc58a777773d, 0xc861f76c1d5426f2,
    0xf6cf255524eb22dc, 0x38deb378a7ec140a, 0x0e9a3a2d46f25b06, 0x4ad0c8070450f9fa,
    0xdacf0af83fa12b78, 0xa0816368a2d00538, 0x2b4a4db20cb0d36a, 0x2cf3a85011fc229b,
    0x8d92839356b79bdc, 0x94722378776ae4ad, 0x66d6e1f3edba68a2, 0x598b4f705bd925b8,
    0xe7e6241dea7ec8c7, 0x535df0bc1ab993fe, 0xd3d8c074a9d1f33d, 0xa0bff06f778455a9,
    0xcad2f3e67e0da1df, 0x5c0df8bd471483fe, 0x81043762990288ff, 0x829b5e19c914c64d,
    0x7970ea838ec9486a, 0xc5f87fb97d5729fc, 0xb13b0239e6981748, 0x1e771c6b51281473,
    0x33f6c02875475db0, 0x01f7e237ec447e59, 0x66f3e3e543f0d067, 0x2c56a10309eb8615,
    0x2dd6b550088508b2, 0xf74bfa9d84d8c0cb, 0xabcba99999fe964c, 0xade0f21d95626b95,
    0x3d7498c8c1c5c606, 0xd8bcf9385672f5b9, 0xefa6ed7626a8c9da, 0x25ba1a5fbdc18b39,
    0xd9edd2888a3f6fab, 0x1fb2f9d7dba66d44, 0xfa016f48b0795b6f, 0xf5537eccfe824993,
    0x57df2e31f43a19eb, 0xbb99a3debbdd845b, 0xd26962893be2ee74, 0x52f032a9eed88b8a,
    0x97f4258f6f3438ea, 0xa9422c9a0bc8ca65, 0x7d31400da52bed24, 0xebc4cece1c02110a,
    0xdbf76189fa7f6f90, 0x46725f3b6ad67aec, 0xd0436c58866cae50, 0x31e0ee7fb1a5a008,
    0x2394fab89fb05461, 0x556e58d6a5f91b4b, 0x80ff3cf0c029e900, 0x8f9d7bec43e45be5,
    0xc3f053df58420c1b, 0x3230d5c41c10a109, 0xf1489ecf8aff0563, 0xdd2d060eecfb42cf,
    0xad8d0eccf23bab6b, 0xfd4a7f5eeff55105, 0xa90c4013cc59e4be, 0x91d89b58fc1f712b,
    0xfefcec5c69765181, 0xdc3f0ed896f69dbe, 0x3ebbdbe716da719e, 0x00032829ccde49bd,
    0xb6ff2628ffdd67d6, 0x875698db1eb0c416, 0xdcd70ae23cd06fc1, 0xaf825cb223e85cf1,
    0x797681bd39b1f741, 0x5e8d8aaac48987f7, 0xa0be38b0ac9b40bb, 0x368d0b9b5e141ce1,
    0xeba5ac81c5e39ac2, 0x33d96d98605e08fb, 0x5f81b8814d8fe085, 0x90ee946a08751090,
    0x23771f9128dae41b, 0x9a9c25c5065bc00e, 0x6592aba3ddee899c, 0xca91cb6f8cfcd59f,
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
