//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. Regenerated after the O2 audit behaviour fixes.

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300` after the O2 audit
/// behaviour fixes (location character triggers, hand highest/lowest select,
/// discard `player: both`, spell `returnToHand`), the Defender playtest
/// ruling, and character targets following uid. 172/300 vs origin/main after
/// the audit fixes; 67/300 after Defender; 100/300 after targets-follow-uid.
const EXPECTED: [u64; 300] = [
    0xcd13ab869e09eccc, 0xb9dd8ee6d3c3af01, 0xa5ad055713925a67, 0xc2db213a89a432c5,
    0xe8adc03aba94a127, 0xf33f8caec63e6711, 0x49e26e49569efcac, 0xc360eac2473f8d2c,
    0xa0e552b7c72d836d, 0x78c08051c88c2b83, 0x65bb7a092483b26c, 0x00cdac6b98c3c1f8,
    0x46875624df2c65cf, 0xd8103d13e51a2a96, 0xbcb446251bcb5314, 0xf35124cfe05bca9e,
    0x6ed2af6de5ee75b9, 0xe2f5056834eb955a, 0x3ff0e06a3dda24d6, 0xdf829eb52dfbad3b,
    0x7aada5f83ae21098, 0xc6f09e1fe4721cf7, 0xb9b328e7d17a3f60, 0x114be007be920ad3,
    0xe3eb9023c52319f1, 0x951c75f3075b2774, 0xc0e78cf841f95775, 0x94e54e751de2b98c,
    0x9b8ecd7cf5e4b9ec, 0xe27dc72039395749, 0x7f9a251c6fec0cc6, 0xbd5662a3383a4ce1,
    0x52230c517beb68c0, 0x1cc0d78e971f266e, 0xe16608591ead0739, 0x31116568fe1842b3,
    0xec3a0a05f7fd2422, 0x573591deccabea82, 0x666cfa67ee550ed1, 0x09d40b0599dd41be,
    0x0c95634d9fa58b86, 0x236b9cd7d903bca4, 0xea8529235949d6c2, 0x33d2da774bee2900,
    0x03fd242af3f14e69, 0xd3fe3113a5a82d23, 0x9dc533e7b94e0f46, 0x92a2dc60ba2ffcd0,
    0x8200f555089fc83a, 0xf5891ae3da6c8979, 0x5d2eb3a8b905d35c, 0x1f30cea88e9e1663,
    0x1cb9a73b34eaba44, 0xc0ba388f305c2cc7, 0x76e073dce1e7bf53, 0xe2459369c8435b2b,
    0x4810d71bf6e64b70, 0xc16264526705e1ca, 0xb74bed111dca0749, 0x972a858dc4e84169,
    0xc038fc7e22c1f204, 0xd991b4b9be787315, 0x8e971301cf38d873, 0xf27c75ad32f7f92f,
    0xb741e8feebf2190d, 0xb3ec60daddae2114, 0x601b3e13bbacad37, 0x9a9508386546b872,
    0x7a257971eefb3298, 0xfd0a31e14efaf5c3, 0x60d2b6f93ef2e82a, 0x116345f5c01699d6,
    0xeb32c6e548b6e6a7, 0x2d5b0897925fce26, 0x7b63952ea3ea0e95, 0x6d1869dcfcfdd66c,
    0xf8b07e98d17bbef2, 0x6aa7ceba00cf8ece, 0x295b90d24fca9b07, 0xba8fd3f242961cc6,
    0x696e7bf18a205e76, 0x1ae9ab67bf85d2e9, 0xd65730764ce98b71, 0x367fe57a7a96a75b,
    0x83649e036205025a, 0xc615c74e87ba459f, 0x30dc67ad77a9da7e, 0xb46f778d6c2e3de6,
    0x3eb3b277c940e78b, 0xddeae7feb58e95f4, 0xcceffbe62407a99d, 0x014432601eeaa46b,
    0x3cb738e990b287b9, 0x8bcbce9dab4b11e0, 0x54ba287e4f35b4e3, 0xc8eb0ee070a7b5df,
    0xd93ade10fc2670fc, 0x2c0476fdb53a85d2, 0x980eb837794fcc8f, 0x504f07c5ef012b41,
    0x5ca41e919dbf44b7, 0x2b5824a1d6d8781e, 0x6de79e2f1e0861e7, 0xa2c9b11b114f47e1,
    0xea63d03b4ab169c4, 0x0276be9511e09334, 0x0581d307b30cb6b6, 0x18c1abbf9243f58b,
    0xf3d825605907879e, 0x2b34150bbf231eff, 0x7e989f93f70a4961, 0x1c88a4ccc8a6ba11,
    0x69741ab5ddf9e41a, 0xa6b8a8fa83a544f4, 0xbe62fab7bca1fc6c, 0x5e289e1bad2b4f37,
    0x7d2c5a1a5310ccc8, 0xc9672d78078b947d, 0xedf6f5b04ea9a7d5, 0x5b490315deb7e596,
    0x6652f238c5ddfba8, 0x8896ea943490a9df, 0x4522991f68cbc973, 0xb89691869193413e,
    0xd8f07312e0254d61, 0x5ab6f76c4a0ae0ce, 0x13a9f7529272d8e8, 0xfa14df60383be458,
    0x7408a7a547ef79ec, 0x8db1efc786a0a5d7, 0x1fd2834b5235c5a1, 0xd0d5e08ea901d8e2,
    0x090bd75ca59041d8, 0x77ddbe1e79e7728d, 0x257d393674f657b3, 0xf6ac710d66c45bff,
    0xe0cd7a931dd6cef2, 0x45281b40175b3f87, 0x72cd55427aa836b3, 0x8d4d7cb65714267a,
    0xdddc8c0d7a6cd6d2, 0x9bab9ef97911b8e9, 0x88e57c4d6b76ff72, 0x8e5d75785d06cacf,
    0x2d92c7eac2565997, 0xf52ada4e5048d93c, 0xbac2a4347b7a2cef, 0x7fbe85e4ad5ec537,
    0x91b894fa04e6f359, 0x075d527a04674665, 0xeafd0c07bb68d2d0, 0x3101c69659e791a6,
    0xb5a309000ebd04f5, 0x6353f0228c41d8e3, 0xe7e09d36306c2e42, 0xb1b471302dac091f,
    0x037c761ab8530b80, 0x2b93385bee23f1e2, 0xc29ed80b58d69d64, 0x9a801ac0c9a885ef,
    0x12b962dd9c4fdff3, 0xbf06f5b9781e6568, 0x2c99f74b14946b01, 0x3843d5f8569025f6,
    0x1d3ff7eb390843e2, 0xb2aba92b30d2854b, 0x46f2d0a05b59fcaa, 0x7236a92a5d49b5b2,
    0x294579590b2659dd, 0x1f12433a1522be8a, 0x9922871c47f2ea4b, 0xaf8d074b55c120fc,
    0xe6554be6127415a8, 0x9741f264b8770461, 0x3f5e130df94c5815, 0xf02ac13b987f056b,
    0x642e950228c7696f, 0x31177832e95913c1, 0x731c64fb3664384a, 0x5f70c97055598aed,
    0x2a576de630b68344, 0xad75f1643cc53b6a, 0xf9129417a12aae71, 0x70334f0242bd244d,
    0xe77b644c8a1c5fac, 0x6361629078f5128b, 0x79cecffd120101e5, 0x9477b696d6c131ba,
    0x333e292217290545, 0x306cdc37f5d198c8, 0x9538715545b899e9, 0x30923574587b0235,
    0xc1b391b6f4a7e04c, 0x7ba7c9cac071c9f2, 0xff8cfe6f13fe1a09, 0xa3cb695b1698c4d7,
    0x778f09e3b8ce98ce, 0x9b628481b3013ef3, 0x37a695ef22ec636f, 0xdb29ddd1f92c5e0c,
    0xbf2b76c2d05fed6d, 0x4343d6e66b43ffbf, 0x7414a4918002a197, 0x5e080872ff0dfcee,
    0x7c0e141eb573d0e6, 0x65017513590dfeab, 0xf08f16bc52f64e53, 0x9863c9eb1dfee6f5,
    0x4915f15383311095, 0x6d433fca6e75cec6, 0xd9abd789c8368e63, 0x15f3654a0a6e29a1,
    0xcee95ac67842516d, 0xa777830195ccff0d, 0x5129fc58a777773d, 0xc861f76c1d5426f2,
    0xf6cf255524eb22dc, 0x38deb378a7ec140a, 0x0e9a3a2d46f25b06, 0x4ad0c8070450f9fa,
    0xaf05b261280f0647, 0xa0816368a2d00538, 0x2b4a4db20cb0d36a, 0x2cf3a85011fc229b,
    0x8d92839356b79bdc, 0x94722378776ae4ad, 0x66d6e1f3edba68a2, 0x4293065be14414f0,
    0xe7e6241dea7ec8c7, 0x535df0bc1ab993fe, 0xd3d8c074a9d1f33d, 0xa0bff06f778455a9,
    0x59d49dbb3f8d7636, 0x5c0df8bd471483fe, 0x81043762990288ff, 0x829b5e19c914c64d,
    0x7970ea838ec9486a, 0xc5f87fb97d5729fc, 0xb13b0239e6981748, 0x1e771c6b51281473,
    0x33f6c02875475db0, 0x03a40812dedb94c8, 0x66f3e3e543f0d067, 0x0c9bb8cde76c533b,
    0x125f3c5609be97da, 0x3673cb6b5e38f14e, 0xabcba99999fe964c, 0xade0f21d95626b95,
    0x3d7498c8c1c5c606, 0x3561aac57118c64f, 0x5a16fc32ae6a7ff6, 0x25ba1a5fbdc18b39,
    0xc0fce0378766c0cf, 0xee1bfcf8cfa9b671, 0xfa016f48b0795b6f, 0xf5537eccfe824993,
    0x57df2e31f43a19eb, 0xbb99a3debbdd845b, 0xd26962893be2ee74, 0x52f032a9eed88b8a,
    0xd1833a69ab1c3288, 0xcabb3ee46ec95392, 0xbb4a47766b711334, 0xebc4cece1c02110a,
    0xf056cba6ea6d1b4b, 0x46725f3b6ad67aec, 0xd0436c58866cae50, 0xec89a7a19ea042da,
    0x2394fab89fb05461, 0x556e58d6a5f91b4b, 0x80ff3cf0c029e900, 0x8f9d7bec43e45be5,
    0xc3f053df58420c1b, 0x76d14bed7f25f59d, 0xf1489ecf8aff0563, 0xdd2d060eecfb42cf,
    0x624e6a0d5948b7df, 0xfd4a7f5eeff55105, 0xa93f48209c3ca9a2, 0x91d89b58fc1f712b,
    0xfefcec5c69765181, 0xcaec78b73dc53baf, 0x3ebbdbe716da719e, 0x64e573f105df6462,
    0xb6ff2628ffdd67d6, 0x875698db1eb0c416, 0xdcd70ae23cd06fc1, 0x2ad7a75b4c0969ef,
    0x797681bd39b1f741, 0x5e8d8aaac48987f7, 0xa0be38b0ac9b40bb, 0x368d0b9b5e141ce1,
    0xe2fb6937c6835afb, 0x33d96d98605e08fb, 0x5f81b8814d8fe085, 0x90ee946a08751090,
    0x23771f9128dae41b, 0x8b78ee841a7dff59, 0x8ccaffd8207aced6, 0xca91cb6f8cfcd59f,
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
