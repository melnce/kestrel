//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. Regenerated after the O2 audit behaviour fixes.

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300` after the O2 audit
/// behaviour fixes (location character triggers, hand highest/lowest select,
/// discard `player: both`, spell `returnToHand`) and the Defender playtest
/// ruling. 172/300 seeds differed from origin/main after the audit fixes;
/// 67/300 then differed after Defender only intercepts barrier-bound attacks.
const EXPECTED: [u64; 300] = [
    0xcd13ab869e09eccc, 0x3d5b3b9671270d88, 0xe19abfc157641206, 0xc2db213a89a432c5,
    0xe8adc03aba94a127, 0xf33f8caec63e6711, 0xbd476f154025cbdb, 0xc360eac2473f8d2c,
    0xa0e552b7c72d836d, 0x51555f0b59913985, 0x9ec3d67ffbf84c7b, 0x00cdac6b98c3c1f8,
    0x46875624df2c65cf, 0xd8103d13e51a2a96, 0xbcb446251bcb5314, 0xf35124cfe05bca9e,
    0x6ed2af6de5ee75b9, 0xe2f5056834eb955a, 0x72ff753b5f97a7b9, 0xdf829eb52dfbad3b,
    0x7aada5f83ae21098, 0xc6f09e1fe4721cf7, 0x1618a55621fa8b73, 0x9dfc87e3fc31cec1,
    0x04fdf4483bf1cb31, 0x4edeb2f5c2f19603, 0xebf9fe360170316d, 0x94e54e751de2b98c,
    0x1bd84262a54c2644, 0xe27dc72039395749, 0x7f9a251c6fec0cc6, 0x8e81c5fa1fd230f7,
    0x52230c517beb68c0, 0x3a89ab750f0035c9, 0xe16608591ead0739, 0x31116568fe1842b3,
    0xec3a0a05f7fd2422, 0x573591deccabea82, 0x666cfa67ee550ed1, 0x09d40b0599dd41be,
    0x0c95634d9fa58b86, 0x236b9cd7d903bca4, 0xea8529235949d6c2, 0x33d2da774bee2900,
    0x4837d6209fb9db6f, 0xdeb6c4c40303de0e, 0x9dc533e7b94e0f46, 0x92a2dc60ba2ffcd0,
    0x8200f555089fc83a, 0xf5891ae3da6c8979, 0x5d2eb3a8b905d35c, 0x1f30cea88e9e1663,
    0x0136a98d63652558, 0xda14298d3558b053, 0x76e073dce1e7bf53, 0xef859ea4d2b7c212,
    0x4810d71bf6e64b70, 0x4877e95231e0f451, 0xb74bed111dca0749, 0x972a858dc4e84169,
    0xc038fc7e22c1f204, 0xd991b4b9be787315, 0x8e971301cf38d873, 0x75e9c47a251fe9ad,
    0xb45872a9ab2036b4, 0xb3ec60daddae2114, 0x601b3e13bbacad37, 0x9a9508386546b872,
    0x7a257971eefb3298, 0x37dc26bb3690b0a6, 0x60d2b6f93ef2e82a, 0x8b62e4f9c61468b7,
    0xeb32c6e548b6e6a7, 0xd1258b2051597ed8, 0x5aff5ce4c9478151, 0xb53e54254fa6cc3e,
    0x84c904bc6d6cb140, 0x6aa7ceba00cf8ece, 0x295b90d24fca9b07, 0xba8fd3f242961cc6,
    0x696e7bf18a205e76, 0x1ae9ab67bf85d2e9, 0xefac7ec13e1a3ae2, 0x367fe57a7a96a75b,
    0x83649e036205025a, 0x6741a1e7983ddc98, 0x30dc67ad77a9da7e, 0xb46f778d6c2e3de6,
    0x3eb3b277c940e78b, 0xddeae7feb58e95f4, 0xe6d4afed65538217, 0x58bcdd406ca896b1,
    0x002762de713658b4, 0x8bcbce9dab4b11e0, 0x33ac78ce76c4f382, 0xc8eb0ee070a7b5df,
    0xd93ade10fc2670fc, 0x05c2af6f086c8e03, 0x980eb837794fcc8f, 0x0b7594d28c7b6004,
    0x5ca41e919dbf44b7, 0x2b5824a1d6d8781e, 0x6de79e2f1e0861e7, 0xa2c9b11b114f47e1,
    0xea63d03b4ab169c4, 0xb1f62063e2f485fe, 0x0581d307b30cb6b6, 0x18c1abbf9243f58b,
    0xf3d825605907879e, 0x2b34150bbf231eff, 0x7e989f93f70a4961, 0x1c88a4ccc8a6ba11,
    0x69741ab5ddf9e41a, 0xa6b8a8fa83a544f4, 0x9872886c349fde2f, 0xdcdda8264dc16b54,
    0x7d2c5a1a5310ccc8, 0x4208bbfc60f2edf1, 0xedf6f5b04ea9a7d5, 0x5b490315deb7e596,
    0xb8766542108fc3e7, 0x8896ea943490a9df, 0x4522991f68cbc973, 0xb89691869193413e,
    0xd8f07312e0254d61, 0x5ab6f76c4a0ae0ce, 0x6472d95f07de7866, 0xfa14df60383be458,
    0x7408a7a547ef79ec, 0x697f18211e3fd254, 0xade1b0bb4bf48b4e, 0x17f88c7a963629d0,
    0x090bd75ca59041d8, 0x77ddbe1e79e7728d, 0xde121d606e35dac7, 0xa933cf0971437820,
    0xa571ee33907f763d, 0x45281b40175b3f87, 0x72cd55427aa836b3, 0x8d4d7cb65714267a,
    0x48b3988c87837873, 0x97bf2b06382e9d80, 0xedc155b9b1b8a10d, 0x8e5d75785d06cacf,
    0x2d92c7eac2565997, 0x3758e7b927400008, 0xbac2a4347b7a2cef, 0x7fbe85e4ad5ec537,
    0xab657d44feedb92e, 0x075d527a04674665, 0xeafd0c07bb68d2d0, 0x3101c69659e791a6,
    0xb5a309000ebd04f5, 0x6353f0228c41d8e3, 0xe7e09d36306c2e42, 0xb1b471302dac091f,
    0x037c761ab8530b80, 0x26fb3d3986b6db22, 0xa884a5adeecc915f, 0xa328282ac1be0f61,
    0x12b962dd9c4fdff3, 0xbf06f5b9781e6568, 0xa1d781b50f4e0317, 0x3843d5f8569025f6,
    0x1d3ff7eb390843e2, 0xb2aba92b30d2854b, 0x46f2d0a05b59fcaa, 0x7236a92a5d49b5b2,
    0x294579590b2659dd, 0x1f12433a1522be8a, 0x9922871c47f2ea4b, 0x471c839da64dfa42,
    0xcd2287c795e6155a, 0x9741f264b8770461, 0x3f5e130df94c5815, 0x54d2d35238c7cd16,
    0x642e950228c7696f, 0x31177832e95913c1, 0x731c64fb3664384a, 0x5f70c97055598aed,
    0x2a576de630b68344, 0xad75f1643cc53b6a, 0xf9129417a12aae71, 0x70334f0242bd244d,
    0xe77b644c8a1c5fac, 0x6361629078f5128b, 0xf826964ac87ed631, 0xb55d9433efef28e8,
    0x333e292217290545, 0x306cdc37f5d198c8, 0x9538715545b899e9, 0x30923574587b0235,
    0xf0ddd8ab5b3f854b, 0x7ba7c9cac071c9f2, 0xff8cfe6f13fe1a09, 0xc445b2ddbdc70c7b,
    0x778f09e3b8ce98ce, 0xb529cf9f7afca0b2, 0x37a695ef22ec636f, 0xdb29ddd1f92c5e0c,
    0xbf2b76c2d05fed6d, 0x4343d6e66b43ffbf, 0x7414a4918002a197, 0x5e080872ff0dfcee,
    0x444ee6b51de25e3c, 0x65017513590dfeab, 0xf08f16bc52f64e53, 0xd634542181874d2f,
    0x3d0ddf335ef40760, 0x6d433fca6e75cec6, 0xd9abd789c8368e63, 0x350eeb665b6f3f9c,
    0xcee95ac67842516d, 0xa777830195ccff0d, 0x5129fc58a777773d, 0x09504cc16ae51438,
    0x03bd4855f08ac8b8, 0xdec8bd8093739b94, 0x74a492514ccaa265, 0x4ad0c8070450f9fa,
    0xaf05b261280f0647, 0xa0816368a2d00538, 0x602e7d44e3aa5146, 0xff6dcd40f2af4f1c,
    0x7996c3d66910f541, 0x94722378776ae4ad, 0xf9c62f1cb3d5102a, 0x4293065be14414f0,
    0x4f293237d219a759, 0x8f897c3d9d8b3dfb, 0xd31b00d204a961bc, 0xa0bff06f778455a9,
    0xcf84dd28babafede, 0x5c0df8bd471483fe, 0x81043762990288ff, 0x829b5e19c914c64d,
    0xc62e8656745b76bf, 0xe67cd44d88812a7a, 0xb13b0239e6981748, 0x1e771c6b51281473,
    0x33f6c02875475db0, 0x129600cbefb407b1, 0x66f3e3e543f0d067, 0x0c9bb8cde76c533b,
    0x2b58df712b60469c, 0x3673cb6b5e38f14e, 0x49958a10f1e4abb8, 0xade0f21d95626b95,
    0x3d7498c8c1c5c606, 0x502b68dc3518fb05, 0x5a16fc32ae6a7ff6, 0x25ba1a5fbdc18b39,
    0xb45d6baa3264865a, 0xee1bfcf8cfa9b671, 0xfa016f48b0795b6f, 0xf5537eccfe824993,
    0x57df2e31f43a19eb, 0xbb99a3debbdd845b, 0xd26962893be2ee74, 0x52f032a9eed88b8a,
    0xb89196b4d7cdf3b8, 0xcabb3ee46ec95392, 0xbb4a47766b711334, 0xebc4cece1c02110a,
    0x00e7a5d605d0c2d0, 0x7b5286c0ff2f7b53, 0xd0436c58866cae50, 0xec89a7a19ea042da,
    0x2a2634ff99a1dc2c, 0x556e58d6a5f91b4b, 0xb6b60a74bee188ef, 0x3a7b06a9f10bb6aa,
    0xc3f053df58420c1b, 0x76d14bed7f25f59d, 0xf1489ecf8aff0563, 0xdd2d060eecfb42cf,
    0x624e6a0d5948b7df, 0xcdbc9c776d1fdb14, 0x78409d9e34533bff, 0x51f390983aadf351,
    0xfefcec5c69765181, 0xcaec78b73dc53baf, 0x3ebbdbe716da719e, 0x64e573f105df6462,
    0xb6ff2628ffdd67d6, 0x875698db1eb0c416, 0xdcd70ae23cd06fc1, 0x2ad7a75b4c0969ef,
    0xd1e27fca5140bf4e, 0x5e8d8aaac48987f7, 0xa0be38b0ac9b40bb, 0xeb19667b7c1e0bb6,
    0xe2fb6937c6835afb, 0x33d96d98605e08fb, 0x5f81b8814d8fe085, 0x90ee946a08751090,
    0x23771f9128dae41b, 0x8b78ee841a7dff59, 0x8ccaffd8207aced6, 0x75d13a311eeb5c78,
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
