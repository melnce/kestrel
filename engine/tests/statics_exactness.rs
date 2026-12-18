//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated: keyword Move once per unit (move_used) plus losing barrier stays at 0 HP.
/// Dump: `tests/statics_exactness.expected`.
const EXPECTED: [u64; 300] = [
    0x21f272c259a61b3e, 0xd0385bf99379ac92, 0x0e6a0dcf1b01fef0, 0xe609b8621776f05f,
    0xf5fac6cd0c6cec96, 0x5fddf48fb3763c1e, 0x282e85b9d47993d6, 0x28f6332091279299,
    0x6a839cec140ca24f, 0x698b78f37466dbed, 0x765916560f3641a9, 0xd76af629660582dd,
    0xe0f656c748e3fcc4, 0x384a8fc2dce870ab, 0x2b9717c7553ec50e, 0xa11e21a41dff0de9,
    0xc03b90d2042a382b, 0x418546cc3cb0211e, 0xff0d70826a0f812f, 0x5a59726f0f24922c,
    0xa02fb434f19bf8fd, 0xe683b9af557d1706, 0x5c885e29f68fc5b6, 0x2287addaef4d9828,
    0x597ba0641a13f299, 0x5075e77cd45a7f73, 0xf635b17d93dd3c81, 0x2c9a496657c5a59e,
    0x575ab420ad74862c, 0xe82d033d25f97956, 0x37862560ceafbb76, 0xa4a12f270d389550,
    0x827962535e9cfcdf, 0x07a89f6a75c336a3, 0xc6ea2c0db8d466f9, 0x64ac534aa8755122,
    0xa1b85c9f2d22a44d, 0xba173df7c0fadc56, 0x2d96e486a74e6e52, 0x1432045e1623bbae,
    0xe676bd4c4b9ae236, 0x8d374e21b5c61df6, 0x01f21fdc4a9f829c, 0x834e9bb0eb4d3687,
    0x0f37c2719e2e3722, 0xccaceb101d1b7b3f, 0x756561d611d7145e, 0x7b3c72bb5dd24ed0,
    0xbb5416efcffd981b, 0xbb9a9e308da6ed7c, 0x2afc60f97b2a49cc, 0xc6f0bee2f1f51989,
    0xe21fbbf67f2b2c5b, 0x27e56af8b9f834c0, 0x9a7a0d312e506911, 0x13b3170ef135082a,
    0x33fa900ccd60ce87, 0x50f6d553c05c402d, 0x62566ea03654560e, 0xf1b3e10a5c1fb554,
    0x0a52659105075a4f, 0x94a7066368b3808c, 0x850d520736d20e59, 0x3bd1655934120ee2,
    0x478ccf26e2076932, 0x2dba4abd75a95ca3, 0x2b521cd96499a6ed, 0x9c9b7ba026d8028b,
    0xcf885a430fb1edd2, 0xc65c9c4ea99e9687, 0xbdcb39fb2a75fe51, 0x2e83ec2efac75772,
    0xcc968f242d63bc4e, 0x13283191aa9b5283, 0x74331441e78247b0, 0x7979e49a6008cc44,
    0x3218612bcbe23667, 0x5b40a7d29f37edbb, 0x3fdfb7b3389aea62, 0x60e6d17428bf2472,
    0x29ed697054f9c7e1, 0xfd7485d7c8b41f8b, 0x3eb0cd7f5ae4328f, 0x20564b6f60537ffa,
    0x77d5632a7e408756, 0xe7727a79ccf1edcd, 0x962e6ead9f62b4ea, 0xfa0e534424660427,
    0xc5e7e3b9bd8ab5bb, 0x8edd17233b52cb73, 0xa91909f0ef339b2d, 0x816d3955f4b7e79a,
    0x10485c7fde8dee8f, 0x4dfceb9be25a7ed8, 0x899d12d404feba53, 0x00de5f3e00ac4f91,
    0xe0d070282a34dce4, 0xddf9b26ede283e6a, 0x2fc0109459e4c913, 0xb09cca2a2dc971c7,
    0x33aeeced98d9dabc, 0x02ed5c514e1e207b, 0x3dee8c1d1c3b0e38, 0x0621546559549b9f,
    0xb3623c73dcd813be, 0x058a8aaf604703e7, 0x580a99989a5b17df, 0x0d5d552d447e6a50,
    0x736db0095bfc9d43, 0x9ee26bb36dcfa9cc, 0x2b455580933ca010, 0xa6d6c10f9eeff58f,
    0x3f1d175493aa1bb2, 0x40db267f1e79ebff, 0x4070f345d83ab5e5, 0x4c56314f5f18ee0a,
    0xaf4fd13eec87e269, 0xef8ce4369324d796, 0x29f12c56b0fe2a9e, 0xaecac2372814ced2,
    0xa17dd337332c7750, 0xbecb238061abf279, 0x3b8d20c3c9ce6543, 0x6589db9d9755a14f,
    0x8870fc8ddbe45e8f, 0xf46c0cf93b25013a, 0x34c4b7529506db25, 0x79043dc9d58eb699,
    0x8118a1adf760f153, 0xc416df3999dba164, 0xb6cee651fc52fb97, 0x34b925a033612026,
    0x761bd9c04211aa60, 0xf641f2f8ced658b2, 0x700076d1c2b9d78c, 0xf42835ca60e96f50,
    0xf8724940d530ab8e, 0xef51ddaf8b22b410, 0x11fa6258f5590bbb, 0x27f7f51ee8f9b43c,
    0xf1ef9aace123ac1b, 0x839464d14f24c821, 0xa7828e5c5d3ee779, 0x8f316d9b8249dd3c,
    0xd1ac4af35b48faa5, 0x20e9509cf7e00cfb, 0x8d372022091f088c, 0x7653dab2bfbfd9f5,
    0xd2088b7711bb29fc, 0x48c18e9240cad215, 0x16a3cb55ae1a295a, 0x39c1afb10fae91d0,
    0x14c5b7f11c36d3f8, 0xc681c579c6218ed0, 0x3cc682778fc14020, 0xb4374cdd7764d1ca,
    0x599931621d24be15, 0xf0fc7cec20ac5c68, 0xd41ed3695d695fcb, 0xacdf852d165efdc5,
    0x1afd3c7f28763afe, 0xb70c6a20fac99166, 0xe6fa40331bc1a842, 0x0a7868e40841ca82,
    0xf3dd11f6a974e508, 0x09416586f5420c2d, 0x47f4c11bdfe6af75, 0x87ca3f38328f8525,
    0xcec5d8d2049f8f51, 0x77fe56d5a6a25ef5, 0xf0bd284d85f19551, 0xfc9f2fb865e04ec4,
    0xced7f081719c80d1, 0x26ea1c1d018abb1d, 0x3d2baeb8adef25ed, 0x39fa81efa2928d0f,
    0x7ba763cff6257043, 0x0b232e35da3b4dba, 0xb5962034bfe2eec2, 0x79ec8fb8fc81add5,
    0x0d65bff6411b4e8b, 0xc7848482f92492bd, 0x48b8dcb700fe276b, 0xec31b29c5f54ce7a,
    0xd92f250aed37e272, 0xe2f5a241ed774e33, 0x8be47627ebc42676, 0x1025ab07d5d3ee21,
    0xa8de50a51bdfb15e, 0xaca37b6d50637965, 0xa108bc2d6dccd657, 0xe62e9c8b3403de83,
    0x8cf9fbc433fcd648, 0xce6d088ba2bdce22, 0xf5467c78d828fccd, 0xd4f0574541aeb877,
    0x8721d1203885db95, 0x021b77f7ee982686, 0xf12dbdba37dcf7a1, 0x47ed4481b14d3018,
    0x1490fb3bf86ee951, 0x52abc0d307a4b5f7, 0x4f85e6ea137662da, 0x8766ca9391a9ea95,
    0x1ef3bdb90c0b7d3d, 0x2fb72a54f41752aa, 0x929eb60d16a3bd25, 0xee08fa63666aacb1,
    0x9efc0775ee866b82, 0x63b3331994b0142e, 0xf5b4a07fd210505b, 0x0335a809b742db89,
    0x4e37446a0e43fa59, 0x9595cf3c33f731b2, 0xcdc04e277d39eadc, 0x9b244c42fa5ca0db,
    0x87aa21648235a5d6, 0xa337c5e20f8569d8, 0xa9fac0d2428e2fd7, 0xcf489720bac82ba8,
    0x922ed2f7018dfaf2, 0x0c11f04eff244b4c, 0xee547baebbd71c8c, 0x746213860124a79f,
    0x280190569384acfa, 0x97ba3a49c182e052, 0xdfc2fb3d3035c3c2, 0xb4b026b8dd0f5d8c,
    0xde66b00dfbd5b239, 0xec0ab88d2a2dcbb4, 0x53abb792e2484578, 0xf839299c2de63864,
    0x11e3e284c3582da1, 0xeaba3792e0d0f36b, 0xb3712397a4e21fe6, 0xcf276538b4362378,
    0x4d0d0c3f37d2f2a2, 0x5ef18d2d1859e2a2, 0xb1a34accaa9d3e25, 0x54e0965a121bfb3c,
    0x59cf2384c72bcb17, 0xed5ba078ccb40721, 0x92fb2498129bcd70, 0x51dca57e8122a629,
    0xc776ea71d34967fc, 0x6dce6677aae2b06f, 0x6627d54eb384cd3f, 0x7241e27338aec54e,
    0xa39f48101ad48a40, 0x33faed6e8ccf0d7c, 0x615a76117364f007, 0x36cfb31145dd164b,
    0x79b848234e6be27f, 0x6d031b0328222dbe, 0x35d77950ea012baf, 0x882f24d480b0c917,
    0xfe602bc082240b39, 0x597234722ad26db4, 0x5538aae11a2ca458, 0xe1133c85b61855f0,
    0x4aa31b36ff6e686a, 0x9b9df20e39359af2, 0x41de1122e08745e4, 0x1a44616b60b5dfe1,
    0x86a51a1dd24cbfba, 0x025e0ab7f0fdbaab, 0xec72cdc8b3cc9992, 0xac1f5482ef158ff1,
    0xf5549c281bba6176, 0x55134f748101ef5b, 0x9d9e00f80c2644ef, 0xd3487be886dd9d28,
    0x3f8ae8a00d43bf91, 0x9a7d686070427d67, 0xa8e313d7dc0067d7, 0x76620f02da55f4f9,
    0x95910cfb21333e10, 0x8e8237c8bd7373fa, 0xdab735d1f01b4f32, 0xfe16b63beb0834ec,
    0xbff10b836df9ec68, 0x4d5e308068438498, 0x4cefbfbc58081164, 0xfb4b8baed65d8a56,
    0x1bf2e8a93f6f868e, 0x604beb85d45f96c0, 0x3eb5070ca6bd4691, 0x0afb741272cd3328,
    0xa35ba8df54cdbcb2, 0x12c96fc522ddb696, 0xf882752efcf5520c, 0x17be6a8740dea460,
    0x1ae9f1789b41104a, 0x00d5e13df27979b5, 0xa8dc747f17d55b62, 0x16cae8f108b177e7,
    0xf4e30a99917ea1f4, 0x2162cbe04381a5d8, 0xbd133baee3a1c0fd, 0x725d9bfc51ec9fe2,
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
