//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated: simultaneous strikes snapshot both hits before either lands (Wicked Witch, owner 2026-12-16).
/// Dump: `tests/statics_exactness.expected`.
const EXPECTED: [u64; 300] = [
    0xa15860cbf490bf07, 0x48eaec1746371122, 0xa81ad421a7f57604, 0x088415ee67ef9638,
    0x6fa7a3d8f3d487f7, 0x9454d9cf7a23bf3c, 0x32932b3d37705853, 0x186f9a2f676d71d6,
    0x9e78c66694a266b7, 0xe6d9232bf8d6355b, 0x2e6e7aaf5d1a54f4, 0x7d48448775d74981,
    0x71bb4cb63bf19235, 0xc79043c02fec48eb, 0x6bccadbc48a08df6, 0x4f6dbcbd332842b9,
    0x65aef3625e868b4a, 0x9c44573db771e129, 0x7e43d88c7491769b, 0xf652710106f9d735,
    0x24f02fa268c619b2, 0xe5b9bb62487bf6c8, 0x567d1e62553af0d1, 0x6deed7ba8a16d9ed,
    0x4b15e0782e0779ac, 0xf7824cd8627e023e, 0xf44952d1f82503ca, 0xc19a2e5cf60c6c26,
    0x94abafd715771df6, 0xefd7bb84fdc8849f, 0x48897701fd5bf950, 0x548ee5c2700c2625,
    0x66481dabe98ffd73, 0x73fc1ad3242ff71f, 0x2057c311ce279928, 0xe4101bfa0e1d35ed,
    0x1939e87b2582d859, 0x7cc765efd96718d2, 0x796b03bdc192e787, 0x863bc626445448e8,
    0xd35a7ab13bdfd522, 0x05d05ab6af5d931b, 0x08917ad57d0621b0, 0xa5c4bae7efd48382,
    0x1e0d29b628d12b13, 0x39fd3c93123bc9b6, 0x3b3d3c8184213ebe, 0x57af9dd55123921c,
    0xe101348dc60b10af, 0xe6dca3e1e61ed558, 0x83586710e4adb511, 0x663ed6abdf510266,
    0x9208e4637e851247, 0x6abd7b405d785315, 0x3e4dcdd5b3d765a4, 0x702e609bfac41b9c,
    0xaea280644e20b979, 0x924c1511207a068c, 0xba1f119720526c33, 0x47196d5c15d5732c,
    0x8e6d7b59aae40153, 0x01d34931580ffc0b, 0x57462ce8aaa2e5d1, 0xd78c66cfa02d8962,
    0x8431a2fe0c82da37, 0x1f098ce3ae830c0e, 0x4ebea1df9f888b10, 0xa45d347f7001db4f,
    0x06940d79ededbea0, 0xe378118ab786e38d, 0x5f9bf09ff9aaaa04, 0xfa9faa172f6bf665,
    0x25ecf7c2e0f07609, 0x9aefe04e8427f970, 0x82e0eebc944aa58a, 0xe6514a09fe80ce8a,
    0x2ace1f40e3994f75, 0x88a6de012a6b84dc, 0x949286266b6a4dd5, 0xa380779534dbcb12,
    0x8079248cc396166c, 0x0eefebdd84e8deff, 0xb56d8fc8d84b1a22, 0x9fff82dc3af8fc51,
    0x40c2698fcf4262fd, 0xb7b73740190d6fd8, 0x356117ffeb308d28, 0x1b2406c2eaebfbd1,
    0x9b6a581c98ab0e14, 0x95c0401efa0dc2f5, 0x315226b0ae9c4afc, 0x8785bbe07916299a,
    0xb631673363b8a7d7, 0x7f3ba9a21afc8789, 0x26c6e924416eedc0, 0xf6e907ed3a691716,
    0xc9f6cde55da581bb, 0x1c2e9d42c752731a, 0xbf8a1e2cfaf25bde, 0x9777a3200336aa56,
    0x668ad7cdce3c43b4, 0xc941336cfab76f44, 0xbba8b0e6c46cea06, 0x5aa732cac9660188,
    0x5883a943cbd45331, 0x1f1c17a22a2688dc, 0x92e7863bef34b3ff, 0x474532f365843ddc,
    0xaac6d2931f7f2f77, 0x379e6fdf11a81586, 0xbc2ac74ffbc6832b, 0xacf4c4ba1034f947,
    0x9377cb4b3452d744, 0xd66a643689968da4, 0xccd0e3031f4479cf, 0x2b384acabc1d7bb6,
    0x61738722a214b139, 0x8e6e791b3c94da63, 0x7602cdcd3671544b, 0x31f615f099e08168,
    0x2a9580656284f873, 0x8be68f79a51447ed, 0x9cef7d2af94c3e62, 0xbda1c45c6b9665a1,
    0x83ab1f1f8b996c78, 0x57bc28c777596218, 0xf978137ca86644fc, 0x03e15109b78e2e6a,
    0x8db25c9aa4f3a846, 0xf3c7976ef1e0e132, 0x0362fad9f2d6a139, 0x15959644c5ce80b8,
    0x97b15a45e5d90991, 0xae8b87acf3cdcdc3, 0x71046830394b845d, 0x746125a4a92a4aed,
    0x3ab141f5bb7d40ef, 0xe985d9dee368536f, 0x752eb5cd3f8afedd, 0x11d4c120955cb8f4,
    0x8bfd577fbb8bc47f, 0xbd428bafaf5ae9e0, 0x78b90bab1df429ac, 0x7d0c2cc727437b39,
    0x970a8e0fa0e3c068, 0xd69b34453d0b49a1, 0xcfb38a0251a330dd, 0xe862e979c3ea56e5,
    0x016b60bb53e27ef6, 0x6214a02cc4300015, 0x7cfe68b11df4ea3d, 0x92b125145e56dd2a,
    0xb72b983dfb738908, 0x923a6571c23b8d07, 0x73217b67a7991087, 0xc64c6d8363dc6a06,
    0x6d784ee83a986e5a, 0xe7bdbc51675a4c66, 0x2eae8d86caacd883, 0xb1e11993558028ca,
    0x1745437a5afbc1a3, 0xedc04da9ea810e78, 0x2c442271d02caef3, 0x266eda530d627479,
    0x6f66d397fa5dfece, 0x9ce5253124bee443, 0xa38a5945277ee55d, 0xc8519a8d83c9513f,
    0x94a4403bae0c7c35, 0x084da7ec948d321b, 0x55f8e6d4edbc7a28, 0x8ccfbbbc1dc1482a,
    0x1e23823376c95f53, 0xd02dfc2846c47ef7, 0x61855f183800490b, 0x762c0a1d5ffe50f9,
    0x9adbc18df885b766, 0x30d1839e178e4c0b, 0x1fd444252307f0d5, 0x5419485c9d5db92d,
    0x25225c161f2ecb5e, 0xab466ddd08d0c041, 0xf10f2c0c8a7a197c, 0x5f79992a2f57c210,
    0xd7c04add44c92f25, 0x9f75fc7cef125840, 0x284766b4883fcee7, 0x89201e5796752d54,
    0xa2991a7b34ef1cbf, 0x500b1eb4c8c18d02, 0x82cbd7cbd5b44fc1, 0xc0e7b4e13eb6ef46,
    0x25814e0e96ef6fbd, 0x0b26816613f85227, 0x79f1e0cb18df8a5e, 0x7976a7240d3bd13c,
    0xce0faa759268343e, 0xded00b6e470005cc, 0x0a91d57b8233ae59, 0x58b0c362d0f654a6,
    0xb7e09954fb7dcbd7, 0x284db84c80b2daf9, 0x1dc84a42e8b41d69, 0x66d13b1b7dcff5f8,
    0xdd7d3ec533b1228f, 0x2a9930bf628366dd, 0xb1a1ccff03e5cbf1, 0x0a6a0aa351fefffb,
    0x0b367bcd2117a0af, 0xff2c592fccdad3b0, 0xda14bf16ded04968, 0x22479c48100e10da,
    0x288d2a92deba98e3, 0x1e2cf19085949ed5, 0x4d65dc89cdce271f, 0xd8f4dcbfdb937abf,
    0x9cf328044592b794, 0x215c378ccf10c22e, 0xfbf3dc3af50b0b38, 0x5aeece96612b0874,
    0xa25379fa40899952, 0xa07013f6609002e8, 0x1541b94740b21918, 0x28e7bbc9ba747fa1,
    0xae3b1e3e336192b9, 0x734336826e62dfa9, 0xd7977c6e036024d9, 0xc16dabdc94253cb8,
    0x6737e9edcf6dfbf9, 0xe0bda27a71b2f088, 0x98a46e48297eebc9, 0xe1ac7071994d0d3f,
    0x53695f71433ffc0e, 0x1f5ba80250e74331, 0xa16d5aeb766d43cd, 0x82f248744cca9413,
    0xe3f6ea45b55245d2, 0x5c26669fb89ea330, 0xceac2791899d53fd, 0xb08052793c30c64b,
    0xcabb57b670a11189, 0x867ec56a5982ad0a, 0x9fb642203afd5ab9, 0x70bfdf6524c80dc4,
    0x34a92aa59f79fe84, 0xd21c30a335012130, 0x1facbc4a5b8acf94, 0xff1414cf8741b203,
    0x5c8b85aeb85d79fd, 0xe9a69deece7c10b7, 0x6e12c87ce94b3921, 0xca9c055bb3dbe802,
    0xdcb28c00c9bcd8fe, 0xf7b1df6b1720855e, 0xb4cc25ed14c194fa, 0xf684ffb7879e50b1,
    0xa0a804355f711f7f, 0x4e0b4a4289718a2e, 0xf56860b5913c6f09, 0x1f43fec190d17380,
    0xd7cfc1ae636895eb, 0x7704a66820a4883a, 0xd0b3f99a093f685a, 0xa3a44a474e0e039a,
    0x8aa40185fac53550, 0xf86a7ca657843a58, 0xc1568526f71dd7ea, 0xa3a49d50e1d0c90a,
    0xb71b278808fe20ca, 0xf58e0b5667fd90fb, 0xf3fd02911ccc6cdd, 0x0fc9faa2934709fa,
    0x0255c9c8021e407f, 0xe8f310921774d2df, 0x56cdd8235f8cd5bf, 0xa18a1bec09bc087f,
    0x70101bad21717129, 0xdd4be59e95deb813, 0xa018f308223b6d71, 0xf25616bf78112969,
    0x77201f270876ebd7, 0x2fc603c5063a753c, 0x9786dfa52ed56897, 0xf8d5486e00e93f7b,
    0x916e3b0a77e7e1e3, 0x6d2b8e89581941ba, 0xd94aaa16a3410097, 0x2190d72bcc5d2e1e,
    0x5952484beb31cb1e, 0xc5dc3621cafff525, 0xfb683df310bb2299, 0x66af27e615c86c4c,
    0x6999c6c27d779faa, 0x42ef1bc14f16df5a, 0x097b87d55b5fd45b, 0x054a6303befc1daf,
    0x3b47f8a8535ca635, 0x83935648c1d22a33, 0xe99dda554fb2bc93, 0x55e59ad65c40b53e,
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
