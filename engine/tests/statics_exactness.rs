//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated: v0.9.1 balance, permanent ability removal, 5 locations (2026-12-16).
/// Dump: `tests/statics_exactness.expected`.
const EXPECTED: [u64; 300] = [
    0xc4a880a7b736b24c, 0x9665fad73b2ccb40, 0xd571a2f938ff6b1e, 0x51e8988b0cfe361c,
    0xbd78a686dae60cb8, 0x8e94cf36623e97d8, 0xf5c3cedaa690e12f, 0x475f70a34c0ea9d6,
    0x7815507736dd387f, 0x9d39100bc676b24d, 0x0a76e65a3ffafdb4, 0x649623c8a49cf894,
    0x2e6638366e9d1f2f, 0x8d72bf1b611b163e, 0xc90bc84da1fda704, 0x4a8020ccebeb9c51,
    0xab307485889e22c8, 0xe575874061410059, 0x26ba777aa17f29d7, 0x995003d9030e27f5,
    0xf1ad0c783202735d, 0xe3a0f0875d12ecf4, 0x8ecc185b31eb7d69, 0xa9e0768267c05090,
    0x8df49cd9f6bd4009, 0x950a98b1652f579c, 0x94b20e96fbbf8810, 0x0ecbf40d0999a594,
    0xdf7e43f89cdc06f9, 0x20ae22dfc7df0679, 0x607e95a0d7e97553, 0xf58c96940bfb10f3,
    0x4aa6f93f050bfe39, 0x2d8a54bc4fc50b58, 0xbc1dfd0eb641ebfb, 0x1cea24db3440ae30,
    0x3bbca7418c086f64, 0xaa5419b71bfb938e, 0xea3c51f67970aa55, 0xfecfdff030442e14,
    0x9b39de489088206c, 0x9aca7a6d60a9705b, 0x533fcdf4d2ed39d9, 0x9cdf8baa89f64e6f,
    0xa2d746d7e97ea665, 0x090f5be310b611a8, 0x24a4554fe90e0664, 0x0ab4ea2132d8cea0,
    0xf82dfc84c9c5bc5c, 0x5efe225f13a033e8, 0x063716fdb06868aa, 0x5276298db518b0d1,
    0x8cfb3a2ffc683049, 0x13685cc3e5c3c680, 0x77d494d5657e1a42, 0xf15a32dd209fb70c,
    0x84c4832f95531ef6, 0x21783152eede4e07, 0x153180eacc95fda7, 0x93e12de8dc8b4218,
    0x2d9e626ebb732f01, 0x38766f302c07b80a, 0x81d8c375d33ab081, 0x0fefca69fbffc904,
    0x99273efca5a6b24d, 0x368228f88b4fcc5b, 0xb70c8dfed7b4d108, 0xfa923a3589aa156d,
    0x031075aeddd777dc, 0xac9e0e1fd15588ea, 0xb95a26bdd524e16d, 0xe8509b1ec053252e,
    0xba3bf5aecd3245c3, 0xdbb5724ad27ef458, 0x6f315be6ec5f0a73, 0xf4159b3174b426f9,
    0xa85c59280cf0bc4d, 0x22ff9c2597398e26, 0xe110f3a1b746add1, 0x320634de9e0aaaf6,
    0xe1d1f62109db149e, 0x5a7095891e0b6824, 0x3949a4bb3d36575c, 0x03847ba675da8374,
    0x0d5841663474730e, 0xe82c40c44af6851d, 0x8ebb57235bb484fb, 0xea99d30bc4c1fe13,
    0xccaf8d943d428c98, 0x9b010482fe21dc9b, 0xbe89cd674c4a819c, 0x899363a8d6b5df9b,
    0xa86d6102438d0c59, 0xf7274d283382a687, 0x3889eed5022a596d, 0x59f373c4026ae03d,
    0x8a3a7fcc752733b4, 0x22ee71bd319d4e9f, 0x2adef32fff4ec9b0, 0x24fd1cc44bdbe3fe,
    0xb0381411259aa605, 0x7800e6a590c5d4e6, 0xf7e3978366b0f0a4, 0xd8add708decae065,
    0x272c5e4ff35aed15, 0x5a89a78f0c01fd22, 0x51f28a1faa22b250, 0x9a66fa58dca95668,
    0x966bba27e92ba0b2, 0x21e483fd910f0f13, 0xded68741aa52d14f, 0xe48e589e62fa3acb,
    0xfd3984fad88db000, 0xd51dce7c0744e4f1, 0x6f04c0dd36ad1404, 0xb18975fbcb078ca1,
    0xe63ef2ca9052a50a, 0x976184aa455f3155, 0x53b6299c25c38957, 0x5f884ac6d19668b4,
    0xbf7a36971725826e, 0x8f5e04eb8bf0f6dc, 0x62347d61d630516b, 0x8f633f01dca1a3ac,
    0x1c89190e01bec533, 0x7bc21affa85fef04, 0xaa7204ad6a1219e7, 0x23dc6e2c1569c0b9,
    0xae73a20eb213ca79, 0xa741782c343c20e8, 0x339ea37cae455a05, 0x0aad8455f002967d,
    0xd9e454031e7264a0, 0x2b5fb7372e57590a, 0x479683be0a55d207, 0x3a5a1103d4e40bf2,
    0x74bd627665e60c26, 0x79f79f691739703e, 0x6c2b204be6fac118, 0x4481365e2bfe9f72,
    0xed881343975bfeee, 0x7c311332e20602ef, 0x8252c23364bd58d5, 0x8416b87b7813f62e,
    0xe2ebcf70a0e5e0aa, 0x2b7730ad93756a7a, 0x62db6f6906cfec94, 0x5d64d45afb332472,
    0x9949637d9ea20b81, 0xf83b0dd0fedbf0f1, 0x86385acd33eef5b6, 0x2785aadb5c110d18,
    0x1303fb3a912b07aa, 0xb2de2c9681fc6b48, 0x8a91bbf0b262876c, 0xefb3b03166a27c8d,
    0xa6915c02fcf17291, 0x222c208063d10335, 0xefe4640d7cffeeb3, 0xda2048e1fb6cf484,
    0x2f5d451cc0492698, 0xc25ba75f90687f7c, 0x3193b2825be143ec, 0x6915460168fd9caa,
    0x1d47c839991d05d9, 0xe1c302d5f14b1195, 0xd54574e8031927ef, 0x8bddcf0ce1ee6f8f,
    0x847af1eec51d8781, 0xd7465bc90970158f, 0x666a1a29eba2dc35, 0xadc06b7c3359590c,
    0xb5b3e925fdeb04d8, 0x26d5ae97ad0f971b, 0x2edf8272508bb8b9, 0x827638fa0e3e0324,
    0x4e0508350289087a, 0xc5f69dfbfdbd7c19, 0x43851a930a4b2e22, 0x5ca1eef8f0c17814,
    0x5d85b5851626eb69, 0x747c5df865e983af, 0x66b6747a13dca6f2, 0x39c760a14cc73afa,
    0xd10637e284adedaf, 0x31bfaa79fcbd0293, 0xd6380137d02aa195, 0xc45b7549e5494ce0,
    0xa3e7d86129d88f98, 0x4f101d670c173542, 0x41b60c014fa44e1a, 0xdd8408ffd0b1f21f,
    0xac3d0321c04b3f29, 0x1735d8103c19cff0, 0x5b0f1dc91739a3e8, 0xf5e586c370f7a401,
    0xde3eaac636cc56cb, 0xcb75c3bed13342ed, 0xeaa37459d2fc0bfd, 0xd57a79adf5a66a86,
    0x93b9c38a206ebc2e, 0x36751362f9f2205c, 0xcc69ec990f3ea0d2, 0x68dc5f65ebd21456,
    0x57e3ac11fdffb510, 0xb7201a74049898b5, 0xe848b0da7e1c4750, 0x5cd1e7fc6dc49b18,
    0x645463651f4250bf, 0xe7ba6d36421381d4, 0xa605c7814cb4e8be, 0xb83d51371b823e94,
    0xc1f82744528c0926, 0x4999241eadd184aa, 0xbc534cb4cc1996e4, 0x7139d5bbcdb5bee8,
    0x9699efcacb5acd9d, 0x9ae03b0330824a6e, 0xe3928f022c51ffe2, 0xa514d4f1c1c5e0e1,
    0xa5054602fb7bdf41, 0x0e55251241da69b2, 0x88a114cba6404995, 0x6127c3d61c2342ba,
    0x87ee01cc24663da4, 0x87bd8a961cc9a70d, 0x02f5f9cc5ae56ee4, 0x227a93d3cf591734,
    0x81d6ce8767325f10, 0xc889cd1db6c62bde, 0x425820cb0dbb97de, 0xc087dd2481fbc9ab,
    0xc5be1e806f4256fd, 0x91af1ff4922f3b9c, 0x1c27e81705c668b9, 0x7236e7122141ea29,
    0x78d3de6b73e89dd8, 0x9752995e1d62c171, 0xd2f1a4b5c8b2876f, 0xbd25f2a193ee7736,
    0x49066dfb18850f73, 0x98951fe3db156e1f, 0x9171fbe329f579af, 0xac643cd582350d05,
    0xc2dac2654a258663, 0xe73631ea640c1170, 0x74bf701da6db3265, 0xbb8e00ef5a4c2747,
    0xa0ff5d372dc91aad, 0x1b44b6573edc3d08, 0xf49b80bead245d31, 0x19252418040fa132,
    0x1781683748303430, 0x0db7bc8e2e415a16, 0x27e40b5743080bc4, 0x864f266250704333,
    0x7606cc91ea77169f, 0x120e85b08991c2de, 0x91722c592e375e1a, 0xb693481e48840bc8,
    0x1fd0f71936fddfad, 0x3d34b6a3cbda1b5e, 0xe7784bdc34e6b1d5, 0xdec6c2b96f983f00,
    0x36a11c4f71786875, 0x18f6946b9fd70815, 0xbfea782412fdc6ca, 0x71e38fc8d41dc7b6,
    0x3f9402e4c59b752d, 0x794e12cbe6f80cc4, 0xe7a3378b93807dc3, 0x20778c23dec25d25,
    0x2f7193a61bf2e281, 0x823bc94b6fdf7af6, 0xb8a59234ee1594b4, 0x0a3f686a0192e456,
    0x5bd1c116b5f00006, 0x885b0125fcf71ec9, 0x6ac67347514b3e6d, 0x45d61ba07a961163,
    0x46a23d42fa26c1a5, 0x52ab90117635c2cc, 0x6e92f556c9e9460f, 0x51f30320b90d7416,
    0x23af224387883759, 0xdc65ca55b5124d9b, 0x4f823f53fa66d7d3, 0x2796f6c5cf44e1fc,
    0x7cf42a9810d7ec65, 0xc0123d6c7bf5cbaa, 0x192dce7f39471a8d, 0xba4458693d32a889,
    0xb013b94788acea14, 0x05905218dafea249, 0xc52ad9597b19f8b0, 0xc35803c4bd323171,
    0x9b6bfb516f18d0fb, 0x5b82b0168b7dbfc3, 0x21f1b24310accb8e, 0x8a0f1172ab19805b,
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
