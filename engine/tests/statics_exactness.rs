//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated: keyword Move once per unit (move_used in snapshots).
/// Dump: `tests/statics_exactness.expected`.
const EXPECTED: [u64; 300] = [
    0xcceb81345c8e7193, 0xadd4784df85569bb, 0x2139dc04fd61c929, 0x5331819ea604f734,
    0x42f35b345b4ce8bf, 0x732d43510ecadb08, 0xc7026cca40865827, 0xfe5150286719f50e,
    0x8bb2b1c41bdbae8e, 0x4f2acfc69511f994, 0x9a1bc518e8e4e80e, 0xb4e22de4d4d61514,
    0x14503f73a88db60d, 0x110b864663b76722, 0x2fc342d514aadb5b, 0x7d030354511dc9b2,
    0xe5ba533129a40cde, 0xc895a4a83113519b, 0x41baa42864954e94, 0xfabf01e83717bdbd,
    0x3a923c3b1ffa163e, 0x02d66a596468bc1d, 0xcc3f0c6885791ef1, 0xa639102b1f5723e9,
    0x45c37eb278bdbcac, 0x68001767b8d881e6, 0xd82a7c7b7f45707a, 0x4dbc83f08e2a9bd7,
    0x6165d2514a57371b, 0x4f2bb66c57d54913, 0x0a1d0e53326fdd3d, 0xd1c24ef3f68ee1e7,
    0xca271eaa3bf33016, 0x04e7e3ac0a84fd02, 0xcf9c2ca88d8efe1e, 0xf15633bc3baa37d9,
    0x88cccea7be87dac4, 0x342478ef0a4d6383, 0x38f65a50289e6801, 0x4815d2a26a6c4e27,
    0xbaad74240dd55e53, 0xf2213d0c2f3bcfb3, 0x0b05f64046edfc89, 0xf056af285f67b90c,
    0x46f8c53f328feda9, 0xdfd71c88edc57dcc, 0x47a388076830ad59, 0x35d8d1075294d179,
    0xe3aecb2a34947d36, 0x24ba4bf6259df1ad, 0x18853b774a491935, 0x5bb100165890da1a,
    0xaf77d760119a73c4, 0xea1799320deff2d9, 0xb189295b7fa00514, 0x103d821792dc5c6f,
    0x137d04bc970fef64, 0x5e13152516afd55c, 0x6a0edcb8422cba75, 0xbcfc352fe7e333c9,
    0xa4b63b733dc33c8e, 0xb9f18733dce600c9, 0x5431bb2642408ef0, 0x45ece9ea47addf97,
    0x8081863d21a05345, 0x0974bafeed94a8ce, 0x74c2f6da6d39bee8, 0x09101c9a8cc02bbc,
    0xb957235d4a0c9b0f, 0x4ad257eb693c3c20, 0x05f9ecf3767c9b6e, 0x772d0d9747933c03,
    0x698185cb89f8fc9b, 0x6ac59740db9b5254, 0xe10e8f6949c35a73, 0xfb49a1e3ab407075,
    0xefa613e3e131d519, 0x4e876632f29a7d72, 0x9101e6906016def5, 0x8d7d9a21d095543b,
    0xa3d1933b56ddf29e, 0x6a91fc3f8fa5f23e, 0xd212699287e4d17c, 0x84fd096f813e8183,
    0x9b3753de8f63a985, 0xdfefa5c8ce87b032, 0x621d69b5ba9efbbd, 0x594a0488a8b34f4e,
    0xb93ed959f856d952, 0xb86165ca128de672, 0x498c5d4234ef3182, 0xfda16ff6438b0f59,
    0xfa9442a712b87bce, 0x884db51a3bcc0145, 0x91ecc54743671438, 0xdc7eb42660581c0e,
    0xeafdc39be2b38987, 0x9caa288424aa0be5, 0x7f5983003571b65a, 0x30460f1ee406afec,
    0xb9057bebe0088583, 0x35b2922ce4f9c336, 0x8d5f9737f74e4132, 0x3e145ed5893ead4a,
    0x426630a768a0faab, 0x14e4c00936b765b1, 0xa02872165c629584, 0x2fab5dd2b3f9577f,
    0x5a6bd5e4ccd6d956, 0x61e1c7f0fc9e0bdb, 0x494740e55269d8a5, 0xcaa78edb4331ad40,
    0x441ff0364c73a0a8, 0xa69f75de808e5906, 0xa1aec171a3ce748a, 0x3caa557dfc2421fb,
    0xaa16a76a98e2449a, 0x43c7904918eff8dd, 0x50b187bad1a7316d, 0xece23fdfff7c1e05,
    0x2bddb5b2fd2b95f9, 0xb115e394d8f5d5c8, 0xf6e28ecc303f18b1, 0xdb495534a1d08cd6,
    0xbb51e5f937970020, 0x8a6d897621d5f4a3, 0xea6ffa7dec07ff3c, 0xd262a5363cc3eefc,
    0xfcf05df3ffa16872, 0x30a76c45be0ac919, 0x053abdc979d063aa, 0xbb411c834d1b2121,
    0x04437076fb2bf003, 0x561a71a6d8440489, 0x8792a58bc504753b, 0xc292d4d8c21c9525,
    0xb323dd0fdad2da3b, 0xe2d2ff4b053a20bd, 0x297e586dc31dba7a, 0x21ec8927503c378d,
    0xf9b8f8a4d78ef4b0, 0x6e8e4b53e13d572e, 0x7768ccfa4e891218, 0x6af9b8523c5db6cd,
    0xbb7de418e764b3eb, 0x847dd7539ddc726c, 0x19303edcd953a5b7, 0xdb6ec69e3dab6e22,
    0x7645acb2e0240709, 0xa93fbeb644011bb8, 0x5a0834884bcda86f, 0x12dcd3aeab1a5db7,
    0x9557ee481e758561, 0xc96bcbc70dd89355, 0x61932ed64a0c14b3, 0xb01cf0475a5892f1,
    0x521c071bfa62ec40, 0x3547502fe870b7fb, 0xfcd4aab91d45597a, 0x81d704a6451fa002,
    0x45def69cd9278db5, 0xeb59e4475bf5a6aa, 0xeacbc037fa602225, 0x0a3e31963c75a891,
    0x059a421bef82dc6f, 0xac3b1a50b19ecb0c, 0x79ca8cfa685918a4, 0xbce1ae34467026dc,
    0x7b93d764d582615c, 0x2af875e4ca72864c, 0xd4b9bd802e197532, 0x95a349aae57e3489,
    0x98a97a1a6d7ad8ac, 0x11ac824154380c50, 0x121ea09ff56eb22a, 0x002f3b2587ff54c0,
    0x07638cd3eedd03a8, 0x03ee1ec7f969af1b, 0x2995074502868781, 0xab3aae6dfa223726,
    0x10106384bfe0f982, 0x058afe650ecf5db6, 0xefb7e25353300e5c, 0xe5d17616c489f449,
    0x1f4a1bbe6bd0e64b, 0x70bd5ae07efe3d38, 0x96b4da49f116b953, 0x1afd388832a40520,
    0xb00280bf3a88cffd, 0xb96e60ab39ad7cfa, 0x9e45efbda391799a, 0xbfdb2ed2e5bb4220,
    0x998e55797f21e86d, 0x2c61c942997d708b, 0xdf4c92b599949f9c, 0x1f4b2e5800a7e034,
    0xa9ff5ff11cdb3bb2, 0x7d2dba04ad346123, 0xe7fe43d8294fa628, 0x63fc30c9ab25afe8,
    0x565305778acccc5c, 0xa39ee5234b7bc9e0, 0xa73b2a2134af8cc5, 0xb7eb8766b91afc7e,
    0x6f43c1b11d9e0938, 0x1451ea2a74808aa5, 0xb092ce3c2efec87e, 0x8e538eaa9c8ce7de,
    0x96f30e6d7983f479, 0xdf0be10f85c1224f, 0x999d5c121d6930ac, 0xfd35ec3e70b3f7f2,
    0xeadb309767d229ca, 0x149b5049423a5e8f, 0x7f0e00a6b37ab23f, 0x803094e3b5a7bb02,
    0x8ea64c77f1d7351b, 0x847bd691d9e3cb75, 0xe61b7b7079894ef6, 0xdac5a603856f174d,
    0xba795686e593d59f, 0x06b6ee152919f756, 0x531dc4647198e63d, 0x894839926887ce52,
    0xb68c99bdcaebbea5, 0x7835f8ecc57ccc3f, 0x4630b0a2c3e3f259, 0x98402f74f0c2fd7f,
    0x03fef515998e3e92, 0x8abd2cfcc4fcfbef, 0xb9bc747b83a17db9, 0xbd214c4a76c2d4ed,
    0x068ae7d1739fb824, 0xa91f007a1741fcbc, 0x39fad94492136fdb, 0x0bad028d96def83f,
    0xb3e4cf522ab5f13d, 0x74e20e15f78d7ab9, 0x1be1e1170ac77a04, 0x30d75f4be45ca689,
    0xd14f8ac4a1b51888, 0x96cd9098e502400c, 0xb6d40309dd8c12b9, 0x3b12c0f91a0cda80,
    0x6d22ccb5870ee8b3, 0xd75eee0e4322e2b6, 0xf0576e5c90651121, 0xff030878900a813d,
    0xa07aa526f767d403, 0x75117fa9b704f8e7, 0xb7de2d7308a78c64, 0xe2a40d39cf5f2c38,
    0x7ca7bb34f1ecd136, 0xdf329f447aabeabb, 0x551c5b167673490c, 0x78fa959ec1047238,
    0xce762bc2fa6041fe, 0xa8c39108ba41034f, 0x331d140e14b85abd, 0x7ab91e75cdf35d09,
    0xf5d68d93794d8adf, 0x96947c878a3e0f51, 0xe09a5c3b04a69e8d, 0xfe9c354225147c78,
    0x2727bd728a2a3e13, 0x9ceaba145a77efaa, 0xf1c7dd314d076971, 0xf4e7b4191854526a,
    0x827f6ad70e0a0757, 0xd63abce0aaa1e6d4, 0xec31e0e71221620e, 0x70251378ad9e2607,
    0x64a2bde7c0a27934, 0x776ef130d2dd8964, 0xbad6805e40bceb84, 0xfc598753756a1430,
    0x352cccf9d5a519a3, 0xb69bb2ceb06fd429, 0xca52ade98e2da9bb, 0x567b6b688401a7bb,
    0x0fd25f679aef3f29, 0x376610687c7a5211, 0x7b03e18564d8c59d, 0x3b534c415b6923ff,
    0x2bd4a2788433bca9, 0xd0c8483c0520a321, 0x3f8e1d5db523a4e2, 0x107bb07d3b291757,
    0x8e20bc75ebca0de9, 0xeefc278ae5501a61, 0x61d4e7afbd858a1f, 0x175e117cdddd9d34,
    0x159bc10a8ab76b8d, 0xc0a4651e5a4a7f9c, 0xa182e9707d1532cb, 0x26f2daeeb2ec1dfe,
    0x2f4d400743fa1ad3, 0xc1ca423fc474a1f9, 0xa29d5713febf6440, 0x90f3436135080d2d,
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
