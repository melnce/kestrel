//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated: Char targets bind from each player's planning view (own Moves
/// applied, opponent's not). Drifted seeds 9, 28, 191, 216, 275 each had an
/// opponent targeting a unit that planned a Move off that space.
/// Dump: `tests/statics_exactness.expected`.
const EXPECTED: [u64; 300] = [
    0xcb50c0c2ee10f946, 0x9464d5b637c52cce, 0xb0326cd0e33d68a7, 0x40dffc3dacca29af,
    0x46605067cec43299, 0x48240dec5eed963c, 0x2323ea78be27f3d8, 0x0b9f2a19cf35e068,
    0xcece217dffd5df98, 0x235a697a8c13fcb3, 0xb7d8ee3885f3cf84, 0xffe957d368222476,
    0x4181162cff61e12d, 0xbe25f581d54996a6, 0xb07f74e4e086f8e4, 0x1dc73f8d85525f2c,
    0x86215cd24b452b31, 0xe33f87049258711a, 0xc2f34023ecf19829, 0xd80648bb47a363f9,
    0xa810ec74d9f2949d, 0x095a4868fc57baee, 0x877b1ef127644b1c, 0x674443ac018f691c,
    0x06e62b26f38893a8, 0x26a53a925bd6f1e0, 0x2a70a516d9ad82df, 0x6d03f582a2dc3ba9,
    0x778ae4149a8e738f, 0x9eadbfe2f65aab53, 0xc593128527f184a8, 0xf8d454999a1583a2,
    0x011bcd2229c5c636, 0x6e9ddafbf18344bb, 0xf7c4d1a0dfad653f, 0x56cf58d7bbec4216,
    0x76df2e6fa7402e43, 0xdafdfe494135446e, 0xc960a4648cc544ab, 0x3d706f3212c8555e,
    0x02772a7409596ec3, 0x80a5f4dbd3d49ab3, 0xcb45043f3f52a984, 0x54765c7858c49752,
    0xeb5a0046bc38baec, 0x5d96d1afbe2aeab4, 0x02f5e55c7ecc93c5, 0x3b837068c0ae3999,
    0x3cc17050b979bbbb, 0x2be27394da4957f1, 0x2e4dff319c66aa99, 0xce30b5732933fbcb,
    0xcad83f5cb21f1faa, 0x8ac2276a618a2294, 0xe0e511ab0e118235, 0x5037f19b4313fe60,
    0x3c335ac284b53cbb, 0x6238f917afaf6080, 0x0eaf5a37ac202d89, 0xa740ae2e9288b8c2,
    0x7aa323268490ba86, 0xc96f1e586c5d1f83, 0x54ad660b996d665a, 0x5933d708ad9f4d76,
    0x74afe18a0badeef2, 0x1278855c50dbeb2d, 0x9d77f012c4722170, 0x87a78e35fa4785f9,
    0x78e36b7b5b475d1d, 0x7be662fdbaace76f, 0x67ca1bb4d386823e, 0x47e7f0b437493140,
    0x0da0780fcc6d0d76, 0x30810927b4fe1e99, 0xb8ea5c60c1876d89, 0x2617eafc2f7c4490,
    0x5b1644eca5cf405c, 0x5df7e6b5a3508a77, 0x3fdfb7b3389aea62, 0xe55c5d564725ccb7,
    0x76f762d7e8c9b4ef, 0xa9c5c6c80c0db55d, 0xd0547e20fc1824f2, 0xcd3a04859fab00fd,
    0x17f7c70a77508f1e, 0x2a7099fe8c5619cf, 0x9095505eefbb2f32, 0x2e2dbc2382e44755,
    0x8f30ce2bf9ecfa2f, 0x0b3df55947b8fe84, 0xede7cd120058d9b6, 0xb849a9d76d36ace6,
    0x5a2ebcf9912266c0, 0xa9c1fa1a76e65968, 0x6f698adbcbab450c, 0x9a18f9dd6c06c935,
    0x448c653b1a18f52f, 0x43d273d865f60afc, 0x7d07ecf022b995b3, 0xa7a3fe69ab5b02ef,
    0xd40a0da251b7ee25, 0xc729e436279dd98d, 0x062f2591a7053bd6, 0xaae9cbc7ab008ad2,
    0xc24f0ba8f19eddd5, 0x0afd73d1aafd1003, 0xdb1f7f4188b19f99, 0x7fcfa364f5b63c6f,
    0x4024d04eaa42aba3, 0xad7e673e04fc9ac2, 0x55e8ab40cf6ad8c5, 0x2b38c18de5861828,
    0x347aea6157fa3279, 0x5b1403e7ef46f432, 0x7212874b7ce00829, 0xc1a5401905afa256,
    0x8876684972df540a, 0x4d47ee9fb75cb211, 0x079a0f460ffddc4d, 0xc1b477418ec5e6fa,
    0x7c181a4faabaf07f, 0x8fd3d9583656ab7c, 0xeeb9d2b178a87ecd, 0x464c92770b9da425,
    0x72659188d080e65d, 0x7b47bf4970b04902, 0x28b26ca65d21680d, 0x003b6748e614a555,
    0x89a745b1c2184adb, 0x8d4851630b4ba48a, 0x54b566e9365ee22b, 0x6e657862c8086048,
    0xa2587c5b60762dab, 0x679e5ad28756fc2d, 0x3468568093141cb6, 0xf851e7301451a84a,
    0xc3b6a649c76f822e, 0x618904ac0991a62b, 0xc6af48c3f56dfd3a, 0xb20075e1dc94e15b,
    0xb3709eca37295166, 0xd731fa37435490ae, 0xa3f962dc56bb7d84, 0xc79e29b11b87a3b7,
    0xb778a8aedadce1cc, 0x1f03213292ecc4fb, 0x4fc93f007587bc13, 0xfbd8f994c0c578e2,
    0x6603559316c14626, 0xec66546a51591e65, 0xfc137fd7da724fdb, 0x7f28356b3f467b71,
    0x44184802964f9ec8, 0x0ae345ce90eef111, 0x35804f1b9fe4e7c7, 0x73572ffda3dd60f5,
    0x99053062c8e061bd, 0x4848695a63a1ff84, 0x3813b2f4c9db826c, 0xed60b19044722393,
    0xb02a6b87c26cb10b, 0xf57fd8dd0fb492c7, 0xf3a84f88d0611bdb, 0x5990378186b46ae8,
    0xd37a347c924816c2, 0xaa29b75c5362c4bf, 0x3d2289814ece2ad2, 0xd9366c61653c5355,
    0xefb8452a059ce6b7, 0xe407012c8782fd7d, 0x00494d8291811b55, 0xa1424c42b6230e44,
    0xf42364adeeb71fe2, 0xa02d2f8a05c666dd, 0xbe657fa21b0d4d5e, 0xa794d339c93a5d5e,
    0x1972bfd42b0fbbd9, 0x448836ed7f31627c, 0x64a9abcdd5c38af4, 0x4f3ee5d96e09f565,
    0x796a3dcc610fc167, 0x296871c4250a0f94, 0x12097124bef372fe, 0x1c0aebc9ba29e857,
    0x0efc7d503ed2a5d9, 0x80abef4842945a51, 0x1de2dfc527063459, 0x4d099ec08ca2026e,
    0x8a9e8635da2f212f, 0x11f8006dc6b66737, 0x5ea5a51cc5fc7e09, 0x3280ffa9ca74c3e8,
    0x0d489e9d4edfdcad, 0x6c0f9e4d3044eaa5, 0x9f40d4a24632692f, 0xdb83635d6c19ee1f,
    0x8721d1203885db95, 0x1146f76ef2586f8a, 0x3ea3723f8b368610, 0x08ec103e168cb488,
    0x070f92cc042b01f3, 0x644dc86c4f01b544, 0x41f062d345d86f6e, 0x6689524dea33c489,
    0x50cd095dc80b757a, 0x5f6db20a2bf722fe, 0x33aaa6e37d67d002, 0x5b1d8e4283818307,
    0x5f1b6672ab8062df, 0x4c22aaa5b25ab645, 0xbfef8b20dd894219, 0x62c8b4583e1dacb2,
    0x82fcd3e69c9fe2eb, 0xc75c8de24883ca72, 0xd1e9cf4262045127, 0xfd14ec091003f2aa,
    0xb2ea9f69c5435834, 0xa0c5924de9d4c478, 0x69062d0084a020f2, 0x9987a2403b67c76b,
    0x0e383e571d8c5b4e, 0x3652a57cf118efe4, 0x4a552ca4c4ecbe7c, 0xd6eb97acedfbf286,
    0x685677b65a723e40, 0x85d2afabf8dc301e, 0xeef804e07e84361f, 0xef01b0f8f944975f,
    0xdb13ae5b0a012356, 0xfeb7883fe838a3a9, 0x8b3f2b1b5c611e95, 0x5ae0fe04c84a748e,
    0x0e30cf2134c64ba0, 0x9432e993f7ba663b, 0xa21e66c59d70a9d6, 0x5e54f28a6948be4a,
    0xc82f671d4503721f, 0x63285f84852fcf85, 0x3603622016b19b24, 0x64b72112508cd450,
    0x0c429bb9e961b893, 0xa7855bdc160048e5, 0x8c36bffc39625e81, 0x7782103f26d22244,
    0x5940b053c30bc1f1, 0x67311f925a26f458, 0xc62a0568642ee795, 0x000788f39be4bec1,
    0x948d472b074cdf40, 0x75e3c5dd4bc04cac, 0x2e1000c247e4be25, 0x2ff8086e2c370a3a,
    0x06d0d67e5a0c6f5a, 0xad42335d64345812, 0x95675d895edbafa0, 0xbc65d7f8af823205,
    0xcca7f834f531f88c, 0x306d40d3c36657f5, 0x6ae75417fe86d636, 0xbf35be1016b10c55,
    0xded164ee311131fe, 0xcd57969f88e9d9f4, 0x13fe9de803c93334, 0x1c423b49a5af286c,
    0x272165761eea7f42, 0x5371b9d27d787cce, 0xe836e3e2ae27adc3, 0xc0374002149b83a8,
    0x0a27f40c32873403, 0x254fb64bff11676b, 0x32e6ab5c33ee838f, 0x7ff176246eb7209a,
    0xd8fa37a7206d7488, 0xeb762b3b3d9c13d4, 0xe270b0d81a29e15b, 0xae9460b307305e6d,
    0xa380748692e720fd, 0x5f5c4c9e7cc5094a, 0xb2c2449924eecc3c, 0x8bfe2a09a6d325b9,
    0xe74b0cb58f6f2ef4, 0x01e323fedfc8b97c, 0xa5c1601d57c4a1b2, 0x014f1291e5ce24cf,
    0x443c5c821f0fc9f7, 0x91f74fba5e03cc75, 0xf35f06f23d14fcc8, 0xf0055c3837ccc3cc,
    0x4fe2f8bf02d6f27f, 0xe2a3f274f15bf7fa, 0x965c7da56a2f10d1, 0x9210857bb4402619,
    0xfba5a4a8cd959705, 0x282476529542af3c, 0x1c4fe4b7fd18f060, 0xb3dd7fc0b010c767,
    0xc0c57e010c5543d7, 0xec6e80175738ca2a, 0x24a753fe63b427e2, 0xacf76f235a66bdc6,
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
