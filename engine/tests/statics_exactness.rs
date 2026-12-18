//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated: the losing barrier no longer respawns (stays at 0 HP).
/// Dump: `tests/statics_exactness.expected`.
const EXPECTED: [u64; 300] = [
    0x7d1e07829ba329ae, 0xccde0491be463d9a, 0xe20d8874faef396c, 0x68f15dc900e229e3,
    0xd72ed87db53b240e, 0x2d48344e038372a6, 0x97203a0e222b22be, 0xeeafeeffc3d4d1e1,
    0x61999153c3ef2113, 0x220ebd80aa9a2979, 0x6f9dc78b9c6c6ab4, 0x834dabd411fb4bc9,
    0xb299d4a905c1739c, 0x76aaea8879f1f5f3, 0xdae239632dd1064a, 0x1b9063ea2e9deba1,
    0x98238419a682a8bf, 0x2666a514514e72a2, 0x18b03bd5eb2cc6ab, 0x9e547814248473b4,
    0xa3e1999821b8e55d, 0x241c5b81923ed86a, 0xdd5327491ab73f5c, 0xf6505afdb71013c2,
    0xa867e795d7ec78d1, 0xc5e647b71a5d9ad3, 0xe464abbf454ebe5d, 0x25dc483d43f9981d,
    0x0429abc2cb8616b8, 0x494fc089188183ce, 0xf893eb5905c41462, 0xaaf99eec61b70108,
    0x63d108feb343037e, 0xaa80c84675fc2a83, 0x09ac5a09632444bd, 0x6b344b748db9b216,
    0x3684568ab5e996f5, 0xee7cca3e915c5f82, 0xe1576c2fdc4d5f2a, 0x157d471cedddf0ea,
    0xd40d59278ece7fd7, 0x77db74f0aa23ef4f, 0x51544d0cb2eda546, 0xa9566adfa8a264a7,
    0xead81a4783aaad72, 0x12bc20148464cd5f, 0xf93bc477a3011be2, 0x43807268859941dc,
    0xcb5ae38b64fef6cb, 0xf14a9034b39f2d74, 0x926855b663f6ee28, 0x39c48facc6bf6e59,
    0x7bc2d638391c5f1b, 0x7bdd3a12edbaa7d0, 0xd856a0dec7586a7d, 0x020b69cb4b04d47c,
    0xf641d5dba3001197, 0x15b41d9068724d6d, 0x7cec99354275feca, 0x36d00426478033e4,
    0xbc98e4025102c497, 0x9dbe463aa4057e54, 0x27b4d97eae1d2e59, 0x041620da2d833a6a,
    0x8600fa00ca1d9f42, 0x766463ab42f8398a, 0xc0a6168409b43c21, 0xd6f4526f4a02fd2f,
    0x84b5f324fa4a0076, 0xc6cf7cea162c9b77, 0x3b2b4d1293cf64d9, 0x6d009253178f4426,
    0x0eaba33bcb6dbb5e, 0xd69f648bfe450789, 0xed003f5020232998, 0x52058f378cd65470,
    0x72979b77e23da6ef, 0x47df9861202fac36, 0xc5ee1edd8effd66e, 0xa638d50d062f2f16,
    0xf8a805704f048c81, 0x4022ea26f1ead60b, 0xa1eaf0e7bfcf0dcf, 0x29be3db6ffb989b2,
    0x7cb0b22113b68c59, 0xbb03d60eed3678b5, 0x81fea2919b2cb17e, 0x1657933b8215d5a3,
    0x5ef620500b7e2e3e, 0xb5eee599d68a6a73, 0xcb40cae9ff88feb5, 0x59ee641debb9499a,
    0xd12ee7990a48348b, 0x8b17254643903a9c, 0x5ee91cdfc590dc93, 0x664f950047dcd0ea,
    0x24246d39f33520dc, 0xbdf4110ffee672f4, 0x7e6e3ce0156b4b17, 0x813658d1a4bed8b7,
    0xff3cb8b0ba086a00, 0x12ec611b63d76fa7, 0x4df995975a421333, 0x07ca7dc1a22da2bf,
    0x5a4d71bfa7b6f749, 0x8a58010e27a1dd9f, 0x8e2d6b3eea054f6f, 0x43256fd282c58b10,
    0xf508abadccf64eab, 0x2a90b49570845ca4, 0x982d9be8e1d052f4, 0x27bb0b771b11a72f,
    0x2a60b052160ce4b6, 0xc99773641265054f, 0x7f431f665282653d, 0xd7fa7204c337b64e,
    0xd6c2e93c914a9ecd, 0x395511e6970c9022, 0xd4e144d9fda9f15a, 0x840a42db34362eba,
    0x9c6f3f26bea47674, 0xb8f65a2671781e0e, 0xb0277f96a21ac8c3, 0x21df009f7f9044b7,
    0xd0c864da67325f27, 0xf128405488e29752, 0xc97d3a3d66db7af1, 0xc26ad02053f7bdb9,
    0xc1244b7f1a1b9da3, 0x721cef61e59fad50, 0xa92b3a1431b8ef7b, 0xd91af7e402e7136a,
    0x3bf62cb4a8b63e7c, 0x7789b8c6fcc4d26a, 0xea1f48f85489dd90, 0xc3f573537e2f1c24,
    0x6f751b6a2ffe8a7d, 0xe7b3035f9af17364, 0xe195519a43340a82, 0x817af904b0aab024,
    0x5ed7d8bb272ec81c, 0x6caeb3a5308fc965, 0x26fb9f497a9626e1, 0x2b931d53efb34eb4,
    0xd8c204cc3e99cff5, 0x1cb791017aef6e97, 0x0fef197618e2de38, 0x7a14ed7c4ae82c71,
    0x79c7989a5534e740, 0x859b936fa94ba28d, 0x797879b2084f46b6, 0xc363b0c433278ff4,
    0x4fbb92427bedfcb4, 0xcaa8d3c70328d6d0, 0x93c3102e864986dc, 0x77e7f14c7d917a4e,
    0xa408fd58d25fb62c, 0xc5ff9ba0eaf54f38, 0x1a7fb2a1efc3a677, 0x4a820d519b3c1719,
    0xad595c6b95241776, 0x763cfbdeeb9c1a1e, 0x4e287a3755687666, 0xefe2ca9a642c35c6,
    0xa993dc2017eca054, 0xc79399c9fdff1f51, 0xc8ca495aa5db0709, 0x4f38ee9bbfbfc6f1,
    0x7cb9c497ca0fb3cd, 0xd7e808b2a90ecf8c, 0xc4bffa6c83e814e1, 0x8bb28c3dd24b24d0,
    0xbbd862c587e96bb2, 0x8b27bff2752cbef9, 0x0177e4a6016b3c89, 0xb5ffcd1e4b09f52f,
    0xff070be92d5f9607, 0x20abf35725a17b96, 0x85b8d4a09b43c19d, 0x72e16e06f4fe2a85,
    0xd212271b39e1d50a, 0x294a7d5bc961ab89, 0xe7bc4cf7c9c78f37, 0x7375d35040647c02,
    0x2ab685bc822b1548, 0x41d9c37eef0209df, 0xe89864372c84a886, 0x87c0b94a13108e36,
    0x7fb28777dd364b92, 0xfc85a679398591d0, 0x23b85fd2a09e2d53, 0xd92ecd0d9f2af52a,
    0xf9743055183aac08, 0xbc830a0afaf64756, 0x56dc158ceaf431ad, 0x684c9633e9301180,
    0xfd28b076dc1e6d4d, 0x34e6dad6b50c534a, 0xb9660d9be7705c11, 0x5a32e16e6f528b07,
    0x0a23538b938ecb8d, 0x819222a4ee767727, 0xd8c10abe4ebf8cbe, 0x2c366a42e6a2476d,
    0xbf5a8e434d11ff61, 0xc0d6214fe425e364, 0xa6dbf1006d6c0fad, 0xbbb126d58c29a941,
    0x8b519f4931bc1d3e, 0xcacab1de13de33eb, 0x012e057ca1dfea63, 0x0c1ecd1ab83daa59,
    0x7a35f33ca1eea90d, 0x268b0d7ef2e7d79a, 0xe92df85e918bd43b, 0xa5b0c07ba93705eb,
    0xc2b0ddd05e1784ba, 0x7657c71a961946d3, 0xbbdcce7de9cf6fc3, 0x840bfc693fa2ed28,
    0xc87f7f39771a34d2, 0x1b4584567978926c, 0x4cf8d7a1cfbbc02c, 0x17eeb56771fae647,
    0x0631e4e6d9cdefa6, 0xb11ef03c173ab5f6, 0x653c6986caa1b1fa, 0x59b6f1d49fe1b4ec,
    0x1057de2236d42d79, 0xaf2dc4709520c014, 0xef5568fb493aa8d4, 0x911556b60b51f766,
    0x76904464bf9a8a7d, 0xeab67510f4d13393, 0x124ef9412958d5c2, 0x3b11b86501784218,
    0x317319661cab1646, 0xe58a71e5a45667ca, 0x112801e0f078c559, 0xd8e251509aa8680c,
    0x6581a4d1a935a0cf, 0x7bea3482ed4e3895, 0x7e586b5022381814, 0x0df6f4a1cbd5f4f5,
    0x9357a9085e56703c, 0xdedae9a970bd8683, 0xe8bdaa94053ec80b, 0x06c1ec52043df7fa,
    0xe1c7c5ce78b3b4f4, 0xa598c1d7d8297794, 0xbe4fe8d93ebe5aa7, 0x4b0fb718e4746277,
    0xba10e6e5c408b707, 0x0a35fc9a8f334236, 0x31b5c9e4e1b29b9f, 0x531eb5344365c68b,
    0xbe8936c3b5c9040d, 0xaa9c62d5c8fa61bc, 0x68da0ab29a43a750, 0x623366f962e30cf8,
    0x240763f040b59b2a, 0x44787847ddbd1394, 0x41f88a0332e59b64, 0xb57cd1f341039092,
    0xdb04d305b1e12c8f, 0x01ee757ab3e236ef, 0x349b9534356370f0, 0xf0ec056fa2037e0d,
    0xea5d5bc923beb636, 0xd371c16209d009a3, 0x3dd0809d49313d37, 0x4bebe39e780d4514,
    0x1f2e0615f0169464, 0xe18bfbd8154123f9, 0x065d1168b34d7303, 0xd255f49209f6cec5,
    0x93e7719798402ab0, 0x6686fbd0abb3a7e6, 0xfba91f99416f1cfd, 0x53eebd381fe7eff8,
    0xc3416343f7a597cc, 0xebbc89fedd76f51b, 0x62e73e306ab2eb2c, 0x83482287cf8cb926,
    0x39987f7fbc63fc46, 0x06be17ad0f4e64b0, 0xa2e47ad3ebd62221, 0x409feda27a0d0f98,
    0x61bf3147554d8822, 0x8588cb2936067782, 0x4c5af0d7e69d45d0, 0x38c1b9b3721b551b,
    0xb4c78c996afa36a6, 0xa8a3871b840b3ec1, 0x453e59808a338626, 0x42136246b8b79a59,
    0x7b258cf4148ecee0, 0x151d585a22d4638c, 0xf1435095d857b8a9, 0x35a2ebe673d47142,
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
