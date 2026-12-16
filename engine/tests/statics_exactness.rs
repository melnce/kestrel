//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated: v0.9.1 Chaos/Bounce cards (2026-12-16).
/// Dump: `tests/statics_exactness.expected`.
const EXPECTED: [u64; 300] = [
    0x35e3e831e86b8651, 0x7ff543845efa4246, 0x215d517727930f05, 0xa08fc6538263806e,
    0xc117eedfa3481bcf, 0xf1d9d7c964faba14, 0x00975a603af347a2, 0x7fa368b9d71fb4ec,
    0xdbfd9f049255cd03, 0x0325cfdd6d81236d, 0x7189a7a443879fb5, 0xf3fc63f764251bff,
    0x498d1956d77e0e20, 0x6f64f8d0ff171ede, 0x76ff403291346650, 0x0f9614409a32f5ea,
    0xb3a60aa52d29ebbc, 0x83278ad2d77a8820, 0xb6605da78576dd93, 0x3246f369a772f1e9,
    0xa012b2e908710711, 0xa705e8bfa9cd5ce3, 0xc1b263740d3f0b74, 0xe03398c82c6eb1d9,
    0x33f8e5ce4aa30434, 0x15093a4a3254ea48, 0xf3f3f8de9c19c245, 0x4006ceac7c581e8a,
    0x0980a6581d6ea0e2, 0x892c037244de2eb1, 0x3160995a16b5d1d9, 0xad1db3681ccc91be,
    0x70b3b43a75a50b60, 0x3da12482823a27f2, 0x6b3dc9e19152b2ef, 0xea326d2d4a1c9d0b,
    0x67c08bd95bdf0f69, 0x4dcea5691e59e3c0, 0x05bcb04599530b8b, 0xa492658c5c93dd59,
    0x684b4806acac15b9, 0x2a1b87a6d664280b, 0xe980c1c3e4f0c8f9, 0x99f7e0c6e824f2d6,
    0x582774c5144aa2a4, 0xc9a6567b971ad1f6, 0x65f338ad746abd16, 0xdfba206193a9cda6,
    0xf147cfbc78d4d910, 0x8b2f333f9cde17e4, 0xe1214726b36ecc5f, 0xb106f1b90cd06e6f,
    0xf0830a2f0d6d904e, 0x313ab4bf4aaf31fa, 0x11b71434362edeb5, 0xe74dbc3f4f7b7a08,
    0x869a0029ce5b21c8, 0x7571cdc518139288, 0x0b9bce729942b15f, 0x36285f9867f71591,
    0x85a80c9f041f6f89, 0x29fc639b2cc83052, 0x84e9fc3e45108356, 0x4b5bb848b30e7fee,
    0x5c29bbc866375aad, 0xa3a97bcca596894a, 0xe8cc78679e3b7692, 0x2f568c0e41116690,
    0x3a1996d0af229f7e, 0x38fccb71b4eee122, 0xf68d60f3ecdbb5a5, 0xe8375cf0ba851adb,
    0xd1e7499de54f308c, 0x1f327a716dd234a7, 0x5d6321187304c58c, 0x02d2730c191b87d4,
    0xab5363025900b098, 0x2053b10cc2406c5a, 0xd371b3915398272c, 0xd97f15dbf5a13316,
    0xd8166e8c038639b1, 0x158ce51004bb41f5, 0x37d0fefb63508d93, 0x98b53e44ea6eb737,
    0x1e4db11278c329ff, 0x4edddd6f8d0e5a63, 0x944306e4cdc48fc4, 0x6e03b97d0f2aa164,
    0x3bad1eeac09467e5, 0x145834f2b9624219, 0xfea860d4366b06b1, 0x17e3a0ac64c02783,
    0x743412890969065f, 0x2b72be3745717deb, 0x40ae97d20e8ce76a, 0xad7d9284135c355e,
    0x9089c02e4a39a338, 0x8ef2ea64c046fcf7, 0x29d1af60af361f4b, 0xca336fbf52b112cc,
    0xb00a4a1ad692f710, 0xc830da664c20eaa3, 0x3e9352ca565a27a4, 0xb164e57eadc94876,
    0x2ce6470836ab404d, 0x29f5c6849db8fbfa, 0x9a1ce7f6ce8864c8, 0xe3d4039d033e500a,
    0x437647fd334cfbb5, 0x45440a249ef0eb1f, 0x0a566c9eaf933b21, 0x87b47c905056f01a,
    0xb01380694f58348a, 0x04c2d4ec003ca050, 0xd61f5a19da4cdb3a, 0x1b2400a549278ca5,
    0x431464b55a524029, 0xa002beaf129236f5, 0xaf0305698922a14b, 0xb0cd3661e1ea3222,
    0x4f2a1d38ff608ae3, 0x9c18a8229945ffdc, 0x9d2f8f1899a53f04, 0x524174606b72b6b9,
    0x5789aa11ab033f6f, 0xf9bb10f5d1a768c6, 0xe81d93b31126125d, 0xa1dd55463d483287,
    0x9b09329515e6290f, 0xb1aac38f41513be9, 0x1e7f807822489c4a, 0x96e56d54b874eeb5,
    0xb411f626ad530fe5, 0xa2905a9a449ec0c0, 0xcba9e8cc82612124, 0x0a0fc81a47916035,
    0xe5e329bafc6b7d57, 0x9d66b0db7fd4f484, 0x15685e0279086e5b, 0xf16c8077f34075dd,
    0xacfcdf167f922359, 0xb2b52c13e65c3937, 0x02cea6c6ddfa0da6, 0x487b40487499f274,
    0xf361c80c2bf73134, 0x86b6bc6afb15c982, 0xacf0a3cbf2b8b3d1, 0x99310c10092d2ab4,
    0x197fbf7f19eb489a, 0x15c3b42ec240808a, 0xfb0fba4be1adc4be, 0xa9099490dd890da8,
    0x2ab2aefe0afbae2c, 0x9a4593d2b30528c0, 0x523e9d9b720052eb, 0x16fa44ca12a9d3f7,
    0x205eda61c3f32cac, 0x1fd5f22c88e9baec, 0x4169df8e08e2c2f5, 0x9f769748c678692d,
    0x5f518d35be106b55, 0x91a9bd17736dd812, 0x1dcf605c4ab990bc, 0xa9191aeebb31d12b,
    0x6d37e4360b8adf90, 0x142150c37b6b4af6, 0xcc30ee6e371d2740, 0x85a2a7f1370fcb78,
    0x821ebd0ae909d1c7, 0x06645f1789c22bd6, 0x1e2d13784cc8c474, 0xce85d85334e98f51,
    0x98b32c352e9b29b7, 0x4c20472cf901477e, 0x38abfdaccc94fdef, 0xba354060ed8cdec4,
    0x30d6f9d39165d4ff, 0x16547f62bf226e4c, 0xcd7eeedcfe61c77f, 0x4e11561fc942bffc,
    0xa07b0deef79f7a4f, 0xd8c9b9418ac26edf, 0xb562b544b386a95e, 0xb100413d6860966c,
    0x5298a67bb31ee3d7, 0xc4050c5d0364fc68, 0x46d03898abdc923f, 0x0fc699087c9d1436,
    0x39351eab55b26192, 0xc4729730a4ace75b, 0x1848d9333f56e6cc, 0x33f23b6ed854cb67,
    0x6a36927738d6ee61, 0x24b216854cb8c2e4, 0xf7cac3f10f17c721, 0x7bbfea81ea59ac32,
    0x5c9d5f1adec920c0, 0x74691447e0bf68ed, 0xed50aebb6a9803b1, 0x5b606cf624be7643,
    0xa2038b5789f7d386, 0x2b2fbb5cf5f9b5c8, 0x0d2bd6764a8fa7c9, 0x3360cb4bc33a4875,
    0xe89f294be0405ea5, 0xcd99ceddc90fe037, 0x0a13621be4757f20, 0x82acd7a08e0efab2,
    0xa9787ae9d6d858f7, 0xac2cd67242f3fa4b, 0xa31042f51255cd25, 0xe6d33b22719b8842,
    0x2dee35dc0937fbe6, 0x1c513b722a4fbcb3, 0xec7ece2607e2c9ac, 0x511b2377631c3ad3,
    0xe99bfd9afc6dd0c8, 0x47a28eb18ce6784f, 0x2c7490bf528bb1c4, 0xb1f2943b6dcbcd34,
    0x2f432780c24e0227, 0x03d6a548b2535e82, 0x8c7744bfe2af49f7, 0xbe41c7c7835c2437,
    0xfe8997fcf7a0125a, 0xeb5fc4d8f9a669d9, 0xf659f7e4b45f1cd7, 0x231c54b13168b70f,
    0x5743481684b28dee, 0x7194bd7c2fa73499, 0xda619f5cc545087e, 0xef4ede18df4a946c,
    0x622682f043e2a400, 0x49d3bbfa0f8b76ed, 0x019d54846962022f, 0xade933f99ea766eb,
    0xc1d14b90c172bfbd, 0x28796f789381fb30, 0x6015a63278677fc8, 0xc9940f6ba026b6e9,
    0xa29a535fdd5cf107, 0xd59e1b14ced3738a, 0xe79a2f34630688f3, 0x52ac6c21c1298ef0,
    0xe1b40437c2bdce14, 0x42a0c9f29178824b, 0x0331ffe5c55dfaca, 0xa882a205d32d4896,
    0x21912bc327b0f841, 0x4ad5241a0a392309, 0xe299ac9618c30176, 0x9fa956dd814394c6,
    0xd7c60f208b4b8d83, 0x63b283df93744eb3, 0x5cdaae9951f7724a, 0xfdb72b307a76c44b,
    0x47f1c08d89071c8d, 0x49ef7ceab3ec7fc3, 0xb4f4a3f325108180, 0xfc3b1a9156775a49,
    0xced90bdb492f663d, 0xf00f9c906f834f4a, 0x18f5ae7e868f9cb1, 0x41c64663472ccc82,
    0xfe10792ab76d7d16, 0xe2bdcc2f91227d04, 0x562c245e188475ce, 0x9ad78d3d97c0583a,
    0x3bbe662acf35c500, 0x5c2cc23a431970e6, 0x6b9c7253a755ed21, 0x591100181b69923f,
    0xb22d8d8f24580774, 0x56808789211c0f9c, 0xac4ceb2d58f3021e, 0x376668c4db41656c,
    0xb547c71159a4c5fc, 0x2a337a7ee70f9c08, 0x1bfd0b3a7ccf8643, 0x6f8d89bd70e43ca1,
    0x9e7bc1674719c4c5, 0x594612486b9f3ff6, 0xbbc8e0f619f8e028, 0xc2a6a4731fb071e8,
    0xaef4f328181346a4, 0x495b51117d870007, 0xca1cb9c7e69626b0, 0x61de54bbfddce3a0,
    0xdf68886915008986, 0x5989f304d5f4a906, 0x040df13935951e20, 0x1b984b7d9d4c7ea7,
    0xfd0ff2e64666a481, 0x069e5c7ee5bf7851, 0xaacd4577f13bfa9e, 0xa90f3515760fbdfe,
    0x0e8e629fe536fbfa, 0xc9ecd6311613d797, 0x2388ff29e9ec4975, 0x7e74f5eba28b054f,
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
