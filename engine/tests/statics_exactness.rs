//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// 300/300 seeds differed from origin/main after always serializing `face_down`
/// (72 also had occupancy/count gameplay changes; the rest are the extra JSON field).
const EXPECTED: [u64; 300] = [
    0x775704f0e5679ae6, 0x10398dadf0a6fceb, 0x35c004f2e4a9c3b2, 0x4767e94f880ad71b,
    0xd5f7fdbf91e58d35, 0xe675f272f3b8ef43, 0x25b2f73086311786, 0x9da332f562d44c06,
    0x8e3842bb786c63e3, 0x982ae1bdb8c01101, 0x3b73778a807fc396, 0x126252c6a57883d2,
    0x312a2e7fda3d037d, 0xace077097bdbd614, 0x7c0119c4d5fb86f1, 0xdceb77e9d8e99608,
    0xc23587678bf7065c, 0x8b852d9ec65e6471, 0x73f1fbc53f14b5e0, 0xac99036f40c41319,
    0x24f02fa268c619b2, 0x09c15e9a41967225, 0x1811582570d0edfe, 0x6a9dca8b06b56a4d,
    0x72814cd6ff9567e7, 0xf906dd120b471efa, 0x08384fafc84f4497, 0xc19a2e5cf60c6c26,
    0x4f8a97ac6062985a, 0xefd7bb84fdc8849f, 0xaf029919362a81b0, 0x9611a2dcd44196f7,
    0x1da70eaf552f2b3a, 0x78b12533a3a2cb78, 0x232db39d0811345d, 0xd03f736041c8bd91,
    0x4b8d6e49b92c019c, 0xddb5f11046c30fbc, 0x796b03bdc192e787, 0x863bc626445448e8,
    0x2500f6b0f0580ff0, 0x31e084a9a293557e, 0x7f7ff7d887850f7c, 0xbd385aee2a4a3bfa,
    0xd37639a84f25167f, 0x5dbe851765b2b74b, 0x331d1dd6c31f3830, 0x9ae9e17c072c65ee,
    0x5dc17bd105eff734, 0x86c1d565ae65e06f, 0x250092ce3207c6c9, 0x42e2b97b1cad60a1,
    0x25630b94b23e7a5e, 0x6abd7b405d785315, 0x7e3ed2527cf83765, 0xa4f2becf77d6e369,
    0x17b6fba3d4a1dc4a, 0x6ff4b4df4b4213e4, 0xba1f119720526c33, 0x6c9959ec28a3369b,
    0x56e21137609cda9e, 0x01d34931580ffc0b, 0x57462ce8aaa2e5d1, 0x12fa992d5398089d,
    0x0b8cda5ac6294843, 0x1f098ce3ae830c0e, 0x7116527963417ee5, 0xa45d347f7001db4f,
    0x2b26c58ea31a7ef4, 0x553e90f9b18be2c1, 0x5f9bf09ff9aaaa04, 0x183bcf18691612e0,
    0x5f82e2e730495eb5, 0x3655e47f8779b8d0, 0xd24838eb3b8b538b, 0x55d4257bb65608c6,
    0x17a7444b04f23f95, 0x65b3c568d2c70018, 0x949286266b6a4dd5, 0xad6e589903e911b0,
    0xbb4af5ccaf17d116, 0x0eefebdd84e8deff, 0x5fb1d6412ab9c567, 0xc3a95d4349b346f9,
    0x40c2698fcf4262fd, 0x2e904f204a6ed0e9, 0x356117ffeb308d28, 0x26b28027a4ebd710,
    0x77b76535a0b91ea3, 0x77ac6dad1315d12e, 0x8f6ab60da8655af0, 0x531615508bcb7dc6,
    0x678c32830a84d447, 0x1327c32c11e1741a, 0x28dd9498df9b9321, 0x66e5e802d8a44a55,
    0x9f380cce25be3f36, 0x85b99516996adbac, 0xaae1a4d3688c78bd, 0xd1fc7924b0a83485,
    0xd9618d1777d4b265, 0x60ea3f24512af303, 0x571d2db887fdaa75, 0x8b37ecd50c97c483,
    0x9de6f6ed620c85de, 0xb3e0fbbcd50e3aee, 0x3be6485b9aaa8700, 0xfbbc666e630bc89a,
    0xa3e86c9abb467b08, 0x8e8f5054f63009cd, 0xbc2ac74ffbc6832b, 0xacf4c4ba1034f947,
    0x3608c70f951843d4, 0x02758c95a019b82e, 0xccd0e3031f4479cf, 0x59e5a2d29f45b0e5,
    0x61738722a214b139, 0x2c2704cb45f4bc8f, 0x7602cdcd3671544b, 0xf9f86418e0d75d20,
    0x0169a9aaa07c03a2, 0x8be68f79a51447ed, 0xa98ded16017d9ed1, 0xbda1c45c6b9665a1,
    0x13d56ec863debb77, 0x57bc28c777596218, 0x416aeddadb745d71, 0x3c4891a06c86ccf2,
    0x8db25c9aa4f3a846, 0x37185324774ad8df, 0x096e147d28e9f137, 0xeb4a171900924adc,
    0x55e9ac4a25137672, 0xae8b87acf3cdcdc3, 0x9f60b8b725c9aa94, 0x01c48c069a8e6ecd,
    0x032031e59329f19d, 0x4f02aef312933655, 0xe3a5932360655191, 0x11d4c120955cb8f4,
    0x33c1da20e037f4ac, 0xbfc3fa62ca8574ff, 0x96082e6abc1f808c, 0x7d0c2cc727437b39,
    0xd359c6937fec4298, 0x09e159b67abfdbf6, 0xcfb38a0251a330dd, 0xe862e979c3ea56e5,
    0xa56c17b2f38b401d, 0xfda7d228dd93b3fb, 0x0d5e4aa827ee406a, 0xfceca574db667850,
    0x8fca461098964f2b, 0xb0243734ab61d721, 0x046038c456e32d19, 0x8ac4ce2a14e410d9,
    0xa920221d7aa7afd6, 0x525ad17fcf5f6bdc, 0x9f4a7a4b8522a1be, 0x654d7e0c0323c90f,
    0x1745437a5afbc1a3, 0x406cec180a824de2, 0xbe93ccd70dba3157, 0x1cc99f38e7ccfdc0,
    0x6f66d397fa5dfece, 0x9ce5253124bee443, 0xa38a5945277ee55d, 0x4d51adc20012404c,
    0xb87a3a927d9636b3, 0xb6434191fe579e24, 0x778b2e39b14da75c, 0xee95531f2e9a6f36,
    0xe9b11d8302916da2, 0x0b986f1df157ea77, 0x61855f183800490b, 0x6b7b3ac7c3a42c5c,
    0xdd304541375cbe5a, 0xab58962d2b2b589c, 0xf578003c1cce7241, 0x5419485c9d5db92d,
    0x25225c161f2ecb5e, 0xe7f8ebdb8b3fffc4, 0x6b27e48e7568c067, 0x28edef93549cd303,
    0xae2e66eb760e5286, 0x3ee310c4dd298409, 0xfa654488bb002b7b, 0x336b000fff881adc,
    0xab94b402052cdd9b, 0x500b1eb4c8c18d02, 0x848e9e6a8ecf9dff, 0x848323a0cbdc8d91,
    0x95204948a001e2ae, 0xb5f48b79f8453f0c, 0x747ae37851c053df, 0x139e5108129d5145,
    0x474adda9f688da18, 0xa756f7a9b71a2051, 0x65b5320717c6bb5d, 0x58b0c362d0f654a6,
    0xbf3c8fc3d0fc76ee, 0x284db84c80b2daf9, 0xab22bc4cdc972d85, 0x66d13b1b7dcff5f8,
    0x5359ac26049ec210, 0x2a9930bf628366dd, 0xb1a1ccff03e5cbf1, 0xbd8f561aba47c12b,
    0x94aa901e1932e58b, 0xff2c592fccdad3b0, 0x07e459a1e98798a1, 0xc9cb476ec86577ca,
    0xf1ab8428db3321e3, 0x1e2cf19085949ed5, 0xc0f0b79437e95353, 0xb0c78c26e6b5c40c,
    0x2819aa3e4e7e1dd6, 0x26f58ef40f9effa4, 0xd1aa6a27bde53b70, 0x5aeece96612b0874,
    0xa25379fa40899952, 0x57a2582f53643b92, 0xcaa5d317784e57c4, 0xe665e7e1a9722cb9,
    0xe876ed9e55609ed6, 0x2135dba86c0e7ca3, 0x86b53cf67b8e8a1c, 0xf70d3b8843188012,
    0x74a75016cd06cf15, 0x7d0cd2cb98da72a8, 0xa15f6b0b38e6af53, 0xe1ac7071994d0d3f,
    0xced3d235e416ffed, 0x165eeed68788e2a8, 0xa16d5aeb766d43cd, 0x9cfc290516820503,
    0xc29ce56d480bb4c4, 0x51e9af43ed370036, 0xadd4a0e66e8d9f82, 0x881b1189840b01d1,
    0x70d29e85f758bb0a, 0x144ff79e8c792d8f, 0xe99c3d4009372cf5, 0x078759f214bc670b,
    0x94230a1f79d8eb4c, 0xe5196bda0bfd24c9, 0x52126b193d19f066, 0xcc0bc3e800c1d88b,
    0x4abbe08d96eabe70, 0xb64a9da5dcaf732f, 0xfccd39f61f76c614, 0xc05c517f58f614af,
    0xffc937c5aa62bbe9, 0xf7b1df6b1720855e, 0x880d8ad8ff59735d, 0xf684ffb7879e50b1,
    0x1940f447dcf0f3a9, 0xfd02b48542cc4bf9, 0xcf3be7007c9d0dae, 0x86a60887c7d31324,
    0xf47eb9e0c0e44944, 0x159f957ed33257fb, 0x31eb1883856329fe, 0xcc6c59d8f84824a4,
    0x30fcc5b11bc7c7aa, 0x4b3358866806f146, 0xc1568526f71dd7ea, 0x8b333a893b0eb8c2,
    0x973d978474efba77, 0x91648eacd018f349, 0xe5dc6467b253fbfa, 0xdeb9d1fef11cd57b,
    0xff77965f734fc239, 0xe8f310921774d2df, 0x74e05eb1b1dd87a1, 0x4063e70cc61e087d,
    0x70101bad21717129, 0x24ee551f86a6e8db, 0x896a24e583fac3e8, 0xf25616bf78112969,
    0x77201f270876ebd7, 0x2d33521a2b3f84e8, 0x740ec89131f33508, 0xebcb5e22ec7d59d3,
    0xc4de55c4a49ed0e0, 0xddae8a5d7780cfa0, 0xd94aaa16a3410097, 0x886be1e7807182e7,
    0xcc8902423596a417, 0xc5dc3621cafff525, 0xfb683df310bb2299, 0xee2776a34d9de6f7,
    0x60fe7f29872df37c, 0x8682568c28cfac59, 0x097b87d55b5fd45b, 0x10b26ac7be86b0aa,
    0xe09fb9a282c55a39, 0xf55c5049e54137d8, 0xa742fe4c3d503616, 0xdfc63c2ef52c822d,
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
