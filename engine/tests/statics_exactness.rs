//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Face-down occupancy hashes from origin/main, then seed 149 after Attack-trigger
/// skip of removed/doomed attackers. Dump: `tests/statics_exactness.expected`.
const EXPECTED: [u64; 300] = [
    0x775704f0e5679ae6, 0x10398dadf0a6fceb, 0x35c004f2e4a9c3b2, 0x088415ee67ef9638,
    0x73ebc114de66d761, 0xe675f272f3b8ef43, 0x32932b3d37705853, 0x9da332f562d44c06,
    0x65e1fe27d742dc6c, 0x982ae1bdb8c01101, 0xc854f3b675318652, 0x209d7e0e56cd3513,
    0x71bb4cb63bf19235, 0x846cf20e83088926, 0x09ca7a9b781357df, 0xdceb77e9d8e99608,
    0x65aef3625e868b4a, 0x8b852d9ec65e6471, 0x73f1fbc53f14b5e0, 0x4f47025cf1491d38,
    0x24f02fa268c619b2, 0xbef6c152940b15cc, 0x1811582570d0edfe, 0x6b98a588198638d8,
    0x72814cd6ff9567e7, 0xf906dd120b471efa, 0x46e7f6ff10a4e759, 0xc19a2e5cf60c6c26,
    0xa40e14ecfd650426, 0xefd7bb84fdc8849f, 0x1d2fdbad0b2b16bf, 0x9611a2dcd44196f7,
    0x1da70eaf552f2b3a, 0x78b12533a3a2cb78, 0x232db39d0811345d, 0xd03f736041c8bd91,
    0x778cc0aa8a86fec9, 0xddb5f11046c30fbc, 0x796b03bdc192e787, 0x863bc626445448e8,
    0x2500f6b0f0580ff0, 0x31e084a9a293557e, 0x538e1ed42b935df4, 0x117e962182610884,
    0xd37639a84f25167f, 0x5dbe851765b2b74b, 0x89bb8150f0caea8e, 0x9ae9e17c072c65ee,
    0x5dc17bd105eff734, 0x86c1d565ae65e06f, 0x250092ce3207c6c9, 0x42e2b97b1cad60a1,
    0x4ab0e4f33499c209, 0x6abd7b405d785315, 0x5dbc86375e966e73, 0xa4f2becf77d6e369,
    0x8940ea62effa5f0f, 0x6ff4b4df4b4213e4, 0xba1f119720526c33, 0x6e8169411e6c0842,
    0xea2a958ca5b8a1e7, 0x01d34931580ffc0b, 0x57462ce8aaa2e5d1, 0x12fa992d5398089d,
    0x8431a2fe0c82da37, 0x1f098ce3ae830c0e, 0xb91214d5348aba50, 0xa45d347f7001db4f,
    0x2b26c58ea31a7ef4, 0x8f4216f71195116a, 0x5f9bf09ff9aaaa04, 0x183bcf18691612e0,
    0x5f82e2e730495eb5, 0x3655e47f8779b8d0, 0xd24838eb3b8b538b, 0x55d4257bb65608c6,
    0x5c103c7251222359, 0x65b3c568d2c70018, 0x949286266b6a4dd5, 0x580a4c5611dc9b74,
    0xbb4af5ccaf17d116, 0x0eefebdd84e8deff, 0x2d863fe9271fd739, 0xa447973f8aef2b09,
    0x40c2698fcf4262fd, 0x2e904f204a6ed0e9, 0x356117ffeb308d28, 0x9087a938661540c5,
    0xdbfc6e678d707d2e, 0x77ac6dad1315d12e, 0x423d84234d41eb00, 0xbde57087b3e1dc37,
    0x678c32830a84d447, 0x18ec1bfcd55f6180, 0x28dd9498df9b9321, 0xf6e907ed3a691716,
    0x9a291eabbf1adf35, 0xb1aa975b12b4ea38, 0xf2a97c750b81ec12, 0xd1fc7924b0a83485,
    0x668ad7cdce3c43b4, 0xc941336cfab76f44, 0x63ac5ca9596f7a6d, 0x8b37ecd50c97c483,
    0x5883a943cbd45331, 0xb3e0fbbcd50e3aee, 0x3be6485b9aaa8700, 0x1b7b43e50805d950,
    0xa3e86c9abb467b08, 0x379e6fdf11a81586, 0xbc2ac74ffbc6832b, 0xacf4c4ba1034f947,
    0x3608c70f951843d4, 0xd66a643689968da4, 0xccd0e3031f4479cf, 0x3c21630ab9e3f067,
    0x61738722a214b139, 0x2c2704cb45f4bc8f, 0x7602cdcd3671544b, 0x31f615f099e08168,
    0x0169a9aaa07c03a2, 0x8be68f79a51447ed, 0x9cef7d2af94c3e62, 0xbda1c45c6b9665a1,
    0x13d56ec863debb77, 0x57bc28c777596218, 0x416aeddadb745d71, 0x83ae7dc1d6860507,
    0x8db25c9aa4f3a846, 0x37185324774ad8df, 0xa9b800d9d4b757d8, 0xe22bfefe8d0497b9,
    0x55e9ac4a25137672, 0xae8b87acf3cdcdc3, 0x0761997a5e4a84a0, 0xff00fccfcb776384,
    0x3ab141f5bb7d40ef, 0x474421b013e7b5e2, 0xe3a5932360655191, 0x11d4c120955cb8f4,
    0x0e6243a1a00c0c8f, 0xef060dc104519403, 0x81cf701d6234f5f8, 0x7d0c2cc727437b39,
    0xd359c6937fec4298, 0x552d7376332a450b, 0xcfb38a0251a330dd, 0xe862e979c3ea56e5,
    0xa56c17b2f38b401d, 0x6abb8a889166c15d, 0x3c0fa9ab22f10e33, 0x92b125145e56dd2a,
    0xc7db7370cb064785, 0xb0243734ab61d721, 0x046038c456e32d19, 0xc64c6d8363dc6a06,
    0x6d784ee83a986e5a, 0xce49da570b0bad7a, 0x9f4a7a4b8522a1be, 0xb1e11993558028ca,
    0x1745437a5afbc1a3, 0x406cec180a824de2, 0xbe93ccd70dba3157, 0x1cc99f38e7ccfdc0,
    0x6f66d397fa5dfece, 0x9ce5253124bee443, 0xa38a5945277ee55d, 0xc8519a8d83c9513f,
    0xb87a3a927d9636b3, 0x9cc1d38e18370c65, 0x55f8e6d4edbc7a28, 0x7f17f995ff0a3e3b,
    0x7fbc2003dbe9cc25, 0x32b268214fbc482a, 0x61855f183800490b, 0x6b7b3ac7c3a42c5c,
    0xdd304541375cbe5a, 0xab58962d2b2b589c, 0xf578003c1cce7241, 0x5419485c9d5db92d,
    0x25225c161f2ecb5e, 0xe7f8ebdb8b3fffc4, 0x6b27e48e7568c067, 0x2c909b54ed556d5b,
    0xae2e66eb760e5286, 0x9f75fc7cef125840, 0xd6b2336a03f5f7a2, 0x6e016e723700589f,
    0xd585244820602ddd, 0x500b1eb4c8c18d02, 0x848e9e6a8ecf9dff, 0xc0e7b4e13eb6ef46,
    0xf91b7c1b6f66f59f, 0x6e5ead7b366172f4, 0x747ae37851c053df, 0x0a8d9d03905e2d17,
    0x474adda9f688da18, 0xa756f7a9b71a2051, 0x68ac4c2665e5ae9e, 0x58b0c362d0f654a6,
    0x1a8a6a51ad3f35ed, 0x284db84c80b2daf9, 0x1dc84a42e8b41d69, 0x66d13b1b7dcff5f8,
    0x5359ac26049ec210, 0x2a9930bf628366dd, 0xb1a1ccff03e5cbf1, 0xbd8f561aba47c12b,
    0x6140344525066713, 0xff2c592fccdad3b0, 0x07e459a1e98798a1, 0xe4054d3273480471,
    0xf1ab8428db3321e3, 0x1e2cf19085949ed5, 0xc0f0b79437e95353, 0xb0c78c26e6b5c40c,
    0x2819aa3e4e7e1dd6, 0x26f58ef40f9effa4, 0xd6872badff4af96f, 0x5aeece96612b0874,
    0xa25379fa40899952, 0xf5cb63ae05017e36, 0xcaa5d317784e57c4, 0x485fc504e2400989,
    0xe876ed9e55609ed6, 0x2135dba86c0e7ca3, 0x86b53cf67b8e8a1c, 0xdb709e930ff9238c,
    0xc73d18a2249c80a2, 0x7d0cd2cb98da72a8, 0x4a050faf04be5adc, 0xe1ac7071994d0d3f,
    0xd6209f0ba9227895, 0x1f5ba80250e74331, 0xa16d5aeb766d43cd, 0x3b454d4f570c21ed,
    0x00784cbb8ee2a546, 0x168492bf7d3cd82f, 0xadd4a0e66e8d9f82, 0xe7ec61b565e4e607,
    0x70d29e85f758bb0a, 0x71d5519dc1b7cb07, 0xe99c3d4009372cf5, 0x4da624c87c758de9,
    0x3045aaa179cd5bae, 0xe5196bda0bfd24c9, 0xf0ca62d06d024e74, 0x33e37ccada0ddc74,
    0x4abbe08d96eabe70, 0x749752012427c160, 0x199023fb0bdaeb37, 0xca9c055bb3dbe802,
    0xffc937c5aa62bbe9, 0xf7b1df6b1720855e, 0xc825f7443692e919, 0xf684ffb7879e50b1,
    0x1940f447dcf0f3a9, 0xfd02b48542cc4bf9, 0xcf3be7007c9d0dae, 0x86a60887c7d31324,
    0x1de65d41cd180dd6, 0x7704a66820a4883a, 0xd0b3f99a093f685a, 0xa3a44a474e0e039a,
    0x30fcc5b11bc7c7aa, 0x4b3358866806f146, 0xc1568526f71dd7ea, 0x8b333a893b0eb8c2,
    0x728eebe20f401196, 0xe25a05ddb3f5186b, 0xe5dc6467b253fbfa, 0x079ce39e2510b3a3,
    0xbd9bc1cff9646bf5, 0xe8f310921774d2df, 0x56cdd8235f8cd5bf, 0xeb1b073329339ee9,
    0x70101bad21717129, 0x24ee551f86a6e8db, 0x896a24e583fac3e8, 0xf25616bf78112969,
    0x77201f270876ebd7, 0x2fc603c5063a753c, 0x9786dfa52ed56897, 0x742248a38b6d0677,
    0x916e3b0a77e7e1e3, 0xd96bc09d84fef559, 0xd94aaa16a3410097, 0x886be1e7807182e7,
    0xcc8902423596a417, 0xc5dc3621cafff525, 0xfb683df310bb2299, 0xee2776a34d9de6f7,
    0x7cea23e5eb289ef4, 0x8682568c28cfac59, 0x097b87d55b5fd45b, 0x2031dc2b5a79ee0c,
    0xf399cd5d3d580fda, 0xf55c5049e54137d8, 0xa05f7d323f780b68, 0x945410eeb2283beb,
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
