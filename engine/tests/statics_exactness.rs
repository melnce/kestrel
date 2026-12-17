//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::Kind;
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::sim::random_game;
use kestrel_engine::snapshot;
use kestrel_engine::state::State;

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated: En Passant may target occupied spaces.
/// Dump: `tests/statics_exactness.expected`.
const EXPECTED: [u64; 300] = [
    0x7294b1ae1a028cdb, 0x24d800f2f34a236f, 0x1e67f539d95af125, 0xf4a11e289c8576ac,
    0x6748abaec285d4ff, 0x7dd90ae7d89fefec, 0x511410df9c464233, 0xd41162415b98b316,
    0xea91518846349586, 0x50d7b2f929fc728c, 0x6d56873b0272577b, 0x0fca1b2e1e4d125c,
    0x9c2ce0173baffa81, 0xf4c93b507402f51e, 0x17beadc871f8b0b7, 0x8bdf628acd998166,
    0x71a3f9a7c3028902, 0x87d14e2cee9996df, 0x7d30d5e84e48b5f8, 0xfb45fca02f2b9e49,
    0x21c4448bc2e336f4, 0xe486c91224d7ea89, 0x504d1a6b077f3125, 0x8926a6209e7f5a39,
    0x92851f7b5eb573ac, 0xde8016af68a01ffa, 0x94bd8566b0f16262, 0xde4c558d68ae5d6a,
    0x9c373ab0cc8b5993, 0x12f421d72b19abaf, 0x6f9b3263408c9855, 0xdf0a299162b53773,
    0x19a05d71a7ef3583, 0xa6318c7ad1083e2e, 0xc4ad76ebb6185056, 0x41ee4e0ad9f3347d,
    0xa15a31edff395d1c, 0x7c8aafddafdfe717, 0x333d1520db8bc05d, 0xacf91a153a77d7af,
    0x328e40b1d5dd5aca, 0xbffc6c6ad15f0cf8, 0xe7a52fc6dad8dd33, 0x72b2c355b87ee37c,
    0xb696bcf1943e4b19, 0x25858bd6291673c8, 0x2f6ec5ca34fb58fd, 0x91ba2e9bc571c4f5,
    0xb83bcdb378762f3e, 0xf0918c87817415ad, 0x8f42bfbae3768939, 0x529c5b35b0199cca,
    0x85d4f42b84343a30, 0xdb66a7f27aabec1d, 0xcc0e0bde23b9251c, 0x7de8c320ceabd52f,
    0xa64700eb1441530a, 0x43672713bdeec5a8, 0xcec4b9af9dd3e201, 0xe823b8b661734e25,
    0x7316e384974ee452, 0x2a0c038db0c9f8e9, 0x5a7ecd06ece333bc, 0x85c92cce80d96247,
    0x653781bfdbdc56a5, 0x61eb24cfbe2845ad, 0x9d7e8103c0c77674, 0xd689a150bfd0d06c,
    0x7156bc5d0f7e95b3, 0x1f0e5bed6ad34744, 0x3d4ee684521a7252, 0x70e9ad6ab7cdadcb,
    0xec3c152dbe52e34b, 0x99c336f2ae99cd76, 0x114d0fbcc873b3db, 0x4a1eda1208b55999,
    0xdd22b0d47ac18a9d, 0x9798bd7716ebce7c, 0x1c4a0756c8629e65, 0xb42f304922936e5f,
    0x469f2d66a1b0bcfe, 0x013917a6ed6b123a, 0x8f55e1d2d8f3b7cc, 0xe374766bc6f94d17,
    0x0066803c27605b58, 0xb198951699350322, 0x0ea7f2e055c442ad, 0x010ec9c37f50a9d6,
    0x2b1a5ff0cc8bc64d, 0xcd03475e1fa08dde, 0xd9637a06b9c48012, 0x602056e292081c09,
    0x3861d0d87ab31952, 0x45b6f7c9fe4e1b55, 0x005d7dd4c36dc26c, 0xf9af6eb0fd4384c3,
    0x7b735fb7f94e68ff, 0x59a83d961e220c31, 0x49f74db81ef9b48e, 0x6e949acf4df4c024,
    0x80d0896cc96bb2bf, 0xf5d3eceac6d78eee, 0xf95d9d97bb569a74, 0x71b9f43783207856,
    0x80c8a2a8a732cd0e, 0x04f5436d4091752d, 0xd62975f115758a84, 0x131f408f5a14eb43,
    0xb0308f8a738bfe36, 0xcc9084a69e930439, 0x43c87e37bfaad535, 0xec0d3e724ea8ff68,
    0xb1eb3821d5b368f4, 0xdf3cb036a8450e2e, 0xfa7af5ee5a6cdb3e, 0x3e8d15ce66d7507b,
    0x398021d5b56beeee, 0xcfbefa91ab373d41, 0x85e3c75a4d6a5c25, 0xc4ce396b42b5f3fd,
    0x51d840fa4ac0b7f9, 0x0bb67a56e70212d5, 0x5556d1fa622ce285, 0xe1772914af2d8442,
    0xa0d2713657695650, 0x9a04ac8634f30a0f, 0x862caa70d061818c, 0xfe95f48c99e33844,
    0x204da70c259f1dfe, 0x6977e3e35b747c41, 0xcbd61f7240914aae, 0x3c29fd56765d48bd,
    0x7b2307b603df97a7, 0x1976037910e15d8d, 0x128afec3c2e936eb, 0x115f2433771dcd9d,
    0xf2919ac8e4cb13ee, 0xb55d3c4baa111ed5, 0x1e1f888e4649f97d, 0xd072ab74a133d99d,
    0x2424ff3b9950de99, 0x5e0b24b5dd1a2f62, 0x26da1b42bd76e2fc, 0xef20d67010848fc1,
    0x17338d3d5cd94a2f, 0xf1657d77979270ac, 0x3c5d6e7ec556f25f, 0xedd3ac9576771e96,
    0x1e99184d0441c139, 0x7f2bfd134ec9e8d0, 0x15398c495d304a3f, 0x8ccda557894384d7,
    0xfa4ed3181f042645, 0xbc4d3f3ad31047a1, 0x470c639bb11304cf, 0x7ba61cd50d389b45,
    0xc8390a8c9c590933, 0xbb62d369be2e6f0f, 0xba65809d093a0fa6, 0xda2f1a24508b5c82,
    0xaf27bf91014ba9b9, 0x93d503f97734ced2, 0xbc5f8f3c46f3fa8d, 0x4a98b3b0704b3705,
    0x3c67b909b8ff05ef, 0x2fcbeb2d62695acc, 0x05333d6d334da0e8, 0x4703bc2ef4db237c,
    0x7ff2dabd9c91fbe8, 0x54608ae2e767cc8f, 0x9509ac56293e98ce, 0x8ee08b9c69932a79,
    0x96fc959e3ecbf385, 0x3ec10f3f6a33ecd8, 0x6eea363812a365a2, 0x2e584430d92e0988,
    0x450b5d02acaaa47c, 0x6f9cfd57d762763b, 0xac20d77cdd94c1fe, 0x5da3bb477276b78e,
    0x376a89bb17e6af2d, 0x6968b21c80c45f3e, 0x9519187420b4a6ac, 0xcbe14931db895b05,
    0x9b2e7cbdf6a3e03b, 0xc8106da8b592b5bc, 0xb8fefa0233920837, 0xa83be386895059d1,
    0x6a08822a845e2499, 0x928603c5b66c7f61, 0x48a103297fa8c48a, 0xc22f61fcd3d19417,
    0xc51d5c08f49bbc89, 0x38aa9511d21c2083, 0xc443e0fb2be8ec5c, 0x910cd997737cabf9,
    0x9f46e8e0f6cd9162, 0x83dc0addfcec6d57, 0x5ee1f79b14c58fac, 0x043f8aa3deb75cae,
    0x531d92950858fc94, 0xa28594bc0f1afd04, 0x5707f49619491f71, 0xc25c04b590a0d5fe,
    0xa8c8ee43f8a22b64, 0x1784cff7a042bd59, 0x874918a5a562ab6a, 0xfa10a2ef01cdb2c2,
    0xef4b84d4bca4f059, 0x9181d03c70e5958e, 0x37c0aebc4e680550, 0xf22e8db70d0cebda,
    0x79c7ee62e481c1fe, 0x53d8805d5804aac7, 0xbcba656c500816b6, 0xda52995bd809ddc2,
    0xedecc3e1500a201b, 0x7185735363d06324, 0x6e9c0cd869f0603e, 0x011303c260212da9,
    0xa364ff610389290f, 0x5d35d5f2d385cb52, 0x6576349a420799bd, 0x5905d9742849761a,
    0x667213a69f21d55d, 0x008b20ba9b960c77, 0x2984cfac2d5fd409, 0xc8d572c992b6c6bf,
    0x923c64319a4f89fa, 0x97e5e44edd6a073b, 0x1e4401a5b6ecbf59, 0x2be4699d01861a85,
    0xa5614db4863b2cc0, 0x25e22bdff3a46658, 0x42fd4e2d73a99b13, 0xbd65b034090d2b77,
    0x58b0f01421ec93bd, 0x999c091a8784fecd, 0x1b43fa8c0bc04990, 0x565196be932e4885,
    0x2405ab9b86fa8738, 0x8476a90c52fdc080, 0x4bcb47b5686b12b1, 0xbd5449acd4c9a548,
    0x148286cf2aa2d5f7, 0x1ebbd26ce7808802, 0x9a9f9ceccfcc0701, 0x234b642000e2005d,
    0x91e670d676b0cbc3, 0xf17018a1a1f27343, 0x447304e42b8747d0, 0xaef4947816a005ec,
    0xac648cb27198c8b4, 0xdb38f3b7debd2ddf, 0x8051ff389839a154, 0xb1252e194f127610,
    0xcbf5cd841169e776, 0xe8a09321d1ac13e3, 0xeb50ee6c50336cb1, 0xd8960908b57cd10d,
    0x89c24eda3e258157, 0x5311deb6554315dd, 0x45cdc332ae8c65e5, 0xf07beea0558a7ae1,
    0xc7580c2f92b64b84, 0x96af66e322573c66, 0xc662287cbff77421, 0x9e673787b867471a,
    0x1a38bad4f71d429f, 0x23f71ed880a06634, 0x71ea5474f59f6a02, 0x5d72fd582dc9b70f,
    0x5b5680370faa64bd, 0x1a07743f7afde56a, 0xb8191f9299e1e040, 0x0edf1c5d2b87af88,
    0xa7ce4e768098d69f, 0xb244b3d38581ea41, 0xefc87dfeef83771c, 0xb63f1cbf9ba1bd31,
    0x4b59cba4e2ce7c2d, 0x2972091d1673fab0, 0xba9c3266bb020e6b, 0x7d96d3c4ed2c9767,
    0xa1aee0c1c2a41ab3, 0x7504933807e0c755, 0xb0697d13b63c496e, 0x03cb40250ccf77db,
    0xf834bb3741979065, 0x8eda1ce3412a4861, 0x971af0c9c81efa73, 0xb481284cbe45947e,
    0x9c6d377b9822d969, 0x1bc4eec66bbdf8fc, 0xf8af569cb9004893, 0x9526e80185225f9e,
    0x7117d4ccb5977a7f, 0xf9b33e391769fb59, 0x6e85c4ba35ae3c28, 0x208a290a2538a959,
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
