//! Exactness gate: 300 seeded random games with every collectible card and
//! every supported location. On mismatch, writes `tests/statics_exactness.expected`
//! with a replacement `EXPECTED` table (the regeneration method).

use kestrel_engine::card::{Ability, Effect, Kind, Trigger};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::game;
use kestrel_engine::game::Setup;
use kestrel_engine::plan::Play;
use kestrel_engine::rng::Rng;
use kestrel_engine::sim::{random_game, random_plan};
use kestrel_engine::snapshot;
use kestrel_engine::state::{Phase, State};

/// FNV-1a of `snapshot::save` for each seed `0..300`.
/// Regenerated after A76 weighted location draws (game data 0.9.1). Every seed
/// remaps because rarity selection consumes RNG before the uniform pick.
/// Uniform-draw proof (local `UNIFORM_LOCATION_DRAW = true`, not committed):
/// `full_pool_games_match_origin_main_hashes` matched origin/main on **282/300**
/// seeds. The 18 drifts `[3, 32, 34, 38, 48, 53, 69, 73, 77, 85, 88, 114, 117,
/// 139, 154, 172, 216, 270]` all had Enchanted Forest and/or Gargoyle /
/// Phantom / Blue Knight on the board, in hand, or in the graveyard — items
/// 1–3, not the draw. Dump: `tests/statics_exactness.expected`. Prior-rule
/// seed lists (A73/A74 / copy-reveal) no longer apply to these seeds and are
/// ignored.
const EXPECTED: [u64; 300] = [
    0x02162458f4ce0f5e,
    0xbf95b3b29a592026,
    0x2fb83ddf2314b2a9,
    0xa6d216fadad63de7,
    0x1a28859ffa79fc53,
    0x7724be62bfa86ced,
    0xc81181ebf6de5680,
    0x9e37b9197711e0e6,
    0x617821b4d4146664,
    0x74a7e3278a2fd021,
    0x5a81ca232de24429,
    0xaf1fc29e3d32ae64,
    0x36be1c646e6f8d2d,
    0x019518d95b35f231,
    0x5c5a0d1a42453d3f,
    0xec4b3d9e6daf7866,
    0xbedcc7aa4c922a22,
    0x28521fdbb4b1f26a,
    0xf12a2d2640f66265,
    0x93ff6a5dfe17e7af,
    0xdf5bcae7aa7ae56c,
    0xb0b47d015e99d761,
    0x4ca885d78bc8323b,
    0x311fd857af61a271,
    0x5a508ded44bfa1b7,
    0x83ac63024ce87d6c,
    0x02e941788b309d91,
    0xcfce52015e7bb4f0,
    0x33fc4ff692ae7706,
    0xaa7f02271531a58a,
    0x98dba64a565e0e9a,
    0x50bbe74d14fa074f,
    0x40075d1b84009ef0,
    0xa9c8cc9f19bbc1d4,
    0x4f6769760332ecf3,
    0xd033981aa461fb78,
    0x44fa03ebbf548db9,
    0xbeface5cc0d55689,
    0x11773119188b2818,
    0x0161bbb49ee58730,
    0xc7e86702397d0b5f,
    0x190af905732356b8,
    0x0aa9ff95a3faf1fc,
    0xa562d8f4f4ea6bcd,
    0x6958e268e3aabfcb,
    0x80c76b8a4b64bc91,
    0x641b5da64c0d04ec,
    0xfd56374f68939921,
    0xecdf5d0291ef63fc,
    0xbaf0d1971b69f1d5,
    0xeb4adc7bcdf1107b,
    0xecd30bdc4da347eb,
    0xbb80a159ac487465,
    0xab0ba22c5a4adb70,
    0x3056ae04301e88a7,
    0x349d906a0ad3315c,
    0x638e94938fe71bb6,
    0xc88bbb8f24ba26f6,
    0x5f5a48632e8d16bb,
    0x37c565507631093c,
    0xe97d98ea224e84b5,
    0xc533e29c79e2e25a,
    0x2346ec31e63a49b7,
    0x39f7540bff3b8980,
    0x00e81a188396f6a8,
    0x7937dc77a0280e8a,
    0xab147c986838baa1,
    0xfd29dc37486ae41f,
    0xcd6a9b0bc87ba156,
    0xbeee88238e16078b,
    0x0021b0a8e0339f74,
    0xb2c2ce2cd9a8907c,
    0x60dcf29edccac2ca,
    0x7904d0f922bd05a9,
    0xba2ef18a38f99a48,
    0x117e71c698dc6c6f,
    0x7e5cfb87c7c8eb5e,
    0x5685bc45f522df13,
    0x0d7814abe7af3c84,
    0x66cca473e8a01c99,
    0x7c46c82cf14f801c,
    0x0bfb6cf9012e2df1,
    0xa858bb54a18fc241,
    0x486cf37c13be0c56,
    0x35d8019fd873f866,
    0xb42a2168943e9a5c,
    0x15f7217df80bbd2a,
    0xd6c42b1a8f3ff305,
    0x62acdff292c33da5,
    0xd5cd39681710e5e4,
    0x8d481d7ff215379c,
    0x7f286c97f9bccae8,
    0x5ef0c38082a2631b,
    0xb9f9b82752f92d7e,
    0x6b10d63ff69149da,
    0x18a8ebffe6351f37,
    0x68d5c1b792b61709,
    0x99ce5e37214b134d,
    0x89f0d5a36bb69a49,
    0xf8783e5dd9d7bff6,
    0x14ee414f652226b4,
    0x4ecefbc75b629d9d,
    0x0c40527c5affbcb8,
    0x307e7992ff2e331c,
    0x74bba84eac1fda14,
    0x0a671622e738b06e,
    0x203f8f139e55abbd,
    0x883dbc88d156f62d,
    0x7bebf06e9ace0ad7,
    0x059ff906347f0c71,
    0xc4ccf1924c23a1a6,
    0x73c76660faac38a7,
    0xff5c0d880ecc0606,
    0x9346e89197daf40e,
    0xe3df486b8b3663fb,
    0x5f9883ab21569b89,
    0x26f1f79857dc2f8f,
    0x88b22ebded8ba8ef,
    0xca622e939c890902,
    0xf06bb7e8521b5531,
    0x4492ce608b7c09b8,
    0xcc87d1fbe9826076,
    0x9bbe5d38fc5f2d28,
    0xbbcfdb1e6e324ead,
    0x4a9e67a8bcfccf9b,
    0x18d4e385d55b67c9,
    0x6d830eaaa9c51cfd,
    0xc5305ebe402d36a8,
    0xcc05f3dd6dc7ace6,
    0x958a4ea2e5c0e57d,
    0x737327e6badd23a6,
    0x65303b525cc88298,
    0x9b2f31eb57f6b6d6,
    0x61f191d098f2e3cb,
    0x535f3235ec3e573e,
    0x1522ac46c7ee30ec,
    0x3695d263430cf7ca,
    0x485db91677e4a3f9,
    0x569ff0ef5ef19db3,
    0x2416eb5561546ec3,
    0xcabf5f92582a4022,
    0xb69f1a8e98783462,
    0xc8d0be1682b4c31f,
    0x0d7913c00a87619f,
    0xd2a78dd51be05053,
    0xf53ceac8d4d5b5c6,
    0x9fe4a667523d224d,
    0xe7ea6647c9881905,
    0xce40f7e21177cb50,
    0x35745eba8c46d1b1,
    0x8eaae7687e9d8710,
    0xc63cac4dc66bb07c,
    0x0490e18856bf1fa2,
    0x638730bc6b777a9a,
    0xff157c971ed7e0ac,
    0xb0c162da73ad90f3,
    0x4d2d5c4d0d498443,
    0x6080d49b2ad3ccee,
    0x6e7f9d9af9f4a77b,
    0x5459ae754044bf45,
    0x56fcccb78600d948,
    0x62a6684b1a689605,
    0x211e5eed25a7c4a9,
    0x8578a494aa278491,
    0x07e20bdb34193534,
    0xa1100dad14fbe500,
    0xd28830cc74db972b,
    0xf6ef47d7e39617c6,
    0xb8ded4edfe1dfbca,
    0x6699b7b6e83b1dfa,
    0x41661f65640f6096,
    0x05341ee8545cd89d,
    0x3b72959218dfb298,
    0x5053d97e34e8841b,
    0x8889db0222544db3,
    0xba8325360763071a,
    0xd58aa86867af944e,
    0x6c59493970541253,
    0x601f8279009b039a,
    0xd0516ad23520e116,
    0x25394cc5dbd1cd98,
    0x33f8e52fca5b1aa5,
    0xcb9ec26f1f1b2391,
    0xaa85341bdc830ab8,
    0x8eb35e4c889fe4ea,
    0xc2e5ac3e94f60fc5,
    0x357324d08d6465d3,
    0x12d5b0f25532cd1f,
    0x9774f72bb1ef0240,
    0x9a69e8bd64469b05,
    0x238403ad628a82b0,
    0xbadb6cb885cee6b6,
    0x4524fc921d660847,
    0xcce3b699919da91a,
    0x94a090b3f56c7f11,
    0x0ca56d756d003859,
    0x1b9dd2fab442d39a,
    0x01d4e0b13d686f39,
    0x482a40ff9dd3e66b,
    0x0a80306d256f2600,
    0xc4087d4aadb97d7b,
    0x91b44806810cf031,
    0xd486d9526f4845a1,
    0xbef00d44833aa8d8,
    0x935085a6e967c9e4,
    0x2ed62541bd079d43,
    0x2be304d216506aa0,
    0xf8ef67d44dd17643,
    0x484f3cbf18af46a5,
    0x18633a04057c1bab,
    0x751ac5e499c146fb,
    0x49c6eb961b3044ce,
    0x12caa7d226011a7b,
    0xbebe99a9027ee6ca,
    0x45d1f15723d6165f,
    0x25a3af0e22a4ddf2,
    0x957da096b5516086,
    0xd65d235269fd8a73,
    0x8fad2488863f6475,
    0x34e93d591de95107,
    0xbeb71252c506e997,
    0x91ef965bcb8d56df,
    0x167f800c86442ffb,
    0x74768d6a808b7625,
    0xc1669679656b517e,
    0x1af69d0dc11a5bd5,
    0xea9da9b23df78d9e,
    0xf1731fa2e39b4928,
    0xa0589810fa413aef,
    0x0c1e9ca6000450bf,
    0xfc12de221ab0d63e,
    0xc4da4174fd855c24,
    0xaee6318367a3f82e,
    0x6a312ce31525d363,
    0x03a356eef75a8147,
    0x3a77f87f6370e6a0,
    0x6b0c734a594ccad5,
    0x85750894274b342a,
    0xec1adcf83b068a85,
    0x3c5b9754e3b9d756,
    0x9fbb9ebbeec7e958,
    0x3081cd0c9255e006,
    0x870b7c95c52c06be,
    0x4b0ec30974b9fefd,
    0xb2efe483877d2cde,
    0x4939e1d6980fc6c1,
    0x2103941955a30a52,
    0x1e0dec1ca4ba2c85,
    0xaed8fa9ce48487a4,
    0xfbaccdcc3fe60cc7,
    0x94b5f2939823a829,
    0x0430379b72991bd4,
    0xc5c28786b073af67,
    0xef36e5324c344a5b,
    0xe70d540e79fc040f,
    0x9fedf28e7ecaf22a,
    0x608088685bd0ab2d,
    0xed12b19b654a0ce4,
    0x305a6f0c32fa929f,
    0xd9a692357f62770e,
    0xebd611e247abd8e3,
    0x9f7c89847b0a7a44,
    0x5db7b2db25809757,
    0xd4fe4c96206f960d,
    0xac950b341be809c9,
    0x20cc04a7d3279697,
    0x3a7b0c981550c36b,
    0xdea28018053c094f,
    0x741e60772689cc28,
    0xe38aec533502ff5f,
    0xd13a466220537131,
    0xa5ae05bf9dd38289,
    0x77bd665ce0aa67ba,
    0x9ac452063ec57848,
    0x0688dfb81da4471f,
    0x77aa62267e36b8fe,
    0x88a671e82f6f7536,
    0x7d70bf8507b4eda0,
    0xe1b90bc667cf0022,
    0x7f64495e7b09ee06,
    0xdd1d30693fc06e21,
    0x75e61d44b723e335,
    0x85ce4d2b984a1c06,
    0xb87f100b6ebacbbf,
    0x17b4a6c44598ff1d,
    0xfd0b4d2ae1b23847,
    0xcc81a4c9132ca9b7,
    0x962f5f232916a7cd,
    0x790648b2b22c67e4,
    0x8fe243956c7950d0,
    0x81d4a5a2438d377f,
    0xd1dca08c2b8748a5,
    0xb020bd5a57345907,
    0x3afc86e2a6b9a7cc,
    0x82741342d727734f,
    0x65e60b3b924962e5,
    0x22b5914b19c48780,
    0x2d3b31af9c040c23,
    0x55a039362e915884,
    0x7729ef2a1f56c30d,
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

/// Seeds whose `EXPECTED` hash drifted vs previous main (copy-reveal goldens).
/// Each must contain Jabberwock, Echo Cavern, Morgan le Fay, or Ashen Grove
/// (board / graveyard / hand for the cards; the three location slots for the
/// locations). Unplayed copies left in the deck do not count.
#[test]
#[ignore = "A76 remapped every statics seed; this list documented a prior-main drift"]
fn vod_rules_hash_drift_seeds_contain_the_four() {
    let db = load_sets();
    let deck = all_collectible_deck(&db);
    let pool: Vec<LocId> = db.supported_locations();
    let loc_hit: Vec<LocId> = ["loc-echo-cavern", "loc-ashen-grove"]
        .iter()
        .map(|id| db.loc_id(id).expect(id))
        .collect();
    let card_hit: Vec<CardId> = ["jabberwock", "morgan-le-fay"]
        .iter()
        .map(|id| db.id(id).expect(id))
        .collect();
    let seeds: [u64; 65] = [
        1, 10, 13, 18, 28, 36, 38, 40, 45, 53, 55, 56, 60, 68, 69, 78, 81, 110, 118, 121, 123, 127,
        129, 132, 136, 140, 141, 144, 151, 157, 164, 165, 176, 179, 180, 181, 187, 189, 191, 193,
        199, 200, 207, 210, 211, 217, 224, 225, 230, 232, 239, 245, 249, 250, 253, 256, 258, 260,
        268, 275, 277, 279, 280, 281, 294,
    ];
    for seed in seeds {
        let (st, _) = random_game(
            &db,
            [deck.clone(), deck.clone()],
            pool.clone(),
            seed,
            200,
            None,
        );
        let loc_names: Vec<String> = st
            .locations
            .iter()
            .map(|l| db.location(l.id).id.clone())
            .collect();
        let loc_ok = st.locations.iter().any(|l| loc_hit.contains(&l.id));
        let mut card_ok = false;
        for p in 0..2 {
            for h in &st.players[p].hand {
                if card_hit.contains(&h.card) {
                    card_ok = true;
                }
            }
            for &c in &st.players[p].graveyard {
                if card_hit.contains(&c) {
                    card_ok = true;
                }
            }
            for l in 0..3 {
                for s in 0..3 {
                    if let Some(u) = &st.board[p][l][s] {
                        if card_hit.contains(&u.card) {
                            card_ok = true;
                        }
                    }
                }
            }
        }
        assert!(
            loc_ok || card_ok,
            "seed {seed} changed but has none of Jabberwock / Echo Cavern / Morgan le Fay / Ashen Grove; locs {loc_names:?}"
        );
    }
}

/// Seeds whose hash drifted because planned prices are now fixed (A73).
const PLANNED_COST_DRIFT_SEEDS: [u64; 18] = [
    16, 38, 44, 73, 91, 99, 113, 117, 128, 133, 151, 155, 171, 216, 228, 251, 281, 285,
];

fn cost_loc(id: &str) -> bool {
    matches!(
        id,
        "loc-castle-in-the-clouds"
            | "loc-goblin-market"
            | "loc-gold-spinning-wheel"
            | "loc-treasurers-office"
            | "loc-mana-battery"
    )
}

/// Replay a statics seed the same way `random_game` does, and note every time
/// a still-planned card's live `card_cost` disagrees with its prepaid price,
/// plus Mana Battery leftover. That is the A73 observable.
fn planned_cost_drift_causes(db: &CardDb, seed: u64) -> Vec<String> {
    let deck = all_collectible_deck(db);
    let pool: Vec<LocId> = db.supported_locations();
    let mut st = game::new_game(
        db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: pool,
            seed,
        },
    );
    let mut rng = Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 1);
    for p in 0..2 {
        let mask = rng.below(16) as u8;
        game::mulligan(db, &mut st, p, mask);
    }
    let mut causes = Vec::new();
    let mut debug = Vec::new();
    debug.push(format!(
        "locs {:?}",
        st.locations
            .iter()
            .map(|l| db.location(l.id).id.clone())
            .collect::<Vec<_>>()
    ));
    while st.phase == Phase::Plan && st.round <= 200 {
        let a = random_plan(&st, db, 0, &mut rng);
        let b = random_plan(&st, db, 1, &mut rng);
        let locs: Vec<String> = st
            .locations
            .iter()
            .map(|l| db.location(l.id).id.clone())
            .collect();
        let battery = locs.iter().any(|id| id == "loc-mana-battery")
            && st
                .locations
                .iter()
                .any(|l| db.location(l.id).id == "loc-mana-battery" && l.revealed && !l.ruined);
        let before_mana = [st.players[0].mana, st.players[1].mana];
        let (_, steps) = game::resolve_round_steps(db, &mut st, [&a, &b]);
        for step in &steps {
            debug.push(format!(
                "r{} {} aside={},{} mana={},{}",
                step.state.round,
                step.label,
                step.state.planned_aside[0].len(),
                step.state.planned_aside[1].len(),
                step.state.players[0].mana,
                step.state.players[1].mana
            ));
            for p in 0..2 {
                for h in &step.state.planned_aside[p] {
                    let live = game::card_cost(&step.state, db, p, h);
                    if live != h.paid_cost {
                        let card = db.card(h.card).id.clone();
                        causes.push(format!(
                            "r{} {} planned {} live {} paid {} after [{}]",
                            step.state.round, p, card, live, h.paid_cost, step.label
                        ));
                    }
                }
            }
            let lab = step.label.to_lowercase();
            if lab.contains("bass reeves") {
                causes.push(format!(
                    "r{} Bass Reeves [{}]",
                    step.state.round, step.label
                ));
            }
            if lab.contains("sandman") {
                causes.push(format!("r{} Sandman [{}]", step.state.round, step.label));
            }
            if step.state.is_over()
                && (step.state.planned_aside[0].len() + step.state.planned_aside[1].len() > 0)
            {
                causes.push(format!(
                    "r{} mid-reveal game over with {} set-aside cards still prepaid [{}]",
                    step.state.round,
                    step.state.planned_aside[0].len() + step.state.planned_aside[1].len(),
                    step.label
                ));
            }
            if battery && step.label.contains("round") && step.label.contains("begins") {
                let leftover = [
                    step.state.players[0].mana - step.state.players[0].max_mana,
                    step.state.players[1].mana - step.state.players[1].max_mana,
                ];
                if leftover[0] > 0 || leftover[1] > 0 {
                    causes.push(format!(
                        "r{} mana-battery leftover {:?} (pre-round mana {:?})",
                        step.state.round, leftover, before_mana
                    ));
                }
            }
        }
        for l in &st.locations {
            let id = db.location(l.id).id.as_str();
            if cost_loc(id) && l.ruined {
                causes.push(format!("ruined {id}"));
            }
        }
    }
    if causes.is_empty() {
        eprintln!(
            "  final round={} outcome={:?} mana={:?} destroyed={:?}",
            st.round,
            st.outcome,
            [st.players[0].mana, st.players[1].mana],
            [st.players[0].destroyed, st.players[1].destroyed]
        );
        for p in 0..2 {
            let gy: Vec<_> = st.players[p]
                .graveyard
                .iter()
                .map(|&c| db.card(c).id.clone())
                .collect();
            eprintln!("  gy{p} {gy:?}");
        }
        let n = debug.len();
        let start = n.saturating_sub(16);
        for line in &debug[start..] {
            eprintln!("  {line}");
        }
    }
    causes.sort();
    causes.dedup();
    causes
}

#[test]
#[ignore = "A76 remapped every statics seed; this list documented A73 drift"]
fn planned_cost_hash_drift_seeds_have_cost_change() {
    let db = load_sets();
    let mut empty = Vec::new();
    for seed in PLANNED_COST_DRIFT_SEEDS {
        let causes = planned_cost_drift_causes(&db, seed);
        if causes.is_empty() {
            eprintln!("EMPTY seed {seed}");
            empty.push(seed);
        } else {
            eprintln!(
                "seed {seed}: {}",
                causes
                    .iter()
                    .take(6)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" | ")
            );
        }
    }
    assert!(
        empty.is_empty(),
        "seeds drifted without mid-reveal cost change, leftover-mana, or mid-reveal game-over prepaid mana: {empty:?}"
    );
}

/// Seeds whose hash drifted because a destroyed cost now dies before later
/// effects of the same list (A74).
const DESTROY_THEN_DRIFT_SEEDS: [u64; 47] = [
    7, 13, 21, 27, 45, 48, 57, 68, 74, 75, 97, 100, 102, 103, 123, 125, 127, 139, 151, 154, 156,
    157, 169, 171, 173, 177, 181, 182, 183, 199, 200, 203, 237, 241, 243, 259, 260, 267, 269, 271,
    282, 286, 289, 290, 291, 293, 295,
];

fn effects_destroy_then_more(db: &CardDb, effects: &[Effect]) -> bool {
    effects.iter().enumerate().any(|(i, e)| match e {
        Effect::Destroy { .. } => i + 1 < effects.len(),
        Effect::Choose { options } => options.iter().any(|o| effects_destroy_then_more(db, o)),
        Effect::If {
            then, otherwise, ..
        } => {
            effects_destroy_then_more(db, then)
                || otherwise
                    .as_ref()
                    .is_some_and(|o| effects_destroy_then_more(db, o))
        }
        Effect::Chance { effects, .. } | Effect::Delayed { effects, .. } => {
            effects_destroy_then_more(db, effects)
        }
        Effect::Cast { card } => db
            .id(card)
            .ok()
            .is_some_and(|cid| card_play_destroy_then_more(db, cid)),
        _ => false,
    })
}

fn card_play_destroy_then_more(db: &CardDb, cid: CardId) -> bool {
    let c = db.card(cid);
    if let Some(sp) = &c.spell {
        if effects_destroy_then_more(db, &sp.effects) {
            return true;
        }
    }
    for ab in &c.abilities {
        if let Ability::Triggered {
            on: Trigger::Reveal,
            effects,
            ..
        } = ab
        {
            if effects_destroy_then_more(db, effects) {
                return true;
            }
        }
    }
    false
}

fn plan_play_names_destroy_then_more(
    db: &CardDb,
    st: &State,
    p: usize,
    plan: &[Play],
) -> Vec<String> {
    let mut names = Vec::new();
    for play in plan {
        let uid = match play {
            Play::Unit { hand, .. } | Play::Spell { hand, .. } => *hand,
            Play::Move { .. } => continue,
        };
        let Some(h) = st.players[p].hand.iter().find(|h| h.uid == uid) else {
            continue;
        };
        if card_play_destroy_then_more(db, h.card) {
            names.push(db.card(h.card).id.clone());
        }
    }
    names
}

fn destroy_then_drift_causes(db: &CardDb, seed: u64) -> Vec<String> {
    let deck = all_collectible_deck(db);
    let pool: Vec<LocId> = db.supported_locations();
    let mut st = game::new_game(
        db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: pool,
            seed,
        },
    );
    let mut rng = Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 1);
    for p in 0..2 {
        let mask = rng.below(16) as u8;
        game::mulligan(db, &mut st, p, mask);
    }
    let mut causes = Vec::new();
    while st.phase == Phase::Plan && st.round <= 200 {
        let a = random_plan(&st, db, 0, &mut rng);
        let b = random_plan(&st, db, 1, &mut rng);
        for (p, plan) in [(0, &a), (1, &b)] {
            for name in plan_play_names_destroy_then_more(db, &st, p, plan) {
                causes.push(format!("r{} p{p} {name}", st.round));
            }
        }
        let _ = game::resolve_round(db, &mut st, [&a, &b]);
    }
    causes.sort();
    causes.dedup();
    causes
}

#[test]
#[ignore = "A76 remapped every statics seed; this list documented A74 drift"]
fn destroy_then_hash_drift_seeds_have_post_destroy_effect() {
    let db = load_sets();
    let mut empty = Vec::new();
    for seed in DESTROY_THEN_DRIFT_SEEDS {
        let causes = destroy_then_drift_causes(&db, seed);
        if causes.is_empty() {
            eprintln!("EMPTY seed {seed}");
            empty.push(seed);
        } else {
            eprintln!(
                "seed {seed}: {}",
                causes
                    .iter()
                    .take(6)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" | ")
            );
        }
    }
    assert!(
        empty.is_empty(),
        "A74 drift seeds with no play whose list has an effect after destroy: {empty:?}"
    );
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
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/statics_exactness.expected");
        std::fs::write(&path, &out).unwrap();
        let seeds: Vec<u64> = mismatches.iter().map(|(s, _, _)| *s).collect();
        eprintln!("drift seeds ({}) {seeds:?}", seeds.len());
        panic!(
            "{} seed(s) drifted from origin/main, first: {:?}; wrote {}",
            mismatches.len(),
            mismatches.first(),
            path.display()
        );
    }
}

/// Whole-pool random games with the statics-cache debug assertions on.
/// `cargo test --release -p kestrel-engine --test statics_exactness -- --ignored --nocapture`
#[test]
#[ignore]
fn random_pool_20000_games_do_not_trip_view_cache_asserts() {
    let db = load_sets();
    let deck = all_collectible_deck(&db);
    let pool: Vec<LocId> = db.supported_locations();
    for seed in 0u64..20_000 {
        let _ = random_game(
            &db,
            [deck.clone(), deck.clone()],
            pool.clone(),
            seed.wrapping_add(10_000),
            200,
            None,
        );
    }
}
