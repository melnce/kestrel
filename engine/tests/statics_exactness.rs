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
/// Regenerated after batches A+B 0.9.1 card rules (LEGACY switch removed).
/// Seed 188 remapped by review item 2 (muted later keywords survive Move).
/// Dump: `tests/statics_exactness.expected`.
const EXPECTED: [u64; 300] = [
    0xa7b9f99c282ad109, 0x08eeb673286be6e4, 0x2c51f5f4cfdb58f5, 0x6c4323a8f2f2fab0,
    0xa37c067bb6e260a9, 0x757ba970b1777c07, 0x6e1d1fd26240381e, 0x66a0b092930c13fd,
    0xc956d1bc0570b0d9, 0x8fff2560a1b98e53, 0x30e4fed56b26114c, 0x0065c907faa0a81c,
    0x9719fe63c0bf7ca2, 0x2f919a774d74e6ed, 0xa15d47cc7ca8e729, 0x4adfb1407f12e074,
    0x6424f7fe354b9c91, 0x8432d24511d063c1, 0x1cb225657816acb9, 0x2ece405659dceac5,
    0xbc010cad4b4ffbd6, 0x2332717eafe10ed7, 0x37ae9b76b28d6f23, 0x4055d044d7420839,
    0xdf29d96b9a3529e7, 0xb0e6fc9487c1d5d8, 0x1874420aff870406, 0x41bf23bd37c6429f,
    0x46c6f3de7b66d59c, 0xf55e13d558cb44b1, 0xfffcae67febf0423, 0xdc9e725a44d308fc,
    0xcca8c4436aad90cb, 0xac19e2945e339e1b, 0x609afad2c0ce8599, 0x38091317dc4c3b4c,
    0x8f3b9e1dda043da2, 0xc61e95386d2f65d4, 0x771b8acd8ff74f3a, 0x0f7316d13ba04401,
    0x1997f6bf87eda6a1, 0x88d419763b2af47f, 0x669d38852ae0dd22, 0x77f297db36d25d8a,
    0xa2cdc73fe3a2f446, 0xdc229aae5cd45fba, 0xc1468808b05426c1, 0x60f7bd6464c39e9c,
    0x05759b7e2a05e48e, 0x57dc2da3ac48e966, 0xe9288301b739ff0a, 0x7e1318cf172d5727,
    0x9aee5ad6837c84fe, 0xd300603356a796bd, 0x2d2bf9b51cb9ebd0, 0xd8e6e26a05380768,
    0x341da4dc2d710085, 0xc3a01255adc3a181, 0x43528ae7940de0cf, 0x0a9a6385d15b3c13,
    0xc053ca7d04f1438c, 0x2e216a04bbe4a8a0, 0xa4c61bd686c5b6e0, 0x7a36d74bc231c0af,
    0x7b42ccf4924de8ac, 0xbb768e6bc12c6355, 0xf12cc297937f01de, 0x2306fa69292b6057,
    0x43751b9fa9bbfc68, 0x97a05256aecbc3c3, 0x192b6fc11b83cb6d, 0xfa7fcd3e496d1c35,
    0xe2f26e46a70c313c, 0xbd73f40c807de5ac, 0x32f85c10329dd745, 0xcdb521c13369343b,
    0x3c0b1f9bbb311be1, 0x3f612dee328974e2, 0xdb79c801d67994a8, 0xf117fb9e4ce82364,
    0x2cb22d7e708b3bf6, 0x172e85f60ab2b9d7, 0xcc0056094538ff09, 0x3ae3913161670e35,
    0xf85a34264d7f04a0, 0xa2db09df2d7b88e4, 0xce88f66d0b68f9aa, 0x188e77d90db5f629,
    0xb0213a8722d3cf49, 0x8f960479ae8ed311, 0xf30a1317990689b6, 0xcef66709fb87ef56,
    0x2215debb59bee369, 0x642f4dfa96bd86e2, 0x57573ff377765b58, 0x69f78d1037a3438d,
    0x5a4edf5669233ca0, 0x7ea3052f033b60cf, 0x1ef10d1638ab5bdf, 0x8317f88ca75a3523,
    0xc07563efab3a2d37, 0xd561c8d490f11d05, 0x919749ad0f114b23, 0x51b4da70b7f224f0,
    0x52276d3c6242d008, 0x76fd0be6731031c2, 0x605796a3e8299280, 0x02e45418230b50eb,
    0x3eb051ac480a7ff7, 0xf80df0d49ee5ebbc, 0x18247fc42ac9cdcd, 0x9e6f40fac5d469e3,
    0x86c2d2d8ffdde64f, 0x7911d9f83885f99b, 0xa4b95d924fa8bbf2, 0x791174a423fe24df,
    0x7d41a322686dced0, 0x3cabc2ffb432dc48, 0x96030b42c6f48fc8, 0xd8289c8e76ea4da1,
    0xc215ee12ddd83b9b, 0xdf5b9c80fb414e3a, 0x1e2442551d4ce339, 0xfca20f3b7a862665,
    0xf89ad0ec9a6ed095, 0x57f81f732b10b955, 0x8711a3d9c44b511d, 0x9ac31e1708d207ae,
    0xe84da83226d7a0a7, 0x8f6df1ca4bd23605, 0x084f0f170346dcb4, 0x2d05eb68a2992d77,
    0xcd6ecb498fe70bbd, 0x8cceaca67699fa54, 0xd01ebe00eed3fccc, 0xae498bf4fc764005,
    0x36cab91021f86f98, 0x0752fdc30788bf58, 0x1ae18d76d765169f, 0xe8b49bbed17c36f0,
    0xb34336a368b1449b, 0xd4768a0fa8c0ed0d, 0xe459e8d0eaaafe67, 0xf76429c2221bbff4,
    0x9e5699a6067fb679, 0x22ad1219c119c169, 0x30b327715e6f65cd, 0xee03f73fb42e4baf,
    0x5560ecf03ca6f494, 0x1459a2d2fae5a51e, 0xaeb48eb8439dc513, 0xcc5bfafd543a0917,
    0xa0d0022219f0d6ea, 0x7214462a3757eaca, 0x9ee50fe47c86889e, 0xd874ccde53e8a1cc,
    0x0597f9c9371439e7, 0x4061d21e75163476, 0xb33a08ef98c5a749, 0x78486fc146a69971,
    0x26408d0342340735, 0x8700cdf0123ad6c7, 0xa26dfbe09454b411, 0x472c50c8fe03c42a,
    0xdb03e9d88833df20, 0x1eb5a238d9b2416e, 0x3497c8927d45f216, 0x2f902361260e2de1,
    0x66d94f518c6344fd, 0x5d79c73761490931, 0xd7177217d92a8ea5, 0x6884fcab7a977db9,
    0x9e64a964aac6f706, 0xb698f1908afedeec, 0x97c9881ea653cd8d, 0x4b62ffe77d88e0e4,
    0x9b70d0f046f62b61, 0x02aed0eccef1ec95, 0x5fd350054440352e, 0xd61177538063d8bf,
    0x7371297b3fef6909, 0x66c9ebe06da66947, 0x0af7cea723d8565b, 0x667397a2bd339a2d,
    0x7f29c6510adc74f3, 0xe75fbed7e15b81e9, 0x33ce89ca82136f78, 0xbf7c988e8b1cd833,
    0xdd9cec8e4354c641, 0xcdcef778e0753c28, 0xc109bd42c0b82e48, 0x1eb19fcf81284d64,
    0x7bfb4409dc812e91, 0xfdd3f12887fef0e9, 0x35fc857757fa667f, 0x1eef988030b9e4a2,
    0x2aafcc20a66fb370, 0xd897f1a1516833f6, 0x4c4fa1c32694ceb0, 0x2002b36a259266ab,
    0xb74124fb4acee1d7, 0xa7d46d08f41e45a7, 0x5cca5e006fc8f663, 0xda78f671d3b04b39,
    0x1a996af51eb0363a, 0xd8f2b86c07bb06c9, 0x2b3099a4f768cc66, 0x226461e5f70d9a6d,
    0x348f7e18c7f0b3e2, 0x773a2af45bab2e2f, 0x86ea3be58cbd3978, 0x95c33c7bbf675424,
    0xcf730dc283112246, 0xa14bcdbafbfef691, 0x701739fc46603fc8, 0xa0acd3019a56e212,
    0x539e75cc0b2794e4, 0x2ec22cf02e0f1d5b, 0x5411904ec2e3fa22, 0x2ebeaeef34e7b4d7,
    0x28a4070f23e45ef6, 0x40837fb42c5bcf65, 0x13b63ab1c739ea7a, 0x6d2bb088f54d41a6,
    0x4a6e870eb817a198, 0xe274ddb5968f72e3, 0x7796ad5085abbfdc, 0xce4e8f05b9e32bd4,
    0x5b41521d73475eeb, 0xf8f5f098ca64873a, 0x89f07494faf198aa, 0x86c2fa6194889f4a,
    0x7432bc27e4cbec58, 0x24580902af8d9f4f, 0x589e17ee794e3f2c, 0xe18a916f19a36d2c,
    0x33a8ca29ead57add, 0x12060cd638ad026d, 0x2e240138ce0185e1, 0x418e827da3f964f7,
    0xe420b75f986010cd, 0x60c1cafd07737c54, 0xc6149b657eedad65, 0xb4305a08ec62c5a4,
    0xda8aa23758eb3915, 0xc0e1e304cae7dfb9, 0x754271e4461c0591, 0x6acca2c29089a11d,
    0x60204694c5342c01, 0xca6f08d8565de396, 0xc908ebcc5830b04c, 0x78221c35b7f7ced2,
    0xa7e414d2b065d511, 0x9a6de1022f2ded13, 0xbc0803150dbe0d05, 0xbca27268f41c4d74,
    0xb8dc4f26365e08ef, 0x518390efb7a737ea, 0xf88303f0b5910e20, 0x362e072fcc3c927d,
    0x21aca1dd971725f4, 0xfc240a57b04aeaa8, 0x24bff217b4bbcb0f, 0xef128dd8be224513,
    0x265488edcfa1ce4e, 0xab0f0c5d94f9cad1, 0x9319d0c9139e3e2e, 0xc055c067474e46dd,
    0xc7893499c30c7680, 0x213c0e875d7783ea, 0x21e02df5fbacce68, 0x04e40013e96e651d,
    0x03c53f7d3999a0c1, 0x4cc85c7c8fea7d6b, 0x1201cacb9bc610cd, 0xd9a50e9882dc6bc0,
    0x6e1ab9f103f81f33, 0xcb0bffc56312124b, 0x37af896880a2792d, 0x5a88d07463460ebe,
    0x413f216ba2b3205f, 0xc4fdbd6037bccb5e, 0xe597c83a1a5d3bf1, 0xfd5e806e6feffe24,
    0x1b5f7d34ab0fb810, 0x9b14ab2c3f1634ab, 0x0514cdd278658bd0, 0xef2a2c9c058fb18d,
    0x0227dbcd2da59274, 0xb2c706e02ff1e28d, 0x342aea9bbf274184, 0x63710617be266f91,
    0x7930b827ba597891, 0xab1954f15339d42c, 0xa5a2f6adf3151a0a, 0x83804252f67c7d46,
    0xf1b22929f301e492, 0x3ac499435980a4d8, 0xffb6f9ab4723ad0a, 0x36f2028632480c85,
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
