//! Saturated vs-pass tie-break (`sat=1`): deciding rounds against an empty
//! opponent plan must keep climbing and must not prune the winning spell.

use kestrel_engine::bot::{
    candidates, evaluate, is_saturated, pack_saturated, prune_plan, DeckInfo, EvalWeights,
    MatrixOptions, MatrixPolicy, PassScore, Policy, SAT_EPS,
};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::{self, Plan, Play, Target};
use kestrel_engine::record::{self, Record};
use kestrel_engine::rng::Rng;
use kestrel_engine::state::*;
use std::path::Path;
use std::time::Instant;

const STRONGEST: &str = "oracle=2,worlds=8,cands=48,anchors=24";
/// Current sandbox `STRONGEST_OPTS` in `wasm/src/lib.rs`.
const SANDBOX_STRONGEST: &str = "oracle=2,worlds=8,cands=32,anchors=16,mutate=8";
const FIXTURE_ROUNDS: usize = 9;
const BOT: usize = 1;

fn load_db() -> CardDb {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
    CardDb::load_dir(&dir).unwrap()
}

fn fixture_record() -> Record {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../wasm/tests/fixtures/g437027280.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// Stand-in for recorded game 437027280 after 9 rounds. That save now ends
/// during round 9 under batch-A 0.9.1 (P0 wins); see
/// `g437027280_record_still_loads_and_now_ends`. Same documented invariants:
/// P1, priority, Obliterate + 10 mana, an enemy 6 HP unshielded barrier, one
/// enemy barrier already destroyed, vs-pass already a win.
fn fixture_position() -> (CardDb, State, Vec<LocId>) {
    let db = load_db();
    let well = db.loc_id("loc-the-well").unwrap();
    let leg = db.id("king-arthur").unwrap();
    let v = db.id("musketeer").unwrap();
    let deck: Vec<CardId> = std::iter::once(leg)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    let mut st = game::new_game(
        &db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: vec![well; 3],
            seed: 7,
        },
    );
    game::mulligan(&db, &mut st, 0, 0);
    game::mulligan(&db, &mut st, 1, 0);
    for p in 0..2 {
        st.players[p].hand.clear();
        st.players[p].graveyard.clear();
        st.gy_delta[p].clear();
        st.players[p].mana = 10;
        st.players[p].max_mana = 10;
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                st.board[p][l][s] = None;
            }
        }
    }
    st.round = 10;
    st.phase = Phase::Plan;
    st.priority = BOT as u8;
    for loc in st.locations.iter_mut() {
        loc.id = well;
        loc.revealed = true;
    }
    let opp = 1 - BOT;
    st.players[opp].destroyed = 1;
    st.players[opp].barriers[0].hp = 6;
    st.players[opp].barriers[0].shield = false;
    let bun = db.id("paul-bunyan").unwrap();
    let traits = db.card(bun).traits.clone();
    let bun_hp = db.card(bun).health.max(1);
    let bun_uid = st.alloc_uid();
    st.board[BOT][0][0] = Some(Unit {
        uid: bun_uid,
        card: bun,
        owner: BOT as u8,
        power: 6,
        health: bun_hp,
        damage: 0,
        traits,
        moved_this_round: false,
        move_used: false,
        played_this_round: false,
        doomed: false,
        muted: false,
        eor_power: 0,
        eor_health: 0,
        eor_grant: Default::default(),
    });
    let obl = db.id("obliterate").unwrap();
    let obl_uid = st.alloc_uid();
    st.players[BOT].hand.push(HandCard {
        uid: obl_uid,
        card: obl,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    // Opponent can still drop a blocker; sat=1 must keep Obliterate to beat
    // that reply (same idea as `prune_plan_in_pass_win_keeps_ref_spell`).
    let pig = db.id("little-pig").unwrap();
    let pig_uid = st.alloc_uid();
    st.players[opp].hand.push(HandCard {
        uid: pig_uid,
        card: pig,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    let pool = db.supported_locations();
    (db, st, pool)
}

fn strongest_opts(sat: bool) -> MatrixOptions {
    let s = if sat {
        STRONGEST.to_string()
    } else {
        format!("{STRONGEST},sat=0")
    };
    MatrixOptions::parse(&s).unwrap()
}

fn matrix_at(seed: u64, opts: &MatrixOptions) -> MatrixPolicy {
    let mut m = MatrixPolicy::new(seed);
    m.deck_info = DeckInfo::Open;
    m.apply_options(opts);
    m
}

fn matrix_at_det(seed: u64, opts: &MatrixOptions) -> MatrixPolicy {
    let mut m = matrix_at(seed, opts);
    // Argmax of the mix: sampling from ~0.06% leftover mass can miss Obliterate
    // even when mix mass on it is 0.999. Seeds still vary determinize / candidates.
    m.deterministic = true;
    m
}

fn plan_has_named(st: &State, db: &CardDb, me: usize, plan: &Plan, name: &str) -> bool {
    let id = db.id(name).unwrap();
    plan.iter().any(|play| match play {
        Play::Spell { hand, .. } | Play::Unit { hand, .. } => st.players[me]
            .hand
            .iter()
            .any(|h| h.uid == *hand && h.card == id),
        Play::Move { .. } => false,
    })
}

fn vs_pass(st: &State, db: &CardDb, me: usize, plan: &Plan) -> f32 {
    let empty: Plan = Vec::new();
    let mut fork = st.clone();
    if me == 0 {
        game::resolve_round(db, &mut fork, [plan, &empty]);
    } else {
        game::resolve_round(db, &mut fork, [&empty, plan]);
    }
    evaluate(&fork, db, me)
}

fn load_starters() -> (CardDb, [Vec<CardId>; 2], Vec<LocId>) {
    let db = load_db();
    let load_deck = |db: &CardDb, f: &str| {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../decks")
            .join(f);
        db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
            .unwrap()
    };
    let pigs = load_deck(&db, "three-pigs.json");
    let arthur = load_deck(&db, "king-arthur.json");
    let pool = db.supported_locations();
    (db, [pigs, arthur], pool)
}

fn opening(db: &CardDb, decks: [Vec<CardId>; 2], pool: Vec<LocId>, seed: u64) -> State {
    let mut st = game::new_game(
        db,
        &Setup {
            decks,
            location_pool: pool,
            seed,
        },
    );
    game::mulligan(db, &mut st, 0, 0);
    game::mulligan(db, &mut st, 1, 0);
    st
}

fn count_obliterate(st: &State, db: &CardDb, opts: &MatrixOptions, n: u64) -> (usize, Vec<String>) {
    let mut hits = 0usize;
    let mut lines = Vec::new();
    for seed in 0..n {
        let mut bot = matrix_at_det(seed, opts);
        let plan = bot.plan(st, db, BOT, &db.supported_locations());
        let has = plan_has_named(st, db, BOT, &plan, "obliterate");
        if has {
            hits += 1;
        }
        let (mix_obl, mix_mass, top_obl) = bot
            .last_mix()
            .map(|(rows, w)| {
                let mut n = 0usize;
                let mut mass = 0.0f32;
                let mut top_i = 0usize;
                let mut top_w = f32::NEG_INFINITY;
                for (i, (p, wi)) in rows.iter().zip(w.iter()).enumerate() {
                    if *wi > top_w {
                        top_w = *wi;
                        top_i = i;
                    }
                    if plan_has_named(st, db, BOT, p, "obliterate") {
                        n += 1;
                        mass += *wi;
                    }
                }
                let top_is = plan_has_named(st, db, BOT, &rows[top_i], "obliterate");
                (n, mass, top_is)
            })
            .unwrap_or((0, 0.0, false));
        lines.push(format!(
            "seed={seed} obliterate={has} mix_obl_rows={mix_obl} mix_obl_mass={mix_mass:.4} argmax_obl={top_obl} raw={:?} pruned={:?} plan={plan:?}",
            bot.last_raw_cands, bot.last_pruned_cands
        ));
    }
    (hits, lines)
}

/// Record 437027280 still loads. Under batch-A 0.9.1 the 9th committed
/// round ends the game (P0 wins) instead of reaching round-10 planning.
#[test]
fn g437027280_record_still_loads_and_now_ends() {
    let db = load_db();
    let rec = fixture_record();
    let st = record::replay(&db, &rec, FIXTURE_ROUNDS).unwrap();
    assert_eq!(st.phase, Phase::Over);
    assert_eq!(st.outcome, Some(Outcome::Win(0)));
    assert!(st.players[1].destroyed >= 2);
}

/// P1, priority, Obliterate + 10 mana, an enemy 6 HP unshielded barrier,
/// one enemy barrier already destroyed (synthetic stand-in for 437027280).
#[test]
fn g437027280_position_is_the_dead_board() {
    let (db, st, _pool) = fixture_position();
    assert_eq!(st.phase, Phase::Plan, "expected planning after 9 rounds");
    assert_eq!(st.round, 10, "after 9 complete rounds, next round is 10");
    assert_eq!(st.priority, BOT as u8, "bot has priority");
    assert!(
        st.players[BOT]
            .hand
            .iter()
            .any(|h| db.card(h.card).id == "obliterate"),
        "bot hand must hold Obliterate: {:?}",
        st.players[BOT]
            .hand
            .iter()
            .map(|h| db.card(h.card).id.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        st.players[BOT].mana >= 10,
        "bot mana {} < 10",
        st.players[BOT].mana
    );
    let opp = 1 - BOT;
    assert!(
        st.players[opp].destroyed >= 1,
        "one enemy barrier already destroyed, got {}",
        st.players[opp].destroyed
    );
    let six = st.players[opp]
        .barriers
        .iter()
        .filter(|b| b.hp == 6 && !b.shield)
        .count();
    assert!(
        six >= 1,
        "expected an enemy 6 HP unshielded barrier, got {:?}",
        st.players[opp].barriers
    );
    let empty: Plan = Vec::new();
    let pass = vs_pass(&st, &db, BOT, &empty);
    assert!(
        is_saturated(pass) && pass > 0.5,
        "board already wins vs pass: {pass}"
    );
}

/// Strongest options, open decklists, 16 policy seeds. Defaults (`sat=1`)
/// must cast Obliterate every time; `sat=0` is today's prune-to-pass.
#[test]
fn g437027280_obliterate_16_of_16_with_sat() {
    let (db, st, pool) = fixture_position();
    let on = strongest_opts(true);
    let off = strongest_opts(false);

    let mut bot0 = matrix_at_det(0, &off);
    let _ = bot0.plan(&st, &db, BOT, &pool);
    eprintln!(
        "sat=0 seed=0 before prune: {} cands, {} with a spell; after: {} cands, {} with a spell",
        bot0.last_raw_cands.0,
        bot0.last_raw_cands.1,
        bot0.last_pruned_cands.0,
        bot0.last_pruned_cands.1
    );

    let mut bot1 = matrix_at_det(0, &on);
    let p1 = bot1.plan(&st, &db, BOT, &pool);
    eprintln!(
        "sat=1 seed=0 before prune: {} cands, {} with a spell; after: {} cands, {} with a spell",
        bot1.last_raw_cands.0,
        bot1.last_raw_cands.1,
        bot1.last_pruned_cands.0,
        bot1.last_pruned_cands.1
    );
    let mix_obl = bot1
        .last_mix()
        .map(|(rows, _)| {
            rows.iter()
                .filter(|p| plan_has_named(&st, &db, BOT, p, "obliterate"))
                .count()
        })
        .unwrap_or(0);
    eprintln!(
        "sat=1 seed=0 mix obliterate rows={mix_obl} chosen has obliterate={}",
        plan_has_named(&st, &db, BOT, &p1, "obliterate")
    );

    let (hits_off, lines_off) = count_obliterate(&st, &db, &off, 16);
    let (hits_on, lines_on) = count_obliterate(&st, &db, &on, 16);
    for line in lines_off.iter().chain(lines_on.iter()) {
        eprintln!("{line}");
    }
    assert!(
        hits_off == 0 || hits_off <= 2,
        "sat=0 should almost never cast Obliterate (got {hits_off}/16); origin/main behaviour"
    );
    assert_eq!(
        hits_on, 16,
        "sat=1 (default) must cast Obliterate 16/16; got {hits_on}/16"
    );
}

#[test]
fn g437027280_obliterate_16_of_16_sandbox_strongest_opts() {
    let (db, st, _pool) = fixture_position();
    let opts = MatrixOptions::parse(SANDBOX_STRONGEST).unwrap();
    let (hits_on, lines_on) = count_obliterate(&st, &db, &opts, 16);
    for line in &lines_on {
        eprintln!("{line}");
    }
    assert_eq!(
        hits_on, 16,
        "sandbox strongest options must cast Obliterate 16/16; got {hits_on}/16"
    );
}

/// Disabling the packed tie-break (identity `pass`) would make every terminal
/// plan tie, which is the g437 failure mode.
#[test]
fn sabotage_pack_saturated_is_not_identity() {
    assert!(pack_saturated(1.0, 0.2) != 1.0);
    assert!(pack_saturated(1.0, 0.9) > pack_saturated(1.0, 0.2));
    assert!(pack_saturated(0.0, 0.4) != 0.0);
    assert_eq!(pack_saturated(0.42, 1.0), 0.42);
}

#[test]
fn sat_zero_matches_sat_one_on_unsaturated_openings() {
    let (db, decks, pool) = load_starters();
    for oracle in [0usize, 2] {
        let mut n = 0usize;
        for seed in 1u64..90 {
            let st = opening(&db, decks.clone(), pool.clone(), seed);
            let empty: Plan = Vec::new();
            if is_saturated(vs_pass(&st, &db, 0, &empty)) {
                continue;
            }
            let base = format!("oracle={oracle},worlds=2,cands=8");
            let on = MatrixOptions::parse(&base).unwrap();
            let off = MatrixOptions::parse(&format!("{base},sat=0")).unwrap();
            let mut a = matrix_at(1000 + seed, &on);
            a.deck_info = DeckInfo::Closed;
            let mut b = matrix_at(1000 + seed, &off);
            b.deck_info = DeckInfo::Closed;
            let pa = a.plan(&st, &db, 0, &pool);
            let pb = b.plan(&st, &db, 0, &pool);
            assert_eq!(pa, pb, "oracle={oracle} seed={seed} plan");
            let (ra, ma) = a.last_mix().expect("mix a");
            let (rb, mb) = b.last_mix().expect("mix b");
            assert_eq!(ra, rb, "oracle={oracle} seed={seed} mix rows");
            assert_eq!(ma, mb, "oracle={oracle} seed={seed} mix weights");
            assert_eq!(
                a.last_value(),
                b.last_value(),
                "oracle={oracle} seed={seed} value"
            );
            assert_eq!(
                a.rng_state(),
                b.rng_state(),
                "oracle={oracle} seed={seed} rng"
            );
            n += 1;
            if n >= 60 {
                break;
            }
        }
        assert!(
            n >= 60,
            "oracle={oracle}: need ≥60 unsaturated openings, got {n}"
        );
    }
}

#[test]
fn sat_zero_is_identical_across_seeds_on_the_saturated_fixture() {
    let (db, st, pool) = fixture_position();
    let off = strongest_opts(false);
    let mut a = matrix_at(3, &off);
    let mut b = matrix_at(3, &off);
    let pa = a.plan(&st, &db, BOT, &pool);
    let pb = b.plan(&st, &db, BOT, &pool);
    assert_eq!(pa, pb);
    assert_eq!(a.last_mix(), b.last_mix());
    assert_eq!(a.rng_state(), b.rng_state());
    assert!(
        !plan_has_named(&st, &db, BOT, &pa, "obliterate"),
        "sat=0 on this fixture is origin/main: must not keep Obliterate, got {pa:?}"
    );
}

/// P0 loses this round against a pass unless both Lightnings hit the 5 HP
/// unblocked unit. A single Strike leaves it alive and lethal.
fn two_lightning_save_fixture() -> (CardDb, State, Vec<LocId>, Uid, Uid) {
    let db = load_db();
    let leg = db.id("king-arthur").unwrap();
    let v = db.id("musketeer").unwrap();
    let deck: Vec<CardId> = std::iter::once(leg)
        .chain(std::iter::repeat(v).take(24))
        .collect();
    let well = db.loc_id("loc-the-well").unwrap();
    let mut st = game::new_game(
        &db,
        &Setup {
            decks: [deck.clone(), deck],
            location_pool: vec![well; 3],
            seed: 7,
        },
    );
    game::mulligan(&db, &mut st, 0, 0);
    game::mulligan(&db, &mut st, 1, 0);
    for p in 0..2 {
        st.players[p].hand.clear();
        st.players[p].graveyard.clear();
        st.gy_delta[p].clear();
        st.players[p].mana = 10;
        st.players[p].max_mana = 10;
        for l in 0..LOCATIONS {
            for s in 0..SPACES {
                st.board[p][l][s] = None;
            }
        }
    }
    st.priority = 0;
    for loc in st.locations.iter_mut() {
        loc.id = well;
        loc.revealed = true;
    }
    st.players[0].destroyed = 1;
    st.players[0].barriers[0].hp = 4;
    // Musketeer has no Defender; printed 3/3, we raise it so one Strike
    // (3) leaves it alive and still lethal, two Strikes kill it.
    let lion = db.id("musketeer").unwrap();
    let uid_u = st.alloc_uid();
    let traits = db.card(lion).traits.clone();
    st.board[1][0][0] = Some(Unit {
        uid: uid_u,
        card: lion,
        owner: 1,
        power: 8,
        health: 5,
        damage: 0,
        traits,
        moved_this_round: false,
        move_used: false,
        played_this_round: false,
        doomed: false,
        muted: false,
        eor_power: 0,
        eor_health: 0,
        eor_grant: Default::default(),
    });
    let ls = db.id("lightning-strike").unwrap();
    let a = st.alloc_uid();
    let b = st.alloc_uid();
    st.players[0].hand.push(HandCard {
        uid: a,
        card: ls,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    st.players[0].hand.push(HandCard {
        uid: b,
        card: ls,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    (db, st, vec![well; 3], a, b)
}

fn is_two_lightning_on_lion(plan: &Plan, a: Uid, b: Uid) -> bool {
    let on_lion = |hand: Uid, play: &Play| {
        matches!(
            play,
            Play::Spell { hand: h, targets, .. }
                if *h == hand && targets == &vec![Target::Char { p: 1, l: 0, s: 0 }]
        )
    };
    plan.iter().any(|p| on_lion(a, p)) && plan.iter().any(|p| on_lion(b, p))
}

#[test]
fn sat_keeps_two_play_save_against_pass_loss() {
    let (db, st, _pool, a, b) = two_lightning_save_fixture();
    let empty: Plan = Vec::new();
    let pass_empty = vs_pass(&st, &db, 0, &empty);
    assert!(
        is_saturated(pass_empty) && pass_empty < 0.5,
        "empty must be a terminal loss vs pass, got {pass_empty}"
    );
    let one = vec![Play::Spell {
        hand: a,
        targets: vec![Target::Char { p: 1, l: 0, s: 0 }],
        choices: vec![],
    }];
    let pass_one = vs_pass(&st, &db, 0, &one);
    assert!(
        is_saturated(pass_one) && pass_one < 0.5,
        "one Strike must still lose vs pass, got {pass_one}"
    );
    let pair = vec![
        Play::Spell {
            hand: a,
            targets: vec![Target::Char { p: 1, l: 0, s: 0 }],
            choices: vec![],
        },
        Play::Spell {
            hand: b,
            targets: vec![Target::Char { p: 1, l: 0, s: 0 }],
            choices: vec![],
        },
    ];
    assert_eq!(plan::validate(&st, &db, 0, &pair), Ok(()));
    let pass_pair = vs_pass(&st, &db, 0, &pair);
    assert!(
        pass_pair > pass_one + SAT_EPS,
        "the pair must save vs pass: one={pass_one} pair={pass_pair}"
    );

    let eval = EvalWeights::default();
    // Anchored climbs start from each singleton. sat=1 ranks the Strike on the
    // unit above other terminal losses (ongoing eval), then the second Strike
    // jumps to a win. sat=0 greedy from empty stops immediately (every
    // singleton still scores 0).
    let mut rng = Rng::new(1);
    let on = candidates(&st, &db, 0, 12, &mut rng, &eval, None, true, 8, None, true);
    assert!(
        on.iter().any(|p| is_two_lightning_on_lion(p, a, b)),
        "sat=1 candidates must include both Strikes on the unit; got {on:?}"
    );
    let mut rng = Rng::new(1);
    let off = candidates(&st, &db, 0, 2, &mut rng, &eval, None, true, 0, None, false);
    assert!(
        !off.iter().any(|p| is_two_lightning_on_lion(p, a, b)),
        "sat=0 greedy (empty+climb) must not assemble the pair; got {off:?}"
    );
}

/// Pass already wins. Keep the spell that beats the reference reply; drop a
/// spell that does not.
#[test]
fn prune_plan_in_pass_win_keeps_ref_spell_drops_useless() {
    let (db, mut st, _pool, _, _) = two_lightning_save_fixture();
    // Flip the seat: we already win vs pass (unblocked lethal), opponent can
    // still play a unit. Reuse the constructed board's mana/locations.
    st.players[0].destroyed = 0;
    st.players[1].destroyed = 1;
    st.players[1].barriers[0].hp = 6;
    st.players[1].barriers[0].shield = false;
    st.board[1][0][0] = None;
    st.players[0].hand.clear();
    st.players[1].hand.clear();
    st.players[0].mana = 20;
    st.players[0].max_mana = 20;
    let bun = db.id("paul-bunyan").unwrap();
    let traits = db.card(bun).traits.clone();
    let bun_hp = db.card(bun).health.max(1);
    let bun_uid = st.alloc_uid();
    st.board[0][0][0] = Some(Unit {
        uid: bun_uid,
        card: bun,
        owner: 0,
        power: 6,
        health: bun_hp,
        damage: 0,
        traits,
        moved_this_round: false,
        move_used: false,
        played_this_round: false,
        doomed: false,
        muted: false,
        eor_power: 0,
        eor_health: 0,
        eor_grant: Default::default(),
    });
    let pig = db.id("little-pig").unwrap();
    let pig_uid = st.alloc_uid();
    st.players[1].hand.push(HandCard {
        uid: pig_uid,
        card: pig,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    let obl = db.id("obliterate").unwrap();
    let obl_uid = st.alloc_uid();
    st.players[0].hand.push(HandCard {
        uid: obl_uid,
        card: obl,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    let ls = db.id("lightning-strike").unwrap();
    let ls_uid = st.alloc_uid();
    st.players[0].hand.push(HandCard {
        uid: ls_uid,
        card: ls,
        cost_delta: 0,
        temporary: false,
        discard_before_combat: None,
        muted: false,
        paid_cost: 0,
    });
    let empty: Plan = Vec::new();
    let pass = vs_pass(&st, &db, 0, &empty);
    assert!(
        is_saturated(pass) && pass > 0.5,
        "empty must already win vs pass, got {pass}"
    );
    let plan = vec![
        Play::Spell {
            hand: obl_uid,
            targets: vec![Target::Barrier { p: 1, l: 0 }],
            choices: vec![],
        },
        Play::Spell {
            hand: ls_uid,
            targets: vec![Target::Barrier { p: 0, l: 1 }],
            choices: vec![],
        },
    ];
    assert_eq!(plan::validate(&st, &db, 0, &plan), Ok(()));
    let eval = EvalWeights::default();
    let mut scorer = PassScore::new(&st, &db, &eval, None, true);
    let pruned = prune_plan(&st, &db, 0, plan, true, |pl| scorer.score(0, pl));
    let has_obl = pruned
        .iter()
        .any(|p| matches!(p, Play::Spell { hand, .. } if *hand == obl_uid));
    let has_ls = pruned
        .iter()
        .any(|p| matches!(p, Play::Spell { hand, .. } if *hand == ls_uid));
    assert!(
        has_obl,
        "Obliterate stops the reference blocker and must stay: {pruned:?}"
    );
    assert!(
        !has_ls,
        "own-barrier Lightning does not beat the reply and must drop: {pruned:?}"
    );
}

/// Timing probe used in the PR report: not a pass/fail gate.
#[test]
fn saturated_decision_timings_for_report() {
    let (db, st, pool) = fixture_position();
    let mut ms_on = Vec::new();
    let mut ms_off = Vec::new();
    for seed in 0..8u64 {
        for (sat, sink) in [(false, &mut ms_off), (true, &mut ms_on)] {
            let mut bot = matrix_at(seed, &strongest_opts(sat));
            let t0 = Instant::now();
            let _ = bot.plan(&st, &db, BOT, &pool);
            sink.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let stats = |xs: &mut [f64]| {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = xs[xs.len() / 2];
        let max = xs[xs.len() - 1];
        (med, max)
    };
    let (med0, max0) = stats(&mut ms_off);
    let (med1, max1) = stats(&mut ms_on);
    eprintln!(
        "saturated fixture oracle=2,worlds=8,cands=48,anchors=24: sat=0 median={med0:.1} max={max0:.1} ms; sat=1 median={med1:.1} max={max1:.1} ms (n=8)"
    );
}
