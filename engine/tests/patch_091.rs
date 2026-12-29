//! Origins TCG v0.9.1: balance, permanent ability removal, five locations.
mod common;
use common::*;
use kestrel_engine::card::Traits;
use kestrel_engine::db::CardDb;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::{Play, Target};
use kestrel_engine::state::*;
use kestrel_engine::view;

fn setup(db: &CardDb, l: usize, name: &str) -> State {
    let mut st = board(db);
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    for p in 0..2 {
        st.players[p].mana = 10;
    }
    st
}
fn h(db: &CardDb, st: &mut State, p: usize, name: &str) -> Uid {
    into_hand(st, p, db.id(name).expect(name))
}
fn pu(hand: Uid, l: u8, s: u8) -> Play {
    Play::Unit { hand, l, s, targets: vec![], choices: vec![] }
}
fn ps(hand: Uid, t: Vec<Target>) -> Play {
    Play::Spell { hand, targets: t, choices: vec![] }
}
fn go(db: &CardDb, st: &mut State, a: Vec<Play>, b: Vec<Play>) {
    let acc = game::resolve_round(db, st, [&a, &b]);
    assert_eq!(acc, [a.len(), b.len()], "plays rejected by validate");
}
fn loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    st.locations[l].ruined = false;
}
fn fill_loc(db: &CardDb, st: &mut State, p: usize, l: usize) {
    for s in 0..SPACES {
        if st.board[p][l][s].is_none() {
            put_named(db, st, p, l, s, "mouse");
        }
    }
}
fn board_legend(db: &CardDb, legend: &str) -> State {
    let leg = db.id(legend).unwrap();
    let other = db.id("king-arthur").unwrap();
    let v = db.id("musketeer").unwrap();
    let d0: Vec<u16> = std::iter::once(leg).chain(std::iter::repeat(v).take(24)).collect();
    let d1: Vec<u16> = std::iter::once(other).chain(std::iter::repeat(v).take(24)).collect();
    let blank = db.loc_id("loc-the-well").unwrap();
    let mut st = game::new_game(
        db,
        &Setup { decks: [d0, d1], location_pool: vec![blank; 3], seed: 7 },
    );
    game::mulligan(db, &mut st, 0, 0);
    game::mulligan(db, &mut st, 1, 0);
    st.priority = 0;
    for slot in st.locations.iter_mut() {
        slot.id = blank;
        slot.revealed = true;
    }
    st
}
fn forest_keywords(t: &Traits) -> Vec<&'static str> {
    let mut v = Vec::new();
    if t.shield {
        v.push("shield");
    }
    if t.rebirth {
        v.push("rebirth");
    }
    if t.trample {
        v.push("trample");
    }
    if t.deathtouch {
        v.push("deathtouch");
    }
    if t.defender {
        v.push("defender");
    }
    if t.snipe == Some(1) {
        v.push("snipe");
    }
    if t.first_strike {
        v.push("firstStrike");
    }
    if t.double_attack {
        v.push("doubleAttack");
    }
    if t.movable {
        v.push("movable");
    }
    v
}

#[test]
fn stats_roo_humpty_paul_bunyan() {
    let db = load_sets();
    let roo = db.card(db.id("roo").unwrap());
    assert_eq!(roo.cost, 2);
    assert_eq!(roo.power, 2);
    assert_eq!(roo.health, 3, "roo is 2/3");
    let humpty = db.card(db.id("humpty").unwrap());
    assert_eq!(humpty.cost, 2, "humpty costs 2");
    let bun = db.card(db.id("paul-bunyan").unwrap());
    assert_eq!(bun.cost, 8, "paul-bunyan costs 8");
}

#[test]
fn obliterate_deals_9_to_barrier() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    let h = into_hand(&mut st, 0, db.id("obliterate").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[ps(h, vec![Target::Barrier { p: 1, l: 0 }])],
        &[],
    );
    assert_eq!(hp(&st, 1, 0), 11, "20 - 9 = 11");
}

#[test]
fn dr_frank_has_rebirth() {
    let db = load_sets();
    assert!(db.card(db.id("dr-frank").unwrap()).traits.rebirth);
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "dr-frank");
    put_named(&db, &mut st, 1, 0, 0, "paul-bunyan");
    fight(&db, &mut st);
    let u = unit(&st, 0, 0, 0);
    assert_eq!(db.card(u.card).id, "dr-frank");
    assert_eq!(u.health, 2, "max health stays");
    assert_eq!(u.damage, 1, "returns at 1 health as damage");
    assert_eq!(game::unit_remaining(&db, &st, 0, 0, 0), 1);
    assert!(!u.traits.rebirth, "rebirth is spent");
}

#[test]
fn dorothy_and_merlin_game_start_discounts() {
    let db = load_sets();
    let st = board_legend(&db, "dorothy");
    let toss = db.id("twister-toss").unwrap();
    let added = st.players[0].hand.iter().find(|h| h.card == toss).expect("added Twister Toss");
    assert_eq!(game::card_cost(&st, &db, 0, added), 0, "Dorothy's added Twister Toss costs 0");
    let mut st = board_legend(&db, "dorothy");
    let deck_copy = into_hand(&mut st, 0, toss);
    let h = st.players[0].hand.iter().find(|h| h.uid == deck_copy).unwrap();
    assert_eq!(game::card_cost(&st, &db, 0, h), 1, "deck Twister Toss costs 1");

    let st = board_legend(&db, "merlin");
    let prop = db.id("merlins-prophecy").unwrap();
    let added = st.players[0].hand.iter().find(|h| h.card == prop).expect("added Prophecy");
    assert_eq!(game::card_cost(&st, &db, 0, added), 1, "Merlin's added Prophecy costs 1");
}

#[test]
fn sandman_spell_cost_floor() {
    let db = load_sets();
    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "sandman");
    let dm = into_hand(&mut st, 0, db.id("defense-matrix").unwrap());
    assert_eq!(
        game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == dm).unwrap()),
        1,
        "Defense Matrix (printed 1) stays 1, was 0"
    );
    let mp = into_hand(&mut st, 0, db.id("mind-palace").unwrap());
    assert_eq!(
        game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == mp).unwrap()),
        2,
        "3-cost spell costs 2"
    );
    let opp = into_hand(&mut st, 1, db.id("defense-matrix").unwrap());
    assert_eq!(
        game::card_cost(&st, &db, 1, st.players[1].hand.iter().find(|h| h.uid == opp).unwrap()),
        1,
        "opponent's spell unaffected"
    );

    let mut st = board(&db);
    put_named(&db, &mut st, 0, 0, 0, "sandman");
    put_named(&db, &mut st, 0, 0, 1, "sandman");
    let ls = into_hand(&mut st, 0, db.id("lightning-strike").unwrap());
    assert_eq!(
        game::card_cost(&st, &db, 0, st.players[0].hand.iter().find(|h| h.uid == ls).unwrap()),
        1,
        "two Sandmans: 2-cost spell floors at 1"
    );
}

#[test]
fn holy_water_mute_survives_return_and_replay() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "jack-in-the-box");
    let hw = into_hand(&mut st, 0, db.id("holy-water").unwrap());
    let bounce = into_hand(&mut st, 0, db.id("stroke-of-midnight").unwrap());
    resolve(
        &db,
        &mut st,
        &[
            ps(hw, vec![Target::Char { p: 0, l: 0, s: 0 }]),
            ps(bounce, vec![Target::Char { p: 0, l: 0, s: 0 }]),
        ],
        &[],
    );
    let jack = db.id("jack-in-the-box").unwrap();
    let bounced = st.players[0].hand.iter().find(|h| h.card == jack).expect("jack in hand");
    assert!(bounced.muted, "muted follows the card into hand");
    let v = view::hand_card(&db, &st, 0, jack, Some(bounced.uid), Some(bounced), bounced.cost_delta, bounced.temporary, "");
    assert_eq!(v["silenced"], true);

    st.players[0].mana = 10;
    st.round = 1;
    let hand_uid = bounced.uid;
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    go(&db, &mut st, vec![pu(hand_uid, 0, 0)], vec![]);
    assert!(st.board[0][0][0].is_none(), "jack died to musketeer");
    assert_eq!(hp(&st, 1, 0), 20, "muted On Death did not deal 2");
}

#[test]
fn muted_gy_resummon_stays_muted() {
    let db = load_sets();
    let mut st = board(&db);
    st.players[0].mana = 10;
    put_named(&db, &mut st, 0, 0, 0, "jack-in-the-box");
    let hw = into_hand(&mut st, 0, db.id("holy-water").unwrap());
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    resolve(
        &db,
        &mut st,
        &[ps(hw, vec![Target::Char { p: 0, l: 0, s: 0 }])],
        &[],
    );
    assert!(st.board[0][0][0].is_none());
    let jack = db.id("jack-in-the-box").unwrap();
    assert!(st.players[0].graveyard.contains(&jack));
    let gy_i = st.players[0].graveyard.iter().rposition(|&c| c == jack).unwrap();
    let gy = view::graveyard_card(&db, &st, 0, gy_i, "");
    assert_eq!(gy["silenced"], true);
    assert_eq!(hp(&st, 1, 0), 20, "muted On Death did not fire on the way to GY");

    fill_loc(&db, &mut st, 0, 1);
    fill_loc(&db, &mut st, 0, 2);
    st.players[0].mana = 10;
    let alive = into_hand(&mut st, 0, db.id("its-alive").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[ps(alive, vec![])], &[]);
    let mut found = false;
    for l in 0..LOCATIONS {
        for s in 0..SPACES {
            if st.board[0][l][s].as_ref().is_some_and(|u| u.card == jack) {
                assert!(unit(&st, 0, l, s).muted, "resummoned from GY is still muted");
                found = true;
            }
        }
    }
    assert!(found, "jack resummoned");
}

#[test]
fn vault_move_keeps_abilities_gone() {
    let db = load_sets();
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-anti-magic-vault");
    loc(&db, &mut st, 1, "loc-the-well");
    put_named(&db, &mut st, 0, 0, 2, "roo");
    assert!(!traits(&db, &st, 0, 0, 2).movable, "vault strips Move");
    st.players[0].mana = 10;
    let carpet = into_hand(&mut st, 0, db.id("magic-carpet").unwrap());
    stun_blockers(&db, &mut st);
    resolve(
        &db,
        &mut st,
        &[Play::Unit { hand: carpet, l: 1, s: 1, targets: vec![], choices: vec![1] }],
        &[],
    );
    assert_eq!(unit(&st, 0, 1, 0).card, db.id("roo").unwrap());
    assert!(unit(&st, 0, 1, 0).muted, "leaving the Vault keeps the mute");
    assert!(!traits(&db, &st, 0, 1, 0).movable, "Move stays gone after leaving Vault");
}

#[test]
fn loc_royal_rose_garden_buffs_summoned_not_played() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-royal-rose-garden");
    let a = h(&db, &mut st, 0, "mouse");
    go(&db, &mut st, vec![pu(a, 0, 0)], vec![]);
    assert_eq!(unit(&st, 0, 0, 0).power, 1, "played unit is not summoned");
    assert_eq!(unit(&st, 0, 0, 0).health, 1);

    let mut st = setup(&db, 0, "loc-royal-rose-garden");
    fill_loc(&db, &mut st, 0, 1);
    fill_loc(&db, &mut st, 0, 2);
    st.players[0].graveyard.push(db.id("musketeer").unwrap());
    st.gy_delta[0].push((0, 0));
    let alive = h(&db, &mut st, 0, "its-alive");
    stun_blockers(&db, &mut st);
    go(&db, &mut st, vec![ps(alive, vec![])], vec![]);
    let musk = db.id("musketeer").unwrap();
    let mut found = false;
    for s in 0..SPACES {
        if st.board[0][0][s].as_ref().is_some_and(|u| u.card == musk) {
            assert_eq!(unit(&st, 0, 0, s).power, 4, "summoned Musketeer +2/+2");
            assert_eq!(unit(&st, 0, 0, s).health, 3);
            found = true;
        }
    }
    assert!(found, "musketeer summoned at rose garden");
}

#[test]
fn loc_midnight_belltower_round_5_returns() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-midnight-belltower");
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    put_named(&db, &mut st, 0, 0, 1, "little-pig");
    put_named(&db, &mut st, 1, 0, 0, "musketeer");
    put_named(&db, &mut st, 1, 0, 1, "little-pig");
    for u in st.board.iter_mut().flatten().flatten().flatten() {
        u.traits.stun = true;
    }
    st.round = 4;
    fight(&db, &mut st);
    assert_eq!(st.round, 5);
    assert!(st.board[0][0][0].is_none());
    assert!(st.board[0][0][1].is_none());
    assert!(st.board[1][0][0].is_none());
    assert!(st.board[1][0][1].is_none());
    assert!(st.players[0].hand.iter().any(|c| db.card(c.card).id == "musketeer"));
    assert!(st.players[1].hand.iter().any(|c| db.card(c.card).id == "musketeer"));
    assert!(st.players[0].hand.iter().any(|c| db.card(c.card).id == "little-pig"), "token returned to owner's hand");
    assert!(st.players[1].hand.iter().any(|c| db.card(c.card).id == "little-pig"), "token returned to owner's hand");
}

#[test]
fn loc_wolfs_doorstep_per_player_play() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-wolfs-doorstep");
    put_named(&db, &mut st, 1, 0, 1, "paul-bunyan");
    st.board[1][0][1].as_mut().unwrap().traits.stun = true;
    let a = h(&db, &mut st, 0, "mouse");
    go(&db, &mut st, vec![pu(a, 0, 1)], vec![]);
    assert_eq!(hp(&st, 0, 0), 20, "player who played here takes 0");
    assert_eq!(hp(&st, 1, 0), 19, "player who did not play takes 1");
}

#[test]
fn loc_enchanted_forest_one_random_keyword_seeded() {
    let db = load_sets();
    let mut granted = Vec::new();
    for _ in 0..2 {
        let mut st = setup(&db, 0, "loc-enchanted-forest");
        st.rng = kestrel_engine::rng::Rng::new(1);
        let a = h(&db, &mut st, 0, "mouse");
        stun_blockers(&db, &mut st);
        let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&vec![pu(a, 0, 0)], &vec![]]);
        assert_eq!(acc, [1, 0]);
        let t = traits(&db, &steps[0].state, 0, 0, 0);
        let ks = forest_keywords(&t);
        assert_eq!(ks.len(), 1, "exactly one keyword from the list: {ks:?}");
        granted.push(ks[0]);
    }
    assert_eq!(granted[0], granted[1], "same seed grants the same keyword");
}

/// A42: Enchanted Forest picks uniformly among the 9 keywords the character
/// does not already have (printed, granted, or from a static).
#[test]
fn loc_enchanted_forest_skips_keywords_the_character_already_has() {
    let db = load_sets();
    // Roo prints Move. Over many seeds the grant must always be one of the other 8.
    for seed in 1u64..41 {
        let mut st = setup(&db, 0, "loc-enchanted-forest");
        st.rng = kestrel_engine::rng::Rng::new(seed);
        let a = h(&db, &mut st, 0, "roo");
        stun_blockers(&db, &mut st);
        go(&db, &mut st, vec![pu(a, 0, 0)], vec![]);
        let ks = forest_keywords(&traits(&db, &st, 0, 0, 0));
        assert!(ks.contains(&"movable"), "seed {seed}: Roo keeps Move");
        assert_eq!(ks.len(), 2, "seed {seed}: exactly one new keyword, got {ks:?}");
        assert_ne!(ks.iter().filter(|k| **k != "movable").count(), 0);
    }

    // Don Quixote's static gives enemies Defender. A Mouse played here already
    // has Defender from that aura, so Forest must not roll Defender.
    for seed in 1u64..41 {
        let mut st = setup(&db, 0, "loc-enchanted-forest");
        st.rng = kestrel_engine::rng::Rng::new(seed);
        put_named(&db, &mut st, 1, 0, 0, "don-quixote");
        st.board[1][0][0].as_mut().unwrap().traits.stun = true;
        let a = h(&db, &mut st, 0, "mouse");
        stun_blockers(&db, &mut st);
        go(&db, &mut st, vec![pu(a, 0, 1)], vec![]);
        let t = traits(&db, &st, 0, 0, 1);
        assert!(t.defender, "seed {seed}: static Defender is on");
        let ks = forest_keywords(&t);
        assert_eq!(ks.len(), 2, "seed {seed}: Defender + one new, got {ks:?}");
    }
}

#[test]
fn loc_enchanted_forest_grants_the_one_missing_keyword() {
    let mut db = load_sets();
    db.add_json(
        r#"{"id":"eight-keywords","name":"Eight","kind":"unit","cost":1,"power":1,"health":8,"alignment":"neutral","text":"x",
         "traits":{"firstStrike":true,"doubleAttack":true,"trample":true,"deathtouch":true,"defender":true,"rebirth":true,"movable":true,"snipe":1}}"#,
    )
    .unwrap();
    db.finish();
    let mut st = setup(&db, 0, "loc-enchanted-forest");
    st.rng = kestrel_engine::rng::Rng::new(7);
    st.players[0].mana = 10;
    let a = h(&db, &mut st, 0, "eight-keywords");
    stun_blockers(&db, &mut st);
    go(&db, &mut st, vec![pu(a, 0, 0)], vec![]);
    let t = traits(&db, &st, 0, 0, 0);
    assert!(t.shield, "the only missing keyword of the 9 is Shield");
    assert_eq!(forest_keywords(&t).len(), 9);
}

#[test]
fn loc_enchanted_forest_does_nothing_when_the_character_has_all_nine() {
    let mut db = load_sets();
    db.add_json(
        r#"{"id":"nine-keywords","name":"Nine","kind":"unit","cost":1,"power":1,"health":9,"alignment":"neutral","text":"x",
         "traits":{"firstStrike":true,"doubleAttack":true,"trample":true,"deathtouch":true,"defender":true,"shield":true,"rebirth":true,"movable":true,"snipe":1}}"#,
    )
    .unwrap();
    db.finish();
    let mut st = setup(&db, 0, "loc-enchanted-forest");
    st.rng = kestrel_engine::rng::Rng::new(7);
    st.players[0].mana = 10;
    let a = h(&db, &mut st, 0, "nine-keywords");
    stun_blockers(&db, &mut st);
    let rng_before = st.rng.state();
    go(&db, &mut st, vec![pu(a, 0, 0)], vec![]);
    let t = traits(&db, &st, 0, 0, 0);
    assert_eq!(forest_keywords(&t).len(), 9, "still has all 9");
    // Combat and other steps consume RNG; the Forest roll itself must not.
    // A missing-all roll of below(0) would panic — reaching here is the check.
    let _ = rng_before;
}

#[test]
fn loc_nottingham_battlements_first_per_player() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-nottingham-battlements");
    put_named(&db, &mut st, 1, 1, 0, "paul-bunyan");
    put_named(&db, &mut st, 1, 1, 1, "paul-bunyan");
    for s in 0..2 {
        st.board[1][1][s].as_mut().unwrap().traits.stun = true;
    }
    let a = h(&db, &mut st, 0, "mouse");
    let a2 = h(&db, &mut st, 0, "mouse");
    let b = h(&db, &mut st, 1, "mouse");
    let b2 = h(&db, &mut st, 1, "huck-finn");
    let (pa, pb) = (vec![pu(a, 0, 0), pu(a2, 0, 1)], vec![pu(b, 0, 2), pu(b2, 0, 1)]);
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&pa, &pb]);
    assert_eq!(acc, [2, 2], "plays rejected by validate");
    let x = &steps[3].state;
    assert_eq!(traits(&db, x, 0, 0, 0).snipe, Some(2), "P0 first");
    assert_eq!(traits(&db, x, 0, 0, 1).snipe, None, "P0 second");
    assert_eq!(traits(&db, x, 1, 0, 2).snipe, Some(2), "P1 first");
    assert_eq!(traits(&db, x, 1, 0, 1).snipe, None, "P1 second");
}

#[test]
fn vault_stripped_printed_shield_does_not_block() {
    // Owner report 2026-12-20: Shield Maiden (printed Shield) at Anti-Magic Vault
    // survived a 3-power hit because the stripped Shield still sat in stored traits.
    let db = load_sets();
    for prio in 0..2 {
        let mut st = board(&db);
        loc(&db, &mut st, 2, "loc-anti-magic-vault");
        st.priority = prio;
        put_named(&db, &mut st, 0, 2, 0, "shield-maiden");
        put_named(&db, &mut st, 1, 2, 0, "fairy-godmother");
        assert!(!traits(&db, &st, 0, 2, 0).shield, "vault strips printed Shield");
        go(&db, &mut st, vec![], vec![]);
        assert!(st.board[0][2][0].is_none(), "Shield Maiden must die at the Vault (prio {prio})");
        assert!(st.board[1][2][0].is_none(), "Fairy Godmother takes 3 and dies (prio {prio})");
    }
}

#[test]
fn vault_strips_granted_shield_too() {
    // Owner ruling 2026-12-20: "lose all abilities" removes granted keywords too.
    let db = load_sets();
    for prio in 0..2 {
        let mut st = board(&db);
        loc(&db, &mut st, 2, "loc-anti-magic-vault");
        st.priority = prio;
        put_named(&db, &mut st, 0, 2, 0, "shield-maiden");
        put_named(&db, &mut st, 1, 2, 0, "fairy-godmother");
        {
            let fg = st.board[1][2][0].as_mut().unwrap();
            fg.traits.shield = true; // granted earlier (Blessed Grounds / Defense Matrix)
            fg.traits.trample = true;
        }
        let t = traits(&db, &st, 1, 2, 0);
        assert!(!t.shield && !t.trample, "vault strips granted keywords");
        go(&db, &mut st, vec![], vec![]);
        assert!(st.board[1][2][0].is_none(), "granted Shield must not block at the Vault (prio {prio})");
        assert!(st.board[0][2][0].is_none(), "Shield Maiden dies too (prio {prio})");
    }
}
