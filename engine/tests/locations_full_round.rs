//! Every location, driven through full `resolve_round` (plans validated),
//! checked against its printed text. Independent of locations_audit.rs.
mod common;
use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::game;
use kestrel_engine::plan::{Play, Target};
use kestrel_engine::state::*;

fn setup(db: &CardDb, l: usize, name: &str) -> State {
    let mut st = board(db);
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    for p in 0..2 { st.players[p].mana = 10; }
    st
}
fn h(db: &CardDb, st: &mut State, p: usize, name: &str) -> Uid { into_hand(st, p, db.id(name).expect(name)) }
fn pu(hand: Uid, l: u8, s: u8) -> Play { Play::Unit { hand, l, s, targets: vec![], choices: vec![] } }
fn ps(hand: Uid, t: Vec<Target>) -> Play { Play::Spell { hand, targets: t, choices: vec![] } }
fn go(db: &CardDb, st: &mut State, a: Vec<Play>, b: Vec<Play>) {
    let acc = game::resolve_round(db, st, [&a, &b]);
    assert_eq!(acc, [a.len(), b.len()], "plays rejected by validate");
}
fn name(db: &CardDb, st: &State, p: usize, l: usize, s: usize) -> String {
    st.board[p][l][s].as_ref().map(|u| db.card(u.card).id.clone()).unwrap_or("-".into())
}
fn names_at(db: &CardDb, st: &State, p: usize, l: usize) -> Vec<String> { (0..SPACES).map(|s| name(db, st, p, l, s)).collect() }
fn count_all(st: &State, p: usize) -> usize { (0..LOCATIONS).flat_map(|l| (0..SPACES).map(move |s| (l, s))).filter(|&(l, s)| st.board[p][l][s].is_some()).count() }
fn hand_named(db: &CardDb, st: &State, p: usize, id: &str) -> usize {
    let cid = db.id(id).expect(id);
    st.players[p].hand.iter().filter(|h| h.card == cid).count()
}
fn fill_lane(db: &CardDb, st: &mut State, p: usize, l: usize) {
    for s in 0..SPACES {
        if st.board[p][l][s].is_none() {
            put_named(db, st, p, l, s, "mouse");
        }
    }
}
fn pu_t(hand: Uid, l: u8, s: u8, targets: Vec<Target>) -> Play {
    Play::Unit { hand, l, s, targets, choices: vec![] }
}
fn after_last_play<'a>(steps: &'a [game::Step]) -> &'a State {
    steps
        .iter()
        .rev()
        .find(|s| !s.label.starts_with("combat") && !s.label.starts_with("round") && s.label != "game over")
        .map(|s| &s.state)
        .expect("a play step")
}

#[test] fn l01_amphitheatre() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-amplifying-amphitheatre");
    put_named(&db, &mut st, 0, 0, 0, "musketeer");
    let ax = h(&db, &mut st, 0, "axe-throw");
    put_named(&db, &mut st, 1, 0, 1, "paul-bunyan"); st.board[1][0][1].as_mut().unwrap().traits.stun = true;
    go(&db, &mut st, vec![ps(ax, vec![Target::Char{p:1,l:0,s:1}])], vec![]);
    assert_eq!(hp(&st,1,0), 16, "combat 2 doubled");
    assert_eq!(unit(&st,1,0,1).damage, 8, "spell 4 doubled");
}
#[test] fn l02_broken_gate() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-broken-gate");
    put_named(&db, &mut st, 0, 0, 0, "musketeer"); st.players[1].barriers[0].hp = 1;
    fight(&db, &mut st);
    assert_eq!(st.players[1].barriers[0].hp, 10); assert_eq!(st.players[1].barriers[0].max, 10);
}
#[test] fn l03_mana_battery() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-mana-battery");
    st.players[0].mana = 2; st.players[1].mana = 2; st.players[0].max_mana = 2; st.players[1].max_mana = 2;
    fight(&db, &mut st);
    assert_eq!(st.players[0].mana, 5);
}
#[test] fn l04_conveyor() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-conveyor-belt");
    put_named(&db, &mut st, 0, 0, 0, "roo"); put_named(&db, &mut st, 1, 0, 2, "roo");
    fight(&db, &mut st);
    assert_eq!(name(&db,&st,0,0,1), "roo"); assert_eq!(name(&db,&st,1,1,0), "roo");
}
#[test] fn l05_cloning_lab() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-cloning-lab");
    let a = h(&db, &mut st, 0, "roo"); let b = h(&db, &mut st, 1, "roo");
    go(&db, &mut st, vec![pu(a,0,0)], vec![pu(b,0,0)]);
    assert_eq!(names_at(&db,&st,0,0), vec!["roo";3]); assert_eq!(names_at(&db,&st,1,0), vec!["roo";3]);
}
#[test] fn l06_nostradamus() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-nostradamus-call"); st.round = 5;
    fight(&db, &mut st);
    assert_eq!(st.round, 6); assert!(st.players[0].deck.is_empty() && st.players[1].deck.is_empty());
}
#[test] fn l07_wall_of_dumpty() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-wall-of-dumpty");
    let a = h(&db, &mut st, 0, "little-pig"); let a2 = h(&db, &mut st, 0, "huck-finn"); let b = h(&db, &mut st, 1, "little-pig");
    go(&db, &mut st, vec![pu(a,0,0), pu(a2,0,1)], vec![pu(b,0,0)]);
    assert_eq!(names_at(&db,&st,0,0), vec!["-","huck-finn","-"]); assert_eq!(names_at(&db,&st,1,0), vec!["-","-","-"]);
}
#[test] fn l08_foot_race() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-foot-race");
    put_named(&db, &mut st, 0, 0, 0, "roo"); assert_eq!(power(&db,&st,0,0,0), 3);
}
#[test] fn l09_human_cannon() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-human-cannon");
    let a = h(&db, &mut st, 0, "paul-bunyan");
    go(&db, &mut st, vec![pu(a,0,0)], vec![]);
    assert_eq!(hp(&st,1,0), 10); assert!(st.board[0][0][0].is_none());
}
#[test] fn l10_anti_magic() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-anti-magic-vault");
    put_named(&db, &mut st, 0, 0, 0, "musketeer"); assert!(!traits(&db,&st,0,0,0).first_strike);
    put_named(&db, &mut st, 0, 0, 1, "jack-in-the-box"); put_named(&db, &mut st, 1, 0, 1, "paul-bunyan");
    fight(&db, &mut st); assert_eq!(hp(&st,1,0), 18, "only musketeer hit; jack's On Death must not fire");
}
#[test] fn l11_arcane_leyline() {
    let db = load_sets(); let mut st = setup(&db, 1, "loc-arcane-leyline"); st.locations[1].revealed = false;
    st.players[0].mana = 2; st.players[0].max_mana = 2;
    fight(&db, &mut st); assert_eq!(st.round, 2); assert_eq!(st.players[0].mana, 5);
}
#[test] fn l12_ashen_grove() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-ashen-grove");
    let a = h(&db, &mut st, 0, "little-pig"); h(&db, &mut st, 0, "huck-finn"); h(&db, &mut st, 0, "thumbelina");
    go(&db, &mut st, vec![pu(a,0,0)], vec![]);
    let gy: Vec<_> = st.players[0].graveyard.iter().map(|c| db.card(*c).id.clone()).collect();
    assert_eq!(gy, vec!["thumbelina"]); assert_eq!(st.players[0].hand.len(), 3, "huck + drawn + round draw");
}
#[test] fn l13_ballroom() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-ballroom");
    put_named(&db, &mut st, 0, 0, 0, "roo"); put_named(&db, &mut st, 0, 0, 1, "roo"); put_named(&db, &mut st, 1, 0, 2, "roo");
    fight(&db, &mut st);
    assert_eq!(names_at(&db,&st,0,0).iter().filter(|n| *n=="roo").count(), 1);
    assert_eq!(names_at(&db,&st,1,0).iter().filter(|n| *n=="roo").count(), 0);
    assert!(st.players[0].hand.iter().any(|c| db.card(c.card).id=="roo")); assert!(st.players[1].hand.iter().any(|c| db.card(c.card).id=="roo"));
}
#[test] fn l14_bandersnatch() {
    let db = load_sets(); let mut n = 0;
    for seed in 0..1000u64 {
        let mut st = setup(&db, 0, "loc-bandersnatch-burrow"); st.rng = kestrel_engine::rng::Rng::new(seed);
        let a = h(&db, &mut st, 0, "little-pig"); put_named(&db,&mut st,1,0,0,"paul-bunyan"); st.board[1][0][0].as_mut().unwrap().traits.stun=true;
        go(&db, &mut st, vec![pu(a,0,0)], vec![]);
        if name(&db,&st,0,0,0)=="bandersnatch" { n+=1; }
    }
    eprintln!("bandersnatch {n}/1000 (still transformed next round)"); assert!(n>50 && n<160, "{n}");
}
#[test] fn l16_blessed() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-blessed-grounds");
    let a = h(&db, &mut st, 0, "huck-finn"); let b = h(&db, &mut st, 1, "zombie");
    go(&db, &mut st, vec![pu(a,0,0)], vec![pu(b,0,1)]);
    assert!(traits(&db,&st,0,0,0).shield); assert!(!traits(&db,&st,1,0,1).shield);
}
fn first_only(loc: &str, f: fn(&kestrel_engine::card::Traits)->bool) {
    let db = load_sets(); let mut st = setup(&db, 0, loc);
    put_named(&db,&mut st,1,0,0,"paul-bunyan"); put_named(&db,&mut st,1,0,1,"paul-bunyan");
    for s in 0..2 { st.board[1][0][s].as_mut().unwrap().traits.stun = true; }
    let a = h(&db, &mut st, 0, "christopher-robin"); let a2 = h(&db, &mut st, 0, "huck-finn"); let b = h(&db,&mut st,1,"thumbelina");
    let (pa, pb) = (vec![pu(a,0,0), pu(a2,0,1)], vec![pu(b,0,2)]);
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&pa, &pb]);
    assert_eq!(acc, [2, 1], "plays rejected by validate");
    // Board right after all three plays resolved, before combat can kill anyone.
    let x = &steps[2].state;
    assert!(f(&traits(&db,x,0,0,0)), "{loc} first"); assert!(!f(&traits(&db,x,0,0,1)), "{loc} second");
    assert!(f(&traits(&db,x,1,0,2)), "{loc} opp first");
    assert!(f(&traits(&db,&st,0,0,0)), "{loc} first keeps it next round");
}
#[test] fn l17_breadcrumb() { first_only("loc-breadcrumb-trail", |t| t.double_attack) }
#[test] fn l36_lake() { first_only("loc-lake-sanctuary", |t| t.shield) }
#[test] fn l39_musketeer_manor() { first_only("loc-musketeer-manor", |t| t.first_strike) }
#[test] fn l42_poison_apple() { first_only("loc-poison-apple-orchard", |t| t.deathtouch) }
#[test] fn l61_troll() { first_only("loc-troll-bridge", |t| t.defender) }
#[test] fn l63_boar() { first_only("loc-wild-boar-woods", |t| t.trample) }
#[test] fn l66_ybr() { first_only("loc-yellow-brick-road", |t| t.movable) }
#[test] fn l22_frankenstein() { first_only("loc-castle-frankenstein", |t| t.rebirth) }
#[test] fn l18_broom_closet() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-broom-closet");
    put_named(&db,&mut st,0,0,0,"roo"); put_named(&db,&mut st,1,0,1,"roo");
    let sp = h(&db,&mut st,0,"silver-bullet");
    go(&db, &mut st, vec![ps(sp, vec![Target::Barrier{p:1,l:2}])], vec![]);
    assert_eq!(power(&db,&st,0,0,0), 3); assert_eq!(power(&db,&st,1,0,1), 2);
}
#[test] fn l19_burial() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-burial-grounds");
    put_named(&db,&mut st,0,0,0,"jack-in-the-box"); put_named(&db,&mut st,1,0,0,"paul-bunyan"); st.board[1][0][0].as_mut().unwrap().traits.stun=false;
    fight(&db,&mut st); assert_eq!(hp(&st,1,0), 16);
}
#[test] fn l20_burnturn() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-burnturn-arena");
    put_named(&db,&mut st,0,0,0,"roo"); put_named(&db,&mut st,1,0,1,"roo"); fight(&db,&mut st);
    assert_eq!(unit(&st,0,0,0).damage, 1); assert_eq!(unit(&st,1,0,1).damage, 1);
}
#[test] fn l21_camelot() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-camelot-courtyard");
    let a = h(&db,&mut st,0,"little-pig"); go(&db,&mut st, vec![pu(a,0,0)], vec![]);
    assert_eq!(power(&db,&st,0,0,0), 2); assert_eq!(health(&db,&st,0,0,0), 2);
}
#[test] fn l22b_frankenstein_rebirth() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-castle-frankenstein");
    put_named(&db,&mut st,1,0,0,"paul-bunyan");
    let a = h(&db,&mut st,0,"little-pig"); go(&db,&mut st, vec![pu(a,0,0)], vec![]);
    assert_eq!(name(&db,&st,0,0,0), "little-pig", "reborn");
}
#[test] fn l23_castle_clouds() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-castle-in-the-clouds"); st.players[0].mana = 7;
    let a = h(&db,&mut st,0,"paul-bunyan"); go(&db,&mut st, vec![pu(a,1,0)], vec![]);
    assert_eq!(name(&db,&st,0,1,0), "paul-bunyan");
}
#[test] fn l24_darkwood() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-darkwood-trail");
    put_named(&db,&mut st,1,0,0,"roo");
    let a = h(&db,&mut st,0,"little-pig"); go(&db,&mut st, vec![pu(a,0,2)], vec![]);
    assert!(st.board[1][0][0].is_none()); assert_eq!(count_all(&st,1), 1);
}
#[test] fn l25_echo() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-echo-cavern");
    let a = h(&db,&mut st,0,"huck-finn"); let a2 = h(&db,&mut st,0,"huck-finn"); go(&db,&mut st, vec![pu(a,0,0),pu(a2,0,1)], vec![]);
    assert_eq!(count_all(&st,0), 3);
    assert_eq!(names_at(&db,&st,0,0).iter().filter(|n| *n=="huck-finn").count(), 2);
}
#[test] fn l26_field_of_mice() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-field-of-mice");
    let a = h(&db,&mut st,0,"huck-finn"); go(&db,&mut st, vec![pu(a,0,0)], vec![]);
    assert_eq!(hp(&st,1,0), 20, "stunned, no attack");
}
#[test] fn l27_giants_beacon() {
    let db = load_sets(); let mut st = setup(&db, 1, "loc-giants-beacon"); st.locations[1].revealed = false;
    st.players[0].deck = vec![db.id("musketeer").unwrap(), db.id("paul-bunyan").unwrap()];
    fight(&db,&mut st);
    let pb = st.players[0].hand.iter().find(|c| db.card(c.card).id=="paul-bunyan").expect("drew paul");
    assert_eq!(game::card_cost(&st,&db,0,pb), 5);
}
#[test] fn l28_goblin_market() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-goblin-market"); st.round = 4;
    let a = h(&db,&mut st,0,"paul-bunyan"); let b = h(&db,&mut st,0,"mouse");
    assert_eq!(game::card_cost(&st,&db,0,&st.players[0].hand[0].clone()), 5);
    assert_eq!(game::card_cost(&st,&db,0,&st.players[0].hand[1].clone()), 5);
    st.players[0].mana = 5; go(&db,&mut st, vec![pu(a,1,0)], vec![]); let _=b;
}
#[test] fn l29_godmother() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-godmothers-cottage");
    let a = h(&db,&mut st,0,"mouse"); let a2 = h(&db,&mut st,0,"mouse"); go(&db,&mut st, vec![pu(a,0,0),pu(a2,0,1)], vec![]);
    assert_eq!(power(&db,&st,0,0,0), 4); assert_eq!(power(&db,&st,0,0,1), 1);
}
#[test] fn l30_gold_wheel() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-gold-spinning-wheel");
    h(&db,&mut st,0,"axe-throw"); assert_eq!(game::card_cost(&st,&db,0,&st.players[0].hand[0].clone()), 1);
}
#[test] fn l31_grendel() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-grendels-mere");
    put_named(&db,&mut st,0,0,0,"shahrazad"); put_named(&db,&mut st,1,0,0,"huck-finn");
    let before = st.players[0].hand.len(); fight(&db,&mut st);
    assert_eq!(st.players[0].hand.len(), before + 2, "grendel + round draw");
}
#[test] fn l32_hero_emerges() {
    let db = load_sets(); let mut st = setup(&db, 1, "loc-hero-emerges"); st.locations[1].revealed = false;
    fight(&db,&mut st);
    assert!(st.players[0].hand.iter().any(|c| db.card(c.card).id=="king-arthur"));
}
#[test] fn l33_hundred_acre() {
    let db = load_sets(); let mut st = setup(&db, 1, "loc-hundred-acre-woods"); st.locations[1].revealed = false;
    fight(&db,&mut st);
    assert!(names_at(&db,&st,0,1).contains(&"christopher-robin".to_string())); assert!(names_at(&db,&st,1,1).contains(&"christopher-robin".to_string()));
}
#[test] fn l34_junkyard() {
    let db = load_sets(); let mut st = setup(&db, 1, "loc-junkyard"); st.locations[1].revealed = false;
    h(&db,&mut st,0,"thumbelina"); h(&db,&mut st,1,"thumbelina"); fight(&db,&mut st);
    assert_eq!(st.players[0].graveyard.len(), 1); assert_eq!(st.players[1].graveyard.len(), 1);
}
#[test] fn l35_knowledge_vault() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-knowledge-vault");
    let a: Vec<_> = (0..3).map(|_| h(&db,&mut st,0,"mouse")).collect(); let b: Vec<_> = (0..3).map(|_| h(&db,&mut st,1,"mouse")).collect();
    st.priority = 0;
    go(&db,&mut st, (0..3).map(|i| pu(a[i],0,i as u8)).collect(), (0..3).map(|i| pu(b[i],0,i as u8)).collect());
    // Same-checkpoint fill (face-down at reveal start): both draw, then each
    // gets the round-2 draw. Owner 2026-12-21.
    assert_eq!(st.players[0].hand.len(), 2); assert_eq!(st.players[1].hand.len(), 2);
}
#[test] fn l37_london() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-london-bridge"); fight(&db,&mut st);
    assert_eq!(hp(&st,0,0), 19); assert_eq!(hp(&st,1,0), 19);
}
#[test] fn l38_mirror() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-mirror-dimension");
    let a = h(&db,&mut st,0,"scarecrow"); go(&db,&mut st, vec![pu(a,0,0)], vec![]);
    assert_eq!(st.players[0].hand.len(), 3);
}
#[test] fn l40_open_meadow() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-open-meadow");
    let a = h(&db,&mut st,0,"mouse"); go(&db,&mut st, vec![pu(a,0,0)], vec![]);
    assert!(traits(&db,&st,0,0,0).movable);
    let lp = kestrel_engine::plan::legal_plays(&st,&db,0,&kestrel_engine::plan::PlanState::new(&st,0));
    assert!(lp.iter().any(|p| matches!(p, Play::Move{..})));
}
#[test] fn l41_overloaded() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-overloaded-circuit");
    let a: Vec<_> = (0..3).map(|_| h(&db,&mut st,0,"mouse")).collect(); let b: Vec<_> = (0..3).map(|_| h(&db,&mut st,1,"mouse")).collect();
    go(&db,&mut st, (0..3).map(|i| pu(a[i],0,i as u8)).collect(), (0..3).map(|i| pu(b[i],0,i as u8)).collect());
    // Same-checkpoint fill: both barriers take 5. Owner 2026-12-21.
    assert_eq!(hp(&st,1,0), 15); assert_eq!(hp(&st,0,0), 15);
}
#[test] fn l43_poison_grounds() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-poison-grounds");
    put_named(&db,&mut st,0,0,0,"zombie"); put_named(&db,&mut st,0,0,1,"mouse");
    assert!(traits(&db,&st,0,0,0).deathtouch); assert!(!traits(&db,&st,0,0,1).deathtouch);
}
#[test] fn l44_reflecting() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-reflecting-pool");
    let a = h(&db,&mut st,0,"mouse"); let a2 = h(&db,&mut st,0,"mouse"); go(&db,&mut st, vec![pu(a,0,0),pu(a2,0,1)], vec![]);
    assert_eq!(count_all(&st,0), 4);
}
#[test] fn l45_sherwood() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-sherwood-forest"); fight(&db,&mut st);
    eprintln!("sherwood after 1 round: p0 {} p1 {}", count_named(&db,&st,0,"merry-man"), count_named(&db,&st,1,"merry-man"));
    assert!(count_named(&db,&st,0,"merry-man") + count_named(&db,&st,1,"merry-man") >= 1);
}
#[test] fn l46_soul_artillery() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-soul-artillery");
    put_named(&db,&mut st,0,0,0,"mouse"); put_named(&db,&mut st,1,0,0,"roo"); fight(&db,&mut st);
    assert_eq!(hp(&st,0,0), 19); assert_eq!(hp(&st,1,0), 19);
}
#[test] fn l47_spikestone() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-spikestone-ridge");
    let a = h(&db,&mut st,0,"roo"); go(&db,&mut st, vec![pu(a,0,0)], vec![]); assert_eq!(unit(&st,0,0,0).damage, 1);
}
#[test] fn l48_stomping() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-stomping-grounds");
    put_named(&db,&mut st,0,0,0,"paul-bunyan"); put_named(&db,&mut st,1,0,0,"mouse"); fight(&db,&mut st); assert_eq!(hp(&st,1,0), 11);
}
#[test] fn l49_colosseum() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-the-colosseum");
    put_named(&db,&mut st,0,0,0,"huck-finn"); fight(&db,&mut st); assert_eq!(hp(&st,1,0), 14);
}
#[test] fn l50_gallows() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-the-gallows");
    put_named(&db,&mut st,1,0,0,"roo"); let a = h(&db,&mut st,0,"mouse"); go(&db,&mut st, vec![pu(a,0,2)], vec![]);
    assert!(st.board[1][0][0].is_none());
}
#[test] fn l51_hill() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-the-hill");
    put_named(&db,&mut st,0,0,0,"roo"); put_named(&db,&mut st,0,0,1,"mouse"); put_named(&db,&mut st,1,0,2,"huck-finn"); put_named(&db,&mut st,1,0,0,"cowardly-lion");
    fight(&db,&mut st);
    // roo2 vs lion2: survive; mouse 1; huck 3 -> only huck stays
    assert_eq!(count_all(&st,0), 0); assert_eq!(names_at(&db,&st,1,0), vec!["-","-","huck-finn"]);
}
#[test] fn l52_nursery() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-the-nursery"); put_named(&db,&mut st,0,0,0,"mouse"); assert_eq!(health(&db,&st,0,0,0), 2);
}
#[test] fn l53_shoe() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-the-old-womans-shoe");
    put_named(&db,&mut st,0,0,0,"mouse"); put_named(&db,&mut st,0,0,1,"musketeer");
    assert_eq!(power(&db,&st,0,0,0), 4); assert_eq!(power(&db,&st,0,0,1), 2);
}
#[test] fn l54_robbers() {
    let db = load_sets(); let mut st = setup(&db, 1, "loc-the-robbers-den"); st.locations[1].revealed = false;
    st.players[1].deck = vec![db.id("mouse").unwrap(); 5];
    fight(&db,&mut st);
    assert_eq!(st.players[0].hand.iter().filter(|c| db.card(c.card).id=="mouse").count(), 2);
}
#[test] fn l55_sultan() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-the-sultans-court");
    fight(&db,&mut st); assert_eq!(st.players[0].hand.len(), 2, "sultan + normal");
    fight(&db,&mut st); assert_eq!(st.players[0].hand.len(), 3, "sultan card gone before combat, +1 normal, +1 sultan");
}
#[test] fn l56_well() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-the-well"); st.players[0].barriers[0].hp = 15;
    let a = h(&db,&mut st,0,"mouse"); go(&db,&mut st, vec![pu(a,0,0)], vec![]); assert_eq!(hp(&st,0,0), 16);
}
#[test] fn l57_tinkerer() {
    let db = load_sets(); let mut st = setup(&db, 1, "loc-tinkerers-toolbox"); st.locations[1].revealed = false;
    st.players[0].deck = vec![db.id("paul-bunyan").unwrap(), db.id("mouse").unwrap()];
    fight(&db,&mut st);
    assert!(st.players[0].hand.iter().any(|c| db.card(c.card).id=="mouse"));
}
#[test] fn l58_dojo() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-training-dojo"); put_named(&db,&mut st,0,0,0,"roo"); put_named(&db,&mut st,1,0,1,"roo");
    fight(&db,&mut st); assert_eq!(power(&db,&st,0,0,0), 3); assert_eq!(power(&db,&st,1,0,1), 3);
}
#[test] fn l59_treasure_cave() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-treasure-cave"); st.round = 6; st.players[0].max_mana = 6; st.players[1].max_mana = 6;
    put_named(&db,&mut st,0,0,0,"roo"); put_named(&db,&mut st,1,0,0,"paul-bunyan");
    st.board[0][0][0].as_mut().unwrap().traits.stun = true;
    st.board[1][0][0].as_mut().unwrap().traits.stun = true;
    st.players[0].barriers[0].hp = 20; st.players[1].barriers[0].hp = 6;
    fight(&db,&mut st); assert_eq!(st.round, 7); assert_eq!(st.players[0].mana, 14); assert_eq!(st.players[1].mana, 7);
}
#[test] fn l60_treasurer() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-treasurers-office");
    h(&db,&mut st,0,"mouse"); assert_eq!(game::card_cost(&st,&db,0,&st.players[0].hand[0].clone()), 2);
    let mut st2 = setup(&db, 0, "loc-treasurers-office"); st2.round = 2; h(&db,&mut st2,0,"mouse");
    assert_eq!(game::card_cost(&st2,&db,0,&st2.players[0].hand[0].clone()), 1, "only reveal round");
}
#[test] fn l62_armory() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-vacant-armory"); put_named(&db,&mut st,0,0,0,"mouse"); fight(&db,&mut st); assert_eq!(hp(&st,1,0), 18);
}
#[test] fn l64_windmill() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-windmill-ridge"); put_named(&db,&mut st,0,0,0,"roo"); put_named(&db,&mut st,1,0,2,"mouse");
    fight(&db,&mut st); assert_eq!(hp(&st,0,0), 20, "roo tanks"); 
}
#[test] fn l65_wonderland() {
    let db = load_sets(); let mut st = setup(&db, 0, "loc-wonderland"); put_named(&db,&mut st,0,0,0,"mouse"); assert!(traits(&db,&st,0,0,0).movable);
}

// Location copies currently skip On Reveal: `after_summon` (engine/src/game.rs)
// fires `entersPlay` / `summoned` / `filled` only — it never calls
// `run_own_trigger(..., Trigger::Reveal)`. A played unit's On Reveal is only
// run from `resolve_play` (`Play::Unit`), after which `fire_played` trips
// Cloning Lab / Reflecting Pool / Echo Cavern. Copies inherit stats but do
// not reveal. Live client 0.9.1 (2026-12-22) contradicts that for those three.

#[test]
fn reflecting_pool_lil_billy_copy_adds_second_billy() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-reflecting-pool");
    let a = h(&db, &mut st, 0, "lil-billy-goat-gruff");
    go(&db, &mut st, vec![pu(a, 0, 0)], vec![]);
    assert_eq!(
        hand_named(&db, &st, 0, "billy-goat-gruff"),
        2,
        "original On Reveal plus the copy's own On Reveal"
    );
}

#[test]
fn cloning_lab_el_charro_permanent_mana_plus_six() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-cloning-lab");
    let a = h(&db, &mut st, 0, "el-charro-negro");
    go(&db, &mut st, vec![pu(a, 0, 0)], vec![]);
    assert_eq!(
        st.players[0].mana_perm, 6,
        "original +2 and each of two copies +2"
    );
}

#[test]
fn echo_cavern_lil_billy_copy_reveals_first_only() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-echo-cavern");
    let a = h(&db, &mut st, 0, "lil-billy-goat-gruff");
    let b = h(&db, &mut st, 0, "mouse");
    go(&db, &mut st, vec![pu(a, 0, 0), pu(b, 0, 1)], vec![]);
    assert_eq!(
        hand_named(&db, &st, 0, "billy-goat-gruff"),
        2,
        "first play: original + copy On Reveal"
    );
    assert_eq!(count_named(&db, &st, 0, "lil-billy-goat-gruff"), 2, "second play makes no copy");
    assert_eq!(count_named(&db, &st, 0, "mouse"), 1);
}

#[test]
fn cloning_lab_bagheera_middle_all_three_3_3() {
    // Already true before copy-reveal: copies stamp the source's current 3/3.
    // Must stay true once copies also On Reveal (side copies are not on middle).
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-cloning-lab");
    let a = h(&db, &mut st, 0, "bagheera");
    go(&db, &mut st, vec![pu(a, 0, 1)], vec![]);
    for s in 0..SPACES {
        assert_eq!(power(&db, &st, 0, 0, s), 3, "middle bagheera copy space {s}");
        assert_eq!(health(&db, &st, 0, 0, s), 3, "middle bagheera copy space {s}");
    }
}

#[test]
fn cloning_lab_bagheera_side_only_middle_copy_buffs() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-cloning-lab");
    let a = h(&db, &mut st, 0, "bagheera");
    go(&db, &mut st, vec![pu(a, 0, 0)], vec![]);
    assert_eq!(power(&db, &st, 0, 0, 0), 1, "original stayed off-middle");
    assert_eq!(health(&db, &st, 0, 0, 0), 1);
    assert_eq!(power(&db, &st, 0, 0, 1), 3, "middle copy's own On Reveal");
    assert_eq!(health(&db, &st, 0, 0, 1), 3);
    assert_eq!(power(&db, &st, 0, 0, 2), 1, "other copy stayed off-middle");
    assert_eq!(health(&db, &st, 0, 0, 2), 1);
}

#[test]
fn reflecting_pool_copy_reveal_suppressed_by_morgiana() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-reflecting-pool");
    put_named(&db, &mut st, 0, 1, 0, "morgiana");
    fill_lane(&db, &mut st, 0, 2);
    let a = h(&db, &mut st, 0, "lil-billy-goat-gruff");
    go(&db, &mut st, vec![pu(a, 0, 0)], vec![]);
    assert_eq!(
        hand_named(&db, &st, 0, "billy-goat-gruff"),
        1,
        "copy landed next to Morgiana; its On Reveal is suppressed"
    );
}

#[test]
fn reflecting_pool_copy_at_mirror_dimension_reveals_twice() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-reflecting-pool");
    st.locations[1].id = db.loc_id("loc-mirror-dimension").expect("loc-mirror-dimension");
    st.locations[1].revealed = true;
    fill_lane(&db, &mut st, 0, 2);
    let a = h(&db, &mut st, 0, "lil-billy-goat-gruff");
    go(&db, &mut st, vec![pu(a, 0, 0)], vec![]);
    assert_eq!(
        hand_named(&db, &st, 0, "billy-goat-gruff"),
        3,
        "original once + copy at Mirror Dimension twice"
    );
}

#[test]
fn reflecting_pool_sherlock_copy_keeps_buffs_draws_only_if_enemy_at_copy() {
    let db = load_sets();
    // Enemy played at the original location: original draws, copy keeps 4/4, copy does not draw.
    let mut st = setup(&db, 0, "loc-reflecting-pool");
    fill_lane(&db, &mut st, 0, 2);
    st.players[1].mana = 10;
    let sh = h(&db, &mut st, 0, "sherlock");
    let en = h(&db, &mut st, 1, "musketeer");
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&vec![pu(sh, 0, 0)], &vec![pu(en, 0, 1)]]);
    assert_eq!(acc, [1, 1]);
    let after = after_last_play(&steps);
    assert_eq!(after.players[0].hand.len(), 2, "original drew 2; copy did not");
    let copy_l = (1..LOCATIONS).find(|&l| after.board[0][l].iter().any(|u| u.is_some())).expect("copy");
    assert_eq!(power(&db, after, 0, 0, 0), 4);
    assert_eq!(health(&db, after, 0, 0, 0), 4);
    let cs = after.board[0][copy_l].iter().position(|u| u.is_some()).unwrap();
    assert_eq!(power(&db, after, 0, copy_l, cs), 4, "copy stamped the original's buffs");
    assert_eq!(health(&db, after, 0, copy_l, cs), 4);

    // Enemy played only at the copy's location: copy draws, original does not.
    let mut st = setup(&db, 0, "loc-reflecting-pool");
    fill_lane(&db, &mut st, 0, 2);
    st.players[1].mana = 10;
    let sh = h(&db, &mut st, 0, "sherlock");
    let en = h(&db, &mut st, 1, "musketeer");
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&vec![pu(sh, 0, 0)], &vec![pu(en, 1, 1)]]);
    assert_eq!(acc, [1, 1]);
    let after = after_last_play(&steps);
    assert_eq!(after.players[0].hand.len(), 2, "copy drew 2 at its own location");
    assert_eq!(count_named(&db, after, 0, "sherlock"), 2);
}

#[test]
fn cloning_lab_flying_monkey_copy_has_no_chosen_target() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-cloning-lab");
    put_named(&db, &mut st, 1, 1, 0, "roo");
    put_named(&db, &mut st, 1, 2, 0, "paul-bunyan");
    st.players[0].mana = 10;
    let monkey = h(&db, &mut st, 0, "flying-monkey");
    let axe = h(&db, &mut st, 0, "axe-throw");
    let a = vec![
        pu_t(monkey, 0, 0, vec![Target::Char { p: 1, l: 1, s: 0 }]),
        ps(axe, vec![Target::Char { p: 1, l: 2, s: 0 }]),
    ];
    let (acc, steps) = game::resolve_round_steps(&db, &mut st, [&a, &vec![]]);
    assert_eq!(acc, [2, 0], "no panic; both plays accepted");
    let after = after_last_play(&steps);
    assert!(after.board[1][1][0].is_none(), "original Flying Monkey moved Roo once");
    assert_eq!(
        count_named(&db, after, 1, "roo"),
        1,
        "copies had no chosen target, so they did not move anyone else"
    );
    assert_eq!(
        after.board[1][2][0].as_ref().map(|u| u.damage),
        Some(4),
        "later Axe Throw still used its own target"
    );
}

/// Three Not So Little Pigs summons a token at each other location (`eachOther` +
/// `random`, `reveal` false). The Gallows' `entersPlay` destroy consumes RNG.
/// Interleaved place/`after_summon` uses that RNG before the next location's
/// space pick; batched place-all-then-after_summon does not. So the loc-2 pig
/// lands on a different space when Gallows has an enemy to destroy.
fn not_so_little_pig_space_at_loc2(gallows_enemy: bool) -> usize {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-the-well");
    st.locations[1].id = db.loc_id("loc-the-gallows").expect("loc-the-gallows");
    st.locations[1].revealed = true;
    if gallows_enemy {
        put_named(&db, &mut st, 1, 1, 0, "roo");
        put_named(&db, &mut st, 1, 1, 1, "mouse");
    }
    let a = h(&db, &mut st, 0, "three-not-so-little-pigs");
    go(&db, &mut st, vec![pu(a, 0, 0)], vec![]);
    assert_eq!(count_named(&db, &st, 0, "not-so-little-pig"), 2);
    if gallows_enemy {
        assert_eq!(
            count_all(&st, 1),
            1,
            "Gallows destroyed one of the two enemies when the loc-1 pig entered"
        );
    }
    (0..SPACES)
        .find(|&s| st.board[0][2][s].is_some())
        .expect("pig at loc 2")
}

#[test]
fn multi_unit_non_reveal_summon_interleaves_after_summon() {
    let with_enemy = not_so_little_pig_space_at_loc2(true);
    let without = not_so_little_pig_space_at_loc2(false);
    assert_ne!(
        with_enemy, without,
        "Gallows after_summon RNG must run before the next location's random space \
         (interleaved place/after_summon, not place-all-then-after_summon); \
         loc2 space with enemy={with_enemy} without={without}"
    );
}

#[test]
fn dr_frank_graveyard_el_charro_does_not_reveal() {
    let db = load_sets();
    let mut st = setup(&db, 0, "loc-the-well");
    put_named(&db, &mut st, 0, 0, 0, "dr-frank");
    let charro = db.id("el-charro-negro").expect("el-charro-negro");
    st.players[0].graveyard.push(charro);
    st.gy_delta[0].push((0, 0));
    st.gy_muted[0].push(false);
    fight(&db, &mut st);
    assert_eq!(count_named(&db, &st, 0, "el-charro-negro"), 1, "summoned from GY");
    assert_eq!(st.players[0].mana_perm, 0, "graveyard summon still skips On Reveal");
}