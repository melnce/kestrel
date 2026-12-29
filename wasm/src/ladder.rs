//! Local tool (not for commit): replay a real match log and let the coach rate each turn.
use crate::{coach, db};
use kestrel_engine::bot::DeckInfo;
use kestrel_engine::db::CardId;
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::{legal_plays, Plan, PlanState, Play, Target};
use kestrel_engine::state::{HandCard, Phase, State, Unit};
use serde_json::Value;

fn nm(c: CardId) -> &'static str { &db().card(c).id }
fn hc(st: &mut State, card: CardId) -> HandCard {
    HandCard { uid: st.alloc_uid(), card, cost_delta: 0, temporary: false, discard_before_combat: None, muted: false, paid_cost: 0 }
}
fn names(v: &Value) -> Vec<CardId> { v.as_array().unwrap().iter().map(|x| db().id(x.as_str().unwrap()).unwrap()).collect() }

/// Board, barriers, mana, hand and deck as the log shows them. Returns the uids of my hand cards the log does not name.
fn sync(st: &mut State, r: &Value, decks: &[Vec<CardId>; 2]) -> Vec<u32> {
    let rn = st.round;
    if rn != r["round"].as_u64().unwrap() as u32 { println!("  !! engine round {rn}, log round {}", r["round"]); }
    let prio = r["prio"].as_u64().unwrap() as u8;
    if st.priority != prio { if rn > 1 { println!("  FIX priority"); } st.priority = prio; }
    for l in 0..3 {
        if let Some(n) = r["loc"][l].as_str() {
            let id = db().loc_id(n).unwrap();
            if st.locations[l].id != id { println!("  FIX location {l} -> {n}"); st.locations[l].id = id; }
            st.locations[l].revealed = true;
        }
    }
    for p in 0..2 {
        for l in 0..3 {
            for s in 0..3 {
                let w = &r["board"][p][l][s];
                let have = st.board[p][l][s].as_ref().map(|u| u.card);
                let want = w["card"].as_str().map(|n| db().id(n).unwrap());
                if have != want {
                    println!("  FIX board p{p} L{}S{}: {:?} -> {:?}", l + 1, s + 1, have.map(nm), want.map(nm));
                    st.board[p][l][s] = want.map(|c| {
                        let d = db().card(c);
                        Unit { uid: st.next_uid, card: c, owner: p as u8, power: d.power, health: d.health, damage: 0, traits: game::printed_traits(db(), c),
                            moved_this_round: false, move_used: false, played_this_round: false, doomed: false, muted: false, eor_power: 0, eor_health: 0, eor_grant: Default::default() }
                    });
                    st.next_uid += 1;
                }
                if let Some(u) = st.board[p][l][s].as_mut() {
                    let d = w["dmg"].as_i64().unwrap() as i32;
                    if u.damage != d && d < u.health { println!("  FIX damage p{p} L{}S{} {}: {} -> {d}", l + 1, s + 1, nm(u.card), u.damage); u.damage = d; }
                }
            }
            let b = &r["bar"][p][l];
            let (hp, resp) = (b["hp"].as_i64().unwrap() as i32, b["resp"].as_bool().unwrap());
            let e = &mut st.players[p].barriers[l];
            if e.hp != hp || e.respawned != resp {
                println!("  FIX barrier p{p} L{}: {} -> {hp}", l + 1, e.hp);
                e.hp = hp; e.respawned = resp; e.max = if resp { 40 } else { 20 };
            }
        }
        st.players[p].destroyed = st.players[p].barriers.iter().filter(|b| b.respawned).count() as u8;
        for (k, v) in [("mana", st.players[p].mana), ("maxMana", st.players[p].max_mana)] {
            let w = r[k][p].as_i64().unwrap() as i32;
            if w != v { println!("  FIX {k} p{p}: {v} -> {w}"); if k == "mana" { st.players[p].mana = w } else { st.players[p].max_mana = w } }
        }
    }
    // my hand
    let mut want = names(&r["hand"]);
    let n = r["hn"][0].as_u64().unwrap() as usize;
    let old = std::mem::take(&mut st.players[0].hand);
    let mut pool0 = st.players[0].deck.clone(); pool0.extend(old.iter().map(|h| h.card));
    let mut hand = Vec::new();
    for h in old {
        if db().card(h.card).token || h.cost_delta != 0 || !decks[0].contains(&h.card) { hand.push(h); }
        else if let Some(i) = want.iter().position(|&c| c == h.card) { want.swap_remove(i); hand.push(h); }
    }
    for c in want { let h = hc(st, c); hand.push(h); }
    // Pumpkins (Old MacDonald) are not in the log: whatever the log's deck count has on top of the real cards
    let pumpkin = db().id("pumpkin").ok();
    let mut deck: Vec<CardId> = pool0.into_iter().filter(|&c| Some(c) != pumpkin).collect();
    for h in &hand { if let Some(i) = deck.iter().position(|&x| x == h.card) { deck.swap_remove(i); } }
    let mut unknown = Vec::new();
    while hand.len() < n && !deck.is_empty() {
        let i = (hand.len() * 7 + 3) % deck.len();
        let c = deck.swap_remove(i);
        let h = hc(st, c); unknown.push(h.uid); hand.push(h);
    }
    if hand.len() != n { println!("  !! hand {} cards, log {n}: {:?}", hand.len(), hand.iter().map(|h| nm(h.card)).collect::<Vec<_>>()); }
    let dn0 = r["dn"][0].as_u64().unwrap() as usize;
    if let Some(k) = pumpkin { if dn0 > deck.len() && r["round"].as_u64().unwrap() > 1 { println!("  my deck: {} Pumpkins", dn0 - deck.len()); while deck.len() < dn0 { deck.push(k); } } }
    if deck.len() != r["dn"][0].as_u64().unwrap() as usize { println!("  !! my deck {} cards, log {}", deck.len(), r["dn"][0]); }
    st.players[0].hand = hand; st.players[0].deck = deck;
    // opponent: right counts, holding what they are about to play; the coach resamples the rest
    let need: Vec<CardId> = r["plays"][1].as_array().unwrap().iter().filter_map(|p| p["card"].as_str()).map(|n| db().id(n).unwrap()).collect();
    let n = r["hn"][1].as_u64().unwrap() as usize;
    let mut h = std::mem::take(&mut st.players[1].hand);
    let mut keep = Vec::new();
    for c in need { match h.iter().position(|x| x.card == c) { Some(i) => keep.push(h.remove(i)), None => { let x = hc(st, c); keep.push(x) } } }
    for x in h { if keep.len() < n { keep.push(x) } }
    while keep.len() < n { let c = decks[1][keep.len() % decks[1].len()]; let x = hc(st, c); keep.push(x); }
    st.players[1].hand = keep;
    let dn = r["dn"][1].as_u64().unwrap() as usize;
    let d = &mut st.players[1].deck; d.truncate(dn);
    while d.len() < dn { let c = decks[1][d.len() % decks[1].len()]; d.push(c); }
    for p in 0..2 { st.deck_delta[p].clear(); st.deck_muted[p].clear(); }
    unknown
}

fn build(st: &State, p: usize, plays: &Value, unknown: &[u32]) -> Plan {
    let mut plan = Plan::new();
    let mut ps = PlanState::new(st, p);
    let at = |v: &Value| (v[0].as_u64().unwrap() as u8, v[1].as_u64().unwrap() as u8);
    for w in plays.as_array().unwrap() {
        let legal = legal_plays(st, db(), p, &ps);
        let hits: Vec<Target> = w["hit"].as_array().map(|a| a.iter().map(|h| Target::Char { p: h[0].as_u64().unwrap() as u8, l: h[1].as_u64().unwrap() as u8, s: h[2].as_u64().unwrap() as u8 }).collect()).unwrap_or_default();
        let score = |t: &Vec<Target>| t.iter().filter(|x| hits.contains(x)).count();
        let card = |u: &u32| st.players[p].hand.iter().find(|h| h.uid == *u).map(|h| nm(h.card));
        let best = legal.into_iter().filter(|q| !matches!(q, Play::Unit { hand, .. } | Play::Spell { hand, .. } if unknown.contains(hand))).filter(|q| match q {
            Play::Unit { hand, l, s, .. } => card(hand) == w["card"].as_str() && w["at"].is_array() && at(&w["at"]) == (*l, *s),
            Play::Spell { hand, .. } => card(hand) == w["card"].as_str() && w["at"].is_null(),
            Play::Move { unit, l, s } => w["move"].is_array() && at(&w["to"]) == (*l, *s) && {
                let f = &w["move"]; st.board[p][f[1].as_u64().unwrap() as usize][f[2].as_u64().unwrap() as usize].as_ref().map(|u| u.uid) == Some(*unit) },
        }).max_by_key(|q| match q { Play::Unit { targets, .. } | Play::Spell { targets, .. } => score(targets), _ => 0 });
        match best {
            Some(q) => {
                if let Play::Unit { targets, .. } | Play::Spell { targets, .. } = &q { if !targets.is_empty() && score(targets) < targets.len() { println!("  ?? target of {} not certain", w["card"]); } }
                ps.apply(st, db(), p, &q); plan.push(q);
            }
            None => println!("  !! p{p} play not legal in the engine: {w}"),
        }
    }
    plan
}

fn text(st: &State, p: usize, plan: &Plan) -> String {
    if plan.is_empty() { return "(nothing)".into(); }
    let card = |u: &u32| st.players[p].hand.iter().find(|h| h.uid == *u).map(|h| nm(h.card)).unwrap_or("?");
    let tg = |t: &Vec<Target>| t.iter().map(|x| match *x {
        Target::Char { p: q, l, s } => format!(" -> {} {} L{}", if q as usize == p { "own" } else { "their" }, st.board[q as usize][l as usize][s as usize].as_ref().map(|u| nm(u.card)).unwrap_or("?"), l + 1),
        Target::Barrier { p: q, l } => format!(" -> {} barrier L{}", if q as usize == p { "own" } else { "their" }, l + 1),
        Target::Space { l, s } => format!(" -> space L{}S{}", l + 1, s + 1),
    }).collect::<String>();
    plan.iter().map(|q| match q {
        Play::Unit { hand, l, s, targets, .. } => format!("{} L{}S{}{}", card(hand), l + 1, s + 1, tg(targets)),
        Play::Spell { hand, targets, .. } => format!("{}{}", card(hand), tg(targets)),
        Play::Move { unit, l, s } => format!("move {} to L{}S{}", st.find_uid(*unit).map(|(a, b, c)| nm(st.board[a][b][c].as_ref().unwrap().card)).unwrap_or("?"), l + 1, s + 1),
    }).collect::<Vec<_>>().join(" + ")
}

/// How far the state is from what the log shows at the start of round `r`.
fn distance(st: &State, r: &Value) -> i32 {
    let mut d = 0;
    for p in 0..2 { for l in 0..3 {
        d += (st.players[p].barriers[l].hp - r["bar"][p][l]["hp"].as_i64().unwrap() as i32).abs().min(20);
        for s in 0..3 {
            let w = &r["board"][p][l][s]; let u = st.board[p][l][s].as_ref();
            if u.map(|u| nm(u.card)) != w["card"].as_str() { d += 10 }
            else if let Some(u) = u { d += (u.damage - w["dmg"].as_i64().unwrap() as i32).abs().min(5) }
        }
    } }
    d
}
/// Replaces targets and choices the log does not show by the ones that lead to the next round of the log.
fn settle(st: &State, plans: [Plan; 2], next: Option<&Value>) -> [Plan; 2] {
    let Some(next) = next else { return plans };
    let try_ = |x: &[Plan; 2]| { let mut w = st.clone(); game::resolve_round(db(), &mut w, [&x[0], &x[1]]); distance(&w, next) };
    let mut best = plans; let mut bd = try_(&best);
    for p in 0..2 { for i in 0..best[p].len() {
        let mut ps = PlanState::new(st, p);
        for q in &best[p][..i] { ps.apply(st, db(), p, q); }
        let key = |q: &Play| match q { Play::Unit { hand, l, s, .. } => (*hand, *l, *s), Play::Spell { hand, .. } => (*hand, 9, 9), Play::Move { unit, l, s } => (*unit, *l, *s) };
        let alts: Vec<Play> = legal_plays(st, db(), p, &ps).into_iter().filter(|q| key(q) == key(&best[p][i])).collect();
        if alts.len() < 2 { continue }
        for q in alts { let mut x = best.clone(); x[p][i] = q; let d = try_(&x); if d < bd { println!("  target of p{p} play {} inferred from the next round ({bd} -> {d})", i + 1); bd = d; best = x; } }
    } }
    best
}

/// rows[sample][plan] = (value two rounds later, final result)
fn samples(st: &State, pool: &[u16], plans: &[Plan], seed: u64, n: u32, full: bool) -> Vec<Vec<(f64, f64)>> {
    let js = serde_json::to_string(plans).unwrap();
    let next = std::sync::atomic::AtomicU32::new(0);
    let out = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|sc| for _ in 0..4 { sc.spawn(|| loop {
        let g = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if g >= n { break }
        let r: Value = serde_json::from_str(&coach::samples_json(st, pool, DeckInfo::Closed, 0, &js, seed, g, 1, 2, full).unwrap()).unwrap();
        out.lock().unwrap().push((g, r[0].as_array().unwrap().iter().map(|x| (x["v"].as_f64().unwrap(), x["end"].as_f64().unwrap_or(0.5))).collect::<Vec<_>>()));
    }); });
    let mut v = out.into_inner().unwrap(); v.sort_by_key(|x| x.0); v.into_iter().map(|x| x.1).collect()
}
fn mean(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64; let m = v.iter().sum::<f64>() / n;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt())
}

pub fn run(path: &str, screen: u32, confirm: u32, only: Option<u64>) {
    let g: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let two = |leg: CardId, v: Vec<CardId>| { let mut d = vec![leg]; for c in v { if c != leg { d.push(c); d.push(c); } } d };
    let mine = two(db().id(g["leg"].as_str().unwrap()).unwrap(), names(&g["me"]));
    let ol = db().id(g["oppleg"].as_str().unwrap()).unwrap();
    let mut oc: Vec<CardId> = names(&g["opp"]).into_iter().filter(|&c| c != ol).collect();
    for i in 0..db().cards.len() as u16 { if oc.len() >= 12 { break } let c = db().card(i); if !c.token && !c.legendary && !oc.contains(&i) && !db().unsupported.contains_key(&i) { oc.push(i); } }
    let decks = [mine, two(ol, oc)];
    let pool = db().supported_locations();
    let mut st = game::new_game(db(), &Setup { decks: decks.clone(), location_pool: pool.clone(), seed: 7 });
    game::mulligan(db(), &mut st, 0, 0); game::mulligan(db(), &mut st, 1, 0);
    let rs = g["rounds"].as_array().unwrap();
    for (ri, r) in rs.iter().enumerate() {
        if st.phase != Phase::Plan { println!("engine says game over before round {}: {:?}", r["round"], st.outcome); break }
        println!("== round {}", r["round"]);
        let unknown = sync(&mut st, r, &decks);
        let plan = build(&st, 0, &r["plays"][0], &unknown); let opp = build(&st, 1, &r["plays"][1], &[]);
        let [plan, opp] = settle(&st, [plan, opp], rs.get(ri + 1));
        println!("  mana {} hand {:?}", st.players[0].mana, st.players[0].hand.iter().map(|h| if unknown.contains(&h.uid) { "?" } else { nm(h.card) }).collect::<Vec<_>>());
        println!("  YOU {}   |  OPP {}", text(&st, 0, &plan), text(&st, 1, &opp));
        if screen > 0 && only.map_or(true, |o| o == r["round"].as_u64().unwrap()) {
            let mut c: Vec<(Plan, f64)> = Vec::new();
            for seed in 0..3u64 {
                let rows: Value = serde_json::from_str(&coach::candidates_json(&st, &pool, DeckInfo::Closed, 0, 9000 + seed).unwrap()).unwrap();
                for x in rows.as_array().unwrap() {
                    let q: Plan = serde_json::from_value(x["plan"].clone()).unwrap();
                    if q.iter().any(|a| matches!(a, Play::Unit { hand, .. } | Play::Spell { hand, .. } if unknown.contains(hand))) || q == plan { continue }
                    let w = x["mix"].as_f64().unwrap();
                    match c.iter_mut().find(|y| y.0 == q) { Some(y) => y.1 += w, None => c.push((q, w)) }
                }
            }
            c.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap()); c.truncate(5);
            let mut plans = vec![plan.clone()]; plans.extend(c.into_iter().map(|x| x.0));
            if plans.len() > 1 {
                let s = samples(&st, &pool, &plans, 11, screen, false);
                let mut b = (0, f64::MIN);
                for i in 0..plans.len() {
                    let v = mean(&s.iter().map(|r| r[i].0).collect::<Vec<_>>()).0; println!("     {:.3} {}", v, text(&st, 0, &plans[i])); if i > 0 && v > b.1 { b = (i, v) }
                }
                let pair = [plan.clone(), plans[b.0].clone()];
                let s = samples(&st, &pool, &pair, 777, confirm, true);
                let (dv, se) = mean(&s.iter().map(|r| r[1].0 - r[0].0).collect::<Vec<_>>());
                let (de, sd) = mean(&s.iter().map(|r| r[1].1 - r[0].1).collect::<Vec<_>>());
                let e = |i: usize| mean(&s.iter().map(|r| r[i].1).collect::<Vec<_>>()).0 * 100.0;
                println!("  >> better: {} | value {:+.1} ±{:.1} | full games {:.0}% -> {:.0}% ({:+.1} ±{:.1})", text(&st, 0, &pair[1]), dv * 100.0, se * 100.0, e(0), e(1), de * 100.0, sd * 100.0);
            }
        }
        game::resolve_round(db(), &mut st, [&plan, &opp]);
    }
}
