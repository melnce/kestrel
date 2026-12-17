//! Post-run review of datagen self-play: per-game stats, odd-pattern report.
//!
//! Stats come from **committed plans** only (never the bot's search). Fizzle
//! detection is omitted: `resolve_round_steps` labels do not say whether a
//! target was gone, and the engine keeps no fizzle counter.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;
use serde_json::json;

use crate::card::{Ability, CardDef};
use crate::db::CardDb;
use crate::game::Step;
use crate::plan::{hand_cost, Play, Target};
use crate::state::{Outcome, State};

/// How a seat's deck was built for one game.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeckOrigin {
    Random,
    Starter(String),
    /// Community list from `--deck-pool`; string is the filename.
    Meta(String),
    /// Themed random; string is the Legendary id.
    Themed(String),
}

#[derive(Clone, Debug)]
pub struct TargetRow {
    pub own_side: bool,
}

#[derive(Clone, Debug)]
pub struct PlayRow {
    pub card: String,
    pub kind: String,
    pub round: u32,
    pub seat: u8,
    pub mana_cost: i32,
    pub accepted: bool,
    pub targets: Vec<TargetRow>,
}

#[derive(Clone, Debug)]
pub struct GameReview {
    pub game_index: u64,
    pub rounds_played: u32,
    pub outcome: Option<Outcome>,
    pub truncated: bool,
    pub r1_priority: u8,
    pub decks: [Vec<String>; 2],
    pub deck_origin: [DeckOrigin; 2],
    /// Theme tags when the seat used a themed random deck.
    pub themes: [Option<Vec<String>>; 2],
    pub payoff: [BTreeMap<String, u32>; 2],
    pub enabler: [BTreeMap<String, u32>; 2],
    pub curve_le2: [usize; 2],
    pub curve_ge7: [usize; 2],
    /// Instances of each card in hand or on the board across Plan snapshots.
    pub positions: BTreeMap<String, u64>,
    pub legendaries: [String; 2],
    pub mulligans: [u8; 2],
    pub unspent_mana: Vec<[i32; 2]>,
    pub plays: Vec<PlayRow>,
    /// Rounds that exhausted the per-`resolve_round` trigger budget.
    pub budget_hits: u32,
    /// Max trigger firings in any one resolved round of this game.
    pub max_triggers_any_round: u32,
}

pub struct ReportMeta {
    pub seed: u64,
    pub games: u64,
    pub a: String,
    pub b: String,
    pub decks: String,
    pub max_rounds: u32,
    pub min_card_count: u64,
}

/// Game indices `i * games / k` for `i in 0..k`, de-duplicated.
pub fn record_game_indices(games: u64, k: u64) -> Vec<u64> {
    if k == 0 || games == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(k.min(games) as usize);
    for i in 0..k {
        let idx = i.saturating_mul(games) / k;
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    out
}

pub fn inspect_play(db: &CardDb, st: &State, seat: u8, play: &Play) -> PlayRow {
    let p = seat as usize;
    let (card, kind, mana_cost, targets) = match play {
        Play::Unit { hand, targets, .. } => {
            let card = hand_card_name(db, st, p, *hand);
            let cost = hand_cost(st, db, p, *hand);
            (
                card,
                "unit",
                if cost == i32::MAX { 0 } else { cost },
                target_rows(seat, targets),
            )
        }
        Play::Spell { hand, targets, .. } => {
            let card = hand_card_name(db, st, p, *hand);
            let cost = hand_cost(st, db, p, *hand);
            (
                card,
                "spell",
                if cost == i32::MAX { 0 } else { cost },
                target_rows(seat, targets),
            )
        }
        Play::Move { unit, .. } => {
            let card = st
                .find_uid(*unit)
                .and_then(|(q, a, b)| st.board[q][a][b].as_ref())
                .map(|u| db.card(u.card).id.clone())
                .unwrap_or_else(|| "?".into());
            // Move destinations are own-side spaces, not Char/Barrier targets.
            (card, "move", 0, Vec::new())
        }
    };
    PlayRow {
        card,
        kind: kind.into(),
        round: st.round,
        seat,
        mana_cost,
        accepted: false,
        targets,
    }
}

fn hand_card_name(db: &CardDb, st: &State, p: usize, uid: crate::state::Uid) -> String {
    st.players[p]
        .hand
        .iter()
        .find(|h| h.uid == uid)
        .map(|h| db.card(h.card).id.clone())
        .unwrap_or_else(|| "?".into())
}

fn target_rows(seat: u8, targets: &[Target]) -> Vec<TargetRow> {
    targets
        .iter()
        .filter_map(|t| match t {
            Target::Char { p, .. } | Target::Barrier { p, .. } => Some(TargetRow {
                own_side: *p == seat,
            }),
            Target::Space { .. } => Some(TargetRow { own_side: true }),
        })
        .collect()
}

/// Mana remaining after plays/combat, before `end_round` refills.
pub fn unspent_from_steps(steps: &[Step], pre_round: [i32; 2]) -> [i32; 2] {
    for step in steps.iter().rev() {
        if step.label == "game over"
            || (step.label.starts_with("round ") && step.label.ends_with(" begins"))
        {
            continue;
        }
        return [step.state.players[0].mana, step.state.players[1].mana];
    }
    pre_round
}

pub fn outcome_label(outcome: Option<Outcome>, truncated: bool) -> &'static str {
    if truncated {
        return "truncated";
    }
    match outcome {
        Some(Outcome::Win(0)) => "win0",
        Some(Outcome::Win(1)) => "win1",
        Some(Outcome::Draw) | Some(Outcome::Win(_)) | None => "draw",
    }
}

pub fn card_text(c: &CardDef) -> String {
    if !c.text.is_empty() {
        return c.text.clone();
    }
    if let Some(s) = &c.spell {
        return s.printed.clone();
    }
    c.abilities
        .iter()
        .map(|a| match a {
            Ability::Triggered { printed, .. } | Ability::Static { printed, .. } => {
                printed.as_str()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn write_reports(
    out: &Path,
    reviews: &[GameReview],
    db: &CardDb,
    meta: &ReportMeta,
) -> Result<(), Box<dyn std::error::Error>> {
    let report = build_report(reviews, db, meta);
    let json = serde_json::to_string_pretty(&report)?;
    std::fs::write(out.join("report.json"), json)?;
    std::fs::write(out.join("report.md"), render_md(&report))?;
    Ok(())
}

#[derive(Serialize)]
struct Wilson {
    lo: f64,
    hi: f64,
}

#[derive(Serialize)]
struct Totals {
    games: u64,
    rounds_mean: f64,
    rounds_median: f64,
    rounds_p95: f64,
    rounds_max: u32,
    draws: u64,
    truncated: u64,
    budget_hits: u64,
    max_triggers_per_round: u32,
    seat0_wins: u64,
    seat0_win_rate: f64,
    seat0_wilson: Wilson,
    r1_priority_wins: u64,
    r1_priority_win_rate: f64,
    r1_priority_wilson: Wilson,
}

#[derive(Serialize)]
struct CardRow {
    id: String,
    name: String,
    text: String,
    games_in_deck: u64,
    positions_in_hand_or_board: u64,
    times_played: u64,
    play_rate_per_game_in_deck: f64,
    play_n: u64,
    play_wins: u64,
    play_win_rate: f64,
    play_wilson: Wilson,
    deck_n: u64,
    deck_wins: u64,
    deck_win_rate: f64,
    deck_wilson: Wilson,
    own_side_targets: u64,
    enemy_side_targets: u64,
    rejected: u64,
}

#[derive(Serialize)]
struct NamedWr {
    id: String,
    n: u64,
    wins: u64,
    win_rate: f64,
    wilson: Wilson,
}

#[derive(Serialize)]
struct OwnSideAnom {
    id: String,
    name: String,
    text: String,
    own_side_targets: u64,
}

#[derive(Serialize)]
struct RejectedAnom {
    id: String,
    name: String,
    rejected: u64,
    times_played: u64,
}

#[derive(Serialize)]
struct NeverPlayedAnom {
    id: String,
    name: String,
    games_in_deck: u64,
}

#[derive(Serialize)]
struct ExtremeWrAnom {
    id: String,
    name: String,
    sample: String,
    n: u64,
    win_rate: f64,
    wilson: Wilson,
}

#[derive(Serialize)]
struct LongGameAnom {
    game_index: u64,
    rounds: u32,
    truncated: bool,
}

#[derive(Serialize)]
struct Anomalies {
    own_side_targeting: Vec<OwnSideAnom>,
    rejected_plays: Vec<RejectedAnom>,
    never_played: Vec<NeverPlayedAnom>,
    extreme_win_rates: Vec<ExtremeWrAnom>,
    long_or_truncated_games: Vec<LongGameAnom>,
}

#[derive(Serialize)]
struct GameSummary {
    index: u64,
    rounds: u32,
    outcome: String,
    r1_priority: u8,
    truncated: bool,
    decks: [Vec<String>; 2],
    deck_origin: [String; 2],
    theme: [Option<Vec<String>>; 2],
    legendaries: [String; 2],
    mulligans: [u8; 2],
    unspent_mana: Vec<[i32; 2]>,
    budget_hits: u32,
    max_triggers_any_round: u32,
}

#[derive(Serialize)]
struct Report {
    meta: serde_json::Value,
    fizzle_implemented: bool,
    fizzle_note: String,
    totals: Totals,
    games: Vec<GameSummary>,
    cards: Vec<CardRow>,
    legendaries: Vec<NamedWr>,
    starter_decks: Vec<NamedWr>,
    deck_origins: Vec<NamedWr>,
    category_pairs: Vec<NamedWr>,
    coverage: CoverageBlock,
    anomalies: Anomalies,
}

#[derive(Serialize)]
struct CoverageBlock {
    min: u64,
    p10: u64,
    median: u64,
    min_card_count: u64,
    below: Vec<CoverageBelow>,
}

#[derive(Serialize)]
struct CoverageBelow {
    id: String,
    positions_in_hand_or_board: u64,
}

struct CardAcc {
    games_in_deck: u64,
    positions_in_hand_or_board: u64,
    times_played: u64,
    play_n: u64,
    play_wins: u64,
    deck_n: u64,
    deck_wins: u64,
    own_side_targets: u64,
    enemy_side_targets: u64,
    rejected: u64,
}

struct WrAcc {
    n: u64,
    wins: u64,
}

fn build_report(reviews: &[GameReview], db: &CardDb, meta: &ReportMeta) -> Report {
    let n = reviews.len() as u64;
    let mut rounds: Vec<f64> = Vec::with_capacity(reviews.len());
    let mut draws = 0u64;
    let mut truncated = 0u64;
    let mut budget_hits = 0u64;
    let mut max_triggers_per_round = 0u32;
    let mut seat0_wins = 0u64;
    let mut r1_pri_wins = 0u64;
    let mut cards: BTreeMap<String, CardAcc> = BTreeMap::new();
    let mut legendaries: BTreeMap<String, WrAcc> = BTreeMap::new();
    let mut starters: BTreeMap<String, WrAcc> = BTreeMap::new();
    let mut origins: BTreeMap<String, WrAcc> = BTreeMap::new();
    let mut pairs: BTreeMap<String, WrAcc> = BTreeMap::new();
    let mut long_games: Vec<LongGameAnom> = Vec::new();

    for g in reviews {
        rounds.push(g.rounds_played as f64);
        if g.truncated {
            truncated += 1;
        }
        budget_hits += g.budget_hits as u64;
        max_triggers_per_round = max_triggers_per_round.max(g.max_triggers_any_round);
        match g.outcome {
            Some(Outcome::Win(0)) => seat0_wins += 1,
            Some(Outcome::Draw) => draws += 1,
            None if !g.truncated => draws += 1,
            _ => {}
        }
        if let Some(Outcome::Win(p)) = g.outcome {
            if p == g.r1_priority {
                r1_pri_wins += 1;
            }
        }

        let seat_won = |seat: u8| matches!(g.outcome, Some(Outcome::Win(p)) if p == seat);

        for seat in 0..2u8 {
            let origin = &g.deck_origin[seat as usize];
            let won = seat_won(seat);
            wr_bump(
                legendaries
                    .entry(g.legendaries[seat as usize].clone())
                    .or_insert(WrAcc { n: 0, wins: 0 }),
                won,
            );
            wr_bump(
                origins
                    .entry(origin_label(origin))
                    .or_insert(WrAcc { n: 0, wins: 0 }),
                won,
            );
            if let DeckOrigin::Starter(name) = origin {
                wr_bump(
                    starters
                        .entry(name.clone())
                        .or_insert(WrAcc { n: 0, wins: 0 }),
                    won,
                );
            }
        }
        wr_bump(
            pairs
                .entry(format!(
                    "{}-{}",
                    origin_kind(&g.deck_origin[0]),
                    origin_kind(&g.deck_origin[1])
                ))
                .or_insert(WrAcc { n: 0, wins: 0 }),
            seat_won(0),
        );
        for (id, n) in &g.positions {
            cards
                .entry(id.clone())
                .or_insert_with(CardAcc::new)
                .positions_in_hand_or_board += n;
        }

        let mut in_deck: BTreeMap<&str, [bool; 2]> = BTreeMap::new();
        for seat in 0..2 {
            let mut seen = std::collections::BTreeSet::new();
            for id in &g.decks[seat] {
                if !seen.insert(id.as_str()) {
                    continue;
                }
                let e = in_deck.entry(id.as_str()).or_insert([false, false]);
                e[seat] = true;
            }
        }
        for (id, seats) in in_deck {
            let acc = cards.entry(id.to_string()).or_insert_with(CardAcc::new);
            acc.games_in_deck += 1;
            for seat in 0..2u8 {
                if seats[seat as usize] {
                    acc.deck_n += 1;
                    if seat_won(seat) {
                        acc.deck_wins += 1;
                    }
                }
            }
        }

        for play in &g.plays {
            let acc = cards.entry(play.card.clone()).or_insert_with(CardAcc::new);
            acc.times_played += 1;
            if !play.accepted {
                acc.rejected += 1;
            }
            for t in &play.targets {
                if t.own_side {
                    acc.own_side_targets += 1;
                } else {
                    acc.enemy_side_targets += 1;
                }
            }
        }
        let played: Vec<(String, u8)> = g
            .plays
            .iter()
            .map(|p| (p.card.clone(), p.seat))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        for (card, seat) in played {
            let acc = cards.entry(card).or_insert_with(CardAcc::new);
            acc.play_n += 1;
            if seat_won(seat) {
                acc.play_wins += 1;
            }
        }
    }

    rounds.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rounds_max = rounds.last().copied().unwrap_or(0.0) as u32;
    let p99 = percentile(&rounds, 0.99);
    for g in reviews {
        if g.truncated || g.rounds_played as f64 > p99 {
            long_games.push(LongGameAnom {
                game_index: g.game_index,
                rounds: g.rounds_played,
                truncated: g.truncated,
            });
        }
    }
    long_games.sort_by(|a, b| {
        b.rounds
            .cmp(&a.rounds)
            .then(b.truncated.cmp(&a.truncated))
            .then(a.game_index.cmp(&b.game_index))
    });

    let seat0_wr = rate(seat0_wins, n);
    let (s0_lo, s0_hi) = wilson(seat0_wins, n, 1.96);
    let pri_wr = rate(r1_pri_wins, n);
    let (p_lo, p_hi) = wilson(r1_pri_wins, n, 1.96);

    let mut card_rows: Vec<CardRow> = cards
        .into_iter()
        .map(|(id, acc)| {
            let def = db.id(&id).ok().map(|cid| db.card(cid));
            let name = def.map(|c| c.name.clone()).unwrap_or_else(|| id.clone());
            let text = def.map(card_text).unwrap_or_default();
            let play_rate = if acc.games_in_deck == 0 {
                0.0
            } else {
                acc.times_played as f64 / acc.games_in_deck as f64
            };
            let (plo, phi) = wilson(acc.play_wins, acc.play_n, 1.96);
            let (dlo, dhi) = wilson(acc.deck_wins, acc.deck_n, 1.96);
            CardRow {
                id,
                name,
                text,
                games_in_deck: acc.games_in_deck,
                positions_in_hand_or_board: acc.positions_in_hand_or_board,
                times_played: acc.times_played,
                play_rate_per_game_in_deck: play_rate,
                play_n: acc.play_n,
                play_wins: acc.play_wins,
                play_win_rate: rate(acc.play_wins, acc.play_n),
                play_wilson: Wilson { lo: plo, hi: phi },
                deck_n: acc.deck_n,
                deck_wins: acc.deck_wins,
                deck_win_rate: rate(acc.deck_wins, acc.deck_n),
                deck_wilson: Wilson { lo: dlo, hi: dhi },
                own_side_targets: acc.own_side_targets,
                enemy_side_targets: acc.enemy_side_targets,
                rejected: acc.rejected,
            }
        })
        .collect();
    card_rows.sort_by(|a, b| a.id.cmp(&b.id));

    let named = |m: BTreeMap<String, WrAcc>| -> Vec<NamedWr> {
        m.into_iter()
            .map(|(id, acc)| {
                let (lo, hi) = wilson(acc.wins, acc.n, 1.96);
                NamedWr {
                    id,
                    n: acc.n,
                    wins: acc.wins,
                    win_rate: rate(acc.wins, acc.n),
                    wilson: Wilson { lo, hi },
                }
            })
            .collect()
    };

    let coverage = coverage_block(db, &card_rows, meta.min_card_count);
    let anomalies = build_anomalies(&card_rows, long_games);
    let games: Vec<GameSummary> = reviews
        .iter()
        .map(|g| GameSummary {
            index: g.game_index,
            rounds: g.rounds_played,
            outcome: outcome_label(g.outcome, g.truncated).into(),
            r1_priority: g.r1_priority,
            truncated: g.truncated,
            decks: g.decks.clone(),
            deck_origin: [
                origin_label(&g.deck_origin[0]),
                origin_label(&g.deck_origin[1]),
            ],
            theme: g.themes.clone(),
            legendaries: g.legendaries.clone(),
            mulligans: g.mulligans,
            unspent_mana: g.unspent_mana.clone(),
            budget_hits: g.budget_hits,
            max_triggers_any_round: g.max_triggers_any_round,
        })
        .collect();

    Report {
        meta: json!({
            "seed": meta.seed,
            "games": meta.games,
            "played": n,
            "a": meta.a,
            "b": meta.b,
            "decks": meta.decks,
            "max_rounds": meta.max_rounds,
        }),
        fizzle_implemented: false,
        fizzle_note: "No clean engine hook: resolve_round_steps labels do not mark gone/illegal targets, and the engine keeps no fizzle counter. Omitted rather than guessed.".into(),
        totals: Totals {
            games: n,
            rounds_mean: mean(&rounds),
            rounds_median: percentile(&rounds, 0.5),
            rounds_p95: percentile(&rounds, 0.95),
            rounds_max,
            draws,
            truncated,
            budget_hits,
            max_triggers_per_round,
            seat0_wins,
            seat0_win_rate: seat0_wr,
            seat0_wilson: Wilson { lo: s0_lo, hi: s0_hi },
            r1_priority_wins: r1_pri_wins,
            r1_priority_win_rate: pri_wr,
            r1_priority_wilson: Wilson { lo: p_lo, hi: p_hi },
        },
        games,
        cards: card_rows,
        legendaries: named(legendaries),
        starter_decks: named(starters),
        deck_origins: named(origins),
        category_pairs: named(pairs),
        coverage,
        anomalies,
    }
}

impl CardAcc {
    fn new() -> Self {
        CardAcc {
            games_in_deck: 0,
            positions_in_hand_or_board: 0,
            times_played: 0,
            play_n: 0,
            play_wins: 0,
            deck_n: 0,
            deck_wins: 0,
            own_side_targets: 0,
            enemy_side_targets: 0,
            rejected: 0,
        }
    }
}

pub fn origin_label(o: &DeckOrigin) -> String {
    match o {
        DeckOrigin::Random => "random".into(),
        DeckOrigin::Starter(n) => format!("starter:{n}"),
        DeckOrigin::Meta(f) => format!("meta:{f}"),
        DeckOrigin::Themed(leg) => format!("themed:{leg}"),
    }
}

/// Shard `deck_origin` / `opp_origin` u8: 0 starter, 1 meta, 2 themed, 3 random.
pub fn origin_code(o: &DeckOrigin) -> u8 {
    match o {
        DeckOrigin::Starter(_) => 0,
        DeckOrigin::Meta(_) => 1,
        DeckOrigin::Themed(_) => 2,
        DeckOrigin::Random => 3,
    }
}

pub fn origin_kind(o: &DeckOrigin) -> &'static str {
    match o {
        DeckOrigin::Starter(_) => "starter",
        DeckOrigin::Meta(_) => "meta",
        DeckOrigin::Themed(_) => "themed",
        DeckOrigin::Random => "random",
    }
}

fn coverage_block(db: &CardDb, cards: &[CardRow], min_card_count: u64) -> CoverageBlock {
    let by_id: BTreeMap<&str, u64> = cards
        .iter()
        .map(|c| (c.id.as_str(), c.positions_in_hand_or_board))
        .collect();
    let mut counts: Vec<(String, u64)> = Vec::new();
    for c in &db.cards {
        if c.token || c.unsupported().is_some() {
            continue;
        }
        let n = by_id.get(c.id.as_str()).copied().unwrap_or(0);
        counts.push((c.id.clone(), n));
    }
    counts.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
    let vals: Vec<u64> = counts.iter().map(|(_, n)| *n).collect();
    let min = vals.first().copied().unwrap_or(0);
    let p10 = if vals.is_empty() {
        0
    } else {
        vals[((vals.len() - 1) as f64 * 0.10).round() as usize]
    };
    let median = if vals.is_empty() {
        0
    } else {
        vals[vals.len() / 2]
    };
    let below: Vec<CoverageBelow> = counts
        .into_iter()
        .filter(|(_, n)| *n < min_card_count)
        .map(|(id, n)| CoverageBelow {
            id,
            positions_in_hand_or_board: n,
        })
        .collect();
    CoverageBlock {
        min,
        p10,
        median,
        min_card_count,
        below,
    }
}

fn wr_bump(acc: &mut WrAcc, won: bool) {
    acc.n += 1;
    if won {
        acc.wins += 1;
    }
}

fn build_anomalies(cards: &[CardRow], long_games: Vec<LongGameAnom>) -> Anomalies {
    let mut own_side: Vec<OwnSideAnom> = cards
        .iter()
        .filter(|c| c.own_side_targets > 0)
        .map(|c| OwnSideAnom {
            id: c.id.clone(),
            name: c.name.clone(),
            text: c.text.clone(),
            own_side_targets: c.own_side_targets,
        })
        .collect();
    own_side.sort_by(|a, b| {
        b.own_side_targets
            .cmp(&a.own_side_targets)
            .then(a.id.cmp(&b.id))
    });

    let mut rejected: Vec<RejectedAnom> = cards
        .iter()
        .filter(|c| c.rejected > 0)
        .map(|c| RejectedAnom {
            id: c.id.clone(),
            name: c.name.clone(),
            rejected: c.rejected,
            times_played: c.times_played,
        })
        .collect();
    rejected.sort_by(|a, b| b.rejected.cmp(&a.rejected).then(a.id.cmp(&b.id)));

    let mut never_played: Vec<NeverPlayedAnom> = cards
        .iter()
        .filter(|c| c.games_in_deck >= 20 && c.times_played == 0)
        .map(|c| NeverPlayedAnom {
            id: c.id.clone(),
            name: c.name.clone(),
            games_in_deck: c.games_in_deck,
        })
        .collect();
    never_played.sort_by(|a, b| b.games_in_deck.cmp(&a.games_in_deck).then(a.id.cmp(&b.id)));

    let mut extreme: Vec<ExtremeWrAnom> = Vec::new();
    for c in cards {
        push_extreme(
            &mut extreme,
            c,
            "played",
            c.play_n,
            c.play_win_rate,
            &c.play_wilson,
        );
        push_extreme(
            &mut extreme,
            c,
            "in_deck",
            c.deck_n,
            c.deck_win_rate,
            &c.deck_wilson,
        );
    }
    extreme.sort_by(|a, b| {
        let da = (a.win_rate - 0.5).abs();
        let db = (b.win_rate - 0.5).abs();
        db.partial_cmp(&da)
            .unwrap()
            .then(b.n.cmp(&a.n))
            .then(a.id.cmp(&b.id))
    });

    Anomalies {
        own_side_targeting: own_side,
        rejected_plays: rejected,
        never_played,
        extreme_win_rates: extreme,
        long_or_truncated_games: long_games,
    }
}

/// Wilson 95% CI excludes 0.5 by at least 5 percentage points; n ≥ 100.
fn push_extreme(
    out: &mut Vec<ExtremeWrAnom>,
    c: &CardRow,
    sample: &str,
    n: u64,
    wr: f64,
    w: &Wilson,
) {
    const MIN_N: u64 = 100;
    const MARGIN: f64 = 0.05;
    if n < MIN_N {
        return;
    }
    let excludes = w.lo > 0.5 + MARGIN || w.hi < 0.5 - MARGIN;
    if !excludes {
        return;
    }
    out.push(ExtremeWrAnom {
        id: c.id.clone(),
        name: c.name.clone(),
        sample: sample.into(),
        n,
        win_rate: wr,
        wilson: Wilson { lo: w.lo, hi: w.hi },
    });
}

fn render_md(r: &Report) -> String {
    let mut s = String::new();
    s.push_str("# Datagen review\n\n");
    s.push_str(&format!(
        "seed {} · {} games · a={} b={} · decks={} · max_rounds={}\n\n",
        r.meta["seed"],
        r.totals.games,
        r.meta["a"].as_str().unwrap_or(""),
        r.meta["b"].as_str().unwrap_or(""),
        r.meta["decks"].as_str().unwrap_or(""),
        r.meta["max_rounds"]
    ));
    s.push_str("## Totals\n\n");
    let t = &r.totals;
    s.push_str(&format!(
        "- games: {}\n- rounds mean/median/p95/max: {:.3} / {:.1} / {:.1} / {}\n- draws: {}\n- truncated: {}\n- budget_hits: {}\n- max_triggers_per_round: {}\n- seat-0 win rate: {:.4}  95% Wilson [{:.4}, {:.4}]\n- round-1-priority win rate: {:.4}  95% Wilson [{:.4}, {:.4}]\n\n",
        t.games,
        t.rounds_mean,
        t.rounds_median,
        t.rounds_p95,
        t.rounds_max,
        t.draws,
        t.truncated,
        t.budget_hits,
        t.max_triggers_per_round,
        t.seat0_win_rate,
        t.seat0_wilson.lo,
        t.seat0_wilson.hi,
        t.r1_priority_win_rate,
        t.r1_priority_wilson.lo,
        t.r1_priority_wilson.hi,
    ));

    s.push_str("## Legendaries\n\n");
    if r.legendaries.is_empty() {
        s.push_str("(none)\n\n");
    } else {
        s.push_str("| id | n | wins | win rate | Wilson |\n|---|---:|---:|---:|---|\n");
        for row in &r.legendaries {
            s.push_str(&format!(
                "| {} | {} | {} | {:.4} | [{:.4}, {:.4}] |\n",
                row.id, row.n, row.wins, row.win_rate, row.wilson.lo, row.wilson.hi
            ));
        }
        s.push('\n');
    }

    s.push_str("## Starter decks\n\n");
    if r.starter_decks.is_empty() {
        s.push_str("(none)\n\n");
    } else {
        s.push_str("| deck | n | wins | win rate | Wilson |\n|---|---:|---:|---:|---|\n");
        for row in &r.starter_decks {
            s.push_str(&format!(
                "| {} | {} | {} | {:.4} | [{:.4}, {:.4}] |\n",
                row.id, row.n, row.wins, row.win_rate, row.wilson.lo, row.wilson.hi
            ));
        }
        s.push('\n');
    }

    s.push_str("## Coverage\n\n");
    let cov = &r.coverage;
    s.push_str(&format!(
        "per-card positions in hand or board (collectible cards): min {} · p10 {} · median {} · min_card_count {}\n\n",
        cov.min, cov.p10, cov.median, cov.min_card_count
    ));
    if cov.below.is_empty() {
        s.push_str("No cards below `--min-card-count`.\n\n");
    } else {
        s.push_str(&format!(
            "{} cards below {} positions:\n\n",
            cov.below.len(),
            cov.min_card_count
        ));
        s.push_str("| id | positions |\n|---|---:|\n");
        for row in &cov.below {
            s.push_str(&format!(
                "| {} | {} |\n",
                row.id, row.positions_in_hand_or_board
            ));
        }
        s.push('\n');
    }

    s.push_str("## Category pairs\n\n");
    if r.category_pairs.is_empty() {
        s.push_str("(none)\n\n");
    } else {
        s.push_str("| pair | n | seat-0 wins | win rate | Wilson |\n|---|---:|---:|---:|---|\n");
        for row in &r.category_pairs {
            s.push_str(&format!(
                "| {} | {} | {} | {:.4} | [{:.4}, {:.4}] |\n",
                row.id, row.n, row.wins, row.win_rate, row.wilson.lo, row.wilson.hi
            ));
        }
        s.push('\n');
    }

    s.push_str("## Deck origins\n\n");
    if r.deck_origins.is_empty() {
        s.push_str("(none)\n\n");
    } else {
        s.push_str("| origin | n | wins | win rate | Wilson |\n|---|---:|---:|---:|---|\n");
        for row in &r.deck_origins {
            s.push_str(&format!(
                "| {} | {} | {} | {:.4} | [{:.4}, {:.4}] |\n",
                row.id, row.n, row.wins, row.win_rate, row.wilson.lo, row.wilson.hi
            ));
        }
        s.push('\n');
    }

    s.push_str("## Cards\n\n");
    s.push_str(
        "| id | in deck | played | rate | play WR | deck WR | own tgt | enemy tgt | rejected |\n",
    );
    s.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for c in &r.cards {
        s.push_str(&format!(
            "| {} | {} | {} | {:.3} | {:.4} | {:.4} | {} | {} | {} |\n",
            c.id,
            c.games_in_deck,
            c.times_played,
            c.play_rate_per_game_in_deck,
            c.play_win_rate,
            c.deck_win_rate,
            c.own_side_targets,
            c.enemy_side_targets,
            c.rejected
        ));
    }
    s.push('\n');

    s.push_str("## Anomalies\n\n");
    s.push_str(&format!("Fizzles: not implemented. {}\n\n", r.fizzle_note));

    s.push_str("### Own-side targeting\n\n");
    if r.anomalies.own_side_targeting.is_empty() {
        s.push_str("(none)\n\n");
    } else {
        for a in &r.anomalies.own_side_targeting {
            s.push_str(&format!(
                "- `{}` ({}) — {}: {}\n",
                a.id,
                a.own_side_targets,
                a.name,
                one_line(&a.text)
            ));
        }
        s.push('\n');
    }

    s.push_str("### Rejected by resolve_round\n\n");
    if r.anomalies.rejected_plays.is_empty() {
        s.push_str("(none)\n\n");
    } else {
        for a in &r.anomalies.rejected_plays {
            s.push_str(&format!(
                "- `{}` ({}/{} plays rejected) — {}\n",
                a.id, a.rejected, a.times_played, a.name
            ));
        }
        s.push('\n');
    }

    s.push_str("### Never played (in ≥20 decks)\n\n");
    if r.anomalies.never_played.is_empty() {
        s.push_str("(none)\n\n");
    } else {
        for a in &r.anomalies.never_played {
            s.push_str(&format!(
                "- `{}` in {} decks, 0 plays — {}\n",
                a.id, a.games_in_deck, a.name
            ));
        }
        s.push('\n');
    }

    s.push_str("### Extreme win rates (n≥100, Wilson 95% excludes 50% by ≥5pp)\n\n");
    if r.anomalies.extreme_win_rates.is_empty() {
        s.push_str("(none)\n\n");
    } else {
        for a in &r.anomalies.extreme_win_rates {
            s.push_str(&format!(
                "- `{}` [{}] n={} WR={:.4} Wilson [{:.4}, {:.4}] — {}\n",
                a.id, a.sample, a.n, a.win_rate, a.wilson.lo, a.wilson.hi, a.name
            ));
        }
        s.push('\n');
    }

    s.push_str("### Long / truncated games\n\n");
    if r.anomalies.long_or_truncated_games.is_empty() {
        s.push_str("(none)\n\n");
    } else {
        for a in &r.anomalies.long_or_truncated_games {
            if a.truncated {
                s.push_str(&format!(
                    "- game {} — {} rounds, truncated (replay with `--only-game {}`)\n",
                    a.game_index, a.rounds, a.game_index
                ));
            } else {
                s.push_str(&format!(
                    "- game {} — {} rounds (replay with `--only-game {}`)\n",
                    a.game_index, a.rounds, a.game_index
                ));
            }
        }
        s.push('\n');
    }
    s
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn rate(k: u64, n: u64) -> f64 {
    if n == 0 {
        0.0
    } else {
        k as f64 / n as f64
    }
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

/// 95% Wilson score interval on `k` successes in `n` trials.
pub fn wilson(k: u64, n: u64, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let n = n as f64;
    let p = k as f64 / n;
    let z2 = z * z;
    let den = 1.0 + z2 / n;
    let centre = p + z2 / (2.0 * n);
    let err = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    ((centre - err) / den, (centre + err) / den)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_indices_spread_evenly() {
        assert_eq!(
            record_game_indices(300, 10),
            vec![0, 30, 60, 90, 120, 150, 180, 210, 240, 270]
        );
        assert_eq!(record_game_indices(10, 0), Vec::<u64>::new());
        assert_eq!(record_game_indices(5, 5), vec![0, 1, 2, 3, 4]);
        assert_eq!(record_game_indices(3, 50)[0], 0);
        let idx = record_game_indices(3, 50);
        let mut uniq = idx.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(idx, uniq);
    }
}
