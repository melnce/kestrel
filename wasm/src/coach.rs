//! Coach play-outs: candidate mix rows and paired samples for a turn.
//!
//! Play-out bot knobs and the end-cap live here so the method stays in one place.
//! Does not touch the sandbox strongest / matrix decision path.

use crate::{db, policy_state, sandbox_prior, strongest_matrix, strongest_net, strongest_pnet};
use kestrel_engine::bot::{
    inline_scorer, leaf_value, resample_chance, DeckInfo, EvalWeights, MatrixPolicy, Policy,
};
use kestrel_engine::db::LocId;
use kestrel_engine::game;
use kestrel_engine::plan::{self, Plan};
use kestrel_engine::state::{Outcome, Phase, State};
use serde::Serialize;

/// Play-out matrix width. Same for every seat and every plan in a sample.
pub const PLAYOUT_WORLDS: usize = 2;
/// Play-out candidate count.
pub const PLAYOUT_CANDS: usize = 8;
/// Extra rounds after the reviewed resolve when `full` (then 0.5 if still going).
pub const PLAYOUT_END_CAP: u32 = 30;

const SEED_GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
const SALT_OPP: u64 = 0x00A5_C0FF_EE01;
const SALT_PLAY: u64 = 0x0100;

fn mix_seed(seed: u64, salt: u64) -> u64 {
    seed.wrapping_mul(SEED_GOLDEN)
        .wrapping_add(salt)
        .wrapping_add(1)
}

/// World seed for sample `g`. Independent of chunking: `g` is the sample index.
fn sample_seed(seed: u64, g: u32) -> u64 {
    mix_seed(seed, g as u64)
}

fn play_seed(seed_g: u64, k: u32, seat: usize) -> u64 {
    mix_seed(
        seed_g,
        SALT_PLAY
            .wrapping_add((k as u64) << 1)
            .wrapping_add(seat as u64),
    )
}

fn playout_bot(seed: u64, deck_info: DeckInfo) -> MatrixPolicy {
    let mut pol = MatrixPolicy::new(seed);
    pol.worlds = PLAYOUT_WORLDS;
    pol.cands = PLAYOUT_CANDS;
    pol.value = strongest_net();
    pol.deck_info = deck_info;
    if deck_info == DeckInfo::Closed {
        pol = pol.with_prior(sandbox_prior().clone());
    }
    pol
}

fn playout_plan(st: &State, me: usize, seed: u64, loc_pool: &[LocId], deck_info: DeckInfo) -> Plan {
    let view = policy_state(st, me, seed, deck_info);
    let mut bot = playout_bot(seed, deck_info);
    bot.plan(&view, db(), me, loc_pool)
}

/// `(leaf(p) + 1 - leaf(1-p)) / 2` with the bundled net. Terminal games are 1 / 0.5 / 0.
///
/// `st` must already be a sampled world (hidden cards filled in). Layout-4 nets
/// encode both seats' private cards; scoring a masked or real closed-info root
/// would peek. Callers pass the continuation of `policy_state` + `resample_chance`.
fn pair_value(st: &State, p: usize) -> f32 {
    let net = strongest_net();
    let w = EvalWeights::default();
    let a = leaf_value(st, db(), p, &w, net.as_deref());
    let b = leaf_value(st, db(), 1 - p, &w, net.as_deref());
    (a + 1.0 - b) / 2.0
}

fn game_result(st: &State, p: usize) -> f32 {
    match st.outcome {
        Some(Outcome::Win(w)) if w as usize == p => 1.0,
        Some(Outcome::Win(_)) => 0.0,
        Some(Outcome::Draw) => 0.5,
        None => {
            let opp = 1 - p;
            if st.players[p].destroyed >= kestrel_engine::state::BARRIERS_TO_LOSE {
                0.0
            } else if st.players[opp].destroyed >= kestrel_engine::state::BARRIERS_TO_LOSE {
                1.0
            } else {
                0.5
            }
        }
    }
}

fn ended_this_round(before: Option<Outcome>, after: Option<Outcome>, p: usize) -> (bool, bool) {
    if before.is_some() {
        return (false, false);
    }
    match after {
        Some(Outcome::Win(w)) if w as usize == p => (true, false),
        Some(Outcome::Win(_)) => (false, true),
        _ => (false, false),
    }
}

fn play_rounds(
    st: &mut State,
    n: u32,
    seed_g: u64,
    start_k: u32,
    loc_pool: &[LocId],
    deck_info: DeckInfo,
) -> u32 {
    let mut played = 0u32;
    for k in start_k..start_k.saturating_add(n) {
        if st.phase != Phase::Plan {
            break;
        }
        let a = playout_plan(st, 0, play_seed(seed_g, k, 0), loc_pool, deck_info);
        let b = playout_plan(st, 1, play_seed(seed_g, k, 1), loc_pool, deck_info);
        game::resolve_round(db(), st, [&a, &b]);
        played += 1;
    }
    played
}

#[derive(Serialize)]
struct CandRow {
    plan: Plan,
    mix: f32,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
struct SampleRow {
    v: f32,
    won: bool,
    lost: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    end: Option<f32>,
}

/// One `strongest` decision from `p`'s masked view (inline scorer); root rows with mix > 0.
pub fn candidates_json(
    state: &State,
    loc_pool: &[LocId],
    deck_info: DeckInfo,
    p: usize,
    seed: u64,
) -> Result<String, String> {
    if p > 1 {
        return Err("player must be 0 or 1".into());
    }
    let st = policy_state(state, p, seed, deck_info);
    let mut pol = strongest_matrix(seed, deck_info, strongest_net(), strongest_pnet())?;
    pol.set_scorer(inline_scorer());
    let _plan = pol.plan(&st, db(), p, loc_pool);
    let out = match pol.last_mix() {
        Some((plans, weights)) => plans
            .into_iter()
            .zip(weights)
            .filter(|(_, m)| *m > 0.0)
            .map(|(plan, mix)| CandRow { plan, mix })
            .collect::<Vec<_>>(),
        None => Vec::new(),
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

/// Samples `first..first+count`. `v` does not depend on `full`.
pub fn samples_json(
    state: &State,
    loc_pool: &[LocId],
    deck_info: DeckInfo,
    p: usize,
    plans_json: &str,
    seed: u64,
    first: u32,
    count: u32,
    horizon: u32,
    full: bool,
) -> Result<String, String> {
    if p > 1 {
        return Err("player must be 0 or 1".into());
    }
    let plans: Vec<Plan> =
        serde_json::from_str(plans_json).map_err(|e| format!("plan json: {e}"))?;
    for (i, plan) in plans.iter().enumerate() {
        if let Err(idx) = plan::validate(state, db(), p, plan) {
            return Err(format!("invalid plan {i} at play {idx}"));
        }
    }
    let mut out: Vec<Vec<SampleRow>> = Vec::with_capacity(count as usize);
    for g in first..first.saturating_add(count) {
        out.push(sample_g(
            state, loc_pool, deck_info, p, &plans, seed, g, horizon, full,
        )?);
    }
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

fn sample_g(
    state: &State,
    loc_pool: &[LocId],
    deck_info: DeckInfo,
    p: usize,
    plans: &[Plan],
    seed: u64,
    g: u32,
    horizon: u32,
    full: bool,
) -> Result<Vec<SampleRow>, String> {
    let seed_g = sample_seed(seed, g);
    let w0 = policy_state(state, p, seed_g, deck_info);
    let mut rng = w0.rng.clone();
    let w = resample_chance(&w0, db(), loc_pool, &mut rng);

    let opp = 1 - p;
    let opp_seed = mix_seed(seed_g, SALT_OPP);
    let opp_plan = playout_plan(&w, opp, opp_seed, loc_pool, deck_info);

    let mut rows = Vec::with_capacity(plans.len());
    for plan in plans {
        let mut fork = w.clone();
        let before = fork.outcome;
        if p == 0 {
            game::resolve_round(db(), &mut fork, [plan, &opp_plan]);
        } else {
            game::resolve_round(db(), &mut fork, [&opp_plan, plan]);
        }
        let (won, lost) = ended_this_round(before, fork.outcome, p);
        let _ = play_rounds(&mut fork, horizon, seed_g, 0, loc_pool, deck_info);
        let v = pair_value(&fork, p);
        let end = if full {
            let extra = PLAYOUT_END_CAP.saturating_sub(horizon);
            let _ = play_rounds(&mut fork, extra, seed_g, horizon, loc_pool, deck_info);
            Some(game_result(&fork, p))
        } else {
            None
        };
        rows.push(SampleRow { v, won, lost, end });
    }
    Ok(rows)
}

/// Test helper: parse samples JSON into the same shape the bindings return.
#[cfg(test)]
fn parse_samples(s: &str) -> Vec<Vec<SampleRow>> {
    #[derive(serde::Deserialize)]
    struct Row {
        v: f32,
        won: bool,
        lost: bool,
        end: Option<f32>,
    }
    let raw: Vec<Vec<Row>> = serde_json::from_str(s).expect("samples json");
    raw.into_iter()
        .map(|block| {
            block
                .into_iter()
                .map(|r| SampleRow {
                    v: r.v,
                    won: r.won,
                    lost: r.lost,
                    end: r.end,
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Inner;
    use kestrel_engine::bot::unknown_hand_card;
    use kestrel_engine::plan::{self, Play};
    use kestrel_engine::rng::Rng;
    use kestrel_engine::sim;
    use kestrel_engine::state::{HandCard, LOCATIONS};
    use serde_json::json;

    fn starter_game(seed: u64) -> Inner {
        Inner::new(seed, "three-pigs.json", "king-arthur.json").unwrap()
    }

    fn after_mulligan(seed: u64) -> Inner {
        let mut g = starter_game(seed);
        g.mulligan(0, 0).unwrap();
        g.mulligan(1, 0).unwrap();
        g
    }

    fn play_to_midgame(seed: u64, min_round: u32, max_round: u32) -> Option<Inner> {
        let mut g = after_mulligan(seed);
        let target = min_round + (seed % (max_round - min_round + 1) as u64) as u32;
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 1);
        while g.state.phase == Phase::Plan && g.state.round < target {
            let pa = sim::random_plan(&g.state, db(), 0, &mut rng);
            let pb = sim::random_plan(&g.state, db(), 1, &mut rng);
            game::resolve_round(db(), &mut g.state, [&pa, &pb]);
        }
        if g.state.phase != Phase::Plan {
            return None;
        }
        if g.state.round < min_round || g.state.round > max_round {
            return None;
        }
        Some(g)
    }

    fn midgame() -> Inner {
        let mut seed = 3u64;
        while seed < 80 {
            if let Some(g) = play_to_midgame(seed, 2, 5) {
                return g;
            }
            seed += 1;
        }
        panic!("no mid-game state");
    }

    fn empty_plans() -> String {
        serde_json::to_string(&[Vec::<Play>::new(), Vec::<Play>::new()]).unwrap()
    }

    fn one_plan(plan: &Plan) -> String {
        serde_json::to_string(&[plan.clone()]).unwrap()
    }

    fn samples(
        g: &Inner,
        p: usize,
        plans: &str,
        seed: u64,
        first: u32,
        count: u32,
        horizon: u32,
        full: bool,
    ) -> Vec<Vec<SampleRow>> {
        let json = samples_json(
            &g.state,
            &g.loc_pool,
            g.deck_info,
            p,
            plans,
            seed,
            first,
            count,
            horizon,
            full,
        )
        .unwrap();
        parse_samples(&json)
    }

    fn lethal_seat(seat: usize) -> (Inner, Plan) {
        let mut g = after_mulligan(11);
        let ls = db().id("lightning-strike").unwrap();
        let opp = 1 - seat;
        for p in 0..2 {
            for l in 0..LOCATIONS {
                for s in 0..3 {
                    g.state.board[p][l][s] = None;
                }
            }
        }
        g.state.played_chars_this_round.clear();
        g.state.played_this_round = [[false; LOCATIONS]; 2];
        g.state.planned_here = [[false; LOCATIONS]; 2];
        let uid = g.state.alloc_uid();
        g.state.players[seat].hand = vec![HandCard {
            uid,
            card: ls,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        }];
        g.state.players[opp].hand.clear();
        g.state.players[seat].mana = 10;
        g.state.players[opp].mana = 0;
        g.state.players[opp].destroyed = 1;
        g.state.players[opp].barriers[0].hp = 1;
        let plan = vec![Play::Spell {
            hand: uid,
            targets: vec![kestrel_engine::plan::Target::Barrier { p: opp as u8, l: 0 }],
            choices: vec![],
        }];
        assert_eq!(plan::validate(&g.state, db(), seat, &plan), Ok(()));
        (g, plan)
    }

    #[test]
    fn chunked_samples_match_one_run() {
        let g = midgame();
        let plans = empty_plans();
        let seed = 42u64;
        let whole = samples(&g, 0, &plans, seed, 0, 4, 0, false);
        let a = samples(&g, 0, &plans, seed, 0, 2, 0, false);
        let b = samples(&g, 0, &plans, seed, 2, 2, 0, false);
        let mut joined = a;
        joined.extend(b);
        assert_eq!(joined, whole);
    }

    #[test]
    fn v_ignores_full_flag() {
        let g = midgame();
        let plans = empty_plans();
        let off = samples(&g, 0, &plans, 7, 0, 3, 1, false);
        let on = samples(&g, 0, &plans, 7, 0, 3, 1, true);
        assert_eq!(off.len(), on.len());
        for (a, b) in off.iter().zip(&on) {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.v, y.v, "v must not depend on full");
                assert_eq!(x.won, y.won);
                assert_eq!(x.lost, y.lost);
                assert!(x.end.is_none());
                assert!(y.end.is_some());
            }
        }
    }

    #[test]
    fn duplicate_plans_give_identical_samples() {
        let g = midgame();
        let plans = empty_plans();
        let rows = samples(&g, 0, &plans, 99, 0, 3, 1, true);
        for block in &rows {
            assert_eq!(block.len(), 2);
            assert_eq!(block[0], block[1]);
        }
    }

    fn swap_unknown_hand_with_deck(st: &mut State, opp: usize) -> bool {
        let hand_n = st.players[opp].hand.len();
        let deck_n = st.players[opp].deck.len();
        for hi in 0..hand_n {
            let h = &st.players[opp].hand[hi];
            if !unknown_hand_card(st, opp, h) {
                continue;
            }
            for di in 0..deck_n {
                if st.players[opp].deck[di] != st.players[opp].hand[hi].card {
                    let card = st.players[opp].hand[hi].card;
                    st.players[opp].hand[hi].card = st.players[opp].deck[di];
                    st.players[opp].deck[di] = card;
                    if di < st.deck_delta[opp].len() {
                        st.deck_delta[opp][di] = (0, 0);
                    }
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn hidden_opponent_hand_does_not_change_samples() {
        let mut found = None;
        let mut seed = 5u64;
        while seed < 200 {
            if let Some(g) = play_to_midgame(seed, 2, 5) {
                let mut alt = g.state.clone();
                if swap_unknown_hand_with_deck(&mut alt, 1) {
                    found = Some((g, alt));
                    break;
                }
            }
            seed += 1;
        }
        let (g, alt_st) = found.expect("a midgame with a swappable hidden card");
        let net = strongest_net().expect("bundled net");
        if net.layout_version >= 4 {
            use kestrel_engine::bot::encode::{encode_layout, Obs, ID_OPP_HAND, N_HAND};
            let mut obs_a = Obs::default();
            let mut obs_b = Obs::default();
            encode_layout(
                &g.state,
                db(),
                0,
                &net.vocab,
                &mut obs_a,
                net.layout_version,
            );
            encode_layout(&alt_st, db(), 0, &net.vocab, &mut obs_b, net.layout_version);
            assert_ne!(
                &obs_a.ids[ID_OPP_HAND..ID_OPP_HAND + N_HAND],
                &obs_b.ids[ID_OPP_HAND..ID_OPP_HAND + N_HAND],
                "layout-4 encode of the real root would see the swapped hidden card"
            );
        }
        let plans = empty_plans();
        let a = samples(&g, 0, &plans, 1234, 0, 2, 0, false);
        let mut g2 = g.clone();
        g2.state = alt_st;
        let b = samples(&g2, 0, &plans, 1234, 0, 2, 0, false);
        assert_eq!(a, b, "must not peek at the true hidden hand");
    }

    #[test]
    fn hidden_location_ids_do_not_change_samples() {
        let mut g = after_mulligan(21);
        let unrevealed = g.state.locations.iter().filter(|l| !l.revealed).count();
        assert!(unrevealed > 0, "opening round should hide some locations");
        let plans = empty_plans();
        let a = samples(&g, 0, &plans, 55, 0, 2, 0, false);
        let pool = g.loc_pool.clone();
        let revealed: Vec<_> = g
            .state
            .locations
            .iter()
            .filter(|l| l.revealed)
            .map(|l| l.id)
            .collect();
        let mut changed = false;
        for loc in g.state.locations.iter_mut() {
            if loc.revealed {
                continue;
            }
            if let Some(&id) = pool
                .iter()
                .find(|id| **id != loc.id && !revealed.contains(id))
            {
                loc.id = id;
                changed = true;
            }
        }
        assert!(changed, "need an unrevealed location to retarget");
        let b = samples(&g, 0, &plans, 55, 0, 2, 0, false);
        assert_eq!(a, b, "true hidden location ids must not leak");
    }

    #[test]
    fn lethal_plan_sets_won() {
        let (g, plan) = lethal_seat(0);
        let plans = one_plan(&plan);
        let rows = samples(&g, 0, &plans, 1, 0, 3, 0, false);
        assert_eq!(rows.len(), 3);
        for block in &rows {
            assert!(block[0].won, "lethal must win this round {:?}", block[0]);
            assert!(!block[0].lost);
            assert_eq!(block[0].v, 1.0);
        }
    }

    #[test]
    fn seat_one_lethal_works() {
        let (g, plan) = lethal_seat(1);
        let plans = one_plan(&plan);
        let rows = samples(&g, 1, &plans, 2, 0, 2, 0, false);
        for block in &rows {
            assert!(block[0].won, "{:?}", block[0]);
            assert_eq!(block[0].v, 1.0);
        }
    }

    #[test]
    fn closed_and_open_both_run() {
        let mut g = midgame();
        let plans = empty_plans();
        g.deck_info = DeckInfo::Closed;
        let closed = samples(&g, 0, &plans, 8, 0, 2, 0, false);
        let closed2 = samples(&g, 0, &plans, 8, 0, 2, 0, false);
        assert_eq!(closed, closed2);
        g.deck_info = DeckInfo::Open;
        let open = samples(&g, 0, &plans, 8, 0, 2, 0, false);
        let open2 = samples(&g, 0, &plans, 8, 0, 2, 0, false);
        assert_eq!(open, open2);
        assert_eq!(closed.len(), 2);
        assert_eq!(open.len(), 2);
    }

    #[test]
    fn invalid_plan_or_seat_is_an_error() {
        let g = after_mulligan(1);
        let bad = samples_json(
            &g.state,
            &g.loc_pool,
            g.deck_info,
            3,
            "[[]]",
            1,
            0,
            1,
            0,
            false,
        );
        assert!(bad.unwrap_err().contains("player"));
        let bogus =
            json!([[{ "play": "spell", "hand": 9_999_999u32, "targets": [], "choices": [] }]]);
        let err = samples_json(
            &g.state,
            &g.loc_pool,
            g.deck_info,
            0,
            &bogus.to_string(),
            1,
            0,
            1,
            0,
            false,
        )
        .unwrap_err();
        assert!(err.contains("invalid plan"), "{err}");
        let cand = candidates_json(&g.state, &g.loc_pool, g.deck_info, 9, 1);
        assert!(cand.unwrap_err().contains("player"));
    }
}
