//! Sibling (same-root) training leaves and the sibeval correlation formulas.
//!
//! Datagen (`--siblings GxG`) resolves a grid of candidate plans from one true
//! root and labels each non-terminal leaf with a cheap search. `sibeval`
//! builds a play-out yardstick and scores nets with a noise-corrected
//! within-root correlation.

use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::bot::encode::{encode_layout, Obs, Vocab, DENSE_LEN, IDS_LEN, LAYOUT_VERSION};
use crate::bot::eval::{evaluate_weighted, EvalVersion};
use crate::bot::hidden::{DeckInfo, OppPrior};
use crate::bot::matrix::{MatrixOptions, MatrixPolicy};
use crate::bot::net::ValueNet;
use crate::bot::Policy;
use crate::db::{CardDb, LocId};
use crate::game;
use crate::plan::Plan;
use crate::rng::Rng;
use crate::state::{Outcome, State, BARRIERS_TO_LOSE};

/// Dedicated SplitMix stream so sibling draws never touch game / policy / explore RNGs.
pub const SIB_STREAM: u64 = 0x51B1_E5B1_B0A1_C0DE;
const SEARCH_STREAM: u64 = 0xA2C9_17E0_4D3B_81F5;

/// One encoded seat-row of a sibling leaf.
#[derive(Clone, Debug)]
pub struct SibSample {
    pub dense: [f32; DENSE_LEN],
    pub ids: [u16; IDS_LEN],
    pub target: f32,
    pub value: f32,
    pub value_opp: f32,
    pub game_id: u64,
    pub round: u16,
    pub seat: u8,
    pub root_id: u64,
    pub own_plan: u8,
    pub opp_plan: u8,
    pub terminal: u8,
    pub hand_eval: f32,
    pub chance_seed: u64,
}

/// Plans + chance seed for one emitted grid; enough to re-resolve the leaf.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SibRootRecord {
    pub root_id: u64,
    pub game_id: u64,
    pub game_index: u64,
    pub round: u16,
    pub chance_seed: u64,
    pub p0: Vec<Plan>,
    pub p1: Vec<Plan>,
}

/// Parse `G`, `GxG`, or `GxH`. Square is the documented form; unequal sides are
/// kept so a seat with fewer candidates can still emit a rectangular grid.
pub fn parse_siblings_spec(s: &str) -> Result<(usize, usize), String> {
    let (a, b) = match s.split_once('x') {
        Some((l, r)) => (l, r),
        None => (s, s),
    };
    let g: usize = a
        .parse()
        .map_err(|_| format!("--siblings {s}: want G or GxG"))?;
    let h: usize = b
        .parse()
        .map_err(|_| format!("--siblings {s}: want G or GxG"))?;
    if g < 2 || h < 2 {
        return Err(format!("--siblings {s}: each side must be >= 2"));
    }
    if g > 255 || h > 255 {
        return Err(format!("--siblings {s}: each side must be <= 255"));
    }
    Ok((g, h))
}

/// Default `--sib-search`: `worlds=2,cands=8`. Other MatrixOptions stay default.
pub fn default_sib_search() -> MatrixOptions {
    let mut o = MatrixOptions::default();
    o.worlds = Some(2);
    o.cands = Some(8);
    o
}

/// Parse `--sib-search key=val,...`, filling worlds/cands with the sibling defaults
/// when the string omits them.
pub fn parse_sib_search(s: &str) -> Result<MatrixOptions, String> {
    let mut o = MatrixOptions::parse(s).map_err(|e| format!("--sib-search: {e}"))?;
    if o.worlds.is_none() {
        o.worlds = Some(2);
    }
    if o.cands.is_none() {
        o.cands = Some(8);
    }
    Ok(o)
}

/// Exact terminal value from `me`'s seat, or `None` if the net would score it.
pub fn exact_leaf_value(st: &State, me: usize) -> Option<f32> {
    match st.outcome {
        Some(Outcome::Win(p)) if p as usize == me => Some(1.0),
        Some(Outcome::Win(_)) => Some(0.0),
        Some(Outcome::Draw) => Some(0.5),
        None => {
            let opp = 1 - me;
            if st.players[me].destroyed >= BARRIERS_TO_LOSE {
                Some(0.0)
            } else if st.players[opp].destroyed >= BARRIERS_TO_LOSE {
                Some(1.0)
            } else {
                None
            }
        }
    }
}

/// Played plan first, then up to `g-1` distinct other mix rows, uniform without
/// replacement. `None` when the mix has fewer than two distinct plans.
pub fn pick_sibling_plans(
    played: &Plan,
    mix: &[Plan],
    g: usize,
    rng: &mut Rng,
) -> Option<Vec<Plan>> {
    if g < 2 {
        return None;
    }
    let mut rest: Vec<Plan> = Vec::new();
    for p in mix {
        if p == played {
            continue;
        }
        if rest.iter().any(|q| q == p) {
            continue;
        }
        rest.push(p.clone());
    }
    if rest.is_empty() {
        return None;
    }
    let take = (g - 1).min(rest.len());
    for i in 0..take {
        let j = i + rng.below(rest.len() - i);
        rest.swap(i, j);
    }
    rest.truncate(take);
    let mut out = Vec::with_capacity(1 + take);
    out.push(played.clone());
    out.append(&mut rest);
    Some(out)
}

pub fn sibling_root_id(game_id: u64, round: u16) -> u64 {
    let mut z = game_id
        .wrapping_add(1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((round as u64).wrapping_mul(0xD1B5_4A32_D192_ED03))
        ^ SIB_STREAM;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn obs_layout3(st: &State, db: &CardDb, me: usize, vocab: &Vocab) -> Obs {
    let mut obs = Obs::default();
    encode_layout(st, db, me, vocab, &mut obs, LAYOUT_VERSION);
    obs
}

fn copy_layout3(obs: &Obs) -> ([f32; DENSE_LEN], [u16; IDS_LEN]) {
    let mut dense = [0.0f32; DENSE_LEN];
    dense.copy_from_slice(&obs.dense[..DENSE_LEN]);
    let mut ids = [0u16; IDS_LEN];
    ids.copy_from_slice(&obs.ids[..IDS_LEN]);
    (dense, ids)
}

fn make_search_policy(
    seed: u64,
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
    net: Option<Arc<ValueNet>>,
    opts: &MatrixOptions,
) -> MatrixPolicy {
    let mut m = MatrixPolicy::new(seed);
    m.deck_info = deck_info;
    m.worlds = 2;
    m.cands = 8;
    m.apply_options(opts);
    if let Some(p) = prior {
        m = m.with_prior(p.clone());
    }
    m.value = net;
    m
}

/// Resolve `p0[i] × p1[j]` on a clone of `st` sharing `chance_seed`, encode both
/// seats, and label with a one-round search (or an exact terminal value).
///
/// The two search policies are built once per grid and **reseeded** to
/// `search_seed` before every leaf, so search noise is shared across siblings.
pub fn generate_sibling_grid(
    st: &State,
    db: &CardDb,
    vocab: &Vocab,
    loc_pool: &[LocId],
    plans: [&[Plan]; 2],
    chance_seed: u64,
    search_seed: [u64; 2],
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
    nets: [Option<Arc<ValueNet>>; 2],
    sib_search: &MatrixOptions,
    hand_eval: EvalVersion,
    game_id: u64,
    round: u16,
    root_id: u64,
    timings: Option<&mut SibGridTimings>,
) -> Vec<SibSample> {
    generate_sibling_grid_with_noise(
        st,
        db,
        vocab,
        loc_pool,
        plans,
        chance_seed,
        search_seed,
        deck_info,
        prior,
        nets,
        sib_search,
        hand_eval,
        game_id,
        round,
        root_id,
        true,
        timings,
    )
}

/// Same as [`generate_sibling_grid`], with `share_search_noise = false` leaving
/// the two policies' RNGs running across leaves (the old behaviour).
pub fn generate_sibling_grid_with_noise(
    st: &State,
    db: &CardDb,
    vocab: &Vocab,
    loc_pool: &[LocId],
    plans: [&[Plan]; 2],
    chance_seed: u64,
    search_seed: [u64; 2],
    deck_info: DeckInfo,
    prior: Option<&OppPrior>,
    nets: [Option<Arc<ValueNet>>; 2],
    sib_search: &MatrixOptions,
    hand_eval: EvalVersion,
    game_id: u64,
    round: u16,
    root_id: u64,
    share_search_noise: bool,
    timings: Option<&mut SibGridTimings>,
) -> Vec<SibSample> {
    let t_setup = Instant::now();
    let g0 = plans[0].len();
    let g1 = plans[1].len();
    let mut pa = make_search_policy(
        search_seed[0],
        deck_info,
        prior,
        nets[0].clone(),
        sib_search,
    );
    let mut pb = make_search_policy(
        search_seed[1],
        deck_info,
        prior,
        nets[1].clone(),
        sib_search,
    );
    let weights = hand_eval.weights();
    let mut leaf = st.clone();
    let setup_secs = t_setup.elapsed().as_secs_f64();
    let mut resolve_secs = 0.0;
    let mut search_secs = 0.0;
    let mut encode_secs = 0.0;
    let mut out = Vec::with_capacity(g0 * g1 * 2);
    for i in 0..g0 {
        for j in 0..g1 {
            let t_res = Instant::now();
            leaf.clone_from_reuse(st);
            leaf.rng = Rng::new(chance_seed);
            game::resolve_round(db, &mut leaf, [&plans[0][i], &plans[1][j]]);
            resolve_secs += t_res.elapsed().as_secs_f64();
            let term = [exact_leaf_value(&leaf, 0), exact_leaf_value(&leaf, 1)];
            let terminal = term[0].is_some() || term[1].is_some();
            let (v0, v1) = if terminal {
                match (term[0], term[1]) {
                    (Some(a), Some(b)) => (a, b),
                    (Some(a), None) => (a, 1.0 - a),
                    (None, Some(b)) => (1.0 - b, b),
                    (None, None) => unreachable!(),
                }
            } else {
                let t_search = Instant::now();
                if share_search_noise {
                    pa.reseed(search_seed[0]);
                    pb.reseed(search_seed[1]);
                }
                let _ = pa.plan(&leaf, db, 0, loc_pool);
                let _ = pb.plan(&leaf, db, 1, loc_pool);
                search_secs += t_search.elapsed().as_secs_f64();
                (
                    pa.last_value().unwrap_or(0.5),
                    pb.last_value().unwrap_or(0.5),
                )
            };
            let raw = [v0, v1];
            let t_enc = Instant::now();
            for seat in 0..2 {
                let obs = obs_layout3(&leaf, db, seat, vocab);
                let (dense, ids) = copy_layout3(&obs);
                let value = raw[seat];
                let value_opp = raw[1 - seat];
                let target = (value + 1.0 - value_opp) * 0.5;
                let own_plan = if seat == 0 { i } else { j };
                let opp_plan = if seat == 0 { j } else { i };
                out.push(SibSample {
                    dense,
                    ids,
                    target,
                    value,
                    value_opp,
                    game_id,
                    round,
                    seat: seat as u8,
                    root_id,
                    own_plan: own_plan as u8,
                    opp_plan: opp_plan as u8,
                    terminal: u8::from(terminal),
                    hand_eval: evaluate_weighted(&leaf, db, seat, &weights),
                    chance_seed,
                });
            }
            encode_secs += t_enc.elapsed().as_secs_f64();
        }
    }
    if let Some(t) = timings {
        t.setup_secs += setup_secs;
        t.resolve_secs += resolve_secs;
        t.search_secs += search_secs;
        t.encode_secs += encode_secs;
    }
    out
}

/// Wall time inside one sibling grid, split so datagen can report if anything
/// other than search + rules is expensive.
#[derive(Clone, Debug, Default)]
pub struct SibGridTimings {
    pub resolve_secs: f64,
    pub search_secs: f64,
    pub encode_secs: f64,
    pub setup_secs: f64,
}

impl SibGridTimings {
    pub fn add(&mut self, other: &Self) {
        self.resolve_secs += other.resolve_secs;
        self.search_secs += other.search_secs;
        self.encode_secs += other.encode_secs;
        self.setup_secs += other.setup_secs;
    }

    pub fn total_secs(&self) -> f64 {
        self.resolve_secs + self.search_secs + self.encode_secs + self.setup_secs
    }
}

/// Seeds for the two leaf-search policies of one grid. Independent of chance.
pub fn search_seeds(sib_rng: &mut Rng) -> [u64; 2] {
    [
        sib_rng.next_u64() ^ SEARCH_STREAM,
        sib_rng.next_u64() ^ SEARCH_STREAM.rotate_left(17),
    ]
}

/// Fisher–Yates using [`Rng::below`].
pub fn shuffle<T>(xs: &mut [T], rng: &mut Rng) {
    let n = xs.len();
    if n < 2 {
        return;
    }
    for i in 0..n - 1 {
        let j = i + rng.below(n - i);
        xs.swap(i, j);
    }
}

/// Redraw unrevealed locations, shuffle both remaining decks, reseed chance.
/// Shared `rng` start ⇒ siblings share the shuffle / location draws as far as
/// their remaining pools match.
pub fn resample_playout(st: &State, db: &CardDb, loc_pool: &[LocId], rng: &mut Rng) -> State {
    let mut out = crate::bot::determinize::resample_chance(st, db, loc_pool, rng);
    for p in 0..2 {
        crate::game::shuffle_deck_keeping_mark(&mut out, p, rng);
    }
    out
}

/// Two-way ANOVA residual variance without interaction.
/// `y` is sibling-major, length `s * k` (`y[i * k + j]`).
/// Returns `SS_res / ((S-1)(K-1))`.
pub fn two_way_resid_var(y: &[f64], s: usize, k: usize) -> f64 {
    assert_eq!(y.len(), s * k);
    if s < 2 || k < 2 {
        return 0.0;
    }
    let n = (s * k) as f64;
    let mut row = vec![0.0f64; s];
    let mut col = vec![0.0f64; k];
    let mut grand = 0.0;
    for i in 0..s {
        for j in 0..k {
            let v = y[i * k + j];
            row[i] += v;
            col[j] += v;
            grand += v;
        }
    }
    for r in &mut row {
        *r /= k as f64;
    }
    for c in &mut col {
        *c /= s as f64;
    }
    grand /= n;
    let mut ss = 0.0;
    for i in 0..s {
        for j in 0..k {
            let fitted = row[i] + col[j] - grand;
            let e = y[i * k + j] - fitted;
            ss += e * e;
        }
    }
    let df = ((s - 1) * (k - 1)) as f64;
    ss / df
}

/// Sample variance of `x` (divide by `n-1`). `n < 2` → 0.
pub fn sample_var(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let mean = x.iter().sum::<f64>() / n as f64;
    let mut ss = 0.0;
    for v in x {
        let d = *v - mean;
        ss += d * d;
    }
    ss / (n - 1) as f64
}

pub fn sample_cov(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let mx = x.iter().sum::<f64>() / n as f64;
    let my = y.iter().sum::<f64>() / n as f64;
    let mut ss = 0.0;
    for i in 0..n {
        ss += (x[i] - mx) * (y[i] - my);
    }
    ss / (n - 1) as f64
}

/// Noise-corrected true sibling variance of one root.
///
/// `var_s(play-out mean) - resid_var / K` with two-way (no interaction) residual.
pub fn noise_corrected_true_var(y: &[f64], s: usize, k: usize) -> f64 {
    assert_eq!(y.len(), s * k);
    let mut means = vec![0.0f64; s];
    for i in 0..s {
        let mut a = 0.0;
        for j in 0..k {
            a += y[i * k + j];
        }
        means[i] = a / k as f64;
    }
    let resid = two_way_resid_var(y, s, k);
    sample_var(&means) - resid / k as f64
}

/// Pooled within-root correlation: mean covariance / sqrt(mean var_pred × true_var).
///
/// `preds[r]` and `ymeans[r]` are the sibling vectors of root `r`. `true_var[r]`
/// is already noise-corrected. Roots with `s < 2` are skipped.
pub fn pooled_within_root_corr(preds: &[Vec<f64>], ymeans: &[Vec<f64>], true_var: &[f64]) -> f64 {
    assert_eq!(preds.len(), ymeans.len());
    assert_eq!(preds.len(), true_var.len());
    let mut cov_sum = 0.0;
    let mut vp_sum = 0.0;
    let mut vt_sum = 0.0;
    let mut n = 0.0;
    for r in 0..preds.len() {
        if preds[r].len() < 2 || preds[r].len() != ymeans[r].len() {
            continue;
        }
        cov_sum += sample_cov(&preds[r], &ymeans[r]);
        vp_sum += sample_var(&preds[r]);
        vt_sum += true_var[r];
        n += 1.0;
    }
    if n == 0.0 {
        return f64::NAN;
    }
    let cov = cov_sum / n;
    let vp = vp_sum / n;
    let vt = vt_sum / n;
    if vp <= 0.0 || vt <= 0.0 {
        return f64::NAN;
    }
    cov / (vp * vt).sqrt()
}

/// OLS slope of `y` on `x` (sample), pooled as mean of per-root slopes.
pub fn pooled_slope(preds: &[Vec<f64>], ymeans: &[Vec<f64>]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    let mut n = 0.0;
    for r in 0..preds.len() {
        if preds[r].len() < 2 || preds[r].len() != ymeans[r].len() {
            continue;
        }
        let vp = sample_var(&preds[r]);
        if vp <= 0.0 {
            continue;
        }
        num += sample_cov(&preds[r], &ymeans[r]);
        den += vp;
        n += 1.0;
    }
    if n == 0.0 || den == 0.0 {
        return f64::NAN;
    }
    // mean cov / mean var, not mean of ratios: stable when a root has tiny pred sd.
    (num / n) / (den / n)
}

pub fn mean_sd(xs: &[f64]) -> f64 {
    sample_var(xs).sqrt()
}

/// RMSE between per-root mean prediction and per-root mean target.
pub fn rmse_root_mean(preds: &[Vec<f64>], ymeans: &[Vec<f64>]) -> f64 {
    let mut ss = 0.0;
    let mut n = 0.0;
    for r in 0..preds.len() {
        if preds[r].is_empty() || preds[r].len() != ymeans[r].len() {
            continue;
        }
        let mp = preds[r].iter().sum::<f64>() / preds[r].len() as f64;
        let my = ymeans[r].iter().sum::<f64>() / ymeans[r].len() as f64;
        let d = mp - my;
        ss += d * d;
        n += 1.0;
    }
    if n == 0.0 {
        return f64::NAN;
    }
    (ss / n).sqrt()
}

/// Percentile of a sorted slice. `p` in `[0, 1]`.
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let x = p.clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = x.floor() as usize;
    let hi = x.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let t = x - lo as f64;
        sorted[lo] * (1.0 - t) + sorted[hi] * t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_siblings_accepts_g_and_gxg() {
        assert_eq!(parse_siblings_spec("3").unwrap(), (3, 3));
        assert_eq!(parse_siblings_spec("3x3").unwrap(), (3, 3));
        assert_eq!(parse_siblings_spec("4x5").unwrap(), (4, 5));
        assert!(parse_siblings_spec("1x3").is_err());
        assert!(parse_siblings_spec("nope").is_err());
    }

    #[test]
    fn pick_plans_keeps_played_and_skips_single() {
        use crate::plan::Play;
        let played: Plan = vec![Play::Move {
            unit: 1,
            l: 0,
            s: 0,
        }];
        let only = vec![played.clone()];
        let mut rng = Rng::new(1);
        assert!(pick_sibling_plans(&played, &only, 3, &mut rng).is_none());
        let a = vec![Play::Move {
            unit: 2,
            l: 0,
            s: 1,
        }];
        let b = vec![Play::Move {
            unit: 3,
            l: 1,
            s: 0,
        }];
        let mix = vec![played.clone(), a.clone(), b.clone(), a.clone()];
        let got = pick_sibling_plans(&played, &mix, 3, &mut rng).unwrap();
        assert_eq!(got[0], played);
        assert_eq!(got.len(), 3);
        assert!(got[1] == a || got[1] == b);
        assert!(got[2] == a || got[2] == b);
        assert_ne!(got[1], got[2]);
    }

    #[test]
    fn two_way_resid_known_additive() {
        // y_ij = i + 10*j, no noise ⇒ residual 0.
        let s = 3;
        let k = 4;
        let mut y = Vec::new();
        for i in 0..s {
            for j in 0..k {
                y.push(i as f64 + 10.0 * j as f64);
            }
        }
        let r = two_way_resid_var(&y, s, k);
        assert!(r.abs() < 1e-12, "{r}");
    }

    #[test]
    fn noise_corrected_var_recovers_true_on_gaussian() {
        // Known true sibling values, plus i.i.d. play-out noise and a play-out
        // main effect. The correction should recover Var(true) ≈ 1.
        let mut rng = Rng::new(42);
        let roots = 400usize;
        let s = 5usize;
        let k = 24usize;
        let mut acc = 0.0;
        for _ in 0..roots {
            let mut tru = vec![0.0f64; s];
            for t in &mut tru {
                // Box-Muller via two uniforms from u64.
                let u1 = (rng.next_u64() as f64 + 0.5) / 2.0f64.powi(64);
                let u2 = (rng.next_u64() as f64 + 0.5) / 2.0f64.powi(64);
                *t = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            }
            let mut beta = vec![0.0f64; k];
            for b in &mut beta {
                let u1 = (rng.next_u64() as f64 + 0.5) / 2.0f64.powi(64);
                let u2 = (rng.next_u64() as f64 + 0.5) / 2.0f64.powi(64);
                *b = 0.3 * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            }
            let mut y = vec![0.0f64; s * k];
            for i in 0..s {
                for j in 0..k {
                    let u1 = (rng.next_u64() as f64 + 0.5) / 2.0f64.powi(64);
                    let u2 = (rng.next_u64() as f64 + 0.5) / 2.0f64.powi(64);
                    let e = 0.5 * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                    y[i * k + j] = tru[i] + beta[j] + e;
                }
            }
            acc += noise_corrected_true_var(&y, s, k);
        }
        let got = acc / roots as f64;
        assert!(
            (got - 1.0).abs() < 0.15,
            "recovered true var {got}, want ~1"
        );
    }

    #[test]
    fn pooled_corr_known_answer() {
        // pred = true (corr 1), y = true + noise. Noise-corrected corr → 1.
        let mut rng = Rng::new(7);
        let roots = 80usize;
        let s = 8usize;
        let k = 40usize;
        let mut preds = Vec::new();
        let mut ymeans = Vec::new();
        let mut tvars = Vec::new();
        for _ in 0..roots {
            let mut tru = vec![0.0f64; s];
            for t in &mut tru {
                let u1 = (rng.next_u64() as f64 + 0.5) / 2.0f64.powi(64);
                let u2 = (rng.next_u64() as f64 + 0.5) / 2.0f64.powi(64);
                *t = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            }
            let mut y = vec![0.0f64; s * k];
            for i in 0..s {
                for j in 0..k {
                    let u1 = (rng.next_u64() as f64 + 0.5) / 2.0f64.powi(64);
                    let u2 = (rng.next_u64() as f64 + 0.5) / 2.0f64.powi(64);
                    let e = 0.8 * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                    y[i * k + j] = tru[i] + e;
                }
            }
            let mut ym = vec![0.0f64; s];
            for i in 0..s {
                ym[i] = y[i * k..(i + 1) * k].iter().sum::<f64>() / k as f64;
            }
            tvars.push(noise_corrected_true_var(&y, s, k));
            preds.push(tru);
            ymeans.push(ym);
        }
        let c = pooled_within_root_corr(&preds, &ymeans, &tvars);
        assert!(c > 0.95, "corr {c} want ~1");
        assert!(c <= 1.02, "corr {c} exploded");
    }
}
