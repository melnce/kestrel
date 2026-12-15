//! Pair scores, Elo conversion, and GSPRT log-likelihood for `matchup`.

/// Deal RNG seed for game `g`. Pairing on: games `2k` and `2k+1` share `base + k`.
pub fn deal_seed(base: u64, g: u64, pairing: bool) -> u64 {
    if pairing {
        base.wrapping_add(g >> 1)
    } else {
        base.wrapping_add(g)
    }
}

/// 0 A win, 1 B win, 2 draw, 3 capped → A's game score (capped counts as 0.5).
pub fn game_score(kind: u8) -> f64 {
    match kind {
        0 => 1.0,
        1 => 0.0,
        _ => 0.5,
    }
}

/// Mean of A's scores in a seat-swapped pair.
pub fn pair_score(kind_even: u8, kind_odd: u8) -> f64 {
    (game_score(kind_even) + game_score(kind_odd)) / 2.0
}

/// Expected score for an Elo difference (`s = 1 / (1 + 10^(-elo/400))`).
pub fn expected_score(elo: f64) -> f64 {
    1.0 / (1.0 + 10.0_f64.powf(-elo / 400.0))
}

/// Elo difference implied by expected score `s`.
pub fn elo_from_score(s: f64) -> f64 {
    const EPS: f64 = 1e-12;
    if !(s.is_finite()) {
        return f64::NAN;
    }
    if s <= EPS {
        return f64::NEG_INFINITY;
    }
    if s >= 1.0 - EPS {
        return f64::INFINITY;
    }
    400.0 * (s / (1.0 - s)).log10()
}

/// Sample mean and unbiased variance. Variance is 0 for `n < 2`.
pub fn mean_var(xs: &[f64]) -> (f64, f64) {
    let n = xs.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mean = xs.iter().copied().sum::<f64>() / n as f64;
    if n < 2 {
        return (mean, 0.0);
    }
    let var = xs
        .iter()
        .map(|x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1) as f64;
    (mean, var)
}

/// Normal 95% CI on the mean: `mean ± z * sqrt(var / n)`.
pub fn mean_ci(mean: f64, var: f64, n: usize, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    if n == 1 || !(var > 0.0) {
        return (mean, mean);
    }
    let se = (var / n as f64).sqrt();
    (mean - z * se, mean + z * se)
}

/// Pearson correlation of two equal-length samples. `NaN` if undefined.
pub fn pearson_rho(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let n = x.len();
    if n < 2 {
        return f64::NAN;
    }
    let (mx, vx) = mean_var(x);
    let (my, vy) = mean_var(y);
    if !(vx > 0.0) || !(vy > 0.0) {
        return f64::NAN;
    }
    let cov = x
        .iter()
        .zip(y)
        .map(|(a, b)| (a - mx) * (b - my))
        .sum::<f64>()
        / (n - 1) as f64;
    cov / (vx.sqrt() * vy.sqrt())
}

/// Fishtest pentanomial-GSPRT LLR on a pair-score mean.
///
/// `LLR ≈ n·(s1 − s0)·(2x̄ − s0 − s1) / (2σ²)` with `σ²` the sample variance
/// of the pair scores. A floor of `1e-12` avoids division by zero.
pub fn sprt_llr(mean: f64, var: f64, n: usize, s0: f64, s1: f64) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let v = if var > 0.0 { var } else { 1e-12 };
    let nn = n as f64;
    nn * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * v)
}

/// Sequential bounds `ln(β/(1-α))` (accept H0) and `ln((1-β)/α)` (accept H1).
pub fn sprt_bounds(alpha: f64, beta: f64) -> (f64, f64) {
    ((beta / (1.0 - alpha)).ln(), ((1.0 - beta) / alpha).ln())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SprtVerdict {
    AcceptH0,
    AcceptH1,
    Inconclusive,
}

impl SprtVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AcceptH0 => "accept H0",
            Self::AcceptH1 => "accept H1",
            Self::Inconclusive => "inconclusive (max games)",
        }
    }
}

pub fn sprt_decide(llr: f64, lo: f64, hi: f64, at_cap: bool) -> Option<SprtVerdict> {
    if llr >= hi {
        Some(SprtVerdict::AcceptH1)
    } else if llr <= lo {
        Some(SprtVerdict::AcceptH0)
    } else if at_cap {
        Some(SprtVerdict::Inconclusive)
    } else {
        None
    }
}

#[derive(Clone, Debug)]
pub struct PairSummary {
    pub n: usize,
    pub mean: f64,
    pub var: f64,
    pub ci_lo: f64,
    pub ci_hi: f64,
    pub rho: f64,
    pub elo: f64,
    pub elo_lo: f64,
    pub elo_hi: f64,
}

/// Pair statistics over an even-length sequence of per-game kinds.
pub fn summarize_pairs(kinds: &[u8]) -> Option<PairSummary> {
    if kinds.len() < 2 || kinds.len() % 2 != 0 {
        return None;
    }
    let n = kinds.len() / 2;
    let mut pairs = Vec::with_capacity(n);
    let mut even = Vec::with_capacity(n);
    let mut odd = Vec::with_capacity(n);
    for i in 0..n {
        let a = game_score(kinds[2 * i]);
        let b = game_score(kinds[2 * i + 1]);
        even.push(a);
        odd.push(b);
        pairs.push((a + b) / 2.0);
    }
    let (mean, var) = mean_var(&pairs);
    let (ci_lo, ci_hi) = mean_ci(mean, var, n, 1.96);
    let rho = pearson_rho(&even, &odd);
    Some(PairSummary {
        n,
        mean,
        var,
        ci_lo,
        ci_hi,
        rho,
        elo: elo_from_score(mean),
        elo_lo: elo_from_score(ci_lo),
        elo_hi: elo_from_score(ci_hi),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deal_seed_pairing_off_is_seed_plus_g() {
        assert_eq!(deal_seed(1, 0, false), 1);
        assert_eq!(deal_seed(1, 7, false), 8);
        assert_eq!(deal_seed(10, 3, false), 13);
    }

    #[test]
    fn deal_seed_pairing_on_shares_pairs() {
        assert_eq!(deal_seed(1, 0, true), deal_seed(1, 1, true));
        assert_eq!(deal_seed(1, 2, true), deal_seed(1, 3, true));
        assert_eq!(deal_seed(1, 0, true), 1);
        assert_eq!(deal_seed(1, 2, true), 2);
        assert_ne!(deal_seed(1, 0, true), deal_seed(1, 2, true));
    }

    #[test]
    fn game_and_pair_scores() {
        assert_eq!(game_score(0), 1.0);
        assert_eq!(game_score(1), 0.0);
        assert_eq!(game_score(2), 0.5);
        assert_eq!(game_score(3), 0.5);
        assert_eq!(pair_score(0, 1), 0.5);
        assert_eq!(pair_score(0, 0), 1.0);
        assert_eq!(pair_score(3, 0), 0.75);
    }

    #[test]
    fn expected_score_elo_roundtrip() {
        assert!((expected_score(0.0) - 0.5).abs() < 1e-15);
        let s20 = expected_score(20.0);
        let want = 1.0 / (1.0 + 10.0_f64.powf(-20.0 / 400.0));
        assert!((s20 - want).abs() < 1e-15);
        assert!((elo_from_score(s20) - 20.0).abs() < 1e-9);
    }

    #[test]
    fn sprt_llr_hand_computed() {
        let s0 = expected_score(0.0);
        let s1 = expected_score(20.0);
        assert!((s0 - 0.5).abs() < 1e-15);
        let mean = 0.54;
        let var = 0.05;
        let n = 100usize;
        let got = sprt_llr(mean, var, n, s0, s1);
        let want = (n as f64) * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * var);
        assert!((got - want).abs() < 1e-12, "got {got} want {want}");
        // Independent arithmetic with the closed form for s1.
        let s1_hand = 1.0 / (1.0 + 10.0_f64.powf(-20.0 / 400.0));
        let want2 = 100.0 * (s1_hand - 0.5) * (1.08 - 0.5 - s1_hand) / 0.1;
        assert!((got - want2).abs() < 1e-12, "got {got} want2 {want2}");
        // n=100, mean=0.54, var=0.05, elo 0 vs 20.
        assert!((got - 1.473450187258071).abs() < 1e-12, "got {got}");
    }

    #[test]
    fn sprt_llr_zero_when_mean_midway() {
        let s0 = 0.5;
        let s1 = expected_score(20.0);
        let mean = 0.5 * (s0 + s1);
        let llr = sprt_llr(mean, 0.04, 200, s0, s1);
        assert!(llr.abs() < 1e-12, "llr {llr}");
    }

    #[test]
    fn sprt_llr_negative_when_mean_is_s0() {
        let s0 = expected_score(0.0);
        let s1 = expected_score(20.0);
        let llr = sprt_llr(s0, 0.06, 400, s0, s1);
        assert!(llr < 0.0, "llr {llr}");
    }

    #[test]
    fn sprt_bounds_five_percent() {
        let (lo, hi) = sprt_bounds(0.05, 0.05);
        assert!((lo + (0.95f64 / 0.05).ln()).abs() < 1e-12);
        assert!((hi - (0.95f64 / 0.05).ln()).abs() < 1e-12);
        assert!((lo + 2.944439).abs() < 1e-5);
        assert!((hi - 2.944439).abs() < 1e-5);
    }

    #[test]
    fn summarize_pairs_rho_and_mean() {
        // Two pairs: (win, loss) and (win, win) → pair scores 0.5, 1.0.
        let s = summarize_pairs(&[0, 1, 0, 0]).unwrap();
        assert_eq!(s.n, 2);
        assert!((s.mean - 0.75).abs() < 1e-12);
        assert!(s.rho.is_nan() || s.rho.abs() <= 1.0);
    }
}
