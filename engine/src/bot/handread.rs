//! Throwaway test of hand reading (not for merge): which unknown cards did the
//! opponent hold through the last planning phase, given leftover mana.
use crate::bot::hidden::unknown_hand_card;
use crate::rng::Rng;
use crate::state::State;
use std::cell::RefCell;
use std::sync::OnceLock;

#[derive(Default, Clone)]
pub struct Seen {
    pub round: u32,
    /// (mana at start, mana left) of every past planning phase.
    pub hist: Vec<(i32, i32)>,
    /// Hand uids that stayed in hand in the last planning phase.
    pub held: Vec<u32>,
    /// Per card id: castability flags and cost in the last planning phase.
    pub card: Vec<(u8, i32)>,
}
thread_local! { pub static SEEN: RefCell<[Vec<Seen>; 2]> = const { RefCell::new([Vec::new(), Vec::new()]) }; }

struct M { e: Vec<Vec<f32>>, w1: Vec<Vec<f32>>, b1: Vec<f32>, w2: Vec<f32>, b2: f32 }
fn model() -> &'static M {
    static X: OnceLock<M> = OnceLock::new();
    X.get_or_init(|| {
        let p = std::env::var("HANDMODEL").unwrap_or("/tmp/hand1.json".into());
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let m = |k: &str| -> Vec<Vec<f32>> { serde_json::from_value(v[k].clone()).unwrap() };
        let b = |k: &str| -> Vec<f32> { serde_json::from_value(v[k].clone()).unwrap() };
        M { e: m("e.weight"), w1: m("f.0.weight"), b1: b("f.0.bias"), w2: m("f.2.weight").remove(0), b2: b("f.2.bias")[0] }
    })
}
pub fn score(id: u16, s: &Seen) -> f32 {
    let (fl, cost) = s.card.get(id as usize).copied().unwrap_or((0, 3));
    let (m0, m1) = *s.hist.last().unwrap();
    let past = &s.hist[..s.hist.len() - 1];
    let b = |x: bool| x as u8 as f32;
    let c = cost as f32;
    let f = [b(fl == 0), b(fl == 1), b(fl >= 2), c.min(8.0) / 8.0, (m0 as f32 - c) / 8.0,
        if m1 > 0 { (m1 as f32 - c) / 8.0 } else { 0.0 },
        past.iter().filter(|h| h.1 >= cost).count() as f32 / 4.0, past.iter().filter(|h| h.0 >= cost).count() as f32 / 4.0,
        s.round as f32 / 8.0, b(cost <= 1), b(cost == 2), b(cost == 3), b(cost == 4), b(cost >= 5), b(m1 >= cost), b(m1 >= 2)];
    let m = model();
    let e = &m.e[id as usize];
    let mut z = m.b2;
    for (k, w) in m.w1.iter().enumerate() {
        let mut a = m.b1[k];
        for i in 0..16 { a += w[i] * f[i]; }
        for i in 0..8 { a += w[16 + i] * e[i]; }
        z += m.w2[k] * a.max(0.0);
    }
    z
}
pub fn resplit(w: &mut State, st: &State, opp: usize, rng: &mut Rng) {
    SEEN.with(|s| {
        let all = s.borrow();
        let Some(s) = all[opp].iter().rev().find(|s| s.round + 1 == st.round) else { return };
        let unk: Vec<usize> = (0..st.players[opp].hand.len()).filter(|&i| unknown_hand_card(st, opp, &st.players[opp].hand[i])).collect();
        let (held, fresh): (Vec<usize>, Vec<usize>) = unk.iter().partition(|&&i| s.held.contains(&st.players[opp].hand[i].uid));
        let mut pool: Vec<u16> = unk.iter().map(|&i| w.players[opp].hand[i].card).chain(w.players[opp].deck.iter().copied()).collect();
        let n = held.len();
        if n == 0 || pool.len() <= n { return; }
        for a in (1..pool.len()).rev() { let b = rng.below(a + 1); pool.swap(a, b); }
        let p: Vec<f64> = pool.iter().map(|&c| (score(c, s) as f64).clamp(-8.0, 8.0).exp()).collect();
        let l = pool.len();
        // e[j][k]: elementary symmetric sums of the suffix j..
        let mut e = vec![vec![0.0f64; n + 1]; l + 1];
        e[l][0] = 1.0;
        for j in (0..l).rev() { for k in 0..=n { e[j][k] = e[j + 1][k] + if k > 0 { p[j] * e[j + 1][k - 1] } else { 0.0 }; } }
        let (mut inn, mut out) = (Vec::new(), Vec::new());
        let mut k = n;
        for j in 0..l {
            let q = if k == 0 { 0.0 } else { p[j] * e[j + 1][k - 1] / e[j][k] };
            let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            if u < q { inn.push(pool[j]); k -= 1; } else { out.push(pool[j]); }
        }
        if inn.len() != n || out.len() < fresh.len() { return; }
        for a in (1..inn.len()).rev() { let b = rng.below(a + 1); inn.swap(a, b); }
        for (x, &i) in held.iter().enumerate() { w.players[opp].hand[i].card = inn[x]; }
        for &i in &fresh { w.players[opp].hand[i].card = out.pop().unwrap(); }
        w.players[opp].deck = out;
    })
}

/// Diagnosis: sampled unknown hand cards that match the true ones (as multisets), and their number.
pub fn hits(w: &State, st: &State, opp: usize) -> (usize, usize) {
    let unk: Vec<usize> = (0..st.players[opp].hand.len()).filter(|&i| unknown_hand_card(st, opp, &st.players[opp].hand[i])).collect();
    let mut t: Vec<u16> = unk.iter().map(|&i| st.players[opp].hand[i].card).collect();
    let mut n = 0;
    for &i in &unk { if let Some(k) = t.iter().position(|&c| c == w.players[opp].hand[i].card) { t.swap_remove(k); n += 1; } }
    (n, unk.len())
}
