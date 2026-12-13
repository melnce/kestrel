# Bot v1 (B1): per-round matrix

Both players commit a whole round at once, so the best plan depends on the opponent's simultaneous commit. Each round is treated as a two-player matrix game with one-round lookahead.

## Algorithm

1. **Determinize** 8 worlds from `me`'s view: resample the opponent's unknown hand from the remaining-card pool (unknown hand + deck, sorted so the true split cannot leak), redraw unrevealed locations from `loc_pool` minus revealed ids (without repeats, as in `game::new_game`), reseed `st.rng`.
2. **Candidates** (up to 12): the empty plan, a greedy hill-climb (score each `legal_plays` extension by resolving against an empty opponent plan and `evaluate`), noisy-greedy at several softmax temperatures, and a few `sim::random_plan`s. Exact duplicates are dropped; at most 48 extensions are scored per step.
3. Payoff `A[i][j]` = mean over worlds of `evaluate` after resolving my candidate *i* against that world's opponent candidate *j*.
4. **Regret matching** (2000 iterations, zero-sum on `A` vs `1 − A`); sample from my average strategy (`deterministic: true` takes argmax).

`GreedyPolicy` is the greedy candidate on one world. Mulligan (matrix and greedy): send back cards costing more than 4.

## Approximations

- Opponent decklist known: remaining cards are the true hidden-hand + deck multiset (equivalent to decklist minus public zones). The split is not used.
- One-round lookahead: `resolve_round` includes combat and the next start-of-round.
- Hand-written logistic eval (`EvalWeights`); unblocked power is “no unit at the facing space (l, s)”. Defenders that intercept from another space are ignored.
- The greedy candidate scores as if the opponent passes.

## Gates (release, `--seed 1`, starter decks)

| check | result |
|---|---|
| `cargo test --release` | 23 passed (17 rules + 6 bot) |
| `matchup --a matrix --b random --games 400` | A 400 / B 0 / draws 0 / capped 0; win rate **1.0000**, 95% Wilson [0.9905, 1.0000]; matrix median **17.64 ms** / plan |
| `matchup --a greedy --b random --games 400` | A 394 / B 6; win rate **0.9850**, Wilson [0.9677, 0.9931] |
| `matchup --a matrix --b greedy --games 400` | A 292 / B 108; win rate **0.7300**, Wilson [0.6845, 0.7712] |
| matrix median ms / `plan` (one core) | 17.6 ms (limit 300) |
| `selfplay --games 2000 --seed 1` | P0 821 P1 1179, ~5400 games/s (outcomes unchanged vs main) |

## Commands

```
cargo test --release
cargo run --release --bin matchup -- --a matrix --b random --games 400 --seed 1
cargo run --release --bin matchup -- --a greedy --b random --games 400 --seed 1
cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1
cargo run --release --bin selfplay -- --games 2000 --seed 1
```
