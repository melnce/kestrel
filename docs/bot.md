# Bot v1 (B1): per-round matrix

Both players commit a whole round at once, so the best plan depends on the opponent's simultaneous commit. Each round is treated as a two-player matrix game with one-round lookahead.

## Algorithm

1. **Determinize** 8 worlds from `me`'s view: resample the opponent's unknown hand according to `DeckInfo` (see below), redraw unrevealed locations from `loc_pool` minus revealed ids (without repeats, as in `game::new_game`), reseed `st.rng`.
2. **Candidates** (up to 12): the empty plan, a greedy hill-climb (score each `legal_plays` extension by resolving against an empty opponent plan and `evaluate`), noisy-greedy at several softmax temperatures, and a few `sim::random_plan`s. Exact duplicates are dropped; at most 48 extensions are scored per step. **Our** candidates then drop a spell when the rest of the plan is legal and scores at least as well vs an empty opponent plan (`prune_plan`, last to first) and are deduped again; opponent columns stay unpruned. Own-side targets stay legal; evaluation decides whether they survive. Dropping units the same way collapsed the matrix toward pass-like plans.
3. Payoff `A[i][j]` = mean over worlds of `evaluate` after resolving my candidate *i* against that world's opponent candidate *j*. Rows within 1e-4 everywhere keep only the shorter plan (then lower mana).
4. **Regret matching** (2000 iterations, zero-sum on `A` vs `1 − A`); sample from my average strategy (`deterministic: true` takes argmax). The chosen plan is pruned once more against the mean matrix-row payoff.

**Defaults are the historical pooled solver.** New behaviour is opt-in via `matrix@key=val` (see below). `solve=world` keeps `a[w][i][j]` per world and gives the opponent its own mix `q_w` (this is a one-round Bayesian game: they know their hand). `oracle=K` is a double oracle: after the first solve, hill-climb best responses against the current mix (top `oracle_support` replies, `oracle_worlds` of the worlds) and add them if they improve value by more than 1e-3, up to `K` rounds. `rm_plus=1` is regret-matching+; `purify=X` plays the top row when its weight is at least `X`.

`GreedyPolicy` is the greedy candidate on one world. It does not inspect hidden opponent cards itself; it calls `determinize` then `greedy_plan`. Mulligan (matrix and greedy): send back cards costing more than 4.

## Policy spec syntax

`--a` / `--b` accept `random`, `greedy`, `matrix`, `matrix-net:<path>`, and an optional `@key=val,key=val` suffix on the matrix forms. Unknown keys are an error. `Display` round-trips. Keys:

| key | default | meaning |
|---|---|---|
| `solve` | `pooled` | `pooled` (today) or `world` (per-world opponent mix) |
| `oracle` | `0` | double-oracle iterations |
| `oracle_worlds` | `4` | worlds used when scoring oracle best responses |
| `oracle_support` | `4` | top mix atoms (renormalised) the oracle scores against |
| `rm_plus` | `0` | `1` = regret-matching+ (clip regrets, linear averaging) |
| `purify` | unset | if the top row weight ≥ this, play it; else sample |
| `worlds` | CLI / 8 | override world count |
| `cands` | CLI / 12 | override candidate count |

Examples: `matrix@solve=world`, `matrix@oracle=2`, `matrix@solve=world,oracle=2,rm_plus=1`, `matrix-net:nets/a.json@solve=world`. Set `KESTREL_MATRIX_LOG=1` to log per decision: matrix size, oracle iterations used, game value before/after oracle, ms.

## Deck information (`DeckInfo`)

Both modes are supported; Origins tournament decklist rules are not yet known.

- **`Closed` (default, ladder / sandbox vs-bot):** only both Legendaries and public seen cards (board units and graveyard, non-token, non-Legendary, capped at 2 copies each) are known. The rest of the opponent's unknown hand and deck is sampled from `OppPrior`: with probability `known_deck_weight` (0.5 from `from_db`) a matching known full decklist, otherwise a uniform 12-card set from the collectible pool. Remaining cards are 2× each of those 12 plus the Legendary once, minus seen copies. The true remaining multiset is not used — only its **size**.
- **`Open`:** the previous behaviour: the opponent's remaining cards (unknown hand + deck) are treated as known. The split is resampled from the sorted pool so the true split cannot leak.

`MatrixPolicy.deck_info` defaults to `Closed`. `OppPrior` is only consulted in Closed; `with_prior` sets known decks / weight. `matchup` flags: `--deck-info open|closed` (default `closed`), `--known-decks on|off` (default `on`, Closed only), `--deck-pool DIR` (independent uniform lists from that directory; Closed prior is the pool plus the starter decks), `--threads N` (default: available parallelism; game outcomes are identical for any `N`), `--a`/`--b` `random|greedy|matrix|matrix-net:<path>[@k=v,…]`. When `MatrixPolicy.value` is set (`matrix-net:`), non-terminal payoff-matrix leaves use the net; terminals stay exact. Candidate generation still uses the hand-written eval unless `value_for_candidates` is on. WASM: `Game.setDeckInfo("open"|"closed")` / `deckInfo()`; vs-bot stays Closed unless the UI sets Open. Self-play with `--deck-mix` fills `known_decks` from the meta pool plus starters. Self-play value-net pipeline: [value-net.md](value-net.md).

## Approximations

- One-round lookahead: `resolve_round` includes combat and the next start-of-round.
- Hand-written logistic eval (`EvalWeights`); unblocked power is “no unit at the facing space (l, s)”. Defenders that intercept from another space are ignored.
- The greedy candidate scores as if the opponent passes.
- Closed sampling does not track cards that left unseen (hand-limit overflow, bounced to hand).

## Gates (release, `--seed 1`, starter decks)

| check | result |
|---|---|
| `cargo test --release --workspace` | all pass |
| `matchup --a matrix --b greedy --games 400 --seed 1 --deck-info open` | A 288 / B 112; win rate **0.7200**, Wilson [0.6741, 0.7617]; matrix median **45.33 ms** |
| `matchup --a matrix --b greedy --games 400 --seed 1 --deck-info closed --known-decks on` | A 284 / B 116; win rate **0.7100**, Wilson [0.6637, 0.7523]; matrix median **48.22 ms** |
| `matchup --a matrix --b greedy --games 400 --seed 1 --deck-info closed --known-decks off` | A 287 / B 112 / draws 1; win rate **0.7175**, Wilson [0.6715, 0.7594]; matrix median **49.36 ms** |
| `matchup --a matrix --b random --games 400 --seed 1` | A 399 / B 1; win rate **0.9975**, Wilson [0.9860, 0.9996]; matrix median **46.76 ms** |
| matrix median ms / `plan` (one core) | 45–49 ms (limit 300) |
| `cargo check -p kestrel-wasm --target wasm32-unknown-unknown` | ok |

B1 with the true remaining decklist (Open, both bots) was matrix vs greedy **73%**. Closed vs greedy is ~71% here; greedy uses the same `DeckInfo`, so this is not “matrix cheated vs honest greedy”. A drop vs a greedy that still saw the true list would be a different comparison.

## Opt-in solver vs plain `matrix`

`origin/main` has no paired `--sprt` matchup yet, so these are 1000-game unpaired matchups (Wilson CI ≈ ±3 points). Seed **1** (tuning smokes used seed 99). Closed, `--known-decks on`, `--deck-pool decks/meta` (159 lists; starters stay in the Closed prior). `--threads 4`. Default `matrix` is unchanged: 40 games vs greedy `--threads 1 --seed 1` is still A 31 / B 9.

| A vs `matrix` | A wins | win rate | 95% Wilson | A median / p95 ms | B (`matrix`) median / p95 ms |
|---|---|---|---|---|---|
| `matrix@solve=world` | 483 / 517 | **0.4830** | [0.4522, 0.5140] | 52.32 / 113.87 | 46.50 / 105.48 |
| `matrix@oracle=2` | 535 / 464 / 1 draw | **0.5350** | [0.5040, 0.5657] | 68.62 / 181.43 | 45.99 / 106.61 |
| `matrix@solve=world,oracle=2` | 508 / 492 | **0.5080** | [0.4770, 0.5389] | 126.80 / 325.33 | 47.30 / 107.58 |
| `matrix@solve=world,oracle=2,rm_plus=1` | 522 / 478 | **0.5220** | [0.4910, 0.5528] | 123.81 / 315.71 | 46.72 / 105.11 |
| `matrix@solve=world,purify=0.6` | 493 / 507 | **0.4930** | [0.4621, 0.5240] | 51.81 / 110.60 | 46.32 / 105.28 |

Honest read: **pooled double oracle (`oracle=2`) is the only variant whose Wilson interval is above 50%**. Per-world solve alone does not beat today’s pooled matrix (slightly worse, interval includes 50%). Combining `solve=world` with the oracle is a coin flip. `rm_plus` on that combo is +2.2 points vs matrix but still includes 50%. Speed: every median is well under the 300 ms/decision budget; `oracle=2` is the best strength/ms trade (median 69 ms). `KESTREL_MATRIX_LOG=1` logs per decision: rows, cols, oracle iterations used, value before→after, ms.

## Commands

```
cargo test --release --workspace
cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1 --deck-info open
cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1 --deck-info closed --known-decks on
cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1 --deck-info closed --known-decks off
cargo run --release --bin matchup -- --a matrix --b random --games 400 --seed 1
cargo check -p kestrel-wasm --target wasm32-unknown-unknown
```
