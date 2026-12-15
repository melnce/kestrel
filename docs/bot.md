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

`MatrixPolicy.deck_info` defaults to `Closed`. `OppPrior` is only consulted in Closed; `with_prior` sets known decks / weight. `matchup` flags: `--deck-info open|closed` (default `closed`), `--known-decks on|off` (default `on`, Closed only), `--deck-pool DIR` (independent uniform lists from that directory; Closed prior is the pool plus the starter decks), `--threads N` (default: available parallelism; game outcomes are identical for any `N`), `--pairing on|off` (default **on**: games `2k`/`2k+1` share a deal seed with seats swapped; `--games` is rounded up to even), `--sprt ELO0,ELO1` (GSPRT on pair scores; `--alpha`/`--beta` default 0.05, `--max-games` 3000, `--chunk` 100 pairs), `--results-csv PATH`, `--a`/`--b` `random|greedy|matrix|matrix-net:<path>[@k=v,…]`. `--pairing off` restores deal seed `seed + g` (pre-pairing behaviour). Policy RNG seeds are unchanged. When `MatrixPolicy.value` is set (`matrix-net:`), non-terminal payoff-matrix leaves use the net; terminals stay exact. Candidate generation still uses the hand-written eval unless `value_for_candidates` is on. WASM: `Game.setDeckInfo("open"|"closed")` / `deckInfo()`; vs-bot stays Closed unless the UI sets Open. Self-play with `--deck-mix` fills `known_decks` from the meta pool plus starters. Self-play value-net pipeline: [value-net.md](value-net.md). Elo ladder over CSV rows: `python py/elo.py nets/results.csv` (anchors `matrix` at 0).

## Approximations

- One-round lookahead: `resolve_round` includes combat and the next start-of-round.
- Hand-written logistic eval (`EvalWeights`); unblocked power is “no unit at the facing space (l, s)”. Defenders that intercept from another space are ignored.
- The greedy candidate scores as if the opponent passes.
- Closed sampling does not track cards that left unseen (hand-limit overflow, bounced to hand).

## Gates (release, `--seed 1`, starter decks)

Paired deals are the default (`--pairing on`). Unpaired numbers below are historical (`--pairing off` / pre-pairing `seed + g`).

| check | result |
|---|---|
| `cargo test --release --workspace` | all pass |
| `matchup --a matrix --b greedy --games 400 --seed 1` (paired default, closed) | A 280 / B 119 / draws 1; win rate **0.7000**, Wilson [0.6534, 0.7428]; **200 pairs** score **0.7013** 95% [0.6614, 0.7411]; **rho −0.149**; Elo 148.2 [116.3, 182.7] |
| `matchup --a matrix --b greedy --games 400 --seed 1 --deck-info open --pairing off` | A 288 / B 112; win rate **0.7200**, Wilson [0.6741, 0.7617]; matrix median **45.33 ms** |
| `matchup --a matrix --b greedy --games 400 --seed 1 --deck-info closed --known-decks on --pairing off` | A 284 / B 116; win rate **0.7100**, Wilson [0.6637, 0.7523]; matrix median **48.22 ms** |
| `matchup --a matrix --b greedy --games 400 --seed 1 --deck-info closed --known-decks off --pairing off` | A 287 / B 112 / draws 1; win rate **0.7175**, Wilson [0.6715, 0.7594]; matrix median **49.36 ms** |
| `matchup --a matrix --b random --games 400 --seed 1 --pairing off` | A 399 / B 1; win rate **0.9975**, Wilson [0.9860, 0.9996]; matrix median **46.76 ms** |
| matrix median ms / `plan` (one core) | 45–49 ms (limit 300) |
| `cargo check -p kestrel-wasm --target wasm32-unknown-unknown` | ok |

B1 with the true remaining decklist (Open, both bots) was matrix vs greedy **73%**. Closed vs greedy is ~71% here; greedy uses the same `DeckInfo`, so this is not “matrix cheated vs honest greedy”. A drop vs a greedy that still saw the true list would be a different comparison.

### How many games?

80% power, two-sided 5%, unpaired Bernoulli. Pairing multiplies the games needed by about `1+ρ` (SE of the pair-score mean vs the unpaired mean). Measured **ρ = −0.149** on matrix vs greedy, 400 games, `--seed 1` (closed, default pairing) — a ~14% cut, not the 30–50% that ρ ≈ −0.3 to −0.5 would give. Measure rho; do not assume it.

| edge | unpaired games | with pairing (ρ = −0.149) |
|---|---|---|
| 3 points | ~2,200 | ~1,870 |
| 5 points | ~790 | ~670 |
| 10 points | ~200 | ~170 |

`matchup --sprt 0,20` stops when the pair-score GSPRT crosses `ln(β/(1−α))` / `ln((1−β)/α)` (about ±2.94 at the default 5%). Use `--results-csv` and `python py/elo.py` for a multi-player ladder.

## Commands

```
cargo test --release --workspace
cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1
cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1 --pairing off
cargo run --release --bin matchup -- --a matrix --b greedy --sprt 0,20 --seed 5
cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1 --results-csv nets/results.csv
python py/elo.py nets/results.csv
cargo check -p kestrel-wasm --target wasm32-unknown-unknown
```
