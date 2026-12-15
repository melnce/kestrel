# B3: self-play value net

The matrix bot’s one-round lookahead scores each leaf with a hand-written logistic (`bot::eval`). This pipeline replaces that leaf with `P(me wins)` from a small net: **Rust generates games, PyTorch trains, Rust infers**. Terminal positions (`outcome`, or `destroyed >= BARRIERS_TO_LOSE`) stay exact.

## Encoding (`engine/src/bot/encode.rs`)

Layout version **1**. Perspective-masked: only what `me` can see at `Phase::Plan`. Terminal positions are not used as net inputs in the bot (they are scored exactly).

| const | value |
|---|---|
| `DENSE_LEN` | **406** |
| `IDS_LEN` | **143** |
| `N_BOARD` / `N_LOC` / `N_HAND` / `N_DECK` / `N_GY` / `N_LEG` | 18 / 3 / 10 / 30 / 40 / 2 |
| `SLOT_DENSE` / `LOC_DENSE` / `HAND_DENSE` / `GLOBAL_DENSE` | 18 / 8 / 4 / 18 |

**Ids** (u16 vocab indices, 0 = empty):

- `[0, 18)` board units, me then opponent, location-major then space
- `[18, 21)` location ids (revealed string id, or token `2` = unrevealed)
- `[21, 31)` own hand (table order, padded)
- `[31, 61)` own remaining deck, **sorted by vocab index** (multiset; order is not information)
- `[61, 101)` own graveyard, sorted
- `[101, 141)` opponent graveyard, sorted
- `[141, 143)` legendaries, me then opponent

**Dense** (f32, roughly `[0, 1]` or a small multiple):

- Board, 18 slots × 18: present, power/10, remaining/10, damage/10, doomed, muted, stun, defender, trample, first_strike, double_attack, deathtouch, shield, rebirth, movable, snipe/5, moved_this_round, temporary. Power / remaining / traits are **effective** (`game::unit_power`, `unit_remaining`, `unit_traits`).
- Locations, 3 × 8: revealed, ruined, my barrier hp/max/respawned, opp hp/max/respawned (hp scaled by 40).
- Own hand, 10 × 4: present, effective cost/10, cost_delta/5, temporary.
- Globals, 18, **me then opponent**: round/20, priority==me, mana/10, max_mana/10, bonus_next_round/5, hand sizes/10, deck sizes/25, fatigue/10, destroyed/2, emblem counts/4.

**Not encoded:** opponent hand contents, opponent deck contents/order, unrevealed location ids, `st.rng`. Opponent hand **size** and deck **size** are globals.

**Vocabulary:** `""` (0), `"<unknown>"` (1), `"<unrevealed>"` (2), then every card and location **string** id in the db, sorted. A string the net has not seen maps to 1. Stored in each shard and in `net.json`.

**Seat-swap symmetry:** skipped. `State` has many player-indexed fields; a faithful swap is not a one-liner. Perspective-masking tests cover hidden opponent cards, rng, and unrevealed location ids.

## Architecture

Shared embedding dim `E` (default 16). **Separate embedding tables** for board, location, hand, own-deck bag, own-gy bag, opp-gy bag, legendaries bag.

Concatenated vector `x` (length `in_dim(E) = 35E + 406`, so **966** at `E=16`):

1. For each of 18 board slots: `emb_board[id] ∥ slot_dense` (E+18)
2. For each of 3 locations: `emb_loc[id] ∥ loc_dense` (E+8)
3. For each of 10 hand slots: `emb_hand[id] ∥ hand_dense` (E+4)
4. Four bags of dim E: sum of embeddings with **id 0 skipped** (own deck, own gy, opp gy, legendaries)
5. Global dense (18)

Then MLP: `ReLU` hidden layers (default **256, 128**) → 1 logit → **sigmoid** = `P(me wins)`. Draw labels are 0.5.

Python (`py/value_arch.py`) and Rust (`engine/src/bot/net.rs`) implement this function. At Rust load time, each embedding row is multiplied by the matching `W1` slice so eval is **row lookups + `dense × W1_dense` + the remaining layers**.

## `net.json`

```
format_version: 1
encoding: { layout_version, dense_len, ids_len, n_board, … }   # must match the compiled encoder
vocab: [string]
arch: { emb, hidden: [256, 128] }
weights:
  emb_board, emb_loc, emb_hand, emb_deck, emb_own_gy, emb_opp_gy, emb_leg   # [V, E]
  layers: [ { w: [out, in], b: [out] }, … ]   # hidden layers then a 1-unit output
meta: { training data, metrics, … }
```

`ValueNet::from_json` **refuses** a net whose `layout_version` or lengths differ from the compiled encoder.

## Commands

```
cargo test --release --workspace
cargo check -p kestrel-wasm --target wasm32-unknown-unknown

cargo run --release --bin datagen -- --games 300 --threads 4 --seed 1 --out data/smoke --worlds 4 --cands 8
python py/train_value.py --data data/smoke --out nets/smoke.json --epochs 5 --device cpu
cargo run --release --bin matchup -- --a matrix-net:nets/smoke.json --b matrix --games 50 --seed 1 --threads 1
```

`matchup` / `datagen` accept `--a`/`--b` `random|greedy|matrix|matrix-net:<path>` and `--threads N` (default: available parallelism). Games are seeded by index; outcomes are identical for any thread count.

`datagen` also: `--decks starter|random|mix` (default mix), `--deck-mix meta=W,themed=W,random=W[,starter=W]` (overrides `--decks`), `--same-category P` (default 0.8: both seats share a mix category; otherwise independent), `--deck-pool DIR` (default `decks/meta`), `--coverage FILE` (previous `report.json`; weights random/themed cards by `1/sqrt(1+seen)`), `--min-card-count N` (default 500; list cards below that many hand/board positions), `--print-tags`, `--deck-info closed|open`, `--max-rounds R`, `--worlds/--cands` (defaults 8×12). Truncated games (hit `--max-rounds` with no outcome) get label 0.5 and `truncated=1`.

`--decks mix` is still 50% both-starter / 50% both-random (legacy, byte-identical `.npy`). `--deck-mix` is the training mix: community lists, themed random, and fully random. Per game the first seat is drawn from the mix weights; with probability `--same-category` the second seat uses the same category.

`matchup --deck-pool DIR` deals both seats independently from that pool; seat-swapped pairs share the two lists (`g` and `g^1`). Closed `OppPrior.known_decks` is then the pool plus the two starter decks.

### Themed random decks

`themed_deck` tags every collectible card from the data (not a hand list): own alignment (`good`/`evil`/`neutral`); every trigger event (`reveal`, `death`, `discard`, `damaged`, `moved`, `barrierDamaged`, `entersHand`, …); every effect op (`discard`, `summon`, `draw`, `move`, `heal`, `buff`, `destroy`, …); keyword traits (`trample`, `defender`, `snipe`, …); and any alignment a selector filter refers to. `datagen --print-tags` prints tag → card-count and the payoff↔enabler table.

**Payoff** = a triggered ability *on* event X. **Enabler** = an op that *causes* X. Mapping (`EVENT_ENABLERS` in `engine/src/bot/decks.rs`):

| payoff event | enabler ops |
|---|---|
| discard, discarded, firstDiscardEachRound | discard |
| death | destroy, damage |
| deathOrDiscarded | destroy, damage, discard |
| moved | move |
| damaged, survivedDamage, barrierDamaged, damagesBarrier | damage |
| healed | heal |
| kill | destroy, damage |
| entersHand | addToHand, draw, returnToHand |
| entersPlay, filled, enterFromGraveyard | summon |
| wouldBeDrawn | draw |

`damage` counts as a death enabler because lethal damage is how most units die. Reveal / played / combat / round-start are not in this table: they are not caused by another card's op.

A themed deck: pick a random Legendary. Theme = that card's mechanic tags plus its alignment; if it has no mechanic tags, a random mechanic tag that at least 6 deck cards share. Draw 8 cards by weighted sampling without replacement (weight = `(1 + shared theme tags) / sqrt(1 + seen)` when `--coverage` is set; zero-overlap cards skipped), then 4 fillers from the rest (coverage-weighted). Then repair:

- For each payoff event in the 25-card list, require at least `max(3, payoff copies)` enabler copies (legendary = 1 copy, others = 2). Swap fillers for enablers, or drop a non-legendary payoff, until it holds (legendary-only payoffs with an empty enabler pool are left as-is).
- Mana curve on the 12: at least 4 cost ≤ 2, at most 3 cost ≥ 7, by resampling fillers. The `--deck-mix` random bucket uses the same curve (`playable_random_deck`); legacy `--decks mix` still uses unconstrained `random_legal_deck`.

Always a legal 1+12 list. The theme is stored on the shard's per-game deck object (`p0_theme` / `p1_theme`). Review origin labels: `meta:<file>`, `themed:<legendary>`, `random`, `starter:<name>`.

Shards (~200k rows) under `--out/NNNNNN/`: `dense.npy`, `ids.npy`, `game_id.npy`, `round.npy`, `seat.npy`, `label.npy`, `hand_eval.npy`, `truncated.npy`, `deck_origin.npy`, `opp_origin.npy`, `package_assembled.npy`, `shard.json`. Origin codes: 0 starter, 1 meta, 2 themed, 3 random (own seat / opponent). `package_assembled` is 1 when a themed seat has seen ≥2 theme-payoff and ≥2 theme-enabler cards in its hand, board, or graveyard at that Plan snapshot. `train_value.py` reports val logloss/AUC/Brier and a 10-bucket calibration table per own-origin, per (own, opponent) pair, and themed split by that flag.

Later generations:

```
python py/loop.py --gen K --games N --threads T
```

Gen 0 is matrix vs matrix; gen K>0 is `matrix-net:nets/gen{K-1}.json` on both seats. Trains on the last `W=3` generations. Datagen uses `--deck-mix meta=0.5,themed=0.33,random=0.17`, `--same-category 0.8`, and `--deck-pool decks/meta` unless overridden. Gen K>0 passes `--coverage data/gen{K-1}/report.json` when that file exists. Fine-tunes (`--init`) use `--finetune-lr` (default `3e-4`); gen 0 uses `--lr` (default `1e-3`). `--emb` / `--hidden` / `--weight-decay` default to `train_value.py`'s values, or to the init net when `--init` is set and they are omitted.

Gates (400 games, `--seed 1`): vs matrix and vs greedy on the starter decks (ladder-comparable), plus vs matrix on `--deck-pool`. Appends `nets/ladder.csv` including `vs_matrix_meta_wr,lo,hi`.

Windows PowerShell: see `py/README.md`.

## Candidate generation

`MatrixPolicy.value: Option<Arc<ValueNet>>` scores **payoff-matrix leaves** with the net. Greedy / noisy candidate generation still uses the hand-written eval unless `value_for_candidates` is set (default **off**). Measure before turning it on.

## Honesty

The smoke net is a plumbing check. It is **not** a strength claim. `train_value.py` runs a Rust/Python parity check (max abs diff `1e-4`; lengths must match) and perturbs the **output bias** so the fail-path does not depend on a live ReLU. `python py/train_value.py --selftest` proves both branches without cargo.

Datagen plays games in batches of 2,000 (RAM-bounded), writes shards as they fill, and prints per-batch progress. `.npy` output is independent of `--threads` and batch size for a given seed.

## Measured in this PR (smoke only)

Commands and numbers are from this workspace (`--release`, one core unless noted). The smoke net was trained on 300 games / 5 CPU epochs; **do not treat it as a strength gain**.

| check | result |
|---|---|
| `cargo test --release --workspace` | all pass; `statics_exactness` hashes unchanged |
| `cargo check -p kestrel-wasm --target wasm32-unknown-unknown` | ok |
| datagen 300 games, worlds 4 × cands 8, seed 1 | 5672 samples, 0 truncated; **1 thread 2.70 games/s, 51.1 samples/s**; **4 threads 10.32 games/s, 195.0 samples/s**; `.npy` byte-identical to each other and to the pre-batch output |
| `train_value.py --epochs 5 --device cpu` | val net logloss **0.6465** AUC **0.6766** vs hand_eval **0.4913 / 0.8254**; parity max abs diff **1.8e-7**; output-bias perturb raised the gap to **0.12** |
| `python py/train_value.py --selftest` | unperturbed diff 0; bias perturb ~0.12 |
| `matchup --a matrix-net:nets/smoke.json --b matrix --games 50 --seed 1` | A **12** / B **38**; A win rate **0.2400** Wilson [0.1430, 0.3741]; median **74.11 ms** (net) vs **47.06 ms** (matrix) |
| `--threads 1` vs `2` on 20 random vs random games | identical 12–8 |
| `ValueNet::value` (encode + folded, one core) | **~25 µs/eval**; folded `forward` **~23 µs/eval** |
