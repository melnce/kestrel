# Bot v1 (B1): per-round matrix

Both players commit a whole round at once, so the best plan depends on the opponent's simultaneous commit. Each round is treated as a two-player matrix game with one-round lookahead.

## Algorithm

1. **Determinize** 8 worlds from `me`'s view: resample the opponent's unknown hand according to `DeckInfo` (see below), redraw unrevealed locations from `loc_pool` minus revealed ids (without repeats, as in `game::new_game`), reseed `st.rng`.
2. **Candidates** (up to 12): the empty plan, a greedy hill-climb (score each `legal_plays` extension by resolving against an empty opponent plan and `evaluate`), noisy-greedy at several softmax temperatures, then (if `anchors=K`) up to K greedy climbs each starting from a different legal first play ranked by `rank_anchors` (policy-net logits when `pnet=` is set, else `score_vs_pass` of that singleton; ties keep legal order), then (opt-in, after anchors) `vsreply=K` climbs scored vs the opponent's greedy plan, `holds=K` climbs that exclude the greedy plan's first K hand cards, and `lanes=1` (one climb per location restricted to unit plays/moves there plus spells), then `sim::random_plan`s to fill. Exact duplicates are dropped; at most 48 extensions are scored per step. When the hand holds a repeat-enabler (a spell whose effect sets `repeat_next_spell`, e.g. Merlin's Prophecy), generation also injects plans that place the enabler immediately before the best other spell, and a reorder pass moves an enabler in front of a preceding spell when that scores better (`order=0` turns this off). **Our** candidates then drop a spell when the rest of the plan is legal and scores at least as well vs an empty opponent plan (`prune_plan`, last to first; same reorder first so a good pair is not stripped) and are deduped again; opponent columns stay unpruned. Own-side targets stay legal; evaluation decides whether they survive. Dropping units the same way collapsed the matrix toward pass-like plans. A lone enabler can still win (Glinda buffs on any spell); order is not forced. `anchors=0` (default) is bit-identical to the historical random fill. All of `vsreply` / `holds` / `lanes` / `cstats` default off; unset `pnet` is bit-identical to evaluator-ranked anchors. When a vs-pass score is already terminal, `sat=1` (default) lexicographically ranks plans by a reference reply of the other side so a winning spell is not pruned and climbs do not stop at pass; `sat=0` restores the historical pass-only scores.
3. Payoff `A[i][j]` = mean over worlds of `evaluate` after resolving my candidate *i* against that world's opponent candidate *j*. Rows within 1e-4 everywhere keep only the shorter plan (then lower mana).
4. **Regret matching** (2000 iterations, zero-sum on `A` vs `1 − A`); sample from my average strategy (`deterministic: true` takes argmax). The chosen plan is pruned once more against the mean matrix-row payoff (`pruneq=1` weights columns by the solved opponent mix `q` instead).

**Defaults are the historical pooled solver.** New behaviour is opt-in via `matrix@key=val` (see below). `solve=world` keeps `a[w][i][j]` per world and gives the opponent its own mix `q_w`, but a world also redraws unrevealed locations and reseeds `st.rng`, so that mix is clairvoyant. `solve=hand` is the information-set fix: sample `hands` opponent hand/decks and, for each, `chance` location/rng draws (default 4×2 = 8 worlds). The opponent has one mix per hand, averaged over that hand's chance samples; candidate columns are generated once per hand. `oracle=K` is a double oracle: after the first solve, hill-climb best responses against the current mix (top `oracle_support` replies, `oracle_worlds` of the worlds; per-hand BRs are scored over that hand's chance samples) and add them if they improve value by more than 1e-3, up to `K` rounds. `mutate=K` (pooled only) then searches the neighbourhood of the solved mix and adds up to K improving rows/columns before one re-solve. `rm_plus=1` is regret-matching+; `purify=X` plays the top row when its weight is at least `X`.

`GreedyPolicy` is the greedy candidate on one world. It does not inspect hidden opponent cards itself; it calls `determinize` then `greedy_plan`. Mulligan: greedy, and matrix with `mull=0` (default), send back cards costing more than 4. `matrix@mull=K` with a value net instead scores one representative mask per sent-back card-id multiset over K determinized worlds (opponent uses cost-over-4; cost-over-4 wins exact ties). Without a net, `mull=K` is the cost rule.

## Sandbox `strongest`

The browser sandbox lists a policy id `strongest` first and selects it by default for vs-bot (watch A also defaults to it; watch B stays `matrix`). It is not a separate algorithm: wasm builds the spec from one options constant

```
const STRONGEST_OPTS: &str = "oracle=2,worlds=8,cands=32,anchors=16,mutate=8,mull=256";
const STRONGEST_OPTS_PAR: &str = "oracle=2,worlds=16,cands=64,anchors=32,mutate=8,mull=256";
const STRONGEST_OPTS_TOP2: &str = "oracle=2,worlds=64,cands=32,anchors=16,mutate=8,mull=256,top2=5,top2w=64,top2sw=1,oppm=100";
const PAR_USES_LARGE_OPTS: bool = false;
const PAR_USES_TOP2: bool = true;
```

as `matrix@…` or, when `wasm/nets/strongest.json` is present at build time, `matrix-net:<bundled>@…`. Pair scoring (fill, oracle, mutate, prune) can run on helper workers: `H = clamp(hardwareConcurrency - 2, 0, 8)` extra wasm instances coordinated from the bot worker over a `SharedArrayBuffer` (`Atomics.wait` on the worker thread). Helpers start in parallel. Coordinator and helpers steal from the same atomic job counter (no reserved coordinator prefix). Each jobs message carries a fresh intern table for that batch (an address identifies a plan only while the batch borrows it). `PAR_USES_LARGE_OPTS` is off, so helpers still run today's candidate counts, just faster. When that flag is on, large options need parallel mode and at least `MIN_HELPERS_LARGE = 4` live helpers; otherwise today's options. `?bigsearch=1` forces `STRONGEST_OPTS_PAR` for tests even with 0 helpers. `PAR_USES_TOP2` is on: every strongest plan uses `STRONGEST_OPTS_TOP2`, including 0 helpers / no SharedArrayBuffer (then it runs inline in the bot worker). There is no helper minimum and no slow-computer fallback. Paired test of `top2=5,top2w=3` vs today's options: **538–461** over 1,000 games, about **+27 Elo** [+8.5, +45.3], ~6× the work spread over the helpers. At the live setting, `top2w=8` vs `top2w=3`: **1,983–1,815–2** over 3,800 games, about **+15 Elo** [+4, +26], ~2.35× time per move. Combo (`worlds=24,top2w=24,top2sw=1` plus the rank pair) vs previous live (sibD_big, `worlds=8,top2w=8`), both with the other live options, closed lists, `decks/meta`, 2,900 games: **1,514–1,386** with 0 draws, 1,450 pairs, pair score **0.5221** [0.5062, 0.5379], **+15.3 Elo** [+4.3, +26.4], about **2.2×** native / about **2.3×** in the browser. This branch ships `worlds=64,top2w=64,top2sw=1,oppm=100` plus **sibD_dist** (`2ca5d7b` / `nets/sibD_dist.json`). Live-setting match: sibD_dist with `worlds=64,top2w=64,oppm=100` against the previous live bot (sibD_big_rank + sibD_big_rank50, `worlds=24,top2w=24`), both with the other live options, closed lists, `decks/meta`, first 2,450 of 2,900 planned games: **1,342–1,107** with 1 draw, 1,225 pairs, pair score **0.5480** [0.5312, 0.5647], **+33.4 Elo** [+21.7, +45.2], about the same time per move (native **0.96×**, browser **0.94×** at 4 helpers). The last 450 games cannot change the verdict. The match ran on the card data before 0.9.1 (commit `4cce92b`). Browser `botPlan(strongest)` on the same 30 greedy-walk decisions, 4-core VM (`nproc=4` / `hardwareConcurrency=4`; default `H = clamp(4-2,0,8) = 2`). 6 helpers is oversubscribe on this machine (live tablet is 8 cores); measured anyway for memory. Same snapshots, this VM, `MEASURE_COMBO=1`:

| helpers | main (rank pair, 24 samples) median / mean / p95 / max ms | this branch (sibD_dist, 64 samples, `oppm=100`) median / mean / p95 / max ms |
|---|---|---|
| 0 | 29594 / 28117 / 44819 / 44931 | 26038 / 23538 / 37284 / 37700 |
| 2 | 12714 / 12339 / 20716 / 22927 | 11894 / 10825 / 17835 / 18290 |
| 4 | 9375 / 8971 / 15113 / 16284 | 8792 / 8102 / 12505 / 13902 |
| 6 | 8773 / 8517 / 14159 / 14277 | 7960 / 7518 / 11829 / 12650 |

Page load to first possible bot move (boot + first `workerPlan(strongest)` at default helpers): **9961 ms** (main, 24 samples) vs **7428 ms** (this branch). Chromium `performance.memory` with 6 helpers (page JS heap only; each helper also holds its own wasm copy and parsed net, which this API does not include): main used **42.1 MB** / total 42.1 MB; this branch used **23.1 MB** / total 26.0 MB. `performance.measureUserAgentSpecificMemory` is not available in this Playwright Chromium. The 64-sample path peaked at 65,536 pair jobs, 2,122 interned plans, 476,286-byte worlds blob, 1,000 leaf jobs, 64 OM jobs, and 808-byte prediction slots (limit 32,768); nothing overflowed. Previous sibD_big `top2w=8` table: 0/2/4/6 helpers 11653/5676/3929/3709 ms median on an earlier run.

`?top2=1` forces top2 for tests. `?top2=0` turns top2 off completely. `?oppm=P` (0 to 100) replaces `oppm=` in the live strongest options (or appends if missing); `?oppm=0` drops `oppm=` so the string plays without opponent-view mix. Coach and mulligan stay on today's options (`STRONGEST_OPTS`). Watch A defaults to `strongest` and uses the same worker pool (never the page thread). Batches of ≤24 pairs stay on the coordinator (no messages). Opponent-view predictions (`oppm>0`: one nested search per world, up to 64) always go through the helper steal loop, like leaf jobs. Timeouts are only for hung workers: `HANG_MS = 20_000` awake milliseconds without progress (`next` / `remaining` / `completed` changing) in `ui/src/par.ts`. Awake time is the sum over wait-loop iterations of `min(real elapsed, 200 ms)`, so a suspended tab (screen off, app switch) adds at most 200 ms per iteration. The same rule covers the worlds handshake; helper start uses a 60 s awake budget. After any helper failure (hang, error, incomplete batch, failed worlds handshake) the whole pool is terminated and that decision finishes inline with the same options; two failures in a row run the next 5 plans inline, then the pool is tried again; a successful pool plan resets the failure count. `pagehide` shuts the bot worker down only when `event.persisted` is false so a bfcache restore cannot leave a thinking bot hung. Isolation headers are `COOP: same-origin` and `COEP: credentialless` (card art is on `originsmeta.com`). The wasm is built with `-C target-feature=+simd128` via `.cargo/config.toml` (Vercel, CI, and local `wasm-pack` all pick it up). Watch mode shares the same coordinator worker and helper pool (plans are queued). `matchup --search-threads N` (default 1) is the native equivalent (`std::thread::scope`). `PolicySpec::parse` and `apply_options` are the same as `matchup` / `build_policy` (Closed deck info, `sandbox_prior`, no-peek `policy_state`). Sandbox `strongest` mulligan uses `mull=256` (value-net opening when a net is bundled; cost-over-4 if not). Sandbox `matrix` stays on the cost-over-4 rule. With `mutate=8`, after the oracle rounds the pooled solver searches the neighbourhood of the top mix rows/columns and re-solves once (see `mutate` below); the engine default for `mutate` stays `0`. The live sandbox leaf is **sibD_dist** (`2ca5d7b` / `nets/sibD_dist.json`), a single residual **set** net (layout 4 full view, `eval_v1`, 282,641 params, `emb` 8, hidden `[256,128]`, `set_unit` 64 / `set_loc` 128 / `set_hand` 64). Compact bundled JSON (`py/compact_json.py`): 3,413,436 bytes. Live-setting match: sibD_dist with `worlds=64,top2w=64,oppm=100` against the previous live bot (sibD_big_rank + sibD_big_rank50, `worlds=24,top2w=24`), both with the other live options, closed lists, `decks/meta`, first 2,450 of 2,900 planned games: **1,342–1,107** with 1 draw, 1,225 pairs, pair score **0.5480** [0.5312, 0.5647], **+33.4 Elo** [+21.7, +45.2], about the same time per move (native **0.96×**, browser **0.94×** at 4 helpers). The last 450 games cannot change the verdict. The match ran on the card data before 0.9.1 (commit `4cce92b`). Previous live leaf was the ensemble of **sibD_big_rank** (`ae1e916`) and **sibD_big_rank50** (`228eda5`), 6,793,888 bytes compact, `sigmoid(mean of member logits)`. vs previous live sibD_big (`worlds=8,top2w=8`), both with the other live options, closed lists, `decks/meta`, 2,900 games: **1,514–1,386** with 0 draws, 1,450 pairs, pair score **0.5221** [0.5062, 0.5379], **+15.3 Elo** [+4.3, +26.4], about **2.2×** native / about **2.3×** in the browser. The pair alone vs sibD_big at `worlds=4,cands=24,anchors=12`, open lists, 8,000 games: **4,090–3,905** with 5 draws, **+8.0 Elo** [+1.7, +14.4]. Previous **sibD_big** (`009724f` / `nets/sibD_big.json`): vs sibA at `top2=5,top2w=3`, closed lists: **4,186–4,010** with 4 draws over 8,200 games, pair score **0.5107** [0.5013, 0.5202], **+7.5 Elo** [+0.9, +14.0], ~1.06× time/move natively. Previous **sibA** (`7a2259b` / `nets/sibA.json`): vs gen13d **1,083–915** / 2,000 games, **+29 Elo**. Live setting: **1,077–921** with 2 draws over 2,000 games, **+27.2 Elo** [+14.3, +40.1]. Drop a trained net into `wasm/nets/strongest.json` and rebuild to upgrade the sandbox leaf; without that file `strongest` is unchanged. Optional `wasm/nets/strongest_pnet.json` is bundled the same way; when both files load, strongest attaches the policy net for `rank_anchors` (`MatrixPolicy::with_pnet`) — `STRONGEST_OPTS` does not contain `pnet=` because the browser has no filesystem. Absent, empty, or unloadable → strongest is unchanged. See [dev.md](dev.md) for bundling. `MatrixPolicy::plan` skips `Instant::now` on wasm (`matrix_tick`) because rustc 1.100's `std` panics there; `KESTREL_MATRIX_LOG` timings stay native-only. Native paired matchups on the meta pool: this spec beats `matrix@oracle=2` about 52% (~+15 Elo); `matrix@oracle=2` beats plain `matrix` about 53% (~+20 Elo). Per decision ~150 ms median / ~350 ms p95 on one native core; a human waiting a few hundred ms per round is the intended sandbox tradeoff. Finished vs-bot games upload an optional `search: { cores, isolated, plans }` field (one entry per strongest plan: round, ms, mode, helpers, whether top2 ran, pool failures so far); `#uploadStatus` then reports how many moves used the full search.

## Policy spec syntax

`--a` / `--b` accept `random`, `greedy`, `matrix`, `matrix-net:<path>`, and an optional `@key=val,key=val` suffix on the matrix forms. Unknown keys are an error. `Display` round-trips. Keys:

| key | default | meaning |
|---|---|---|
| `solve` | `pooled` | `pooled` (today), `world` (one mix per determinized world), or `hand` (one mix per opponent hand) |
| `oracle` | `0` | double-oracle iterations |
| `oracle_worlds` | `4` | worlds used when scoring oracle best responses |
| `oracle_support` | `4` | top mix atoms (renormalised) the oracle scores against |
| `rm_plus` | `0` | `1` = regret-matching+ (clip regrets, linear averaging) |
| `purify` | unset | if the top row weight ≥ this, play it; else sample |
| `worlds` | CLI / 8 | override world count (`pooled` / `world`) |
| `cands` | CLI / 12 | override candidate count |
| `mull` | `0` | Opening mulligan. `0` is send-back-cost>4 and draws nothing from the policy rng. `K>0` with a value net lists one representative mask per distinct multiset of sent-back card ids (the cost-over-4 mask stays as its class's representative), scores each on K shared determinized worlds (opponent cost-over-4, then `game::mulligan` player 0 then 1), and keeps the highest mean `leaf_value` from `me`; cost-over-4 wins exact ties. Worlds, never `st` itself. Without a net, same as `0`. |
| `deep` | `0` | After the round-1 solve, replace the leaf of the top-K own rows and top-K opp columns (by mix mass, ties by index) with the value of a small next-round matrix game. `0` is today's one-round leaf (bit-identical, no extra rng). Only `solve=pooled` with `oracle=0`; other modes error. Enabled default K is 6 (`deep=6`). |
| `deep_cands` | `4` | Candidates per seat in each depth-2 sub-game (no anchors). |
| `deep_iters` | `300` | Regret-matching iterations for each depth-2 sub-game. |
| `deep_mix` | `1.0` | Blend `A ← (1−a)·A + a·v₂` before the re-solve. `1` replaces the leaf. |
| `top2` | `0` | After the round-1 solve (oracle / mutate included), take the top-K own rows and top-K opponent columns (mix mass, treating weight ≤0.02 as 0; ties by EV then index) and, in the first `top2w` worlds, replace the net's rating of each resulting position by the value of a small search of the following round (both seats, mean). Re-solve that K×K matrix and play from it. `0` is off (bit-identical, no extra rng). Only `solve=pooled`; incompatible with `deep>0`. |
| `top2w` | `3` | Root worlds used for the refine (clamped to the sampled set, at least 1). The prototype defaulted this to 4; pass it explicitly when matching that commit. |
| `top2sw` | `2` | Worlds inside each next-round sub-search. |
| `top2c` | `8` | Candidates per seat in each next-round sub-search. |
| `top2mix` | `1.0` | Blend `A ← A + mix·(v₂−A)` on the refined cells before the re-solve. `1` replaces the leaf. |
| `oppm` | `0` | Percent weight of a small search from the opponent's seat that does not see our hand. `0` is off (bit-identical, no extra rng). Each sampled world gets its own nested search (`oppw` worlds, `oppc` candidates); plans under 3 % mix are dropped; the predicted row value is blended `(1−λ)·cell + λ·row`. With `top2`, predicted plans of at least 8 % are judged in the next-round refine; `oppm=100` skips judging rank cells. Inside `top2` at `oracle=1,worlds=8,cands=16,anchors=8,mutate=8,top2=5,top2w=8,top2sw=1`: `oppm=100` **811–689** over 1,500 games, **+28 Elo** [+13, +43], **0.38×** the time per move; `oppm=60` there **792–708**, **+19.5 Elo** [+5, +34]. |
| `oppw` | `2` | Worlds inside each opponent-view prediction. |
| `oppc` | `8` | Candidates per seat in each opponent-view prediction. |
| `hands` | `4` | opponent hand/deck draws (`solve=hand`; worlds = hands × chance) |
| `chance` | `2` | location/rng draws per hand (`solve=hand`) |
| `order` | `1` | `1` = inject repeat-enabler-before-spell candidates and reorder in `prune_plan`; `0` = historical climb (best singleton first) |
| `mana` | `1` | `1` = score own−opp `max_mana` (0.04) and `bonus_next_round` (0.013) in the hand-written leaf (`eval_v2`); `0` = those weights are zero (`eval_v1`). Residual nets ignore this key and use `residual_base` from the json. |
| `anchors` | `0` | After enabler injection, start this many greedy climbs from the top `rank_anchors` first plays before the random fill. `0` is historical (random fill only). |
| `pnet` | unset | Path to a policy-net JSON (`kind: policy`). Parsed on the first `=`, so Windows paths work. When set and `anchors>0`, `rank_anchors` uses policy logits instead of `score_vs_pass` (both seats). Unset is bit-identical to before. |
| `vsreply` | `0` | After anchors, K extra climbs (greedy, then noisy at 0.1, 0.3, …) scored vs the opponent's greedy plan instead of pass. |
| `holds` | `0` | After vsreply, one `score_vs_pass` climb per of the greedy plan's first K hand cards, with that card excluded. |
| `lanes` | `0` | After holds, one `score_vs_pass` climb per location restricted to unit plays/moves at that location plus spells (3 extra plans). |
| `cstats` | `0` | `1` = accumulate per-source mix stats on own root rows after pruning and solving; `matchup` prints a table when any policy has stats. |
| `mutate` | `0` | After the oracle rounds (also with `oracle=0`), search the neighbourhood of the top `mutate_support` rows of our mix: drop a play, move a unit play to another legal slot, change targets/choices, replace a play by another card, insert a legal play, swap adjacent plays. Neighbours are generated with `legal_plays` at the edited prefix, kept only if `plan::validate` accepts the whole plan, and sampled to `mutate_cap` without replacement. Screen vs the top support of `q` on the first `oracle_worlds` worlds, re-score the best `2×K` vs full `q` on all worlds, add those better than the solved value by more than 1e-3 (at most K). Opponent columns use `mutate_opp` (default: same as `mutate`); pooled column alignment matches `oracle_round` (a new plan is copied onto every world where it is legal). One re-solve. Only `solve=pooled`; other modes error. New rows are tagged `CandSource::Mutate`. |
| `mutate_support` | `4` | Top mix atoms whose neighbourhood is searched (and the mix truncated to when screening). |
| `mutate_cap` | `128` | Max neighbours scored (uniform sample without replacement if more). |
| `mutate_opp` | same as `mutate` | How many opponent columns the mutate round may add. `mutate_opp=0` skips the opponent side completely (no neighbour pool, no screening, no `add_col`). |
| `pruneq` | `0` | `1` = the final `prune_plan` under `solve=pooled` weights opponent columns by the solved `q` (aligned per world as in the solve) instead of equally. Also applies in the legacy `plan_pooled` path. |
| `sat` | `1` | Saturated vs-pass tie-break in candidate generation and prune (both seats). When a plan's score vs an empty opponent plan is terminal (`≥ 1−1e-4` or `≤ 1e-4`), rank it further by its score against the other side's greedy climb in that world (lazily, at most once per world/side, and only if a saturated score occurs). Terminal wins outrank every non-terminal score; terminal losses rank below; within a class the reference score decides (`prune_plan`'s 1e-4 threshold applies within a class). If the reference climb is itself saturated, it uses the hand-written eval of the final state as if the game were not over (no further recursion). `sat=0` is today's pass-only scores. Unsaturated decisions are bit-identical to `sat=0`. The payoff matrix, solve, and leaf values do not change. |

Examples: `matrix@solve=hand`, `matrix@oracle=2`, `matrix@solve=hand,oracle=2`, `matrix-net:nets/a.json@solve=hand`, `matrix@anchors=8`, `matrix@anchors=12,pnet=nets/pgen0.json`, `matrix@anchors=12,vsreply=4,holds=2,lanes=1,cstats=1`, `matrix@worlds=4,cands=24,anchors=12,deep=6`, `matrix@oracle=2,mutate=8`, `matrix@oracle=2,mutate=8,mutate_opp=0`, `matrix@pruneq=1`, `matrix@oracle=2,worlds=64,cands=32,anchors=16,mutate=8,top2=5,top2w=64,top2sw=1,oppm=100`, `matrix@oracle=1,worlds=4,cands=12,oppm=60,mutate=8,anchors=6`. Set `KESTREL_MATRIX_LOG=1` to log per decision: matrix size, oracle iterations used, game value before/after oracle, ms, and a timing breakdown (determinize, our candidates, opponent candidates, fill payoffs, oracle, mutate, solve, final prune) with plan-pair resolve counts for each. Timing uses `matrix_tick` (no `Instant::now` on wasm, and no tick when the log is off). The greedy candidate still scores as if the opponent passes; `determinize` is `sample_hidden_hand` then `resample_chance` and is bit-identical to before.

## Deck information (`DeckInfo`)

Both modes are supported; Origins tournament decklist rules are not yet known.

- **`Closed` (default, ladder / sandbox vs-bot):** both Legendaries, public seen cards (board units and graveyard, non-token, non-Legendary, capped at 2 copies each), and the public-knowledge tracker (`known_hand` / `known_deck`) are known. The rest of the opponent's unknown hand and deck is sampled from `OppPrior`: with probability `known_deck_weight` (0.5 from `from_db`) a matching known full decklist, otherwise a uniform 12-card set from the collectible pool. Remaining cards are 2× each of those 12 plus the Legendary once, minus seen copies. The true remaining multiset is not used — only its **size**.
- **`Open`:** the previous behaviour: the opponent's remaining cards (unknown hand + deck) are treated as known. The split is resampled from the sorted pool so the true split cannot leak.

`MatrixPolicy.deck_info` defaults to `Closed`. `OppPrior` is only consulted in Closed; `with_prior` sets known decks / weight. `matchup` flags: `--deck-info open|closed` (default `closed`), `--known-decks on|off` (default `on`, Closed only), `--deck-pool DIR` (independent uniform lists from that directory; Closed prior is the pool plus the starter decks), `--vs-deck PATH` (with `--deck-pool`: every pair is a pool deck vs this fixed list), `--vs-pool DIR` (with `--deck-pool`: pool A vs an independent sample from DIR), `--card-stats on|off` (Merlin's Prophecy / Piggy Bank plays per game and Prophecy hold rounds while another spell is castable), `--threads N` (default: available parallelism; game outcomes are identical for any `N`), `--search-threads N` (default **1**: native pair-scoring threads inside one `plan`; `1` is today's inline path; results are bit-identical for any `N`), `--pairing on|off` (default **on**: games `2k`/`2k+1` share a deal seed with seats swapped; `--games` is rounded up to even), `--sprt ELO0,ELO1` (GSPRT on pair scores; `--alpha`/`--beta` default 0.05, `--max-games` 3000, `--chunk` 100 pairs), `--results-csv PATH`, `--a`/`--b` `random|greedy|matrix|matrix-net:<path>[@k=v,…]`. `--pairing off` restores deal seed `seed + g` (pre-pairing behaviour). Policy RNG seeds are unchanged. When `MatrixPolicy.value` is set (`matrix-net:`), non-terminal payoff-matrix leaves use the net; terminals stay exact. Candidate generation still uses the hand-written eval unless `value_for_candidates` is on. WASM: `Game.setDeckInfo("open"|"closed")` / `deckInfo()`; vs-bot stays Closed unless the UI sets Open. Self-play with `--deck-mix` fills `known_decks` from the meta pool plus starters. Self-play value-net pipeline: [value-net.md](value-net.md). Elo ladder over CSV rows: `python py/elo.py nets/results.csv` (anchors `matrix` at 0).

## Approximations

- One-round lookahead: `resolve_round` includes combat and the next start-of-round.
- Hand-written logistic eval (`EvalWeights`); unblocked power is “no unit at the facing space (l, s)”. Defenders that intercept from another space are ignored. `Default` is **eval_v2**: `max_mana` 0.04 (about one hand card) and `bonus_next_round` 0.013 (about a third of that). `matrix@mana=0` zeros them (eval_v1). Residual nets pin the version via `residual_base` in `net.json` (`eval_v1` when omitted) so a Default change cannot silently shift them. See [value-net.md](value-net.md).
- The greedy candidate scores as if the opponent passes.
- Closed sampling pins public-knowledge cards (`known_hand` / `known_deck`: bounced/returned to hand, named `addToHand`, named shuffle-into-deck). Hand-limit overflow (the card never enters a zone) and random creates (Genie, Morgan le Fay's discounted spell, King Shahryar / Sultan's Court draws) stay untracked, even when they are temporary or cost-modified.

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

### Opt-in solver (paired SPRT, `--deck-pool decks/meta`, `--seed 1`)

`--sprt -10,10 --max-games 3000`, pairing on (H0 = −10 Elo, H1 = +10 Elo). Defaults stay pooled. Nothing here beat `matrix@oracle=2`.

| A vs B | games | pair score | 95% CI | Elo | SPRT | A median / p95 ms | B median / p95 ms |
|---|---|---|---|---|---|---|---|
| `matrix@oracle=2` vs `matrix` | 400 | **0.5413** | [0.5023, 0.5802] | 28.7 [1.6, 56.2] | **accept H1** | 69.40 / 175.33 | 46.40 / 105.96 |
| `matrix@solve=hand` vs `matrix` | 400 | **0.4225** | [0.3802, 0.4648] | −54.3 [−84.9, −24.5] | **accept H0** | 38.61 / 82.63 | 46.86 / 104.41 |
| `matrix@solve=hand,oracle=2` vs `matrix` | 1800 | **0.4881** | [0.4694, 0.5067] | −8.3 [−21.3, 4.6] | **accept H0** | 100.29 / 276.01 | 47.36 / 107.34 |
| best vs `matrix@oracle=2` | — | not run (best of the three is already `oracle=2`) | | | | | |
| `matrix@oracle=2` vs `greedy` | 200 | **0.6900** | [0.6364, 0.7436] | 139.0 [97.3, 184.9] | **accept H1** | 71.33 / 190.19 | 0.37 / 1.62 |

Follow-up `--games 400` (no SPRT) `oracle=2` vs `greedy` on the same pool: pair score **0.6800** 95% [0.6419, 0.7181], Elo 130.9 [101.4, 162.4]; median 70.30 / p95 183.63 ms. Point estimate is under the historical starter-deck 0.70; the CI still covers it. `solve=hand` is the information-set-correct opponent mix; it lost to pooled `matrix` (and did not beat `oracle=2`).

## Commands

```
cargo test --release --workspace
cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1
cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1 --pairing off
cargo run --release --bin matchup -- --a matrix --b greedy --sprt 0,20 --seed 5
cargo run --release --bin matchup -- --a matrix --b greedy --games 400 --seed 1 --results-csv nets/results.csv
cargo run --release --bin matchup -- --a matrix --b greedy --games 20 --seed 1 --search-threads 4
python py/elo.py nets/results.csv
cargo check -p kestrel-wasm --target wasm32-unknown-unknown
```
