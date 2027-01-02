# Build and test

```
pip install jsonschema
python3 tools/gen_schema.py
CARD_DATA=/path/to/card-data python3 tools/validate.py

cargo test --release
cargo run --release --bin selfplay -- --games 20000 --trace /tmp/trace.jsonl --snapshot /tmp/last.json
```

Card data is not committed. Set `CARD_DATA` to a directory that contains `cards.json`. Without it, the validator skips the stats check.

## Sandbox

Deployed by Vercel from `main` via `vercel.json` + `scripts/vercel-build.sh`.

Play vs-bot defaults to policy `strongest`. Options live as `STRONGEST_OPTS = "oracle=2,worlds=8,cands=32,anchors=16,mutate=8,mull=256"` in `wasm/src/lib.rs` (`STRONGEST_OPTS_PAR` is the 16×64×32 setting; `PAR_USES_LARGE_OPTS` is false, so helpers still run today's options). `STRONGEST_OPTS_TOP2` ships `oppm=100`, `omown=1`, and `lean=1` (`worlds=128,top2=6,top2w=128`). Live-setting match (`omown=1` vs the same options without it, sibD_dist both sides), closed lists, `decks/meta`, 5,500 games: **2,861–2,638** with 1 draw, 2,750 pairs, pair score **0.5203** [0.5093, 0.5312], **+14.1 Elo** [+6.5, +21.7], about **2.6%** more time per move natively and **3–9%** (median) in the browser (commit `705f396`, card data 0.9.1). Live-setting match (`worlds=128,top2=6,top2w=128,lean=1` against the previous live bot (`worlds=64,top2=5,top2w=64`, no `lean`), the other live options and sibD_dist both sides, closed lists, `decks/meta`, 5,000 games): **2,579–2,420** with 1 draw, 2,500 pairs, pair score **0.5159** [0.5045, 0.5273], **+11.1 Elo** [+3.1, +19.0], about the same time per move (browser median **10.0 s** on both sides with 4 helpers). Ran with the prototype at `a4797bb6` (main `0c31b796`), which plays identically. `?oppm=P` (0 to 100) replaces `oppm=` in the live strongest options (`?oppm=0` drops it; `omown=1` remains but is inert). `?omown=1` / `?omown=0` overlay `omown=` the same way (`?omown=0` drops it). `?lean=1` / `?lean=0` overlay `lean=` the same way (`?lean=0` drops it). Live ships `lean=1`. Without a bundled net that is `matrix@oracle=2,worlds=8,cands=32,anchors=16,mutate=8,mull=256` (hand-written leaf eval, so mulligan stays cost-over-4). Watch-bots default A to `strongest` and B to `matrix` and share the bot-worker helper pool. Planning runs in a Web Worker so the table stays interactive while the thinking indicator is shown. Vercel and the Vite dev/preview servers send `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` so `SharedArrayBuffer` works without blocking card art on `originsmeta.com`. See [bot.md](bot.md) for the algorithm and option keys.

The deployed sandbox bundles **sibD_dist** (residual **set** architecture, layout 4 full view, `residual_base: eval_v1`, `wasm/nets/strongest.json` from `2ca5d7b` / `nets/sibD_dist.json`, compact shortest-f32 JSON 3,413,436 bytes, 282,641 parameters). Same design family as sibD_big / sibA (set, layout 4). Built with `python py/compact_json.py nets/sibD_dist.json -o wasm/nets/strongest.json` (no indent, shortest decimal that parses back to the same f32). Previous live bundle was **sibD_big_rank + sibD_big_rank50** (`ae1e916` then `228eda5`, 6,793,888 bytes, two 282,641-parameter members, `sigmoid(mean of member logits)`). Live-setting match: sibD_dist with `worlds=64,top2w=64,oppm=100` against the previous live bot (sibD_big_rank + sibD_big_rank50, `worlds=24,top2w=24`), both with the other live options, closed lists, `decks/meta`, first 2,450 of 2,900 planned games: **1,342–1,107** with 1 draw, 1,225 pairs, pair score **0.5480** [0.5312, 0.5647], **+33.4 Elo** [+21.7, +45.2], about the same time per move (native **0.96×**, browser **0.94×** at 4 helpers). The last 450 games cannot change the verdict. The match ran on the card data before 0.9.1 (commit `4cce92b`). vs previous live sibD_big (`worlds=8,top2w=8`), both with the other live options, closed lists, `decks/meta`, 2,900 games: **1,514–1,386** with 0 draws, 1,450 pairs, pair score **0.5221** [0.5062, 0.5379], **+15.3 Elo** [+4.3, +26.4], about **2.2×** native / about **2.3×** in the browser. The pair alone vs sibD_big at `worlds=4,cands=24,anchors=12`, open lists, 8,000 games: **4,090–3,905** with 5 draws, **+8.0 Elo** [+1.7, +14.4]. Previous bundled **sibD_big** (`009724f` / `nets/sibD_big.json`, blob `dfacd3ba37ff8cddf4186d49dca03cbdb3a384bd`, 6,154,577 bytes): at the exact live options of the time (`top2=5,top2w=3`, closed lists) vs sibA: **4,186–4,010** with 4 draws over 8,200 games, pair score **0.5107** [0.5013, 0.5202], **+7.5 Elo** [+0.9, +14.0], about **1.06×** the time per move natively. Previous bundled **sibA** (residual **set**, layout 4, `7a2259b` / `nets/sibA.json`, blob `7458fe35ec1ed8b123e5d3d1b3d9e68ac5132479`, 2,141,137 bytes): paired **sibA vs gen13d** over 2,000 games: **1,083–915**, Elo **+29**. Live setting: **1,077–921** with 2 draws over 2,000 games, **+27.2 Elo** [+14.3, +40.1]. Previous bundled **gen13d** (residual **set**, layout 3, `b9e6451` / `nets/gen13d.json`, blob `379e48f100c1e1f27757993f207fc8284cacde2d`, 1,987,168 bytes): SPRT vs gen10 at `oracle=2,worlds=8,cands=32,anchors=16` (meta decks, closed info, equal native time per move) **344–256** over 600 games, Elo **+51** [27, 76], median **1314 vs 1300** ms/move; at the current sandbox setting vs `cands=48,anchors=24` on the training PC (main a8f9637, 2,000 games, seed 103): **1057–943**, Elo **+19.8**. Previous **gen10** (flat residual MLP) replaced gen3; see git history.

### Bundling a value net

Copy a trained `net.json` to `wasm/nets/strongest.json` (or `python py/make_ensemble.py a.json b.json -o wasm/nets/strongest.json` for an ensemble; default write is compact shortest-f32 JSON, see `py/compact_json.py`) and rebuild wasm (`wasm-pack` / `npm run build`). `build.rs` embeds the file (like card data) and `strongest` becomes `matrix-net:<bundled>@oracle=2,worlds=8,cands=32,anchors=16,mutate=8,mull=256` — same search options, net leaf, value-net opening mulligan. The JSON is parsed **once** (lazy static) on first use; a residual net still adds the hand eval at each leaf, as native does. A net trained on an older card db loads against the bundled db the same way native `ValueNet::load_with_db` does (unknown ids → `<unknown>`, `W_f` features matched by name). If the file is missing, empty, or fails to parse, `strongest` stays the no-net matrix spec; the sandbox logs one `console.warn` and never traps.

### Bundling a policy net

Copy a trained policy-net JSON (`kind: policy`) to `wasm/nets/strongest_pnet.json` and rebuild. `build.rs` embeds it when the file is present and non-empty (`cfg(kestrel_bundled_pnet)`), the same way as the value net. Wasm sets `MatrixPolicy.pnet` from the parsed bytes (`with_pnet`) after `apply_options`; it does **not** put `pnet=<path>` in `STRONGEST_OPTS`. Strongest attaches the pnet only when the value net is also bundled. Missing, empty, or unloadable → `rank_anchors` stays evaluator-ranked; one `console.warn`. Do not commit the file (gitignored) until a measured sandbox test.

Do not commit `wasm/nets/strongest.json` (gitignored) unless shipping a live net (`git add -f`). Measured `wasm-pack --release` (`ui/pkg/kestrel_wasm_bg.wasm`):

| bundle | wasm | gzip |
|---|---|---|
| no net | 1,372,153 (1.31 MiB) | 444,563 (434 KiB) |
| fixture net (895 KB JSON) | 2,327,486 | 861,733 |
| padded 2.7 MB JSON (repeat-`x`) | 4,132,842 | 866,936 |
| gen13d (1,987,168 JSON) | 4,064,951 | 1,513,021 |
| sibA (2,141,137 JSON) | 4,218,930 | 1,586,419 |
| sibD_big (6,154,577 JSON) | 8,232,368 | 3,309,477 |
| sibD_big_rank+rank50 compact (6,793,888 JSON) | 8,871,690 | 3,415,226 |
| sibD_dist compact (3,413,436 JSON) | 5,523,823 | 2,053,921 |

The padded-`x` gzip is not representative (the pad compresses away). Scaling the fixture's float JSON (+417 KB gzip for 895 KB source) to a ~2.7 MB residual MLP is about **+1.26 MB gzip** / **+2.88 MB raw** (wasm ~4.25 MB, gzip ~1.70 MB). Measure with `gzip -c ui/pkg/kestrel_wasm_bg.wasm | wc -c` before and after.

```
rustup target add wasm32-unknown-unknown
wasm-pack build wasm --target web --release --out-dir ../ui/pkg
cd ui && npm ci && npm run dev
```

Other scripts: `npm run build`, `npm run typecheck`, `npm run test` (Playwright, Chromium).

### vs-bot game uploads

Finished **vs-bot** games are POSTed to `/api/games` as JSON envelopes (`games/<VERCEL_ENV>/<id>.json` in the project's private Blob store). Hot-seat and watch games are never uploaded. Capture of bot policy, sides, and decklist setting happens when the game starts, not from the start-screen selects at save time.

- **Finished:** one upload when the outcome screen first appears, or when leaving (Start screen / another game / `pagehide`) after the engine is already `Over` but the outcome screen has not been shown yet (last-round reveal still playing). That leave also writes one `saveRecent` entry. If the outcome screen was already reached, nothing more is sent. Returning from History does not save or upload again.
- **Abandoned:** an unfinished vs-bot game (engine not `Over`) with at least one resolved round is uploaded as `abandoned` when leaving (Start screen, starting/loading another game, or `pagehide` with `fetch(..., { keepalive: true })`). Finishing the same id later overwrites the blob.
- **Undo after outcome:** the original finished game stays as stored. Continued play is a new id (same policy, sides, and deckInfo; `undoCount` includes this undo) and is saved and uploaded like any other game. Undo before the game is over keeps the same id.
- Failed uploads retry from a `localStorage` queue (once per page load and after the next success). A `400` or `413` is dropped from the queue and skipped by backfill so later entries still go. Network / `401` / `403` / `5xx` keep the entry, stop the backfill, and retry on the next load. Local `npm run dev` / `npm run preview` do not upload unless `localStorage["kestrel.uploadUrl"]` is set.
- Existing `kestrel.recentGames` vs-bot entries are backfilled once per browser.

Reads (no login; the deployment itself is behind Vercel Authentication):

- `GET /api/games?limit=N` — newest first, envelopes **without** `record` (default 20, max 100).
- `GET /api/games?id=<id>` — full envelope, or 404.

Data is private to the Blob store; the sandbox has no list UI and no delete endpoint.

## Puzzles

`puzzles/puzzles.json` holds "win this round" positions (`engine/src/puzzle.rs`): from the owner's games (`yours`), streamed games (`stream`) and bot games (`bots`). Each stores the opponent replies an answer is tested against.

- `forced`: the stored solutions won against every reply that was tried. For 20 sampled opponent hands that is every legal reply, or 3,000 random full-mana replies when a hand has more than 3,000. The stored replies include at least one that beats each other plan that was tried. Each solution then won against 120,000 more random replies from freshly dealt hands.
- Not `forced`: 60 bot replies and 60 random full-mana replies, plus the real one where it is legal. An answer must beat `target` of them, 4 % fewer than the best plan found.

`bots` puzzles are wins that a small-search bot missed, so the solve rate compares bots with each other; it does not say how often a bot misses a win in play.

```
cargo run --release --bin puzzles -- --policy matrix-net:wasm/nets/strongest.json@oracle=2,worlds=8,cands=32,anchors=16,mutate=8 --runs 4 --list on
cargo run --release --bin puzzles -- --prune on
```

The sandbox shows the set under "Missed wins".

A rule or card change can break a puzzle, and `engine/tests/puzzles.rs` then fails. Run `--prune on` to drop the broken ones, and say so in the PR.

## Cloud agents

Cursor cloud agents read `.cursor/environment.json` on the default branch. `baseInstall` runs `.cursor/base-install.sh` on full environment builds (Rust stable + clippy/rustfmt + `wasm32-unknown-unknown`, wasm-pack, Node 22 if missing, Playwright Chromium system deps, a CPU-only PyTorch venv). `install` runs `.cursor/install.sh` on every build (`cargo fetch` / `cargo build --release --workspace --all-targets`, wasm-pack into `ui/pkg/`, `ui` npm ci + Playwright Chromium, and `py/requirements.txt` when that file exists).

The Python venv is `$HOME/.venvs/kestrel`. Interactive shells pick it up via `~/.bashrc` / `~/.profile`; `python` and `pip` are exec wrappers in `/usr/local/bin` (so a fresh non-login shell finds the venv without replacing system `python3`). `cargo`, `rustc`, `rustup`, `node`, `npm`, and `npx` are also exec wrappers there (they inject `CARGO_HOME`/`RUSTUP_HOME` or keep npm/npx relative paths). That venv's `python` is the one with torch (CPU wheels only — the cloud VM has no GPU).

Re-run by hand from the repo root (both scripts are idempotent):

```
bash .cursor/base-install.sh
bash .cursor/install.sh
```

## `target-cpu=native`

Measured on this cloud VM (`nproc=4`, `rustc 1.100.1`) with

```
cargo run --release --bin matchup -- --a matrix --b greedy --games 200 --seed 3 --threads 4 --pairing off
```

| build | wall | matrix plan median |
|---|---|---|
| baseline `parallel_map` (static chunks, generic CPU) | **25.856 s** | 49.04 ms |
| work-stealing `parallel_map`, generic CPU | **25.024 s** | 49.37 ms |
| work-stealing + `RUSTFLAGS="-C target-cpu=native"` | **24.749 s** | 48.77 ms |

Native vs the post-work-stealing generic binary is about **1%** wall / **1%** plan ms — below the 10% bar to commit `[target.'cfg(not(target_arch = "wasm32"))'] rustflags = ["-C", "target-cpu=native"]`. Game counts matched the generic run (A 139 / B 61). Matrix-net was not re-timed (no smoke net in this change).

## Match tracker for the real game

`ui/public/tracker/tracker.ps1` runs on the Windows PC where Origins TCG is played. Install with `irm https://kestrel-six-kappa.vercel.app/tracker/tracker.ps1 | iex`, remove with `-Uninstall` (see the file header). It switches on the match log the game itself writes (`[MatchLog]` in `CompanionFiles.ini`, files in `MatchLog/*.jsonl` next to it), then sends each finished log to `POST /api/matches`.

`api/matches.ts` removes player names and account ids before saving, hashes the log id, and stores `matches/<VERCEL_ENV>/<id>.json` in the private Blob store. Sending the same match again replaces it.

- `GET /api/matches?limit=N`: newest first, `{ total, matches }`, each with a `summary` (queue, my deck and Legendary, the opponent's Legendary where the log proves it, their revealed cards, result). The log's `commander` is only the avatar, without `events` (default 20, max 100).
- `GET /api/matches?id=<id>`: everything, including the full event list.
