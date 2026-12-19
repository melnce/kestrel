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

Play vs-bot defaults to policy `strongest`. Options live as `STRONGEST_OPTS = "oracle=2,worlds=8,cands=32,anchors=16"` in `wasm/src/lib.rs`. Without a bundled net that is `matrix@oracle=2,worlds=8,cands=32,anchors=16` (hand-written leaf eval), same as before. Watch-bots default A to `strongest` and B to `matrix`. Planning runs in a Web Worker so the table stays interactive while the thinking indicator is shown. See [bot.md](bot.md) for the algorithm and option keys.

The deployed sandbox bundles **value net v3 gen10** (residual MLP with static card features, `residual_base: eval_v1`, `wasm/nets/strongest.json` from `8c91d56` / `nets/gen10.json`, git blob `386bb0522ca615414ccc209356f38d5d5368ee92`). Paired SPRT **gen10 at `oracle=2,worlds=8,cands=32,anchors=16` vs gen10 at the previous sandbox setting** (`oracle=2,worlds=16,cands=16,anchors=12`, meta decks, closed info, 2,000 games): **1039–961**, pair **0.5195** [0.5005, 0.5385], Elo **+13.6** [0.3, 26.8], median **1333 vs 1153** ms/move native (+16%). Paired SPRT **gen10 with `anchors=12` vs bundled gen3** at the old setting (`oracle=2,worlds=16,cands=16,anchors=12`, meta decks, closed info): **348–252** over 600 games, Elo **+56** [34, 79] (H1). The same gen10 **without** `anchors` at `oracle=2,worlds=16,cands=16` scored **+34** [15, 53] in that test, so anchors add about **+22 Elo** for **+20%** time (median 1180 vs 984 ms/move native). Earlier SPRT gen10 vs gen3 **without** anchors over 1,000 games: **549–451**, Elo **+34** [15, 53].

### Bundling a value net

Copy a trained `net.json` to `wasm/nets/strongest.json` and rebuild wasm (`wasm-pack` / `npm run build`). `build.rs` embeds the file (like card data) and `strongest` becomes `matrix-net:<bundled>@oracle=2,worlds=8,cands=32,anchors=16` — same search options, net leaf. The JSON is parsed **once** (lazy static) on first use; a residual net still adds the hand eval at each leaf, as native does. A net trained on an older card db loads against the bundled db the same way native `ValueNet::load_with_db` does (unknown ids → `<unknown>`, `W_f` features matched by name). If the file is missing, empty, or fails to parse, `strongest` stays the no-net matrix spec; the sandbox logs one `console.warn` and never traps.

Do not commit `wasm/nets/strongest.json` (gitignored). Measured `wasm-pack --release` (`ui/pkg/kestrel_wasm_bg.wasm`):

| bundle | wasm | gzip |
|---|---|---|
| no net | 1,372,153 (1.31 MiB) | 444,563 (434 KiB) |
| fixture net (895 KB JSON) | 2,327,486 | 861,733 |
| padded 2.7 MB JSON (repeat-`x`) | 4,132,842 | 866,936 |

The padded-`x` gzip is not representative (the pad compresses away). Scaling the fixture's float JSON (+417 KB gzip for 895 KB source) to a ~2.7 MB residual MLP is about **+1.26 MB gzip** / **+2.88 MB raw** (wasm ~4.25 MB, gzip ~1.70 MB). Measure with `gzip -c ui/pkg/kestrel_wasm_bg.wasm | wc -c` before and after.

```
rustup target add wasm32-unknown-unknown
wasm-pack build wasm --target web --release --out-dir ../ui/pkg
cd ui && npm ci && npm run dev
```

Other scripts: `npm run build`, `npm run typecheck`, `npm run test` (Playwright, Chromium).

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
