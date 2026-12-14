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
