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