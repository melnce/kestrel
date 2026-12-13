#!/usr/bin/env bash
set -euo pipefail

echo "=== Initial tool versions ==="
command -v node >/dev/null && node --version || echo "node: not found"
command -v npm >/dev/null && npm --version || echo "npm: not found"
command -v cargo >/dev/null && cargo --version || echo "cargo: not found"
command -v wasm-pack >/dev/null && wasm-pack --version || echo "wasm-pack: not found"

if ! command -v cargo >/dev/null; then
  echo "=== Installing Rust (rustup minimal stable) ==="
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
fi

for env_file in "${CARGO_HOME:-}/env" "$HOME/.cargo/env" /usr/local/cargo/env; do
  if [[ -f "$env_file" ]]; then
    # shellcheck source=/dev/null
    source "$env_file"
    break
  fi
done

export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:${PATH:-}"

echo "=== Adding wasm32-unknown-unknown target ==="
rustup target add wasm32-unknown-unknown

if ! command -v wasm-pack >/dev/null; then
  echo "=== Installing wasm-pack (prebuilt installer) ==="
  curl https://rustwasm.github.io/wasm-pack/installer/init.sh -sSf | sh
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi

echo "=== Tool versions after setup ==="
node --version
npm --version
cargo --version
rustc --version
wasm-pack --version
rustup target list --installed

echo "=== Building WASM ==="
wasm-pack build wasm --target web --release --out-dir ../ui/pkg

echo "=== Building UI ==="
cd ui && npm run build