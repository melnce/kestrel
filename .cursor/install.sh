#!/usr/bin/env bash
# Repo-level deps for Cursor cloud-agent builds. Idempotent and fast when
# lockfiles, wasm output, and target/ are already current.
set -euo pipefail

# Cloud-agent install runs from /agent; local runs are from the repo root.
[ ! -d '/agent/repos/kestrel' ] || cd '/agent/repos/kestrel' || exit $?
if [ ! -f Cargo.toml ]; then
  cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

VENV="${HOME}/.venvs/kestrel"
export CARGO_HOME="${CARGO_HOME:-}"
export RUSTUP_HOME="${RUSTUP_HOME:-}"
if [ -z "${CARGO_HOME}" ]; then
  if [ -x /usr/local/cargo/bin/cargo ]; then
    CARGO_HOME=/usr/local/cargo
  else
    CARGO_HOME="${HOME}/.cargo"
  fi
fi
if [ -z "${RUSTUP_HOME}" ]; then
  if [ -d /usr/local/rustup/toolchains ]; then
    RUSTUP_HOME=/usr/local/rustup
  else
    RUSTUP_HOME="${HOME}/.rustup"
  fi
fi
export CARGO_HOME RUSTUP_HOME
export PATH="/usr/local/bin:${CARGO_HOME}/bin:${HOME}/.cargo/bin:${VENV}/bin:${PATH}"

log() { printf '%s\n' "$*"; }
skip() { log "[skip] $*"; }
do_log() { log "[do] $*"; }

if [ ! -f Cargo.toml ]; then
  log "error: not in the kestrel repo (Cargo.toml missing in $(pwd))"
  exit 1
fi

# --- Rust workspace ---
do_log "cargo fetch"
cargo fetch
do_log "cargo build --release --workspace --all-targets"
cargo build --release --workspace --all-targets

# --- wasm-pack ---
wasm_out="ui/pkg/kestrel_wasm_bg.wasm"
wasm_stamp="ui/pkg/.kestrel-wasm-stamp"
rustc_ver="$(rustc --version)"
need_wasm=1
if [ -f "$wasm_out" ] && [ -f "$wasm_stamp" ] && [ "$(cat "$wasm_stamp")" = "$rustc_ver" ]; then
  if ! find engine wasm cards decks Cargo.toml Cargo.lock \
      -type f \( -name '*.rs' -o -name '*.toml' -o -name '*.json' -o -name 'Cargo.lock' -o -name 'Cargo.toml' \) \
      -newer "$wasm_out" -print -quit | grep -q .; then
    need_wasm=0
  fi
fi
if [ "$need_wasm" -eq 0 ]; then
  skip "wasm-pack ( ${wasm_out} is up to date for ${rustc_ver} )"
else
  do_log "wasm-pack build wasm --target web --release --out-dir ../ui/pkg"
  set +e
  wasm-pack build wasm --target web --release --out-dir ../ui/pkg
  wasm_status=$?
  set -e
  if [ "$wasm_status" -ne 0 ]; then
    log "wasm-pack build failed (often wasm-opt/binaryen download); retrying with --no-opt"
    wasm-pack build wasm --target web --release --out-dir ../ui/pkg --no-opt
  fi
  printf '%s\n' "$rustc_ver" > "$wasm_stamp"
fi

# --- UI / Playwright ---
lock_hash="$(sha256sum ui/package-lock.json | awk '{print $1}')"
hash_file="ui/node_modules/.kestrel-lock-hash"
if [ -d ui/node_modules ] && [ -f "$hash_file" ] && [ "$(cat "$hash_file")" = "$lock_hash" ]; then
  skip "npm ci (ui/node_modules matches package-lock.json)"
else
  do_log "cd ui && npm ci"
  (cd ui && npm ci)
  printf '%s\n' "$lock_hash" > "$hash_file"
fi
do_log "npx playwright install chromium (pinned 1.49.1 via @playwright/test)"
(cd ui && npx playwright install chromium)

# --- Python project deps (B3 may add py/requirements.txt) ---
if [ -f py/requirements.txt ]; then
  if [ ! -x "${VENV}/bin/python" ]; then
    log "error: venv missing at ${VENV}; run bash .cursor/base-install.sh first"
    exit 1
  fi
  stamp="${VENV}/.kestrel-requirements-stamp"
  req_hash="$(sha256sum py/requirements.txt | awk '{print $1}')"
  if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$req_hash" ]; then
    skip "pip install -r py/requirements.txt (stamp current)"
  else
    do_log "pip install -r py/requirements.txt (keep torch CPU-only)"
    "${VENV}/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    "${VENV}/bin/python" -m pip install -r py/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    if ! "${VENV}/bin/python" -c 'import torch; raise SystemExit(0 if "+cpu" in torch.__version__ and not torch.cuda.is_available() else 1)'; then
      log "torch was replaced; reinstalling CPU wheel"
      "${VENV}/bin/python" -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cpu
    fi
    printf '%s\n' "$req_hash" > "$stamp"
  fi
else
  skip "py/requirements.txt not present yet (will appear when the B3 value-net branch merges)"
fi

log ""
log "=== install complete ==="
log "pwd: $(pwd)"
log "wasm out: $( [ -f "$wasm_out" ] && ls -l "$wasm_out" | awk '{print $5, $9}' )"
