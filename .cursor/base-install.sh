#!/usr/bin/env bash
# System toolchains for Cursor cloud-agent builds. Idempotent; skip work that
# is already satisfied. Invoked from the repo via environment.json; all
# installs run from /tmp so a repo package-manager config cannot intercept them.
set -euo pipefail

# Global npm/pip/cargo installs must not run inside the repository.
cd /tmp

RUSTUP_INIT_VERSION="1.28.2"
WASM_PACK_VERSION="0.15.1"
NODE_VERSION="22.21.0"
PLAYWRIGHT_VERSION="1.49.1"
VENV="${HOME}/.venvs/kestrel"
WASM_PACK_ROUTE_FILE="${HOME}/.cache/kestrel/wasm-pack-install-route"
PATH_MARKER="# kestrel-cloud-agent PATH"
SUDO_USED=0
WASM_PACK_ROUTE="already-present"

as_root() {
  if [ "$(id -u)" -eq 0 ]; then
    "$@"
  else
    SUDO_USED=1
    sudo -n "$@"
  fi
}

log() { printf '%s\n' "$*"; }
skip() { log "[skip] $*"; }
do_log() { log "[do] $*"; }

host_triple_gnu() {
  case "$(uname -m)" in
    x86_64) printf '%s\n' "x86_64-unknown-linux-gnu" ;;
    aarch64|arm64) printf '%s\n' "aarch64-unknown-linux-gnu" ;;
    *) log "unsupported architecture: $(uname -m)"; exit 1 ;;
  esac
}

host_triple_musl() {
  case "$(uname -m)" in
    x86_64) printf '%s\n' "x86_64-unknown-linux-musl" ;;
    aarch64|arm64) printf '%s\n' "aarch64-unknown-linux-musl" ;;
    *) log "unsupported architecture: $(uname -m)"; exit 1 ;;
  esac
}

node_arch() {
  case "$(uname -m)" in
    x86_64) printf '%s\n' "linux-x64" ;;
    aarch64|arm64) printf '%s\n' "linux-arm64" ;;
    *) log "unsupported architecture: $(uname -m)"; exit 1 ;;
  esac
}

# Prefer known rustup locations over /usr/local/bin, which may already hold wrappers.
export CARGO_HOME="${CARGO_HOME:-}"
export RUSTUP_HOME="${RUSTUP_HOME:-}"
if [ -z "${CARGO_HOME}" ]; then
  if [ -x /usr/local/cargo/bin/rustup ]; then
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
export PATH="${CARGO_HOME}/bin:/usr/local/bin:${HOME}/.cargo/bin:${PATH}"

# Copy a real ELF into /usr/local/bin (wasm-pack). Do not use readlink -f on
# venv/npm shims: resolving them drops pyvenv.cfg / relative module paths.
link_to_usr_local() {
  local src="$1"
  local name="$2"
  local dest="/usr/local/bin/${name}"
  if [ ! -e "$src" ] && [ ! -L "$src" ]; then
    log "cannot link missing binary: $src"
    exit 1
  fi
  if [ -e "$dest" ] || [ -L "$dest" ]; then
    if [ "$(readlink -f "$dest" 2>/dev/null || true)" = "$(readlink -f "$src")" ]; then
      return 0
    fi
  fi
  do_log "install ${dest} from ${src}"
  as_root install -m 0755 "$src" "$dest"
}

# Exec wrapper keeps argv0/relative requires of the original binary.
# Needed for venv python (pyvenv.cfg) and npm/npx shims.
write_exec_wrapper() {
  local name="$1"
  local target="$2"
  local dest="/usr/local/bin/${name}"
  local tmp
  if [ ! -e "$target" ] && [ ! -L "$target" ]; then
    log "cannot wrap missing binary: $target"
    exit 1
  fi
  tmp="$(mktemp)"
  cat > "$tmp" <<EOF
#!/bin/sh
exec '${target}' "\$@"
EOF
  chmod +x "$tmp"
  if [ -f "$dest" ] && [ ! -L "$dest" ] && cmp -s "$tmp" "$dest"; then
    rm -f "$tmp"
    return 0
  fi
  do_log "install exec wrapper ${dest} -> ${target}"
  as_root install -m 0755 "$tmp" "$dest"
  rm -f "$tmp"
}

pick_working_bin() {
  local name="$1"
  local c
  local nvm_root="${HOME}/.nvm/versions/node"
  for c in \
      /usr/local/lib/kestrel-node/bin/"$name" \
      "${nvm_root}"/*/bin/"$name" \
      /exec-daemon/"$name" \
      /usr/bin/"$name"; do
    if [ -e "$c" ] && "$c" --version >/dev/null 2>&1; then
      printf '%s\n' "$c"
      return 0
    fi
  done
  return 1
}

write_rust_wrapper() {
  local name="$1"
  local target="$2"
  local dest="/usr/local/bin/${name}"
  local tmp
  tmp="$(mktemp)"
  cat > "$tmp" <<EOF
#!/bin/sh
export CARGO_HOME='${CARGO_HOME}'
export RUSTUP_HOME='${RUSTUP_HOME}'
export PATH='${CARGO_HOME}/bin':"\$PATH"
exec '${target}' "\$@"
EOF
  chmod +x "$tmp"
  if [ -f "$dest" ] && cmp -s "$tmp" "$dest"; then
    rm -f "$tmp"
    return 0
  fi
  do_log "install rust wrapper ${dest} -> ${target}"
  as_root install -m 0755 "$tmp" "$dest"
  rm -f "$tmp"
}

ensure_path_snippet() {
  local file="$1"
  touch "$file"
  if grep -Fq "$PATH_MARKER" "$file"; then
    return 0
  fi
  do_log "append PATH snippet to ${file}"
  cat >> "$file" <<EOF

${PATH_MARKER}
export CARGO_HOME="\${CARGO_HOME:-${CARGO_HOME}}"
export RUSTUP_HOME="\${RUSTUP_HOME:-${RUSTUP_HOME}}"
export PATH="\${HOME}/.venvs/kestrel/bin:\${CARGO_HOME}/bin:\${HOME}/.cargo/bin:\${PATH}"
# kestrel-cloud-agent PATH end
EOF
}

node_major_or_zero() {
  if ! command -v node >/dev/null 2>&1; then
    printf '%s\n' "0"
    return 0
  fi
  node -e 'process.stdout.write(String(parseInt(process.versions.node, 10) || 0))'
}

# rustup mutates RUSTUP_HOME/CARGO_HOME. Use sudo (keeping those vars) if
# the image's /usr/local/rustup is not writable by this user.
run_rustup() {
  if [ -w "${RUSTUP_HOME}" ] && [ -w "${CARGO_HOME}" ]; then
    rustup "$@"
  else
    as_root env CARGO_HOME="${CARGO_HOME}" RUSTUP_HOME="${RUSTUP_HOME}" \
      PATH="${CARGO_HOME}/bin:${PATH}" \
      rustup "$@"
  fi
}

# --- Rust via rustup (current stable, matching CI's dtolnay/rust-toolchain@stable) ---
install_rustup() {
  if command -v rustup >/dev/null 2>&1; then
    skip "rustup already present ($(rustup --version 2>/dev/null | head -1))"
  else
    local triple url tmp
    triple="$(host_triple_gnu)"
    url="https://static.rust-lang.org/rustup/archive/${RUSTUP_INIT_VERSION}/${triple}/rustup-init"
    tmp="$(mktemp -d)"
    do_log "install rustup ${RUSTUP_INIT_VERSION} from ${url}"
    # Fresh install into the user-default homes so env -i HOME=\$HOME works
    # without wrappers. Do not inherit an image CARGO_HOME if rustup is missing.
    export CARGO_HOME="${HOME}/.cargo"
    export RUSTUP_HOME="${HOME}/.rustup"
    curl -fsSL "$url" -o "${tmp}/rustup-init"
    chmod +x "${tmp}/rustup-init"
    "${tmp}/rustup-init" -y --default-toolchain stable --profile minimal \
      --no-modify-path \
      --component clippy --component rustfmt \
      --target wasm32-unknown-unknown
    rm -rf "$tmp"
    export PATH="${CARGO_HOME}/bin:${PATH}"
  fi

  # Always install/update the stable toolchain on full builds so agents match
  # CI (dtolnay/rust-toolchain@stable) instead of an image-pinned rustc.
  do_log "rustup toolchain install stable --profile minimal + clippy, rustfmt, wasm32-unknown-unknown"
  run_rustup toolchain install stable --profile minimal \
    --component clippy --component rustfmt \
    --target wasm32-unknown-unknown
  do_log "rustup default stable"
  run_rustup default stable

  local cargo_bin rustc_bin rustup_bin
  cargo_bin="${CARGO_HOME}/bin/cargo"
  rustc_bin="${CARGO_HOME}/bin/rustc"
  rustup_bin="${CARGO_HOME}/bin/rustup"
  if [ "$CARGO_HOME" = "${HOME}/.cargo" ] && [ "$RUSTUP_HOME" = "${HOME}/.rustup" ]; then
    link_to_usr_local "$cargo_bin" cargo
    link_to_usr_local "$rustc_bin" rustc
    link_to_usr_local "$rustup_bin" rustup
  else
    # Image rustup lives outside ~/.cargo; wrappers inject CARGO_HOME/RUSTUP_HOME
    # so a fresh env -i shell with only /usr/local/bin still works.
    write_rust_wrapper cargo "$cargo_bin"
    write_rust_wrapper rustc "$rustc_bin"
    write_rust_wrapper rustup "$rustup_bin"
  fi
}

# --- wasm-pack ---
install_wasm_pack() {
  if command -v wasm-pack >/dev/null 2>&1 && [ -x /usr/local/bin/wasm-pack ]; then
    skip "wasm-pack already installed ($(wasm-pack --version))"
    if [ -f "$WASM_PACK_ROUTE_FILE" ]; then
      WASM_PACK_ROUTE="$(cat "$WASM_PACK_ROUTE_FILE")"
    else
      WASM_PACK_ROUTE="already-present"
    fi
    return 0
  fi

  mkdir -p "$(dirname "$WASM_PACK_ROUTE_FILE")"
  local triple url tmp wp
  triple="$(host_triple_musl)"
  url="https://github.com/wasm-bindgen/wasm-pack/releases/download/v${WASM_PACK_VERSION}/wasm-pack-v${WASM_PACK_VERSION}-${triple}.tar.gz"
  tmp="$(mktemp -d)"
  if curl -fsSL "$url" -o "${tmp}/wasm-pack.tar.gz"; then
    tar -xzf "${tmp}/wasm-pack.tar.gz" -C "$tmp"
    wp="$(find "$tmp" -type f -name wasm-pack -print -quit)"
    if [ -n "$wp" ] && [ -x "$wp" ]; then
      do_log "install wasm-pack ${WASM_PACK_VERSION} from GitHub release tarball"
      as_root install -m 0755 "$wp" /usr/local/bin/wasm-pack
      WASM_PACK_ROUTE="github-release-tarball:v${WASM_PACK_VERSION}"
      printf '%s\n' "$WASM_PACK_ROUTE" > "$WASM_PACK_ROUTE_FILE"
      rm -rf "$tmp"
      return 0
    fi
  fi
  log "GitHub wasm-pack tarball failed; trying rustwasm installer"
  rm -rf "$tmp"

  if curl -fsSL https://rustwasm.github.io/wasm-pack/installer/init.sh | sh; then
    if command -v wasm-pack >/dev/null 2>&1; then
      link_to_usr_local "$(command -v wasm-pack)" wasm-pack
      WASM_PACK_ROUTE="rustwasm-installer-init.sh"
      printf '%s\n' "$WASM_PACK_ROUTE" > "$WASM_PACK_ROUTE_FILE"
      return 0
    fi
  fi
  log "rustwasm installer failed; falling back to cargo install wasm-pack --locked"
  cargo install wasm-pack --locked
  link_to_usr_local "${CARGO_HOME}/bin/wasm-pack" wasm-pack
  WASM_PACK_ROUTE="cargo-install-wasm-pack-locked"
  printf '%s\n' "$WASM_PACK_ROUTE" > "$WASM_PACK_ROUTE_FILE"
}

# --- Node 22 LTS ---
install_node_tarball() {
  local prefix="/usr/local/lib/kestrel-node"
  local arch url tmp
  if [ -x "${prefix}/bin/node" ] && "${prefix}/bin/node" -e 'process.exit(parseInt(process.versions.node, 10) >= 20 ? 0 : 1)'; then
    skip "Node tarball already at ${prefix} ($(${prefix}/bin/node --version))"
    write_exec_wrapper node "${prefix}/bin/node"
    write_exec_wrapper npm "${prefix}/bin/npm"
    write_exec_wrapper npx "${prefix}/bin/npx"
    return 0
  fi
  arch="$(node_arch)"
  url="https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-${arch}.tar.xz"
  tmp="$(mktemp -d)"
  do_log "install Node ${NODE_VERSION} into ${prefix} from ${url}"
  curl -fsSL "$url" -o "${tmp}/node.tar.xz"
  as_root mkdir -p "$prefix"
  as_root tar -xJ -C "$prefix" --strip-components=1 --no-same-owner -f "${tmp}/node.tar.xz"
  rm -rf "$tmp"
  write_exec_wrapper node "${prefix}/bin/node"
  write_exec_wrapper npm "${prefix}/bin/npm"
  write_exec_wrapper npx "${prefix}/bin/npx"
}

install_node() {
  local node_bin npm_bin npx_bin major
  node_bin="$(pick_working_bin node || true)"
  npm_bin="$(pick_working_bin npm || true)"
  npx_bin="$(pick_working_bin npx || true)"
  if [ -n "$node_bin" ]; then
    major="$("$node_bin" -e 'process.stdout.write(String(parseInt(process.versions.node, 10) || 0))')"
  else
    major=0
  fi
  if [ "$major" -ge 20 ] && [ -n "$npm_bin" ] && [ -n "$npx_bin" ]; then
    skip "node $($node_bin --version) and npm $($npm_bin --version) already satisfy >= 20"
    write_exec_wrapper node "$node_bin"
    write_exec_wrapper npm "$npm_bin"
    write_exec_wrapper npx "$npx_bin"
    return 0
  fi
  install_node_tarball
}

# --- Python venv with CPU-only torch + numpy ---
install_python_venv() {
  local py
  py="$(command -v python3)"
  if ! "$py" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
    do_log "python3 is older than 3.10; installing python3.12"
    as_root apt-get update -qq
    as_root apt-get install -y --no-install-recommends python3.12 python3.12-venv python3.12-dev
    py="$(command -v python3.12)"
  fi

  if ! "$py" -c 'import ensurepip' 2>/dev/null; then
    do_log "install python3-venv (ensurepip missing)"
    as_root apt-get update -qq
    as_root DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      python3-venv python3-pip || \
      as_root DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        python3.12-venv python3-pip
  else
    skip "python3 ensurepip available ($("$py" --version))"
  fi

  if [ -x "${VENV}/bin/python" ]; then
    skip "venv already exists at ${VENV}"
  else
    do_log "create venv at ${VENV}"
    mkdir -p "$(dirname "$VENV")"
    "$py" -m venv "$VENV"
  fi

  if "${VENV}/bin/python" -c 'import torch, numpy; raise SystemExit(0 if "+cpu" in torch.__version__ and not torch.cuda.is_available() else 1)' 2>/dev/null; then
    skip "CPU-only torch + numpy already in venv"
  else
    do_log "pip install CPU-only torch + numpy into ${VENV}"
    "${VENV}/bin/python" -m pip install --upgrade pip
    "${VENV}/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    "${VENV}/bin/python" -m pip install numpy
  fi

  # python/pip (not python3) into /usr/local/bin so a fresh non-login shell
  # finds the venv without shadowing the system python3 binary.
  # Wrappers (not symlinks) are required: venv's python is a symlink to the
  # system interpreter and only honours pyvenv.cfg when invoked via that path.
  write_exec_wrapper python "${VENV}/bin/python"
  write_exec_wrapper pip "${VENV}/bin/pip"
}

install_playwright_deps() {
  local marker="${HOME}/.cache/kestrel/playwright-${PLAYWRIGHT_VERSION}-chromium-deps-ok"
  if [ -f "$marker" ]; then
    skip "Playwright ${PLAYWRIGHT_VERSION} Chromium system deps already installed"
    return 0
  fi
  do_log "npx playwright@${PLAYWRIGHT_VERSION} install-deps chromium"
  export DEBIAN_FRONTEND=noninteractive
  if npx -y "playwright@${PLAYWRIGHT_VERSION}" install-deps chromium; then
    mkdir -p "$(dirname "$marker")"
    date -u +'%Y-%m-%dT%H:%M:%SZ' > "$marker"
    return 0
  fi
  do_log "retry Playwright install-deps with sudo"
  as_root npx -y "playwright@${PLAYWRIGHT_VERSION}" install-deps chromium
  mkdir -p "$(dirname "$marker")"
  date -u +'%Y-%m-%dT%H:%M:%SZ' > "$marker"
}

install_rustup
install_wasm_pack
install_node
install_python_venv
ensure_path_snippet "${HOME}/.bashrc"
ensure_path_snippet "${HOME}/.profile"
export PATH="/usr/local/bin:${PATH}"
hash -r
install_playwright_deps

hash -r
export PATH="/usr/local/bin:${PATH}"

log ""
log "=== toolchain versions ==="
log "cargo:     $(cargo --version)"
log "rustc:     $(rustc --version)"
log "rustup:    $(rustup --version 2>/dev/null | head -1)"
log "wasm-pack: $(wasm-pack --version)  [route: ${WASM_PACK_ROUTE}]"
log "node:      $(node --version)"
log "npm:       $(npm --version)"
log "python:    $("${VENV}/bin/python" --version)  [${VENV}]"
"${VENV}/bin/python" -c 'import torch, numpy; print("torch:    ", torch.__version__, "cuda=", torch.cuda.is_available()); print("numpy:    ", numpy.__version__)'
log "wasm32:    $(rustup target list --installed | grep wasm32 || echo 'MISSING')"
if [ "$SUDO_USED" -eq 1 ]; then
  log "sudo:      used (symlinks into /usr/local/bin and/or apt/playwright deps)"
else
  log "sudo:      not needed"
fi
