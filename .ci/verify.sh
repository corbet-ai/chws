#!/usr/bin/env bash
set -euo pipefail
exec 2>&1
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
export CARGO_TERM_COLOR="${CARGO_TERM_COLOR:-always}"
# The two public embedding files of the cggf test (71 MB together) are fetched
# once per runner, with checksums, and reused.
export CHWS_MODELS="${CHWS_MODELS:-${XDG_CACHE_HOME:-$HOME/.cache}/chws}"

# Retain the exact committed graph used by all locked checks.
cp Cargo.lock "${ARTIFACT_ROOT:?}/Cargo.lock"

rustc --version
cargo fmt --all --check
cargo metadata --locked --format-version 1 > dependency-metadata.json
cargo clippy --locked --workspace --all-targets -- -D warnings
# Unit tests, the ONNX back end on a model the test writes itself, no network.
cargo test --locked --workspace
# The selector has no heavy dependency and must stay buildable for the web.
if rustup target list --installed 2>/dev/null | grep -qx wasm32-unknown-unknown; then
  cargo build --locked -p chws --target wasm32-unknown-unknown
else
  echo "wasm32-unknown-unknown is not installed on this runner: wasm build skipped"
fi
# The platform rule of the MLX back end must keep compiling for Apple silicon.
if rustup target list --installed 2>/dev/null | grep -qx aarch64-apple-darwin; then
  cargo check --locked -p chws -p cmlx --target aarch64-apple-darwin
else
  echo "aarch64-apple-darwin is not installed on this runner: Apple check skipped"
fi
# The GGUF back end compiles llama.cpp (cmake, a C++ compiler, libclang; all in
# .ci/check-shell.nix) and runs against a public embedding model.
cargo clippy --locked -p cggf --features llama --all-targets -- -D warnings
cargo test --locked -p cggf --features llama
