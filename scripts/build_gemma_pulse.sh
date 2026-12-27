#!/usr/bin/env bash
# Reproducible SSD-only build & test script for GemmaOS's native Rust `gemma-pulse` daemon.
# Enforces Alan's standing storage rule: zero /tmp or eMMC writes; removes Cargo cache tree post-verify.
set -euo pipefail

SSD_ROOT="${GEMMA_OS_STORAGE_ROOT:-/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_SCRATCH="${SSD_ROOT}/dexter-work-20260912/rust-build-$$"
export TMPDIR="${SSD_ROOT}/dexter-work-20260912/tmp"
export CARGO_HOME="${BUILD_SCRATCH}/cargo_home"
export CARGO_TARGET_DIR="${BUILD_SCRATCH}/target"

mkdir -p "${TMPDIR}" "${CARGO_HOME}" "${CARGO_TARGET_DIR}" "${REPO_ROOT}/bin"
trap 'rm -rf "${BUILD_SCRATCH}"' EXIT

cargo test --manifest-path "${REPO_ROOT}/rust/gemma_pulse/Cargo.toml"
cargo build --release --manifest-path "${REPO_ROOT}/rust/gemma_pulse/Cargo.toml"

cp -f "${CARGO_TARGET_DIR}/release/gemma_pulse" "${REPO_ROOT}/bin/gemma-pulse"
chmod 755 "${REPO_ROOT}/bin/gemma-pulse"
sha256sum "${REPO_ROOT}/bin/gemma-pulse"
