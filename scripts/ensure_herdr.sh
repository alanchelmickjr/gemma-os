#!/usr/bin/env bash
# Preflight checker & installer for Herdr (https://github.com/herdrdev/herdr / https://herdr.dev),
# the required terminal agent runtime powering Gemma-Prime's White House Red Phone (`agy`, `codex`, `claude`).
set -euo pipefail

MIN_VERSION="0.9.5"
MODE="${1:---check}"
HERDR_BIN="${HERDR_BIN:-${HOME}/.local/bin/herdr}"
if [[ ! -x "${HERDR_BIN}" ]] && command -v herdr >/dev/null 2>&1; then
  HERDR_BIN="$(command -v herdr)"
fi

version_ge() {
  # Returns 0 if $1 >= $2 using sort -V
  [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" == "$2" ]]
}

check_herdr() {
  if [[ ! -x "${HERDR_BIN}" ]]; then
    return 1
  fi
  local raw_ver
  raw_ver="$("${HERDR_BIN}" --version 2>/dev/null | awk '{print $NF}' | head -n1)"
  if [[ -z "${raw_ver}" ]]; then
    return 1
  fi
  if version_ge "${raw_ver}" "${MIN_VERSION}"; then
    echo "[OK] herdr ${raw_ver} (>= ${MIN_VERSION}) found at ${HERDR_BIN}"
    return 0
  fi
  echo "[WARN] herdr ${raw_ver} at ${HERDR_BIN} is older than required ${MIN_VERSION}" >&2
  return 2
}

if [[ "${MODE}" == "--check" ]]; then
  if check_herdr; then
    exit 0
  fi
  cat >&2 <<EOF
[MISSING] GemmaOS multi-agent orchestration requires Herdr >= ${MIN_VERSION} (https://github.com/herdrdev/herdr).
Install or upgrade with:
  ./scripts/ensure_herdr.sh --install
  # or directly: curl -fsSL https://herdr.dev/install.sh | sh
EOF
  exit 1
elif [[ "${MODE}" == "--install" ]]; then
  if check_herdr; then
    exit 0
  fi
  if [[ -n "${GEMMA_OS_STORAGE_ROOT:-}" && -d "${GEMMA_OS_STORAGE_ROOT}" ]]; then
    export TMPDIR="${GEMMA_OS_STORAGE_ROOT}/gemma-os/tmp"
    mkdir -p "${TMPDIR}"
  fi
  echo "[INSTALL] Installing Herdr runtime from https://herdr.dev/install.sh ..."
  curl -fsSL https://herdr.dev/install.sh | sh
  HERDR_BIN="${HOME}/.local/bin/herdr"
  check_herdr
else
  echo "Usage: $0 [--check | --install]" >&2
  exit 2
fi
