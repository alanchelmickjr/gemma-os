#!/usr/bin/env bash
# Turnkey Open-Source Jetson AGX Xavier / Linux Bootstrap & Preflight Doctor for GemmaOS (Gemma-Prime).
# Usage:
#   ./scripts/bootstrap_jetson.sh --check-only                  # Non-mutating preflight audit
#   GEMMA_OS_STORAGE_ROOT=/mnt/nvme ./scripts/bootstrap_jetson.sh  # Full SSD setup + Rust gemma-pulse build
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:---setup}"

# 1. Resolve SSD / NVMe storage root (never fall back to eMMC /tmp for scratch/builds)
if [[ -z "${GEMMA_OS_STORAGE_ROOT:-}" ]]; then
  if [[ -f "${REPO_ROOT}/.env" ]]; then
    # shellcheck disable=SC1091
    set -a && source "${REPO_ROOT}/.env" && set +a
  fi
fi
STORAGE_ROOT="${GEMMA_OS_STORAGE_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"

echo "=== GemmaOS (Gemma-Prime) Jetson / Linux Preflight & Bootstrap ==="
echo "Repo Root    : ${REPO_ROOT}"
echo "Storage Root : ${STORAGE_ROOT}"

if [[ ! -d "${STORAGE_ROOT}" ]]; then
  echo "[ERROR] Storage root '${STORAGE_ROOT}' is not mounted or accessible." >&2
  echo "Set GEMMA_OS_STORAGE_ROOT=/path/to/mounted/ssd before running." >&2
  exit 1
fi

FREE_MIB="$(df -Pm "${STORAGE_ROOT}" | awk 'NR==2 {print $4}')"
echo "[OK] Storage mount verified (${FREE_MIB} MiB free on ${STORAGE_ROOT})"

# 2. Verify core Linux / Jetson runtime prerequisites
MISSING=()
for bin in python3 bwrap openssl sqlite3 git cargo rustc; do
  if ! command -v "${bin}" >/dev/null 2>&1; then
    MISSING+=("${bin}")
  fi
done

if (( ${#MISSING[@]} > 0 )); then
  echo "[ERROR] Missing required system binaries: ${MISSING[*]}" >&2
  echo "On Ubuntu / JetPack: sudo apt-get install -y python3 bubblewrap openssl sqlite3 git rustc cargo poppler-utils" >&2
  exit 1
fi
echo "[OK] Core binaries present (python3, bwrap, openssl, sqlite3, git, rustc, cargo)"

# 3. Verify Herdr >= 0.9.5 multi-agent terminal runtime (https://github.com/herdrdev/herdr)
if ! "${REPO_ROOT}/scripts/ensure_herdr.sh" --check; then
  if [[ "${MODE}" == "--install-herdr" ]]; then
    GEMMA_OS_STORAGE_ROOT="${STORAGE_ROOT}" "${REPO_ROOT}/scripts/ensure_herdr.sh" --install
  else
    echo "[NOTE] Run './scripts/bootstrap_jetson.sh --install-herdr' to install Herdr automatically."
  fi
fi

if [[ "${MODE}" == "--check-only" ]]; then
  echo "=== Preflight check complete (--check-only) ==="
  exit 0
fi

# 4. Initialize SSD directories & .env if absent
mkdir -p "${STORAGE_ROOT}/gemma-os/data" "${STORAGE_ROOT}/gemma-os/logs" "${STORAGE_ROOT}/gemma-os/tmp"
if [[ ! -f "${REPO_ROOT}/.env" && -f "${REPO_ROOT}/.env.example" ]]; then
  sed "s|^GEMMA_OS_STORAGE_ROOT=.*|GEMMA_OS_STORAGE_ROOT=${STORAGE_ROOT}|" "${REPO_ROOT}/.env.example" > "${REPO_ROOT}/.env"
  echo "[OK] Created ${REPO_ROOT}/.env pointing to ${STORAGE_ROOT}"
fi

# 5. Build zero-dependency native ARM64/x86_64 Rust `bin/gemma-pulse` daemon on SSD
echo "[BUILD] Compiling native Rust gemma-pulse autonomous core on SSD ..."
GEMMA_OS_STORAGE_ROOT="${STORAGE_ROOT}" "${REPO_ROOT}/scripts/build_gemma_pulse.sh"

# 6. Symlink ~/.local/bin/gemma-os -> bin/gemma-os CLI & MCP wrapper
mkdir -p "${HOME}/.local/bin"
chmod 755 "${REPO_ROOT}/bin/gemma-os"
ln -sfn "${REPO_ROOT}/bin/gemma-os" "${HOME}/.local/bin/gemma-os"
echo "[OK] Linked CLI & MCP entrypoint ${HOME}/.local/bin/gemma-os -> ${REPO_ROOT}/bin/gemma-os"

cat <<EOF

=== GemmaOS Bootstrap Complete ===
1. Start GemmaOS + Command Deck (:8095) + Rust gemma-pulse (boots DISARMED):
     ~/.local/bin/gemma-os up
2. Wire GemmaOS MCP server into your Herdr coding agents ('agy', 'codex', 'claude'):
     codex mcp add gemma-os -- ~/.local/bin/gemma-os mcp
     claude mcp add gemma-os -- ~/.local/bin/gemma-os mcp
3. Run the full SSD verification suite:
     TMPDIR=${STORAGE_ROOT}/gemma-os/tmp PYTHONPATH=${REPO_ROOT}/src python3 -B -m unittest discover -s ${REPO_ROOT}/tests -v
EOF
