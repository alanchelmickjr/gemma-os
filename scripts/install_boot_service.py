#!/usr/bin/env python3
"""Idempotently configures boot-time SSD mount (/etc/fstab) & gemma-os.service via EncryptedVault.

Zero plaintext credentials appear in arguments, files, or stdout:
uses VAULT_REF:host_sudo_password sealed in data/vault.aes256gcm.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from gemma_os.config import GemmaOSConfig  # noqa: E402
from gemma_os.vault import EncryptedVault  # noqa: E402

SSD_UUID = "c60f3495-69e9-4df7-aac4-0e1fc33e873f"
SSD_MOUNT = f"/media/robot/{SSD_UUID}"
FSTAB_LINE = (
    f"UUID={SSD_UUID} {SSD_MOUNT} ext4 "
    "defaults,nofail,x-systemd.device-timeout=20s 0 2"
)
SERVICE_SRC = os.path.join(REPO_ROOT, "deploy", "gemma-os.service")
SERVICE_DST = "/etc/systemd/system/gemma-os.service"


def _must_sudo(vault: EncryptedVault, argv: list, label: str) -> str:
    rc, out, err = vault.exec_sudo(argv, timeout_sec=30.0)
    if rc != 0:
        raise RuntimeError(f"{label} failed (rc={rc}): {err.strip() or out.strip()}")
    return out.strip()


def main() -> int:
    cfg = GemmaOSConfig.from_env()
    os.makedirs(cfg.tmp_dir, exist_ok=True)
    vault = EncryptedVault(cfg)

    # 1. Ensure mount directory exists and UUID is present in /etc/fstab (nofail-safe)
    _must_sudo(vault, ["mkdir", "-p", SSD_MOUNT], "mkdir SSD_MOUNT")
    with open("/etc/fstab", "r", encoding="utf-8") as fh:
        fstab_raw = fh.read()

    if SSD_UUID not in fstab_raw:
        staged_fstab = os.path.join(cfg.tmp_dir, "fstab.gemma_os.staged")
        updated = fstab_raw.rstrip("\n") + "\n" + FSTAB_LINE + "\n"
        with open(staged_fstab, "w", encoding="utf-8") as sfh:
            sfh.write(updated)
        _must_sudo(vault, ["cp", "/etc/fstab", "/etc/fstab.bak.gemma_os"], "backup /etc/fstab")
        _must_sudo(vault, ["install", "-m", "0644", "-o", "root", "-g", "root", staged_fstab, "/etc/fstab"], "update /etc/fstab")
        os.remove(staged_fstab)
        # Validate fstab syntax immediately without disrupting active mount
        _must_sudo(vault, ["mount", "-a"], "verify mount -a")
        fstab_status = "added"
    else:
        fstab_status = "already_present"

    # 2. Install & enable /etc/systemd/system/gemma-os.service
    _must_sudo(
        vault,
        ["install", "-m", "0644", "-o", "root", "-g", "root", SERVICE_SRC, SERVICE_DST],
        "install gemma-os.service",
    )
    _must_sudo(vault, ["systemctl", "daemon-reload"], "systemctl daemon-reload")
    _must_sudo(vault, ["systemctl", "enable", "gemma-os.service"], "systemctl enable gemma-os.service")
    _must_sudo(vault, ["systemctl", "restart", "gemma-os.service"], "systemctl restart gemma-os.service")

    enabled_out = _must_sudo(vault, ["systemctl", "is-enabled", "gemma-os.service"], "is-enabled")
    active_out = _must_sudo(vault, ["systemctl", "is-active", "gemma-os.service"], "is-active")
    print(
        f'{{"fstab": "{fstab_status}", "service": "gemma-os.service", '
        f'"enabled": "{enabled_out}", "active": "{active_out}"}}'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
