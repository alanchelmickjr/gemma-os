"""Tests for AES-256-GCM EncryptedVault, 4-Tier Memory Priorities, and PowerConf HID LEDs.

All temporary SQLite WAL databases, vault envelopes, keys, and synthetic sysfs trees
execute strictly under GEMMA_OS_TMP_DIR on the verified SSD.
"""

import base64
import dataclasses
import json
import os
import shutil
import stat
import unittest
from typing import List, Tuple

from gemma_os.config import GemmaOSConfig
from gemma_os.duplex_audio import (
    PowerConfLedController,
    discover_powerconf_hidraw,
)
from gemma_os.gates import GateViolationError
from gemma_os.memory_graph import SalienceMemoryGraph
from gemma_os.salience import SalienceSignals
from gemma_os.socket_bridge import GemmaOSService
from gemma_os.vault import (
    EncryptedVault,
    VaultIntegrityError,
    scrub_potential_secrets,
)


class VaultPrioritiesAndPowerConfLedsTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = GemmaOSConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"gos_vault_led_test_{os.getpid()}")
        os.makedirs(self.test_root, exist_ok=True)
        self.cfg = dataclasses.replace(
            base_cfg,
            data_dir=self.test_root,
            log_dir=os.path.join(self.test_root, "logs"),
            tmp_dir=os.path.join(self.test_root, "tmp"),
            memory_graph_db_path=os.path.join(self.test_root, "vault_graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(self.test_root, "lora_jsonl"),
            socket_path=os.path.join(self.test_root, "gos_vault.sock"),
        )

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root)

    def test_encrypted_vault_aes256gcm_permissions_tamper_and_storage_gate(self) -> None:
        # StorageBoundaryGate must reject placing vault or key on system /tmp
        with self.assertRaises(GateViolationError):
            EncryptedVault(
                self.cfg,
                vault_path="/tmp/forbidden_vault.aes256gcm",
                key_path=os.path.join(self.test_root, ".vault.key"),
            )

        vault = EncryptedVault(self.cfg)
        synthetic_secret = "SyntheticVaultFixture_DoNotLeak_42!"
        meta = vault.set_secret(
            "unit_test_capability",
            synthetic_secret,
            description="Synthetic privileged test fixture",
        )
        self.assertEqual(meta["vault_ref"], "VAULT_REF:unit_test_capability")

        key_mode = stat.S_IMODE(os.stat(vault.key_path).st_mode)
        vault_mode = stat.S_IMODE(os.stat(vault.vault_path).st_mode)
        self.assertEqual(key_mode, 0o400)
        self.assertEqual(vault_mode, 0o600)

        # Raw disk envelope must never contain plaintext secret
        with open(vault.vault_path, "r", encoding="utf-8") as fh:
            raw_on_disk = fh.read()
        self.assertNotIn(synthetic_secret, raw_on_disk)

        # Metadata listing must never expose secret value
        listed = vault.list_metadata()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["vault_ref"], "VAULT_REF:unit_test_capability")
        self.assertNotIn("secret", listed[0])
        self.assertNotIn(synthetic_secret, json.dumps(listed))

        # Round-trip decrypt via fresh EncryptedVault instance
        reopened = EncryptedVault(self.cfg)
        self.assertTrue(reopened.has_secret("unit_test_capability"))
        self.assertEqual(reopened.get_secret("unit_test_capability"), synthetic_secret)

        # Flipping 1 bit in GCM authentication tag must trigger VaultIntegrityError
        envelope = json.loads(raw_on_disk)
        tag_bytes = bytearray(base64.b64decode(envelope["tag"]))
        tag_bytes[0] ^= 0x01
        envelope["tag"] = base64.b64encode(bytes(tag_bytes)).decode("ascii")
        with open(vault.vault_path, "w", encoding="utf-8") as fh:
            json.dump(envelope, fh)

        with self.assertRaises(VaultIntegrityError):
            reopened.get_secret("unit_test_capability")

    def test_secret_scrubbing_gate_and_vault_capability_pointer_via_rpc(self) -> None:
        fake_ghp = "ghp_" + ("A" * 28)
        fake_sk = "sk-" + ("b" * 28)
        dirty = f"Deploy with token {fake_ghp}, key {fake_sk}, and password= SuperFakePass99"
        cleaned = scrub_potential_secrets(dirty)
        self.assertNotIn(fake_ghp, cleaned)
        self.assertNotIn(fake_sk, cleaned)
        self.assertNotIn("SuperFakePass99", cleaned)
        self.assertIn("[REDACTED_BY_VAULT_GATE]", cleaned)

        svc = GemmaOSService(self.cfg)
        try:
            # Storing dirty text via RPC must persist redacted summary only
            stored = svc.handle(
                "store_memory",
                {
                    "kind": "EPISODE",
                    "summary": dirty,
                    "priority": "EPISODIC_STANDARD",
                },
            )
            row = svc.graph._conn.execute(
                "SELECT summary FROM memory_nodes WHERE node_id = ?",
                (stored["node_id"],),
            ).fetchone()
            self.assertNotIn(fake_ghp, row["summary"])
            self.assertNotIn("SuperFakePass99", row["summary"])

            # Rules and supersede must also scrub inline secrets
            svc.handle(
                "add_rule",
                {
                    "rule_id": "rule_no_inline_pwd",
                    "summary": "Never echo password=PlaintextRuleSecret in logs",
                },
            )
            rule_row = svc.graph._conn.execute(
                "SELECT summary FROM memory_nodes WHERE node_id = 'rule_no_inline_pwd'"
            ).fetchone()
            self.assertNotIn("PlaintextRuleSecret", rule_row["summary"])

            # Sealing a secret via vault_set registers CRITICAL_LOCKED VAULT_REF pointer
            synthetic_cred = "SyntheticRootFixture_8877"
            v_res = svc.handle(
                "vault_set",
                {
                    "key_name": "synthetic_sudo_cap",
                    "secret_value": synthetic_cred,
                    "description": "Host root administration capability via vaulted sudo",
                },
            )
            self.assertEqual(v_res["pointer_node_id"], "VAULT_REF:synthetic_sudo_cap")
            self.assertNotIn(synthetic_cred, json.dumps(v_res))

            ptr_row = svc.graph._conn.execute(
                "SELECT summary, salience_init, decay_lambda, status FROM memory_nodes WHERE node_id = ?",
                ("VAULT_REF:synthetic_sudo_cap",),
            ).fetchone()
            self.assertEqual(ptr_row["status"], "ACTIVE")
            self.assertAlmostEqual(float(ptr_row["salience_init"]), 1.0, places=6)
            self.assertAlmostEqual(float(ptr_row["decay_lambda"]), 0.0, places=8)
            self.assertNotIn(synthetic_cred, ptr_row["summary"])

            v_list = svc.handle("vault_list", {})
            self.assertEqual(len(v_list["vault_keys"]), 1)
            self.assertNotIn(synthetic_cred, json.dumps(v_list))
        finally:
            svc.close()

    def test_four_tier_memory_priorities_retention_and_pruning(self) -> None:
        graph = SalienceMemoryGraph(self.cfg)
        try:
            t0 = 1_700_000_000.0
            low_sig = SalienceSignals(prediction_error=0.2, consequence=0.1)

            with self.assertRaises(ValueError):
                graph.ingest_node(
                    kind="EPISODE",
                    summary="Invalid priority check",
                    signals=low_sig,
                    priority="NON_EXISTENT_TIER",
                    now_epoch=t0,
                )

            id_crit = graph.ingest_node(
                kind="PROCEDURAL",
                summary="Immortal vault capability pointer",
                signals=low_sig,
                priority="CRITICAL_LOCKED",
                now_epoch=t0,
            )
            id_high = graph.ingest_node(
                kind="DECISION",
                summary="Operational hardware quirk for PowerConf PulseAudio",
                signals=low_sig,
                priority="OPERATIONAL_HIGH",
                now_epoch=t0,
            )
            id_noise = graph.ingest_node(
                kind="EPISODE",
                summary="Transient hello microphone check",
                signals=SalienceSignals(prediction_error=0.8, consequence=0.8),
                priority="EPHEMERAL_NOISE",
                now_epoch=t0,
            )

            # Advance 30 days and run idle consolidation
            thirty_days_later = t0 + (30.0 * 86400.0)
            graph.run_consolidation_cycle(now_epoch=thirty_days_later)

            statuses = {
                r["node_id"]: r["status"]
                for r in graph._conn.execute(
                    "SELECT node_id, status FROM memory_nodes WHERE node_id IN (?, ?, ?)",
                    (id_crit, id_high, id_noise),
                ).fetchall()
            }
            self.assertEqual(statuses[id_crit], "ACTIVE")
            self.assertEqual(statuses[id_high], "ACTIVE")
            self.assertEqual(statuses[id_noise], "PRUNED")
        finally:
            graph.close()

    def test_powerconf_hidraw_sysfs_discovery_and_led_state_machine(self) -> None:
        fake_sysfs = os.path.join(self.test_root, "sys_class_hidraw")
        fake_dev = os.path.join(self.test_root, "dev")
        os.makedirs(os.path.join(fake_sysfs, "hidraw0", "device"), exist_ok=True)
        os.makedirs(os.path.join(fake_sysfs, "hidraw9", "device"), exist_ok=True)
        os.makedirs(fake_dev, exist_ok=True)

        with open(os.path.join(fake_sysfs, "hidraw0", "device", "uevent"), "w", encoding="utf-8") as fh:
            fh.write("DRIVER=hid-generic\nHID_ID=0003:0000046D:0000C548\nHID_NAME=Logitech USB Receiver\n")
        with open(os.path.join(fake_sysfs, "hidraw9", "device", "uevent"), "w", encoding="utf-8") as fh:
            fh.write("DRIVER=hid-generic\nHID_ID=0003:0000291A:00003301\nHID_NAME=Anker PowerConf\n")

        for node in ("hidraw0", "hidraw9"):
            with open(os.path.join(fake_dev, node), "wb") as dfh:
                dfh.write(b"")

        found = discover_powerconf_hidraw(
            vendor_hex="291a",
            product_hex="3301",
            sysfs_hidraw_root=fake_sysfs,
            dev_root=fake_dev,
        )
        expected_dev = os.path.join(fake_dev, "hidraw9")
        self.assertEqual(found, expected_dev)

        emitted: List[Tuple[str, bytes]] = []

        def _capture_write(path: str, payload: bytes) -> int:
            emitted.append((path, payload))
            return len(payload)

        incoming_packets: List[bytes] = []
        leds = PowerConfLedController(
            self.cfg,
            hidraw_path=expected_dev,
            write_report_fn=_capture_write,
            read_reports_fn=lambda _path: [incoming_packets.pop(0) for _ in range(len(incoming_packets))],
        )
        self.assertTrue(leds.set_state("LISTENING"))
        self.assertTrue(leds.set_state("THINKING"))
        # If TTS completion fires late while already THINKING, transition_if must NOT clobber THINKING!
        self.assertFalse(leds.transition_if("SPEAKING", "LISTENING"))
        self.assertEqual(leds.current_state, "THINKING")

        self.assertTrue(leds.set_state("SPEAKING"))
        self.assertTrue(leds.transition_if("SPEAKING", "LISTENING"))
        self.assertEqual(leds.current_state, "LISTENING")

        self.assertTrue(leds.set_state("MUTED"))
        leds.close()

        self.assertEqual(
            [payload for _, payload in emitted],
            [
                b"\x02\x11\x00",  # LISTENING (Off-Hook | Mic -> Blue DOA Ring)
                b"\x02\x09\x00",  # THINKING (Off-Hook | Hold)
                b"\x02\x05\x00",  # SPEAKING (Off-Hook | Ring -> Green Ring)
                b"\x02\x11\x00",  # transition_if SPEAKING -> LISTENING
                b"\x02\x03\x00",  # MUTED (Off-Hook | Mute -> Red Ring)
                b"\x02\x00\x00",  # OFF on close()
            ],
        )

        # Physical button polling: 02 03 00 (Hook Switch + Line Busy echo) must NOT trigger mute when unmuted;
        # 02 07 00 (PhoneMute=1) transitions False -> True, and 02 03 00 (PhoneMute=0) transitions True -> False!
        incoming_packets.extend([b"\x02\x03\x00"])
        self.assertIsNone(leds.poll_hardware_mute_state(False))
        incoming_packets.extend([b"\x02\x07\x00"])
        self.assertIs(leds.poll_hardware_mute_state(False), True)
        incoming_packets.extend([b"\x02\x03\x00"])
        self.assertIs(leds.poll_hardware_mute_state(True), False)
        incoming_packets.extend([b"\x01\x04"])
        self.assertIs(leds.poll_hardware_mute_state(False), True)

        # Graceful degradation when no HID device is attached or permission fails
        def _fail_write(_path: str, _payload: bytes) -> int:
            raise OSError("Simulated unplugged HID device")

        disconnected = PowerConfLedController(
            self.cfg,
            hidraw_path=expected_dev,
            write_report_fn=_fail_write,
        )
        self.assertFalse(disconnected.set_state("LISTENING"))


if __name__ == "__main__":
    unittest.main()
