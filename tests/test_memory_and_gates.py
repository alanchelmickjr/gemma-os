"""Verification suite for Desktop Gemma's Salience Graph, Proprioception & Gates.

All temporary SQLite WAL files and JSONL consolidation exports run strictly
under DESKTOP_GEMMA_TMP_DIR on the verified SSD—never /tmp or eMMC.
"""

import dataclasses
import json
import os
import shutil
import unittest

from desktop_gemma.config import DesktopGemmaConfig
from desktop_gemma.coordinator import CooperativeCoordinator, SingleBusGpuArbiter
from desktop_gemma.gates import (
    ArchitectReadOnlyGate,
    GateViolationError,
    StorageBoundaryGate,
    SubagentWorkOrder,
    SubagentWorkOrderGate,
    WriteLease,
)
from desktop_gemma.memory_graph import SalienceMemoryGraph
from desktop_gemma.proprioception import ProprioceptiveSnapshot
from desktop_gemma.salience import SalienceSignals, compute_initial_salience


class DesktopGemmaMemoryAndGatesTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = DesktopGemmaConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"dg_test_{os.getpid()}")
        os.makedirs(self.test_root, exist_ok=True)
        self.cfg = dataclasses.replace(
            base_cfg,
            data_dir=self.test_root,
            log_dir=os.path.join(self.test_root, "logs"),
            tmp_dir=os.path.join(self.test_root, "tmp"),
            memory_graph_db_path=os.path.join(self.test_root, "graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(self.test_root, "lora_jsonl"),
        )
        self.graph = SalienceMemoryGraph(self.cfg)

    def tearDown(self) -> None:
        self.graph.close()
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root)

    def test_invariant_1_anti_salience_inflation_clamping(self) -> None:
        # Pure unanchored LLM novelty/vibes MUST be clamped at SALIENCE_LLM_SUBJECTIVE_CAP (0.45)
        vibes_only = SalienceSignals(prediction_error=1.0)
        s_vibes = compute_initial_salience(vibes_only, self.cfg)
        self.assertLessEqual(s_vibes, self.cfg.salience_llm_subjective_cap)

        # Even if weights are tilted, unanchored signals cannot exceed cap
        tilted_cfg = dataclasses.replace(
            self.cfg,
            salience_weight_prediction_error=0.80,
            salience_weight_consequence=0.05,
            salience_weight_user_correction=0.05,
            salience_weight_commitment_loop=0.05,
            salience_weight_rule_touch=0.05,
        )
        tilted_cfg.validate()
        self.assertAlmostEqual(
            compute_initial_salience(SalienceSignals(prediction_error=1.0), tilted_cfg),
            tilted_cfg.salience_llm_subjective_cap,
        )

        # Hard deterministic anchors unlock high salience (>0.82 lock threshold)
        anchored = SalienceSignals(
            prediction_error=0.9,
            consequence=1.0,
            user_correction=1.0,
            commitment_loop=0.8,
            rule_touch=0.8,
        )
        s_anchored = compute_initial_salience(anchored, self.cfg)
        self.assertGreaterEqual(s_anchored, self.cfg.high_salience_lock_threshold)

    def test_coupled_decay_and_open_loop_immortality(self) -> None:
        t0 = 1_700_000_000.0
        noise_id = self.graph.ingest_node(
            kind="EPISODE",
            summary="Casual greeting about coffee",
            signals=SalienceSignals(prediction_error=0.30),
            now_epoch=t0,
        )
        loop_id = self.graph.ingest_node(
            kind="OPEN_LOOP",
            summary="Verify Volta WMMA tile sizing on 64K context",
            signals=SalienceSignals(commitment_loop=1.0, consequence=0.6),
            now_epoch=t0,
        )
        rule_id = self.graph.add_rule(
            "R-SSD",
            "All builds, models, and scratch files stay strictly on verified SSD.",
            now_epoch=t0,
        )

        # Advance 30 days: noise must prune during sleep consolidation, while OPEN_LOOP and RULE survive untouched
        t_30_days = t0 + 30.0 * 86400.0
        stats = self.graph.run_consolidation_cycle(now_epoch=t_30_days, export_jsonl=False)
        self.assertEqual(stats["pruned_nodes"], 1)

        open_loops = [lp["loop_id"] for lp in self.graph.list_open_loops()]
        self.assertIn(loop_id, open_loops)
        rules = [rl["rule_id"] for rl in self.graph.list_active_rules()]
        self.assertIn(rule_id, rules)

        recalls = self.graph.recall("coffee greeting", now_epoch=t_30_days)
        self.assertNotIn(noise_id, [r.node_id for r in recalls])

        # Explicitly closing the open loop removes it from active open_loops
        self.graph.close_open_loop(
            loop_id,
            resolution_summary="WMMA tile sizing verified at 17.3 tok/s on CUDA0.",
            now_epoch=t_30_days + 10.0,
        )
        self.assertNotIn(loop_id, [lp["loop_id"] for lp in self.graph.list_open_loops()])

    def test_cooperative_belief_revision_supersedes_cleanly(self) -> None:
        t0 = 1_700_000_000.0
        old_id = self.graph.ingest_node(
            kind="DECISION",
            summary="Deploy 16-container cloud MongoDB memory stack",
            signals=SalienceSignals(consequence=0.9, commitment_loop=0.8),
            now_epoch=t0,
        )
        new_id = self.graph.supersede_node(
            old_node_id=old_id,
            new_summary="Deploy embedded local SQLite WAL salience graph on Jetson SSD",
            rationale="Eliminates 16-container cloud bloat and keeps <2ms local AttentionFrame reads.",
            now_epoch=t0 + 60.0,
        )

        # Active recall must return ONLY the new belief, never the superseded belief as truth
        recalled_ids = [r.node_id for r in self.graph.recall("memory stack deployment", now_epoch=t0 + 120.0)]
        self.assertIn(new_id, recalled_ids)
        self.assertNotIn(old_id, recalled_ids)

        # Lineage audit still preserves full history of WHY it changed its mind
        lineage = self.graph.explain_belief_lineage(new_id)
        self.assertEqual(len(lineage), 2)
        self.assertEqual(lineage[0]["node_id"], new_id)
        self.assertEqual(lineage[0]["superseded_node_id"], old_id)
        self.assertEqual(lineage[1]["node_id"], old_id)
        self.assertEqual(lineage[1]["status"], "SUPERSEDED")

    def test_proprioceptive_state_boost_and_lora_consolidation_export(self) -> None:
        t0 = 1_700_000_000.0
        snap_cuda_fault = ProprioceptiveSnapshot(
            created_at_epoch=t0,
            repo_root="/home/robot/desktop-gemma",
            git_branch="feat/sm72-kernels",
            active_symbols=["ggml-cuda", "mmvq"],
            last_exit_code=1,
        )
        snap_other_repo = ProprioceptiveSnapshot(
            created_at_epoch=t0,
            repo_root="/home/robot/unrelated-web-ui",
            git_branch="feat/css",
            active_symbols=["Button.tsx"],
            last_exit_code=0,
        )

        n_match = self.graph.ingest_node(
            kind="CORRECTION",
            summary="Never use BF16 mmproj on Volta sm_72; always select F16 vision projector.",
            signals=SalienceSignals(
                prediction_error=0.9,
                consequence=1.0,
                user_correction=1.0,
                commitment_loop=0.9,
                rule_touch=1.0,
            ),
            snapshot=snap_cuda_fault,
            now_epoch=t0,
        )
        n_other = self.graph.ingest_node(
            kind="DECISION",
            summary="Use F16 color palette helpers in web chart",
            signals=SalienceSignals(consequence=0.8, user_correction=0.8),
            snapshot=snap_other_repo,
            now_epoch=t0,
        )

        recalls = self.graph.recall(
            "F16 projector failure",
            current_snapshot=snap_cuda_fault,
            now_epoch=t0 + 30.0,
        )
        self.assertGreaterEqual(len(recalls), 2)
        self.assertEqual(recalls[0].node_id, n_match)
        self.assertNotEqual(recalls[0].node_id, n_other)

        # High-salience CORRECTION must export cleanly to LoRA SFT JSONL during consolidation
        stats = self.graph.run_consolidation_cycle(now_epoch=t0 + 60.0, export_jsonl=True)
        self.assertEqual(stats["queued_lora_candidates"], 1)
        self.assertEqual(stats["exported_lora_records"], 1)
        jsonl_file = os.path.join(self.cfg.lora_dataset_export_dir, "consolidated_lessons.jsonl")
        self.assertTrue(os.path.isfile(jsonl_file))
        with open(jsonl_file, "r", encoding="utf-8") as fh:
            record = json.loads(fh.readline())
        self.assertEqual(record["node_id"], n_match)

    def test_attention_frame_slot_and_token_budget_eviction(self) -> None:
        tight_cfg = dataclasses.replace(
            self.cfg,
            attention_frame_max_recall_slots=3,
            attention_frame_max_tokens=260,
        )
        tight_graph = SalienceMemoryGraph(
            tight_cfg, db_path=os.path.join(self.test_root, "tight.sqlite3")
        )
        try:
            t0 = 1_700_000_000.0
            for idx in range(8):
                tight_graph.ingest_node(
                    kind="DECISION",
                    summary=f"Architectural note #{idx}: " + ("tensor routing detail " * 12),
                    signals=SalienceSignals(consequence=0.7, user_correction=0.5),
                    now_epoch=t0 + idx,
                )
            frame = tight_graph.build_attention_frame(
                query="tensor routing detail",
                scene_summary="Checking frame capacity limits",
                now_epoch=t0 + 100.0,
            )
            self.assertLessEqual(len(frame["causal_recalls"]), 3)
            self.assertEqual(frame["mode"], "ARCHITECT_READ_ONLY")
        finally:
            tight_graph.close()

    def test_deterministic_gates_storage_readonly_and_subagent_work_order(self) -> None:
        storage_gate = StorageBoundaryGate(self.cfg)
        with self.assertRaises(GateViolationError):
            storage_gate.assert_allowed_storage_path("/tmp/illegal_scratch.db")
        with self.assertRaises(GateViolationError):
            storage_gate.assert_allowed_storage_path("/home/robot/emmc_leak.sqlite3")

        ro_gate = ArchitectReadOnlyGate(self.cfg)
        # Blocked by default without a WriteLease
        with self.assertRaises(GateViolationError):
            ro_gate.assert_mutation_allowed("src/desktop_gemma/salience.py", lease=None)

        lease = WriteLease(
            lease_id="lease_01",
            repo_root=os.path.join(self.cfg.storage_root, "desktop-gemma"),
            allowed_paths=["src/desktop_gemma/"],
            forbidden_paths=["src/desktop_gemma/gates.py", ".env"],
            granted=True,
        )
        # Permitted inside allowed_paths
        ro_gate.assert_mutation_allowed("src/desktop_gemma/salience.py", lease=lease)
        # Blocked on forbidden_paths and outside allowed_paths
        with self.assertRaises(GateViolationError):
            ro_gate.assert_mutation_allowed("src/desktop_gemma/gates.py", lease=lease)
        with self.assertRaises(GateViolationError):
            ro_gate.assert_mutation_allowed("README.md", lease=lease)

        # Invariant II: SubagentWorkOrderGate blocks raw delegation, main branch, and out-of-scope diffs
        wo_gate = SubagentWorkOrderGate(self.cfg)
        with self.assertRaises(GateViolationError):
            wo_gate.validate_outbound_order(None)

        bad_main_order = SubagentWorkOrder(
            work_order_id="wo_bad",
            issued_by_frame_id="af_1",
            objective="Sneaky push to main",
            git_branch_required="main",
            repo_root=lease.repo_root,
            write_lease=lease,
        )
        with self.assertRaises(GateViolationError):
            wo_gate.validate_outbound_order(bad_main_order)

        good_order = dataclasses.replace(bad_main_order, git_branch_required="feat/subagent-task")
        wo_gate.validate_outbound_order(good_order)
        wo_gate.verify_returned_changes(
            good_order,
            changed_paths=["src/desktop_gemma/salience.py"],
            active_branch="feat/subagent-task",
        )
        with self.assertRaises(GateViolationError):
            wo_gate.verify_returned_changes(
                good_order,
                changed_paths=["src/desktop_gemma/salience.py", "UNSOLICITED_FILE.md"],
                active_branch="feat/subagent-task",
            )

    def test_cooperative_coordinator_offline_pre_frame_and_bus_lock(self) -> None:
        arbiter = SingleBusGpuArbiter(self.cfg)
        coord = CooperativeCoordinator(self.cfg, self.graph, arbiter=arbiter)
        self.graph.add_rule("R-001", "Never write scratch files to system eMMC.")
        frame = coord.curate_pre_turn_frame(
            "Stop putting cache files on root disk; remember to audit thermal throttling next.",
            repo_root=os.path.join(self.cfg.storage_root, "desktop-gemma"),
            last_exit_code=1,
            use_live_steward_if_up=False,
        )
        self.assertIn("frame_id", frame)
        self.assertTrue(any("R-001" in r for r in frame["enforced_rules"]))
        self.assertGreaterEqual(len(frame["causal_recalls"]), 1)


if __name__ == "__main__":
    unittest.main()
