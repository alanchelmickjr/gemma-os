"""Tests for Python, TypeScript/JS, and Rust Structural Code-Intelligence Outliner (TSK-011)."""

import dataclasses
import json
import os
import shutil
import unittest

from gemma_os.config import GemmaOSConfig
from gemma_os.socket_bridge import GemmaOSService


class MultiLanguageCodeIntelTest(unittest.TestCase):
    def setUp(self) -> None:
        base_cfg = GemmaOSConfig.from_env()
        self.test_root = os.path.join(base_cfg.tmp_dir, f"gos_code_intel_{os.getpid()}_{id(self)}")
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root)
        os.makedirs(self.test_root, exist_ok=True)
        data_dir = os.path.join(self.test_root, "data")
        self.cfg = dataclasses.replace(
            base_cfg,
            storage_root=self.test_root,
            data_dir=data_dir,
            log_dir=os.path.join(self.test_root, "logs"),
            tmp_dir=os.path.join(self.test_root, "tmp"),
            memory_graph_db_path=os.path.join(data_dir, "ci_graph.sqlite3"),
            lora_dataset_export_dir=os.path.join(data_dir, "consolidation_jsonl"),
            socket_path=os.path.join(data_dir, "gos.sock"),
            sandbox_home_dir=os.path.join(data_dir, "sb_home"),
            sandbox_tmp_dir=os.path.join(self.test_root, "tmp", "sb_tmp"),
        )
        self.proj_dir = os.path.join(self.test_root, "polyglot_fixture")
        os.makedirs(os.path.join(self.proj_dir, "src"), exist_ok=True)

    def tearDown(self) -> None:
        if os.path.exists(self.test_root):
            shutil.rmtree(self.test_root, ignore_errors=True)

    def test_python_typescript_and_rust_outlines_and_boundary_safety(self) -> None:
        py_file = os.path.join(self.proj_dir, "src", "engine.py")
        with open(py_file, "w", encoding="utf-8") as fh:
            fh.write(
                "from dataclasses import dataclass\n"
                "from typing import List\n\n"
                "@dataclass(frozen=True)\n"
                "class FrameBudget:\n"
                "    max_slots: int\n"
                "    def clamp(self, items: List[str]) -> List[str]:\n"
                "        return items[: self.max_slots]\n\n"
                "async def stream_frames(limit: int = 4) -> int:\n"
                "    return limit\n"
            )

        ts_file = os.path.join(self.proj_dir, "src", "deck.tsx")
        with open(ts_file, "w", encoding="utf-8") as fh:
            fh.write(
                "import { useState } from 'react';\n\n"
                "export interface GaugeProps {\n"
                "  label: string;\n"
                "  value: number;\n"
                "}\n\n"
                "export class TelemetryBus {\n"
                "  async pollState(endpoint: string): Promise<GaugeProps> {\n"
                "    return { label: endpoint, value: 1 };\n"
                "  }\n"
                "}\n\n"
                "export const BrassGauge = ({ label, value }: GaugeProps) => {\n"
                "  return null;\n"
                "};\n"
            )

        rs_file = os.path.join(self.proj_dir, "src", "lib.rs")
        with open(rs_file, "w", encoding="utf-8") as fh:
            fh.write(
                "use std::sync::Arc;\n\n"
                "#[derive(Debug, Clone)]\n"
                "pub struct RingBuffer<T> {\n"
                "    cap: usize,\n"
                "    _marker: std::marker::PhantomData<T>,\n"
                "}\n\n"
                "pub trait AcousticFilter: Send + Sync {\n"
                "    fn process_frame(&mut self, pcm: &[f32]) -> Result<Vec<f32>, String>;\n"
                "}\n\n"
                "impl<T: Send + Sync> RingBuffer<T> {\n"
                "    pub fn with_capacity(cap: usize) -> Self {\n"
                "        Self { cap, _marker: std::marker::PhantomData }\n"
                "    }\n"
                "}\n"
            )

        cargo_file = os.path.join(self.proj_dir, "Cargo.toml")
        with open(cargo_file, "w", encoding="utf-8") as fh:
            fh.write(
                "[package]\n"
                'name = "gemma-audio-core"\n'
                'version = "0.1.0"\n'
                'edition = "2021"\n\n'
                "[dependencies]\n"
                'tokio = { version = "1", features = ["rt"] }\n'
            )

        pkg_file = os.path.join(self.proj_dir, "package.json")
        with open(pkg_file, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "name": "steampunk-ui",
                    "type": "module",
                    "scripts": {"build": "tsc"},
                    "dependencies": {"react": "^18.3.0"},
                },
                fh,
            )

        svc = GemmaOSService(self.cfg)
        try:
            # 1. Python AST outline
            py_out = svc.handle("symbol_outline", {"path": py_file})
            self.assertTrue(py_out["ok"])
            self.assertEqual(py_out["language"], "python")
            self.assertIn("dataclass", py_out["idioms"])
            self.assertIn("async/await", py_out["idioms"])
            self.assertEqual(py_out["symbols"][0]["name"], "FrameBudget")
            self.assertEqual(py_out["symbols"][0]["methods"][0]["name"], "clamp")
            self.assertEqual(py_out["symbols"][1]["name"], "stream_frames")

            # 2. TypeScript / TSX outline
            ts_out = svc.handle("symbol_outline", {"path": ts_file})
            self.assertTrue(ts_out["ok"])
            self.assertEqual(ts_out["language"], "typescript")
            self.assertIn("typescript_type_system", ts_out["idioms"])
            self.assertIn("jsx_component", ts_out["idioms"])
            ts_names = [s["name"] for s in ts_out["symbols"]]
            self.assertIn("GaugeProps", ts_names)
            self.assertIn("TelemetryBus", ts_names)
            self.assertIn("BrassGauge", ts_names)

            # 3. Rust source + Cargo.toml outline
            rs_out = svc.handle("symbol_outline", {"path": rs_file})
            self.assertTrue(rs_out["ok"])
            self.assertEqual(rs_out["language"], "rust")
            self.assertIn("derive_macros", rs_out["idioms"])
            self.assertIn("trait_polymorphism", rs_out["idioms"])
            self.assertIn("result_error_propagation", rs_out["idioms"])
            self.assertIn("send_sync_concurrency", rs_out["idioms"])
            rs_kinds = {(s["kind"], s["name"]) for s in rs_out["symbols"]}
            self.assertIn(("struct", "RingBuffer"), rs_kinds)
            self.assertIn(("trait", "AcousticFilter"), rs_kinds)

            cargo_out = svc.handle("symbol_outline", {"path": cargo_file})
            self.assertTrue(cargo_out["ok"])
            self.assertEqual(cargo_out["ecosystem"], "rust_cargo")
            self.assertEqual(cargo_out["metadata"]["edition"], "2021")
            self.assertIn("tokio", cargo_out["dependencies"])

            # 4. Directory polyglot summary
            dir_out = svc.handle("symbol_outline", {"path": self.proj_dir})
            self.assertTrue(dir_out["ok"])
            self.assertEqual(dir_out["kind"], "directory_outline")
            self.assertEqual(
                dir_out["language_file_counts"],
                {"python": 1, "typescript": 1, "rust": 1},
            )
            self.assertEqual(len(dir_out["manifests"]), 2)

            # 5. Boundary safety: blocked on .env and vault files
            env_path = os.path.join(self.proj_dir, ".env")
            with open(env_path, "w", encoding="utf-8") as fh:
                fh.write("SECRET=1\n")
            blocked = svc.handle("symbol_outline", {"path": env_path})
            self.assertFalse(blocked["ok"])
            self.assertIn("blocked", blocked["error"].lower())
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
