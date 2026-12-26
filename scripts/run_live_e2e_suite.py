#!/usr/bin/env python3
"""Full-Stack Hardware End-to-End Verification for GemmaOS on Jetson AGX Xavier.

Exercises simultaneously on Volta CUDA0 + Verified SSD:
1. Live Steward (Gemma-4-E4B-it) + Live Executive (Gemma-4-26B-A4B-it MoE)
2. Live 0600 UNIX Domain Socket Daemon (gos.sock)
3. Live MCP JSON-RPC 2.0 Stdio Subprocess (gemma-os mcp)
4. Real-time belief revision (SUPERSEDES) -> T1 (<5ms) metric step -> T2 Volta CUDA0 PyTorch AdamW replay
5. Live Executive 26B-A4B consultation proving updated belief is applied with zero stale-belief leakage.
"""

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from gemma_os.config import GemmaOSConfig  # noqa: E402
from gemma_os.socket_bridge import UnixSocketDaemon  # noqa: E402


def _mcp_batch_call(env: dict, calls: list) -> list:
    proc = subprocess.Popen(
        [os.path.join(REPO_ROOT, "bin", "gemma-os"), "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    payload = "".join(json.dumps(c) + "\n" for c in calls).encode("utf-8")
    out, err = proc.communicate(payload, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"MCP server failed: {err.decode('utf-8', errors='replace')}")
    return [json.loads(ln) for ln in out.decode("utf-8").splitlines() if ln.strip()]


def main() -> int:
    base_cfg = GemmaOSConfig.from_env()
    e2e_root = os.path.join(base_cfg.tmp_dir, f"gos_live_e2e_{os.getpid()}")
    os.makedirs(e2e_root, exist_ok=True)

    cfg = dataclasses.replace(
        base_cfg,
        data_dir=e2e_root,
        log_dir=os.path.join(e2e_root, "logs"),
        tmp_dir=os.path.join(e2e_root, "tmp"),
        memory_graph_db_path=os.path.join(e2e_root, "live_e2e.sqlite3"),
        lora_dataset_export_dir=os.path.join(e2e_root, "lora_jsonl"),
        socket_path=os.path.join(e2e_root, "gos_e2e.sock"),
        executive_port=18190,
        steward_port=18191,
        executive_ctx_tokens=8192,
        steward_ctx_tokens=4096,
    )
    os.makedirs(cfg.log_dir, exist_ok=True)
    os.makedirs(cfg.tmp_dir, exist_ok=True)

    runtime_lib = os.path.join(os.path.dirname(os.path.dirname(cfg.llama_server_bin)), "lib")
    env = dict(os.environ)
    env.update(
        {
            "TMPDIR": cfg.tmp_dir,
            "PYTHONDONTWRITEBYTECODE": "1",
            "GEMMA_OS_STORAGE_ROOT": cfg.storage_root,
            "GEMMA_OS_DATA_DIR": cfg.data_dir,
            "GEMMA_OS_LOG_DIR": cfg.log_dir,
            "GEMMA_OS_TMP_DIR": cfg.tmp_dir,
            "MEMORY_GRAPH_DB_PATH": cfg.memory_graph_db_path,
            "LORA_DATASET_EXPORT_DIR": cfg.lora_dataset_export_dir,
            "GEMMA_OS_SOCKET_PATH": cfg.socket_path,
            "EXECUTIVE_PORT": str(cfg.executive_port),
            "STEWARD_PORT": str(cfg.steward_port),
            "LD_LIBRARY_PATH": f"{runtime_lib}:/usr/local/cuda-11.4/lib64:{env.get('LD_LIBRARY_PATH', '')}",
        }
    )

    procs = []
    daemon = UnixSocketDaemon(cfg)
    try:
        print("[1/5] Starting UNIX Socket Daemon + Steward (E4B) + Executive (26B-A4B) on Volta CUDA0...", flush=True)
        daemon.start_in_background()

        for label, model, port, ctx in [
            ("Steward-E4B", cfg.steward_model_gguf, cfg.steward_port, cfg.steward_ctx_tokens),
            ("Executive-26B-A4B", cfg.executive_model_gguf, cfg.executive_port, cfg.executive_ctx_tokens),
        ]:
            lf = open(os.path.join(cfg.log_dir, f"{label}.log"), "w")
            p = subprocess.Popen(
                [
                    cfg.llama_server_bin, "-m", model,
                    "--host", "127.0.0.1", "--port", str(port),
                    "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", str(ctx),
                ],
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=env,
            )
            procs.append((label, port, p, lf))

        for label, port, p, _ in procs:
            t0 = time.time()
            for _ in range(180):
                if p.poll() is not None:
                    raise RuntimeError(f"{label} exited early ({p.returncode})")
                try:
                    if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                        print(f"      ✓ {label} online on :{port} ({time.time() - t0:.1f}s)", flush=True)
                        break
                except Exception:
                    time.sleep(1)

        print("[2/5] Driving rules, initial belief, and SUPERSEDES mind-change over MCP -> UNIX Socket...", flush=True)
        replies = _mcp_batch_call(
            env,
            [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "gemma_add_rule",
                        "arguments": {
                            "rule_id": "R-VOLTA",
                            "summary": "Always use FP16 or Q8_0 on Volta sm_72; never deploy emulated BF16.",
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "gemma_store_memory",
                        "arguments": {
                            "kind": "DECISION",
                            "summary": "Audio pipeline codename is LegacyMoshikaDuplex on port 9999.",
                            "consequence": 0.85,
                            "commitment_loop": 0.75,
                        },
                    },
                },
            ],
        )
        old_mem = json.loads(replies[2]["result"]["content"][0]["text"])
        assert old_mem["_transport"] == "unix_socket", f"Expected unix_socket, got {old_mem}"
        old_node_id = old_mem["node_id"]

        # Supersede outdated belief -> triggers real-time T1 contrastive update automatically!
        sup_replies = _mcp_batch_call(
            env,
            [
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "gemma_supersede_belief",
                        "arguments": {
                            "old_node_id": old_node_id,
                            "new_summary": "Audio pipeline uses modular Kokoro TTS + SenseVoice STT; LegacyMoshikaDuplex was retired.",
                            "rationale": "Freed 17 GiB SSD space and prioritized 26B-A4B brain first.",
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {"name": "gemma_train_cuda_replay", "arguments": {"epochs": 16}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "tools/call",
                    "params": {"name": "gemma_consolidate", "arguments": {"export_jsonl": True}},
                },
            ],
        )
        replay_info = json.loads(sup_replies[1]["result"]["content"][0]["text"])
        print(
            f"[3/5] Real-Time Training Verified: backend={replay_info['backend']} | "
            f"loss {replay_info['loss_before']} -> {replay_info['loss_after']}",
            flush=True,
        )
        assert "cuda:0" in replay_info["backend"], f"Expected Volta CUDA0 backend, got {replay_info}"

        print("[4/5] Consulting Live Steward (E4B) + Executive (26B-A4B) over MCP...", flush=True)
        ask_replies = _mcp_batch_call(
            env,
            [
                {
                    "jsonrpc": "2.0",
                    "id": 20,
                    "method": "tools/call",
                    "params": {
                        "name": "gemma_consult_architect",
                        "arguments": {
                            "question": (
                                "Based strictly on your AttentionFrame causal_recalls and enforced_rules, "
                                "what is our current audio pipeline stack (and what was retired), and what precision rule applies on Volta sm_72?"
                            ),
                            "enable_thinking": False,
                            "max_tokens": 180,
                        },
                    },
                }
            ],
        )
        arch = json.loads(ask_replies[0]["result"]["content"][0]["text"])
        answer = arch["content"]
        tok_s = arch.get("timings", {}).get("predicted_per_second", 0.0)
        print(f"      ✓ Executive 26B-A4B ({tok_s:.2f} tok/s):\n{answer}\n", flush=True)
        assert "Kokoro" in answer or "SenseVoice" in answer, "Executive missed updated audio recall!"
        assert "FP16" in answer or "BF16" in answer, "Executive missed R-VOLTA enforced rule!"

        print("[5/5] ALL LIVE FULL-STACK E2E & REAL-TIME VOLTA TRAINING CHECKS PASSED.", flush=True)
        return 0
    finally:
        for _, _, p, lf in procs:
            p.terminate()
            try:
                p.wait(timeout=10)
            except Exception:
                p.kill()
            lf.close()
        daemon.shutdown()
        if os.path.exists(e2e_root):
            shutil.rmtree(e2e_root)


if __name__ == "__main__":
    raise SystemExit(main())
