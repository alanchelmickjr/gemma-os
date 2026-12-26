# Real-Time Multi-Timescale Learning & Live E2E Verification Spec

> **Design Rule:** An always-on AI operating layer cannot shut down for hours every time its operator corrects a mistake—nor can naive unconstrained online weight updates be allowed to cause catastrophic forgetting or bypass boundary gates.

GemmaOS implements **three-timescale real-time learning**, coupled with a deterministic + live-GPU end-to-end verification harness.

---

## 1. Three-Timescale Real-Time Plasticity

| Timescale | Mechanism | Trigger | Latency | Hardware |
| :--- | :--- | :--- | ---: | :--- |
| **T1: Online Metric & Salience Plasticity** | Diagonal-bilinear + residual retrieval projection & outcome-error salience head (`OnlinePlasticityEngine`) | Every feedback / correction / `SUPERSEDES` / verified outcome | `<5 ms` | CPU / Unified RAM (persisted in SQLite WAL) |
| **T2: Idle Contrastive Replay** | Margin-ranking & TD outcome replay over `(query, positive_memory, superseded_negative)` triplets | `PHASE_IDLE_CONSOLIDATION` (after `IDLE_CONSOLIDATION_QUIET_SECONDS`) | `50–400 ms` | Volta `CUDA0` PyTorch (`${GEMMA_OS_STORAGE_ROOT}/miniforge3/envs/mother/bin/python`, `cuda: True Xavier`) + exact stdlib parity engine |
| **T3: Synaptic LoRA Crystallization** | Versioned LoRA adapter build from `consolidated_lessons.jsonl` + live `POST /lora-adapters` scale hot-swap | When `unapplied_lessons >= LORA_CRYSTALLIZE_THRESHOLD` | Background | Volta `CUDA0` (`FP16`, never `BF16`) under `SingleBusGpuArbiter` |

---

## 2. Mathematical Model for T1 & T2 Online Plasticity

### 2.1 Adaptive Feature-Weighted Retrieval Metric
Given L2-normalized embedding vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ and learned positive diagonal metric weights $\mathbf{w} \in \mathbb{R}_+^d$ (initialized to $\mathbf{1}_d$, mean-normalized after each step so cosine scale stays bounded in $[-1, 1]$):

$$\text{Sim}_{\mathbf{w}}(\mathbf{u}, \mathbf{v}) = \frac{\sum_{i=1}^d w_i u_i v_i}{\sqrt{\sum_{i=1}^d w_i u_i^2}\;\sqrt{\sum_{i=1}^d w_i v_i^2}}$$

When an operator accepts/verifies memory $v^+$ (or supersedes $v^-$ with $v^+$ via `SUPERSEDES` for context query $q$), GemmaOS minimizes the pairwise margin ranking loss with $L_2$ weight-decay regularization toward $\mathbf{1}_d$:

$$\mathcal{L}_{\text{rank}}(\mathbf{w}) = \max\!\Bigl(0,\; m - \bigl(\text{Sim}_{\mathbf{w}}(\mathbf{e}_q, \mathbf{e}_{v^+}) - \text{Sim}_{\mathbf{w}}(\mathbf{e}_q, \mathbf{e}_{v^-})\bigr)\Bigr) + \frac{\mu}{2}\|\mathbf{w} - \mathbf{1}_d\|_2^2$$

Where margin $m = \text{ONLINE_CONTRASTIVE_MARGIN}$, learning rate $\eta = \text{ONLINE_LEARNING_RATE}$, and regularization $\mu = \text{ONLINE_WEIGHT_DECAY}$ come strictly from `GemmaOSConfig`.

### 2.2 Safety Invariants Under Online Learning
1. **Invariant I Never Weakens:** Learned salience calibration weights cannot lift an unanchored subjective event above `SALIENCE_LLM_SUBJECTIVE_CAP`. Deterministic gate clamping runs *after* any learned estimator.
2. **Bounded Metric Stability:** Each coordinate $w_i$ is clamped to `[ONLINE_METRIC_MIN_WEIGHT, ONLINE_METRIC_MAX_WEIGHT]` and mean-normalized ($\frac{1}{d}\sum_i w_i = 1$) so embeddings never collapse or explode over months of 24/7 uptime.
3. **Atomic Snapshot & Rollback:** `learned_parameters` stores `(version, step_count, ema_loss, weights_blob, prev_weights_blob)`. If replay loss diverges, `rollback_parameters()` restores the previous verified state in one SQLite transaction.

---

## 3. T3 LoRA Hot-Swap Protocol (`llama-server`)

`llama-server` (`1.2.0-dev` compiled for `sm_72`) exposes `--lora-init-without-apply` and `POST /lora-adapters`:
1. During `PHASE_IDLE_CONSOLIDATION`, `SingleBusGpuArbiter` acquires exclusive Volta bus access so active inference never stalls.
2. Verified lessons from `consolidated_lessons.jsonl` are packaged into a versioned training manifest (`adapters/manifest_v<N>.json`).
3. Once a GGUF LoRA adapter artifact is verified by `StorageBoundaryGate` and SHA-256 hash check, the coordinator posts `[ {"id": slot_id, "scale": LORA_ACTIVE_SCALE} ]` to `http://127.0.0.1:<PORT>/lora-adapters`.

---

## 4. End-to-End Verification Matrix

1. **Unit & Deterministic Online Learning Tests (`tests/test_realtime_learning.py`):**
   * Contrastive metric update strictly decreases ranking loss and promotes verified/superseded truth over hard distractors.
   * Weight bounds (`[min_w, max_w]`, mean `1.0`), SQLite persistence across restarts, and instant atomic rollback.
   * Invariant I anti-salience-inflation clamp still holds after arbitrary online updates.
2. **Live Full-Stack Hardware E2E Test (`gemma-os e2e-live` / `tests/live_e2e_harness.py`):**
   * Boots `UnixSocketDaemon` (`0600` on SSD), connects via `Desktop/GemmaOS MCP` JSON-RPC stdio, verifies live `Steward-E4B` + `Executive-26B-A4B` cooperative turn on `CUDA0`, injects an operator correction + `SUPERSEDES` mind-change + online contrastive training step, runs idle consolidation, and verifies `Executive-26B-A4B` applies the updated belief with zero stale-memory leakage.
