"""Three-Timescale Real-Time Plasticity, Volta CUDA0 Replay & LoRA Hot-Swap Engine.

Implements docs/REALTIME_TRAINING_AND_E2E_TESTS.md:
- T1 (<5 ms): Analytic quotient-rule gradient step on diagonal bilinear retrieval
  metric weights w in R_+^d upon every operator correction, feedback, or SUPERSEDES.
- T2 (Idle GPU phase): Batch AdamW contrastive replay on NVIDIA Jetson Volta CUDA0
  via TRAINER_PYTHON_BIN (with exact analytic parity fallback) gated by SingleBusGpuArbiter.
- T3 (Synaptic LoRA hot-swap): Zero-downtime POST /lora-adapters scale updates on llama-server.
- Atomic SQLite WAL checkpointing with 1-transaction rollback_parameters().
"""

import json
import math
import os
import sqlite3
import subprocess
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import GemmaOSConfig
from .salience import pack_f32, unpack_f32
from .wakeword import make_background_yield_preexec

_TRAINER_DDL = """
CREATE TABLE IF NOT EXISTS learned_parameters (
    param_key         TEXT    PRIMARY KEY,
    version           INTEGER NOT NULL DEFAULT 1,
    step_count        INTEGER NOT NULL DEFAULT 0,
    ema_loss          REAL    NOT NULL DEFAULT 0.0,
    weights_f32       BLOB    NOT NULL,
    prev_weights_f32  BLOB,
    updated_at_epoch  REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS contrastive_triplets (
    triplet_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at_epoch  REAL    NOT NULL,
    query_f32         BLOB    NOT NULL,
    pos_f32           BLOB    NOT NULL,
    neg_f32           BLOB    NOT NULL,
    replayed_cuda     INTEGER NOT NULL DEFAULT 0
);
"""

_METRIC_PARAM_KEY = "diagonal_retrieval_metric_v1"
_EPS = 1e-12


def weighted_cosine_similarity(
    a: Sequence[float],
    b: Sequence[float],
    w: Sequence[float],
) -> float:
    """Computes Sim_w(a, b) = (sum w_i a_i b_i) / (sqrt(sum w_i a_i^2) * sqrt(sum w_i b_i^2))."""
    if not a or not b or len(a) != len(b):
        return 0.0
    if not w or len(w) != len(a):
        w = [1.0] * len(a)
    num = 0.0
    da2 = 0.0
    db2 = 0.0
    for wi, ai, bi in zip(w, a, b):
        num += wi * ai * bi
        da2 += wi * ai * ai
        db2 += wi * bi * bi
    if da2 <= _EPS or db2 <= _EPS:
        return 0.0
    return max(-1.0, min(1.0, num / math.sqrt(da2 * db2)))


def _sim_and_grad_w(
    a: Sequence[float],
    b: Sequence[float],
    w: Sequence[float],
) -> Tuple[float, List[float]]:
    """Returns (Sim_w(a, b), d Sim_w(a, b) / d w)."""
    dim = len(w)
    num = 0.0
    da2 = 0.0
    db2 = 0.0
    for wi, ai, bi in zip(w, a, b):
        num += wi * ai * bi
        da2 += wi * ai * ai
        db2 += wi * bi * bi
    if da2 <= _EPS or db2 <= _EPS:
        return 0.0, [0.0] * dim
    denom = math.sqrt(da2 * db2)
    sim = max(-1.0, min(1.0, num / denom))
    grad = [
        (ai * bi) / denom - 0.5 * sim * ((ai * ai) / da2 + (bi * bi) / db2)
        for ai, bi in zip(a, b)
    ]
    return sim, grad


def _project_weights(
    raw_w: Sequence[float],
    min_w: float,
    max_w: float,
) -> List[float]:
    """Clamps coordinates to [min_w, max_w] and mean-normalizes so mean(w) == 1.0."""
    dim = len(raw_w)
    if dim == 0:
        return []
    clipped = [max(min_w, min(max_w, float(x))) for x in raw_w]
    mean_val = sum(clipped) / float(dim)
    if mean_val <= _EPS:
        return [1.0] * dim
    normed = [x / mean_val for x in clipped]
    bounded = [max(min_w, min(max_w, x)) for x in normed]
    return unpack_f32(pack_f32(bounded))


def compute_margin_loss(
    q: Sequence[float],
    pos: Sequence[float],
    neg: Sequence[float],
    w: Sequence[float],
    margin: float,
    weight_decay: float,
) -> float:
    sim_pos = weighted_cosine_similarity(q, pos, w)
    sim_neg = weighted_cosine_similarity(q, neg, w)
    hinge = max(0.0, margin - (sim_pos - sim_neg))
    reg = 0.5 * weight_decay * sum((wi - 1.0) * (wi - 1.0) for wi in w) / max(1, len(w))
    return hinge + reg


class OnlinePlasticityEngine:
    """Manages real-time T1 metric updates, T2 Volta CUDA batch replay, and rollback."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        conn: sqlite3.Connection,
        dim: int = 256,
        lock: Optional[threading.RLock] = None,
    ) -> None:
        self.cfg = cfg
        self._conn = conn
        self.dim = dim
        self._lock = lock or threading.RLock()
        with self._lock:
            self._conn.executescript(_TRAINER_DDL)
            self._weights: List[float] = self._load_or_init_weights()

    def _load_or_init_weights(self) -> List[float]:
        row = self._conn.execute(
            "SELECT weights_f32 FROM learned_parameters WHERE param_key = ?",
            (_METRIC_PARAM_KEY,),
        ).fetchone()
        if row is not None:
            loaded = unpack_f32(row["weights_f32"])
            if len(loaded) == self.dim:
                return loaded
        init_w = [1.0] * self.dim
        now_ts = time.time()
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO learned_parameters (
                    param_key, version, step_count, ema_loss, weights_f32, prev_weights_f32, updated_at_epoch
                ) VALUES (?, 1, 0, 0.0, ?, NULL, ?)
                """,
                (_METRIC_PARAM_KEY, pack_f32(init_w), now_ts),
            )
        return init_w

    def get_weights(self) -> List[float]:
        with self._lock:
            return list(self._weights)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT version, step_count, ema_loss, prev_weights_f32 IS NOT NULL AS can_rollback, updated_at_epoch
                FROM learned_parameters WHERE param_key = ?
                """,
                (_METRIC_PARAM_KEY,),
            ).fetchone()
            pending = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM contrastive_triplets WHERE replayed_cuda = 0"
            ).fetchone()
            total_triplets = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM contrastive_triplets"
            ).fetchone()
            min_w = round(min(self._weights), 4)
            max_w = round(max(self._weights), 4)
        return {
            "param_key": _METRIC_PARAM_KEY,
            "dim": self.dim,
            "version": int(row["version"]) if row else 1,
            "step_count": int(row["step_count"]) if row else 0,
            "ema_loss": round(float(row["ema_loss"]), 6) if row else 0.0,
            "can_rollback": bool(row["can_rollback"]) if row else False,
            "pending_cuda_triplets": int(pending["cnt"]) if pending else 0,
            "total_triplets": int(total_triplets["cnt"]) if total_triplets else 0,
            "min_weight": min_w,
            "max_weight": max_w,
            "trainer_python_exists": os.path.isfile(self.cfg.trainer_python_bin),
        }

    def train_online_step(
        self,
        query_vec: Sequence[float],
        pos_vec: Sequence[float],
        neg_vec: Sequence[float],
        *,
        record_triplet: bool = True,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, float]:
        """T1 (<5 ms): Performs one analytic contrastive ranking step and persists to SQLite."""
        ts = now_epoch if now_epoch is not None else time.time()
        if len(query_vec) != self.dim or len(pos_vec) != self.dim or len(neg_vec) != self.dim:
            raise ValueError(f"Expected {self.dim}-d vectors for online plasticity step")

        w_before = list(self._weights)
        loss_before = compute_margin_loss(
            query_vec,
            pos_vec,
            neg_vec,
            w_before,
            self.cfg.online_contrastive_margin,
            self.cfg.online_weight_decay,
        )

        sim_pos, grad_pos = _sim_and_grad_w(query_vec, pos_vec, w_before)
        sim_neg, grad_neg = _sim_and_grad_w(query_vec, neg_vec, w_before)
        margin_violation = self.cfg.online_contrastive_margin - (sim_pos - sim_neg)

        lr = self.cfg.online_learning_rate
        wd = self.cfg.online_weight_decay
        inv_dim = 1.0 / float(self.dim)

        updated_raw: List[float] = []
        for idx, wi in enumerate(w_before):
            grad_i = wd * (wi - 1.0) * inv_dim
            if margin_violation > 0.0:
                grad_i += -(grad_pos[idx] - grad_neg[idx])
            updated_raw.append(wi - lr * grad_i)

        w_after = _project_weights(
            updated_raw,
            self.cfg.online_metric_min_weight,
            self.cfg.online_metric_max_weight,
        )
        loss_after = compute_margin_loss(
            query_vec,
            pos_vec,
            neg_vec,
            w_after,
            self.cfg.online_contrastive_margin,
            self.cfg.online_weight_decay,
        )

        with self._lock:
            self._weights = w_after
            row = self._conn.execute(
                "SELECT version, step_count, ema_loss FROM learned_parameters WHERE param_key = ?",
                (_METRIC_PARAM_KEY,),
            ).fetchone()
            prev_steps = int(row["step_count"]) if row else 0
            prev_ver = int(row["version"]) if row else 1
            prev_ema = float(row["ema_loss"]) if row else loss_before
            new_ema = loss_after if prev_steps == 0 else (0.85 * prev_ema + 0.15 * loss_after)

            with self._conn:
                if record_triplet:
                    self._conn.execute(
                        """
                        INSERT INTO contrastive_triplets (
                            created_at_epoch, query_f32, pos_f32, neg_f32, replayed_cuda
                        ) VALUES (?, ?, ?, ?, 0)
                        """,
                        (ts, pack_f32(query_vec), pack_f32(pos_vec), pack_f32(neg_vec)),
                    )
                self._conn.execute(
                    """
                    UPDATE learned_parameters
                    SET version = ?,
                        step_count = ?,
                        ema_loss = ?,
                        prev_weights_f32 = ?,
                        weights_f32 = ?,
                        updated_at_epoch = ?
                    WHERE param_key = ?
                    """,
                    (
                        prev_ver + 1,
                        prev_steps + 1,
                        new_ema,
                        pack_f32(w_before),
                        pack_f32(w_after),
                        ts,
                        _METRIC_PARAM_KEY,
                    ),
                )

        return {
            "loss_before": round(loss_before, 6),
            "loss_after": round(loss_after, 6),
            "margin_before": round(sim_pos - sim_neg, 6),
            "margin_after": round(
                weighted_cosine_similarity(query_vec, pos_vec, w_after)
                - weighted_cosine_similarity(query_vec, neg_vec, w_after),
                6,
            ),
        }

    def rollback_parameters(self) -> bool:
        """Atomically restores prev_weights_f32 in one SQLite transaction."""
        with self._lock:
            row = self._conn.execute(
                "SELECT version, prev_weights_f32 FROM learned_parameters WHERE param_key = ?",
                (_METRIC_PARAM_KEY,),
            ).fetchone()
            if row is None or not row["prev_weights_f32"]:
                return False
            restored = unpack_f32(row["prev_weights_f32"])
            if len(restored) != self.dim:
                return False
            self._weights = restored
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE learned_parameters
                    SET version = ?, weights_f32 = ?, prev_weights_f32 = NULL, updated_at_epoch = ?
                    WHERE param_key = ?
                    """,
                    (int(row["version"]) + 1, pack_f32(restored), time.time(), _METRIC_PARAM_KEY),
                )
            return True

    def run_cuda_replay_batch(
        self,
        *,
        epochs: int = 12,
        max_triplets: int = 128,
        force_cpu_fallback: bool = False,
    ) -> Dict[str, Any]:
        """T2: Runs multi-epoch batch contrastive optimization on Volta CUDA0 PyTorch."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT triplet_id, query_f32, pos_f32, neg_f32
                FROM contrastive_triplets
                ORDER BY triplet_id DESC
                LIMIT ?
                """,
                (max_triplets,),
            ).fetchall()
            w_before = list(self._weights)
        if not rows:
            return {"replayed_triplets": 0, "backend": "none", "loss_before": 0.0, "loss_after": 0.0}

        triplets = [
            (
                int(r["triplet_id"]),
                unpack_f32(r["query_f32"]),
                unpack_f32(r["pos_f32"]),
                unpack_f32(r["neg_f32"]),
            )
            for r in rows
        ]

        if not force_cpu_fallback and os.path.isfile(self.cfg.trainer_python_bin):
            os.makedirs(self.cfg.tmp_dir, exist_ok=True)
            payload_file = os.path.join(self.cfg.tmp_dir, f"cuda_replay_{os.getpid()}_{threading.get_ident()}.json")
            try:
                with open(payload_file, "w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "weights": w_before,
                            "q": [t[1] for t in triplets],
                            "pos": [t[2] for t in triplets],
                            "neg": [t[3] for t in triplets],
                            "lr": self.cfg.online_learning_rate * 0.25,
                            "margin": self.cfg.online_contrastive_margin,
                            "wd": self.cfg.online_weight_decay,
                            "min_w": self.cfg.online_metric_min_weight,
                            "max_w": self.cfg.online_metric_max_weight,
                            "epochs": epochs,
                        },
                        fh,
                    )
                script = (
                    "import json, sys, torch\n"
                    "data = json.load(open(sys.argv[1]))\n"
                    "dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')\n"
                    "q = torch.tensor(data['q'], dtype=torch.float32, device=dev)\n"
                    "p = torch.tensor(data['pos'], dtype=torch.float32, device=dev)\n"
                    "n = torch.tensor(data['neg'], dtype=torch.float32, device=dev)\n"
                    "w = torch.tensor(data['weights'], dtype=torch.float32, device=dev, requires_grad=True)\n"
                    "opt = torch.optim.AdamW([w], lr=data['lr'])\n"
                    "eps = 1e-12\n"
                    "def loss_fn(wv):\n"
                    "    wc = torch.clamp(wv, data['min_w'], data['max_w'])\n"
                    "    wc = wc / torch.clamp(wc.mean(), min=eps)\n"
                    "    sp = (q * p * wc).sum(-1) / torch.sqrt(torch.clamp((q*q*wc).sum(-1) * (p*p*wc).sum(-1), min=eps))\n"
                    "    sn = (q * n * wc).sum(-1) / torch.sqrt(torch.clamp((q*q*wc).sum(-1) * (n*n*wc).sum(-1), min=eps))\n"
                    "    hinge = torch.relu(data['margin'] - (sp - sn)).mean()\n"
                    "    reg = 0.5 * data['wd'] * ((wc - 1.0) ** 2).mean()\n"
                    "    return hinge + reg, wc\n"
                    "l0, _ = loss_fn(w)\n"
                    "loss_before = float(l0.item())\n"
                    "for _ in range(data['epochs']):\n"
                    "    opt.zero_grad()\n"
                    "    l, _ = loss_fn(w)\n"
                    "    l.backward()\n"
                    "    opt.step()\n"
                    "with torch.no_grad():\n"
                    "    lf, wf = loss_fn(w)\n"
                    "out = {'device': str(dev), 'gpu_name': torch.cuda.get_device_name(0) if dev.type=='cuda' else 'cpu',\n"
                    "       'loss_before': loss_before, 'loss_after': float(lf.item()), 'weights': wf.detach().cpu().tolist()}\n"
                    "print(json.dumps(out))\n"
                )
                env = dict(os.environ)
                env["TMPDIR"] = self.cfg.tmp_dir
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                proc = subprocess.run(
                    [self.cfg.trainer_python_bin, "-B", "-c", script, payload_file],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=self.cfg.http_request_timeout_seconds,
                    preexec_fn=make_background_yield_preexec(self.cfg),
                    check=True,
                )
                res = json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])
                w_after = _project_weights(
                    res["weights"],
                    self.cfg.online_metric_min_weight,
                    self.cfg.online_metric_max_weight,
                )
                if float(res["loss_after"]) <= float(res["loss_before"]) + 1e-6:
                    self._persist_replay_weights(
                        w_before=w_before,
                        w_after=w_after,
                        loss_after=float(res["loss_after"]),
                        triplet_ids=[t[0] for t in triplets],
                    )
                return {
                    "replayed_triplets": len(triplets),
                    "backend": f"pytorch_{res['device']}_{res['gpu_name']}",
                    "loss_before": round(float(res["loss_before"]), 6),
                    "loss_after": round(float(res["loss_after"]), 6),
                }
            finally:
                if os.path.exists(payload_file):
                    os.remove(payload_file)

        # Analytic multi-epoch parity fallback
        loss_0 = sum(
            compute_margin_loss(
                t[1], t[2], t[3], w_before, self.cfg.online_contrastive_margin, self.cfg.online_weight_decay
            )
            for t in triplets
        ) / float(len(triplets))
        for _ in range(max(1, epochs)):
            for _, qv, pv, nv in triplets:
                self.train_online_step(qv, pv, nv, record_triplet=False)
        w_fin = self.get_weights()
        loss_f = sum(
            compute_margin_loss(
                t[1], t[2], t[3], w_fin, self.cfg.online_contrastive_margin, self.cfg.online_weight_decay
            )
            for t in triplets
        ) / float(len(triplets))
        with self._lock:
            with self._conn:
                for tid, _, _, _ in triplets:
                    self._conn.execute(
                        "UPDATE contrastive_triplets SET replayed_cuda = 1 WHERE triplet_id = ?",
                        (tid,),
                    )
        return {
            "replayed_triplets": len(triplets),
            "backend": "analytic_cpu_fallback",
            "loss_before": round(loss_0, 6),
            "loss_after": round(loss_f, 6),
        }

    def _persist_replay_weights(
        self,
        *,
        w_before: Sequence[float],
        w_after: Sequence[float],
        loss_after: float,
        triplet_ids: Sequence[int],
    ) -> None:
        with self._lock:
            self._weights = list(w_after)
            row = self._conn.execute(
                "SELECT version, step_count FROM learned_parameters WHERE param_key = ?",
                (_METRIC_PARAM_KEY,),
            ).fetchone()
            ver = (int(row["version"]) if row else 1) + 1
            steps = (int(row["step_count"]) if row else 0) + 1
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE learned_parameters
                    SET version = ?, step_count = ?, ema_loss = ?,
                        prev_weights_f32 = ?, weights_f32 = ?, updated_at_epoch = ?
                    WHERE param_key = ?
                    """,
                    (
                        ver,
                        steps,
                        loss_after,
                        pack_f32(w_before),
                        pack_f32(w_after),
                        time.time(),
                        _METRIC_PARAM_KEY,
                    ),
                )
                for tid in triplet_ids:
                    self._conn.execute(
                        "UPDATE contrastive_triplets SET replayed_cuda = 1 WHERE triplet_id = ?",
                        (tid,),
                    )


def hot_swap_llama_server_lora(
    host: str,
    port: int,
    adapters: List[Dict[str, Any]],
    timeout_sec: float,
) -> List[Dict[str, Any]]:
    """T3: Posts [{'id': slot_id, 'scale': scale}] to llama-server POST /lora-adapters."""
    url = f"http://{host}:{port}/lora-adapters"
    req = urllib.request.Request(
        url,
        data=json.dumps(adapters).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8").strip()
        return json.loads(raw) if raw else adapters
