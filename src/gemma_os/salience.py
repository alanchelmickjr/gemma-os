"""Salience mathematics, coupled temporal decay, anti-inflation clamping, and vector math.

Implements Sections 2 and 4.1 of docs/MEMORY_GRAPH_SPEC.md.
"""

import hashlib
import math
import re
import struct
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .config import GemmaOSConfig

_SECONDS_PER_HOUR = 3600.0
_DEFAULT_HASH_DIM = 256
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_./:-]+")


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass(frozen=True)
class SalienceSignals:
    """Orthogonal ingest salience signals in [0.0, 1.0]."""

    prediction_error: float = 0.0
    consequence: float = 0.0
    user_correction: float = 0.0
    commitment_loop: float = 0.0
    rule_touch: float = 0.0

    def has_deterministic_anchor(self) -> bool:
        """Invariant I: True iff at least one hard anchor fired beyond subjective novelty."""
        return (
            self.consequence > 0.0
            or self.user_correction > 0.0
            or self.commitment_loop > 0.0
            or self.rule_touch > 0.0
        )


def compute_initial_salience(
    signals: SalienceSignals,
    cfg: GemmaOSConfig,
) -> float:
    """Computes S_0(v) in [0.0, 1.0] with Invariant I anti-salience-inflation clamping."""
    raw = (
        cfg.salience_weight_prediction_error * _clamp01(signals.prediction_error)
        + cfg.salience_weight_consequence * _clamp01(signals.consequence)
        + cfg.salience_weight_user_correction * _clamp01(signals.user_correction)
        + cfg.salience_weight_commitment_loop * _clamp01(signals.commitment_loop)
        + cfg.salience_weight_rule_touch * _clamp01(signals.rule_touch)
    )
    clamped = _clamp01(raw)
    if not signals.has_deterministic_anchor():
        clamped = min(clamped, cfg.salience_llm_subjective_cap)
    return clamped


def compute_decay_lambda(
    salience_init: float,
    kind: str,
    status: str,
    cfg: GemmaOSConfig,
) -> float:
    """Computes decay rate lambda(v) in inverse hours (1/hour).

    Open loops, standing rules, and locked high-salience memories never silently fade.
    """
    if (
        status == "OPEN_LOOP"
        or kind in ("RULE", "OPEN_LOOP")
        or salience_init >= cfg.high_salience_lock_threshold
    ):
        return 0.0
    base_rate = math.log(2.0) / cfg.base_decay_half_life_hours
    return max(0.0, base_rate * (1.0 - _clamp01(salience_init)))


def retained_salience(
    salience_init: float,
    decay_lambda_per_hour: float,
    elapsed_seconds: float,
) -> float:
    """Returns S_0 * exp(-lambda * dt_hours)."""
    dt_hours = max(0.0, elapsed_seconds) / _SECONDS_PER_HOUR
    return _clamp01(salience_init) * math.exp(-max(0.0, decay_lambda_per_hour) * dt_hours)


def compute_recall_score(
    *,
    is_active: bool,
    salience_init: float,
    decay_lambda_per_hour: float,
    elapsed_seconds: float,
    recall_count: int,
    semantic_cosine: float,
    proprio_match: float,
    cfg: GemmaOSConfig,
) -> float:
    """Implements Section 2.3 relevance-gated active recall ranking equation.

    Eliminates two attention-drift pathologies:
    1. Negative-cosine hash-collision spikes (`sem_norm` clamps `< 0` cleanly to `0.0`).
    2. Zero-overlap Matthew-effect monopoly (`proprio_match` and `recall_count` reinforcement
       scale smoothly with `sem_gate` so unrelated `branch=main` episodes never outrank
       genuinely relevant memories).
    """
    if not is_active:
        return 0.0
    decayed = retained_salience(salience_init, decay_lambda_per_hour, elapsed_seconds)
    raw_reinforce = 1.0 + cfg.recall_reinforcement_alpha * math.log1p(max(0, recall_count))
    sem_norm = _clamp01(semantic_cosine)
    sem_gate = min(1.0, sem_norm / 0.12) if sem_norm > 0.0 else 0.04
    eff_reinforce = 1.0 + (raw_reinforce - 1.0) * sem_gate
    relevance = (1.0 - cfg.proprioceptive_match_beta) * sem_norm + (
        cfg.proprioceptive_match_beta * _clamp01(proprio_match) * sem_gate
    )
    return decayed * eff_reinforce * relevance


def deterministic_text_embedding(text: str, dim: int = _DEFAULT_HASH_DIM) -> List[float]:
    """Signed feature-hashed unigram + bigram L2-normalized embedding fallback.

    Provides zero-dependency, sub-millisecond semantic/lexical matching out of
    the box while remaining interchangeable with neural float32 embeddings.
    """
    vec = [0.0] * dim
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    if not tokens:
        return vec
    features: List[str] = list(tokens)
    for idx in range(len(tokens) - 1):
        features.append(tokens[idx] + "__" + tokens[idx + 1])

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def pack_f32(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_f32(blob: Optional[bytes]) -> List[float]:
    if not blob:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob[: count * 4]))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for xa, xb in zip(a, b):
        dot += xa * xb
        na += xa * xa
        nb += xb * xb
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (math.sqrt(na) * math.sqrt(nb))))
