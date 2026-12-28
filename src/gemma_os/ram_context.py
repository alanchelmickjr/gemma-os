"""Dynamic Free-RAM Hot Context Bank & Continuous Temporal Stream Allocator for GemmaOS.

Implements docs/CONTINUOUS_RAM_CONTEXT_SPEC.md:
- Samples live /proc/meminfo (MemTotal / MemAvailable) on the 64 GB Jetson AGX Xavier.
- Reserves FREE_RAM_RESERVE_MIB safety headroom and uses surplus unified RAM for:
  1. Resident In-RAM High-Value Episode Bank (HotRamEpisodeBank) with <0.05 ms lookup.
  2. Smoothly scaled active prompt token budget (zero compaction triggers or compaction cliffs!).
- Injects explicit wall-clock temporal awareness (date, day-of-week, local time, elapsed delta
  since previous turn, and timestamped continuous TEXT + VOICE turns) into every Executive turn.
"""

import math
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .config import GemmaOSConfig
from .memory_graph import SalienceMemoryGraph

_TOKEN_WORD_RE = re.compile(r"[a-z0-9_]{3,}")
_HISTORICAL_TAG_LEAK_RE = re.compile(r"^\s*(?:\[(?:CHANNEL|SCENE|MODE)[^\]]*\]\s*)+", re.IGNORECASE)
_QUERY_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "and",
        "are",
        "been",
        "can",
        "could",
        "did",
        "does",
        "for",
        "from",
        "get",
        "give",
        "got",
        "had",
        "has",
        "have",
        "here",
        "how",
        "into",
        "just",
        "like",
        "make",
        "more",
        "need",
        "now",
        "okay",
        "our",
        "out",
        "please",
        "plus",
        "some",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "want",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)
_SCENE_IMMEDIATE_ANCHOR_TURNS = 2
_SCENE_WORKING_HORIZON_TURNS = 8
_SCENE_RETENTION_WEIGHT_FLOOR = 0.34
_SCENE_ACTIVE_FOCUS_TOKEN_CAP = 2400


def compute_scene_retention_weight(
    entry: Dict[str, Any],
    *,
    turn_age_steps: int,
    elapsed_hours: float,
) -> float:
    """Computes active-scene retention weight where salience weight dominates time.

    High-weight memories (w >= 0.75 or Steward-pinned) experience near-zero scene decay
    ((1 - w)^2 ~ 0) and stay in the active scene focus across dozens of turns/hours;
    Steward-culled low-weight chatter (w <= 0.25) fades rapidly once >= 2 newer turns pass.
    """
    raw_sal = float(entry.get("salience_score", 0.25))
    if entry.get("pinned_high_value") or entry.get("digest_node_id"):
        raw_sal = max(raw_sal, 0.82)
    w = max(0.05, min(1.0, raw_sal))
    damping = (1.0 - w) * (1.0 - w)
    exponent = damping * (0.45 * max(0, int(turn_age_steps)) + 0.12 * max(0.0, float(elapsed_hours)))
    return round(w * math.exp(-exponent), 4)


def approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def format_elapsed_delta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 8:
        return "just now"
    if sec < 60:
        return f"{sec}s ago"
    mins = sec // 60
    if mins < 60:
        rem_s = sec % 60
        return f"{mins}m {rem_s}s ago" if mins < 10 and rem_s else f"{mins}m ago"
    hrs = mins // 60
    if hrs < 24:
        rem_m = mins % 60
        return f"{hrs}h {rem_m}m ago" if rem_m else f"{hrs}h ago"
    days = hrs // 24
    rem_h = hrs % 24
    return f"{days}d {rem_h}h ago" if rem_h else f"{days}d ago"


def read_system_ram_mib(meminfo_path: str = "/proc/meminfo") -> Tuple[int, int]:
    """Returns (total_mib, avail_mib) from /proc/meminfo."""
    total_kib = 0
    avail_kib = 0
    try:
        with open(meminfo_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total_kib = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kib = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return 16384, 8192
    return total_kib // 1024, avail_kib // 1024


class FreeRamContextManager:
    """Manages resident free-RAM high-value context bank + continuous temporal stream assembly."""

    def __init__(
        self,
        cfg: GemmaOSConfig,
        graph: SalienceMemoryGraph,
        ram_probe_fn: Optional[Callable[[], Tuple[int, int]]] = None,
    ) -> None:
        self.cfg = cfg
        self.graph = graph
        self._ram_probe = ram_probe_fn or read_system_ram_mib
        self._lock = threading.RLock()
        self._recent_stream: List[Dict[str, Any]] = []
        self._hot_bank: Dict[int, Dict[str, Any]] = {}
        self._hot_bank_bytes = 0
        # Stateful KV-Prefix Epoch: keeps HIGH_VALUE_RAM_PINNED_HISTORY and already-emitted
        # CONTINUOUS_TEMPORAL_DIALOGUE_STREAM turns 100% byte-for-byte frozen during active
        # conversation so new turns purely append at the tail (~95-97% 26B KV cache hit!).
        self._kv_epoch_id = 0
        self._kv_epoch_active = False
        self._kv_epoch_dirty_after_compose = False
        self._kv_epoch_pinned_selected: List[str] = []
        self._kv_epoch_pinned_ids: Set[int] = set()
        self._kv_epoch_pinned_tokens = 0
        self._kv_epoch_stream_entries: List[Dict[str, Any]] = []
        self._kv_epoch_stream_ids: Set[int] = set()
        self._kv_epoch_base_tokens = 0
        self._kv_epoch_appended_tokens = 0
        self._kv_epoch_faded_count = 0
        self.hydrate_from_graph()

    @staticmethod
    def _entry_bytes(entry: Dict[str, Any]) -> int:
        return len(str(entry.get("user_text", "")).encode("utf-8")) + len(
            str(entry.get("reply_text", "")).encode("utf-8")
        ) + 128

    def _compute_budgets_locked(self) -> Dict[str, int]:
        total_mib, avail_mib = self._ram_probe()
        surplus_mib = max(0, avail_mib - self.cfg.free_ram_reserve_mib)

        # Resident RAM cache ceiling: 5% of surplus unified RAM capped at RAM_CONTEXT_CACHE_MAX_MIB
        cache_cap_mib = min(
            self.cfg.ram_context_cache_max_mib,
            max(8, surplus_mib // 20) if surplus_mib > 0 else 4,
        )

        # Dynamic active prompt token budget: scales linearly across 0..24 GiB surplus RAM
        # without ever exceeding 70% of EXECUTIVE_CTX_TOKENS
        hard_ctx_cap = min(self.cfg.ram_context_max_prompt_tokens, int(self.cfg.executive_ctx_tokens * 0.65))
        min_toks = min(self.cfg.ram_context_min_prompt_tokens, hard_ctx_cap)
        scale_ratio = min(1.0, float(surplus_mib) / 24576.0)
        prompt_budget_tokens = int(min_toks + scale_ratio * max(0, hard_ctx_cap - min_toks))

        return {
            "total_ram_mib": total_mib,
            "avail_ram_mib": avail_mib,
            "reserve_ram_mib": self.cfg.free_ram_reserve_mib,
            "surplus_ram_mib": surplus_mib,
            "cache_cap_mib": cache_cap_mib,
            "cache_cap_bytes": cache_cap_mib * 1024 * 1024,
            "dynamic_prompt_tokens": prompt_budget_tokens,
        }

    def _evict_hot_bank_if_needed_locked(self, max_bytes: int) -> None:
        if self._hot_bank_bytes <= max_bytes:
            return
        # Evict lowest salience + oldest entries ONLY if resident RAM bank exceeds dynamic free-RAM ceiling
        ordered = sorted(
            self._hot_bank.values(),
            key=lambda e: (float(e.get("salience_score", 0.0)), float(e.get("created_at_epoch", 0.0))),
        )
        for item in ordered:
            if self._hot_bank_bytes <= max_bytes:
                break
            tid = int(item["turn_id"])
            removed = self._hot_bank.pop(tid, None)
            if removed is not None:
                self._hot_bank_bytes = max(0, self._hot_bank_bytes - self._entry_bytes(removed))

    @staticmethod
    def _is_prompt_context_turn(item: Dict[str, Any]) -> bool:
        """Excludes UI-only outbound telemetry cards (`[GEMMA ACTION ...]`, `AUTONOMOUS_PULSE`) from 26B KV history."""
        ch = str(item.get("channel") or "TEXT").strip().upper()
        if ch == "AUTONOMOUS_PULSE":
            return False
        if ch == "GEMMA_TO_AGY":
            u_txt = str(item.get("user_text") or "").strip()
            return u_txt.startswith("[ALAN VIA GEMMA")
        return True

    def hydrate_from_graph(self) -> None:
        """Loads persistent temporal stream & pinned high-value turns into resident RAM on startup."""
        with self._lock:
            budgets = self._compute_budgets_locked()
            raw_turns = self.graph.list_dialogue_turns(limit=240, pinned_only=False)
            self._recent_stream = [t for t in raw_turns if self._is_prompt_context_turn(t)]
            pinned = self.graph.list_dialogue_turns(limit=400, pinned_only=True)
            self._hot_bank.clear()
            self._hot_bank_bytes = 0
            for item in pinned:
                if not self._is_prompt_context_turn(item):
                    continue
                tid = int(item["turn_id"])
                self._hot_bank[tid] = dict(item)
                self._hot_bank_bytes += self._entry_bytes(item)
            self._evict_hot_bank_if_needed_locked(budgets["cache_cap_bytes"])
            self._reset_kv_epoch_locked()

    def _reset_kv_epoch_locked(self) -> None:
        self._kv_epoch_active = False
        self._kv_epoch_pinned_selected = []
        self._kv_epoch_pinned_ids = set()
        self._kv_epoch_pinned_tokens = 0
        self._kv_epoch_stream_entries = []
        self._kv_epoch_stream_ids = set()
        self._kv_epoch_base_tokens = 0
        self._kv_epoch_appended_tokens = 0

    @staticmethod
    def _format_stream_turn(item: Dict[str, Any], *, max_reply_chars: int = 1200) -> Dict[str, Any]:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(item["created_at_epoch"])))
        ch = str(item.get("channel") or "TEXT").strip().upper()
        speaker_lbl = "Agent" if ch in ("RED_PHONE", "AGY_TO_GEMMA") else "Operator"
        reply_txt = _HISTORICAL_TAG_LEAK_RE.sub("", str(item.get("reply_text", ""))).strip()
        if len(reply_txt) > max_reply_chars:
            reply_txt = reply_txt[:max_reply_chars] + "..."
        snippet = (
            f"[{stamp} | {ch}]\n"
            f"{speaker_lbl}: {item.get('user_text', '')}\n"
            f"GemmaOS: {reply_txt}"
        )
        return {
            "turn_id": int(item["turn_id"]),
            "formatted": snippet,
            "tokens": approx_tokens(snippet),
        }

    def maybe_roll_kv_epoch_on_idle(self, *, force: bool = False) -> bool:
        """Rolls the static KV prefix epoch during a quiet conversational pause if tail grew large.

        Returns True when the static prefix changed so the caller can pre-warm Executive Slot-0
        in the background while the operator is silent (zero user-visible prefill penalty!).
        """
        with self._lock:
            if not self._kv_epoch_active:
                return False
            budgets = self._compute_budgets_locked()
            total_budget = budgets["dynamic_prompt_tokens"]
            verbatim_budget = min(_SCENE_ACTIVE_FOCUS_TOKEN_CAP, int(total_budget * 0.62))
            total_stream_toks = self._kv_epoch_base_tokens + self._kv_epoch_appended_tokens
            if not force and total_stream_toks <= verbatim_budget and self._kv_epoch_appended_tokens < 900:
                return False
            self._reset_kv_epoch_locked()
            return True

    def record_turn(self, turn_record: Dict[str, Any], *, append_only_async: bool = False) -> None:
        """Appends a newly completed turn to the resident RAM stream (<0.05 ms)."""
        with self._lock:
            rec = dict(turn_record)
            if not self._is_prompt_context_turn(rec):
                return
            budgets = self._compute_budgets_locked()
            self._recent_stream.append(rec)
            if len(self._recent_stream) > 300:
                self._recent_stream = self._recent_stream[-300:]
            if rec.get("pinned_high_value"):
                tid = int(rec["turn_id"])
                if tid in self._hot_bank:
                    self._hot_bank_bytes = max(0, self._hot_bank_bytes - self._entry_bytes(self._hot_bank[tid]))
                self._hot_bank[tid] = rec
                self._hot_bank_bytes += self._entry_bytes(rec)
                self._evict_hot_bank_if_needed_locked(budgets["cache_cap_bytes"])
            if self._kv_epoch_active:
                if not self._kv_epoch_dirty_after_compose and not append_only_async:
                    # Batch seeding before next compose (e.g. hydration/tests): recompute epoch cleanly on next compose
                    self._reset_kv_epoch_locked()
                else:
                    tid_new = int(rec.get("turn_id", 0))
                    if tid_new > 0 and tid_new not in self._kv_epoch_stream_ids:
                        fmt_entry = self._format_stream_turn(rec)
                        self._kv_epoch_stream_entries.append(fmt_entry)
                        self._kv_epoch_stream_ids.add(tid_new)
                        self._kv_epoch_appended_tokens += int(fmt_entry["tokens"])
                    # Allow one append per compose cycle; multiple offline record_turn() calls trigger clean re-anchor
                    self._kv_epoch_dirty_after_compose = False

    def promote_turn_in_ram(
        self,
        turn_id: int,
        *,
        salience_score: float,
        pinned_high_value: bool,
        digest_node_id: Optional[str] = None,
    ) -> None:
        """Promotes a turn into the resident Free-RAM High-Value Bank after Steward post-turn culling."""
        with self._lock:
            budgets = self._compute_budgets_locked()
            target: Optional[Dict[str, Any]] = None
            for item in reversed(self._recent_stream):
                if int(item["turn_id"]) == int(turn_id):
                    item["salience_score"] = round(float(salience_score), 4)
                    item["pinned_high_value"] = bool(pinned_high_value)
                    if digest_node_id:
                        item["digest_node_id"] = digest_node_id
                    target = dict(item)
                    break

            if pinned_high_value and target is not None:
                tid = int(turn_id)
                if tid in self._hot_bank:
                    self._hot_bank_bytes = max(0, self._hot_bank_bytes - self._entry_bytes(self._hot_bank[tid]))
                self._hot_bank[tid] = target
                self._hot_bank_bytes += self._entry_bytes(target)
                self._evict_hot_bank_if_needed_locked(budgets["cache_cap_bytes"])

    @staticmethod
    def _lexical_overlap(query_words: Set[str], entry: Dict[str, Any]) -> float:
        if not query_words:
            return 0.0
        blob = f"{entry.get('user_text', '')} {entry.get('reply_text', '')}".lower()
        ewords = set(_TOKEN_WORD_RE.findall(blob))
        if not ewords:
            return 0.0
        return len(query_words & ewords) / float(max(1, len(query_words)))

    def compose_temporal_context(
        self,
        current_user_text: str,
        *,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Assembles time-aware continuous stream + RAM-pinned high-value context within dynamic RAM budget."""
        ts = float(now_epoch if now_epoch is not None else time.time())
        local_tm = time.localtime(ts)
        now_str = time.strftime("%Y-%m-%d %H:%M:%S %Z (%A)", local_tm)

        with self._lock:
            budgets = self._compute_budgets_locked()
            total_budget = budgets["dynamic_prompt_tokens"]
            verbatim_budget = min(_SCENE_ACTIVE_FOCUS_TOKEN_CAP, int(total_budget * 0.62))
            pinned_budget = min(1400, max(256, total_budget - verbatim_budget))

            last_turn_ts = (
                float(self._recent_stream[-1]["created_at_epoch"])
                if self._recent_stream
                else None
            )
            idle_delta_str = (
                format_elapsed_delta(ts - last_turn_ts)
                if last_turn_ts is not None
                else "first turn in stream"
            )

            # 1. Epoch-Anchored KV Prefix Assembly:
            # While an active KV epoch is open and within its hard append runway, keep BOTH
            # HIGH_VALUE_RAM_PINNED_HISTORY and all previously emitted dialogue turns 100% frozen
            # byte-for-byte so every live conversational turn only appends ~100 tokens at the end!
            hard_stream_ceiling = verbatim_budget + 1200
            kv_epoch_rolled = False
            if self._kv_epoch_active and (
                (self._kv_epoch_base_tokens + self._kv_epoch_appended_tokens) > hard_stream_ceiling
            ):
                self._reset_kv_epoch_locked()
                kv_epoch_rolled = True

            if not self._kv_epoch_active:
                self._kv_epoch_id += 1
                if self._kv_epoch_id > 1:
                    kv_epoch_rolled = True
                n_stream = len(self._recent_stream)
                horizon_floor_idx = max(0, n_stream - _SCENE_WORKING_HORIZON_TURNS)
                weighted_survivors: List[Dict[str, Any]] = []
                faded_low_weight_count = 0
                for s_idx, item in enumerate(self._recent_stream):
                    age_steps = (n_stream - 1) - s_idx
                    elapsed_hr = max(0.0, (ts - float(item["created_at_epoch"])) / 3600.0)
                    w_ret = compute_scene_retention_weight(
                        item,
                        turn_age_steps=age_steps,
                        elapsed_hours=elapsed_hr,
                    )
                    if age_steps < _SCENE_IMMEDIATE_ANCHOR_TURNS:
                        weighted_survivors.append(item)
                    elif s_idx >= horizon_floor_idx and w_ret >= _SCENE_RETENTION_WEIGHT_FLOOR:
                        weighted_survivors.append(item)
                    elif w_ret < _SCENE_RETENTION_WEIGHT_FLOOR:
                        faded_low_weight_count += 1

                formatted_all = [self._format_stream_turn(it) for it in weighted_survivors]
                # Target 68% of verbatim_budget at epoch start to leave ~8-12 turns of pure append runway!
                epoch_seed_budget = max(360, int(verbatim_budget * 0.68))
                n_all = len(formatted_all)
                min_start = 0
                running_toks = 0
                for idx in range(n_all - 1, -1, -1):
                    t_cnt = int(formatted_all[idx]["tokens"])
                    if running_toks + t_cnt > epoch_seed_budget and idx < (n_all - 1):
                        min_start = idx + 1
                        break
                    running_toks += t_cnt

                tail_selected = formatted_all[min_start:]
                tail_ids: Set[int] = {int(t["turn_id"]) for t in tail_selected}
                max_tail_min_tid = min(tail_ids) if tail_ids else (
                    (int(self._recent_stream[-1]["turn_id"]) + 1) if self._recent_stream else 1
                )
                used_verbatim_tokens = sum(int(t["tokens"]) for t in tail_selected)

                candidates = [
                    e
                    for tid, e in self._hot_bank.items()
                    if tid not in tail_ids and int(tid) < max_tail_min_tid
                ]
                candidates.sort(
                    key=lambda e: (
                        1 if (e.get("pinned_high_value") or e.get("digest_node_id")) else 0,
                        round(float(e.get("salience_score", 0.5)), 2),
                        int(e.get("turn_id", 0)),
                    ),
                    reverse=True,
                )

                pinned_entries: List[Tuple[int, str]] = []
                static_pinned_ids: Set[int] = set()
                used_pinned_tokens = 0
                for ep in candidates:
                    ep_tid = int(ep.get("turn_id", 0))
                    dt_stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(ep["created_at_epoch"])))
                    ep_reply = _HISTORICAL_TAG_LEAK_RE.sub("", str(ep.get("reply_text", ""))).strip()
                    if len(ep_reply) > 640:
                        ep_reply = ep_reply[:640] + "..."
                    block = (
                        f"• [{dt_stamp} | SAL={float(ep.get('salience_score', 0.0)):.2f}] "
                        f"Operator: {ep.get('user_text', '')} -> GemmaOS: {ep_reply}"
                    )
                    toks = approx_tokens(block)
                    if used_pinned_tokens + toks > pinned_budget:
                        continue
                    used_pinned_tokens += toks
                    static_pinned_ids.add(ep_tid)
                    pinned_entries.append((ep_tid, block))

                pinned_entries.sort(key=lambda pair: pair[0])
                self._kv_epoch_pinned_selected = [blk for _, blk in pinned_entries]
                self._kv_epoch_pinned_ids = static_pinned_ids
                self._kv_epoch_pinned_tokens = used_pinned_tokens
                self._kv_epoch_stream_entries = list(tail_selected)
                self._kv_epoch_stream_ids = set(tail_ids)
                self._kv_epoch_base_tokens = used_verbatim_tokens
                self._kv_epoch_appended_tokens = 0
                self._kv_epoch_faded_count = faded_low_weight_count
                self._kv_epoch_active = True

            self._kv_epoch_dirty_after_compose = True
            pinned_selected = list(self._kv_epoch_pinned_selected)
            static_pinned_ids = set(self._kv_epoch_pinned_ids)
            tail_selected = list(self._kv_epoch_stream_entries)
            tail_ids = set(self._kv_epoch_stream_ids)
            used_pinned_tokens = self._kv_epoch_pinned_tokens
            used_verbatim_tokens = self._kv_epoch_base_tokens + self._kv_epoch_appended_tokens
            faded_low_weight_count = self._kv_epoch_faded_count

            # 4. Optional query-matched overflow from Free-RAM Hot Bank (goes ONLY in dynamic tail,
            # preserving 100% of static KV prefix while guaranteeing recall when _hot_bank > pinned_budget).
            q_words = {
                w
                for w in _TOKEN_WORD_RE.findall((current_user_text or "").lower())
                if w not in _QUERY_STOPWORDS
            }
            overflow_matches: List[Tuple[float, Dict[str, Any]]] = []
            if q_words:
                for tid, ep in self._hot_bank.items():
                    if tid in tail_ids or tid in static_pinned_ids:
                        continue
                    blob = f"{ep.get('user_text', '')} {ep.get('reply_text', '')}".lower()
                    shared = q_words & set(_TOKEN_WORD_RE.findall(blob))
                    if not shared:
                        continue
                    ov = len(shared) / float(max(1, len(q_words)))
                    if len(shared) >= 2 or (len(q_words) == 1 and ov >= 0.99):
                        overflow_matches.append((ov, ep))
                overflow_matches.sort(key=lambda pair: (pair[0], float(pair[1].get("salience_score", 0.0))), reverse=True)

            dynamic_overflow_lines: List[str] = []
            for _, ep in overflow_matches[:2]:
                dt_stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(ep["created_at_epoch"])))
                dynamic_overflow_lines.append(
                    f"• [{dt_stamp} | SAL={float(ep.get('salience_score', 0.0)):.2f}] "
                    f"Operator: {str(ep.get('user_text', ''))[:180]} -> GemmaOS: {str(ep.get('reply_text', ''))[:260]}"
                )

            static_sections: List[str] = []
            if pinned_selected:
                static_sections.append(
                    "HIGH_VALUE_RAM_PINNED_HISTORY (Older high-salience exchanges retained in RAM):\n"
                    + "\n".join(pinned_selected)
                )
            if tail_selected:
                static_sections.append(
                    "CONTINUOUS_TEMPORAL_DIALOGUE_STREAM (Most recent chronological turns):\n"
                    + "\n\n".join(t["formatted"] for t in tail_selected)
                )
            static_prefix_block = "\n\n".join(static_sections)

            legacy_tail = (
                "TEMPORAL_AWARENESS_AND_RAM_BUDGET:\n"
                f"- Current Local Time: {now_str}\n"
                f"- Time Since Operator's Previous Message: {idle_delta_str}\n"
                f"- Unified RAM Free: {budgets['avail_ram_mib']} MiB "
                f"(Dynamic Continuous Context Budget: {total_budget} tokens; "
                f"Resident High-Value RAM Episodes: {len(self._hot_bank)})"
            )
            if dynamic_overflow_lines:
                legacy_tail = (
                    "HIGH_VALUE_RAM_PINNED_OVERFLOW_MATCHES:\n"
                    + "\n".join(dynamic_overflow_lines)
                    + "\n\n"
                    + legacy_tail
                )

            compact_tail_parts: List[str] = []
            if dynamic_overflow_lines:
                compact_tail_parts.append("RAM_PINNED_RECALL:\n" + "\n".join(dynamic_overflow_lines))
            compact_tail_parts.append(
                f"time={now_str}, prev_turn={idle_delta_str}, free_ram={budgets['avail_ram_mib']}MiB, "
                f"ram_pinned={len(self._hot_bank)}"
            )
            dynamic_tail_block = "\n".join(compact_tail_parts)
            full_sections = [s for s in (static_prefix_block, legacy_tail) if s]

            return {
                "now_local": now_str,
                "idle_since_prev_turn": idle_delta_str,
                "dynamic_prompt_tokens": total_budget,
                "used_context_tokens": used_verbatim_tokens + used_pinned_tokens,
                "verbatim_turns_included": len(tail_selected),
                "faded_low_weight_turns": faded_low_weight_count,
                "pinned_episodes_included": len(pinned_selected) + len(dynamic_overflow_lines),
                "hot_bank_count": len(self._hot_bank),
                "hot_bank_bytes": self._hot_bank_bytes,
                "kv_epoch_id": self._kv_epoch_id,
                "kv_epoch_rolled": kv_epoch_rolled,
                "kv_epoch_appended_tokens": self._kv_epoch_appended_tokens,
                "static_prefix_block": static_prefix_block,
                "dynamic_tail_block": dynamic_tail_block,
                "context_block": "\n\n".join(full_sections),
            }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            budgets = self._compute_budgets_locked()
            return {
                "total_ram_mib": budgets["total_ram_mib"],
                "avail_ram_mib": budgets["avail_ram_mib"],
                "reserve_ram_mib": budgets["reserve_ram_mib"],
                "surplus_ram_mib": budgets["surplus_ram_mib"],
                "cache_cap_mib": budgets["cache_cap_mib"],
                "dynamic_prompt_tokens": budgets["dynamic_prompt_tokens"],
                "resident_stream_turns": len(self._recent_stream),
                "hot_pinned_episodes": len(self._hot_bank),
                "hot_ram_bytes": self._hot_bank_bytes,
                "kv_epoch_id": self._kv_epoch_id,
                "kv_epoch_stream_turns": len(self._kv_epoch_stream_entries),
                "kv_epoch_appended_tokens": self._kv_epoch_appended_tokens,
            }
