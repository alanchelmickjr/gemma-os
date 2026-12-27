"""Typed environment configuration for GemmaOS.

Rule: ZERO magic numbers or hardcoded timeouts in engine logic; every threshold,
weight, window, and boundary flag resolves through GemmaOSConfig.
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in ("1", "true", "yes", "on")


def _load_dotenv_dict(dotenv_path: Optional[str]) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not dotenv_path or not os.path.isfile(dotenv_path):
        return values
    with open(dotenv_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            # Expand ${VAR} references against already-parsed values + os.environ
            for prev_k, prev_v in list(values.items()):
                val = val.replace("${" + prev_k + "}", prev_v)
            val = os.path.expandvars(val)
            values[key] = val
    return values


@dataclass(frozen=True)
class GemmaOSConfig:
    # Storage & workspace paths
    storage_root: str
    data_dir: str
    log_dir: str
    tmp_dir: str
    memory_graph_db_path: str
    lora_dataset_export_dir: str

    # Runtime binaries & dual-model endpoints
    llama_server_bin: str
    llama_cli_bin: str
    executive_model_gguf: str
    executive_mmproj_gguf: str
    executive_host: str
    executive_port: int
    executive_ctx_tokens: int
    executive_gpu_layers: int
    executive_kv_cache_type: str

    steward_model_gguf: str
    steward_mmproj_gguf: str
    steward_host: str
    steward_port: int
    steward_ctx_tokens: int
    steward_gpu_layers: int
    steward_kv_cache_type: str

    # GPU heartbeat & network timeouts
    gpu_arbitration_enabled: bool
    steward_preturn_budget_ms: int
    idle_consolidation_quiet_seconds: float
    http_request_timeout_seconds: float
    healthcheck_interval_seconds: float

    # Salience weights
    salience_weight_prediction_error: float
    salience_weight_consequence: float
    salience_weight_user_correction: float
    salience_weight_commitment_loop: float
    salience_weight_rule_touch: float

    # Temporal decay & recall dynamics
    working_window_seconds: float
    episodic_window_seconds: float
    base_decay_half_life_hours: float
    low_salience_prune_threshold: float
    high_salience_lock_threshold: float
    recall_reinforcement_alpha: float
    proprioceptive_match_beta: float

    # Anti-salience-inflation & frame capacity budgets
    salience_llm_subjective_cap: float
    attention_frame_max_recall_slots: int
    attention_frame_max_rules: int
    attention_frame_max_tokens: int

    # Deterministic boundary gates
    architect_read_only_default: bool
    block_main_branch_push: bool
    enforce_storage_boundary: bool
    subagent_require_work_order_contract: bool
    subagent_verify_diff_at_gate: bool

    # Bidirectional UNIX socket & frontier subagent harness
    socket_path: str
    socket_request_timeout_seconds: float
    frontier_default_provider: str
    agy_cli_bin: str
    gemini_cli_bin: str
    subagent_timeout_seconds: float

    # Real-time online plasticity & Volta CUDA replay / LoRA hot-swap
    trainer_python_bin: str
    online_learning_rate: float
    online_contrastive_margin: float
    online_weight_decay: float
    online_metric_min_weight: float
    online_metric_max_weight: float
    lora_crystallize_threshold: int
    lora_active_scale: float

    # Master orchestrator, chat & Anker PowerConf full-duplex audio
    consolidation_check_interval_seconds: float
    chat_history_max_turns: int
    powerconf_card_name: str
    powerconf_usb_vendor_hex: str
    powerconf_usb_product_hex: str
    audio_sample_rate_hz: int
    asr_sample_rate_hz: int
    asr_language: str
    asr_backend: str
    asr_num_threads: int
    audio_preroll_ms: int
    audio_digital_pregain: float
    audio_wavelet_denoise_enabled: bool
    kokoro_sample_rate_hz: int
    audio_capture_latency_ms: int
    vad_speech_threshold: float
    vad_min_silence_seconds: float
    vad_min_speech_seconds: float
    vad_max_speech_seconds: float
    tts_voice_name: str
    tts_speed: float
    tts_num_threads: int
    voice_wakeword_enabled: bool
    voice_wakeword_phrase: str
    voice_conversation_window_seconds: float
    wakeword_backend: str
    microwakeword_model_path: str
    microwakeword_prob_cutoff: float
    microwakeword_sliding_window: int
    kws_model_dir: str
    kws_keywords_score: float
    kws_keywords_threshold: float
    moonshine_model_dir: str
    parakeet_model_dir: str
    sensevoice_model_dir: str
    kokoro_model_dir: str
    silero_vad_model_path: str

    # Volta GPU & 8-core Carmel CPU affinity balancing + Voice/STT non-safety precedence
    cpu_pinning_enabled: bool
    safety_reserved_cpu_cores: str
    llm_cpu_range: str
    llm_num_threads: int
    voice_asr_cpu_cores: str
    voice_stt_precedence_cores: str
    voice_stt_precedence_threads: int
    voice_realtime_nice: int
    voice_background_nice: int
    voice_tts_cpu_cores: str

    # Space-Edge Steampunk Command Deck & Telemetry Dashboard
    dashboard_enabled: bool
    dashboard_host: str
    dashboard_port: int
    dashboard_poll_interval_ms: int

    # Bubblewrap (bwrap) SSD Sandbox, Repo & LAN/Internet Tool Harness
    bwrap_bin: str
    sandbox_home_dir: str
    sandbox_tmp_dir: str
    sandbox_tools_enabled: bool
    sandbox_net_enabled: bool
    sandbox_cmd_timeout_seconds: float
    sandbox_net_timeout_seconds: float
    sandbox_max_output_chars: int
    sandbox_max_tool_steps: int

    # Continuous Temporal Stream, Free-RAM Hot Context & Async Steward Culling
    free_ram_reserve_mib: int
    ram_context_cache_max_mib: int
    ram_context_min_prompt_tokens: int
    ram_context_max_prompt_tokens: int
    steward_preturn_sync: bool
    steward_postturn_digest_enabled: bool
    steward_digest_timeout_seconds: float
    steward_quiet_gap_seconds: float

    def validate(self) -> None:
        weight_sum = (
            self.salience_weight_prediction_error
            + self.salience_weight_consequence
            + self.salience_weight_user_correction
            + self.salience_weight_commitment_loop
            + self.salience_weight_rule_touch
        )
        if abs(weight_sum - 1.0) > 1e-5:
            raise ValueError(
                f"Salience weights must sum to 1.0; got {weight_sum:.6f}"
            )
        if not (0.0 < self.salience_llm_subjective_cap < self.high_salience_lock_threshold <= 1.0):
            raise ValueError(
                "Expected 0 < SALIENCE_LLM_SUBJECTIVE_CAP < HIGH_SALIENCE_LOCK_THRESHOLD <= 1.0"
            )
        if self.base_decay_half_life_hours <= 0.0:
            raise ValueError("BASE_DECAY_HALF_LIFE_HOURS must be positive")
        if self.attention_frame_max_recall_slots < 1 or self.attention_frame_max_rules < 1:
            raise ValueError("AttentionFrame slot limits must be >= 1")
        if self.frontier_default_provider not in ("agy", "gemini"):
            raise ValueError("FRONTIER_DEFAULT_PROVIDER must be 'agy' or 'gemini'")
        if self.online_learning_rate <= 0.0:
            raise ValueError("ONLINE_LEARNING_RATE must be positive")
        if not (0.0 < self.online_metric_min_weight < 1.0 < self.online_metric_max_weight):
            raise ValueError("Expected 0 < ONLINE_METRIC_MIN_WEIGHT < 1.0 < ONLINE_METRIC_MAX_WEIGHT")
        if self.consolidation_check_interval_seconds <= 0.0:
            raise ValueError("CONSOLIDATION_CHECK_INTERVAL_SECONDS must be positive")
        if self.audio_sample_rate_hz <= 0 or self.asr_sample_rate_hz <= 0:
            raise ValueError("Audio sample rates must be positive")
        if self.asr_backend not in ("moonshine", "parakeet", "sensevoice", "auto"):
            raise ValueError("ASR_BACKEND must be moonshine, parakeet, sensevoice, or auto")
        if self.wakeword_backend not in ("auto", "microwakeword", "kws", "asr"):
            raise ValueError("WAKEWORD_BACKEND must be auto, microwakeword, kws, or asr")
        if self.audio_preroll_ms < 0 or self.audio_digital_pregain <= 0.0:
            raise ValueError("AUDIO_PREROLL_MS >= 0 and AUDIO_DIGITAL_PREGAIN > 0 required")
        if self.asr_num_threads < 1 or self.tts_num_threads < 1 or self.llm_num_threads < 1 or self.voice_stt_precedence_threads < 1:
            raise ValueError("Thread counts must be >= 1")
        if self.sandbox_cmd_timeout_seconds <= 0.0 or self.sandbox_net_timeout_seconds <= 0.0:
            raise ValueError("Sandbox command/network timeouts must be positive")
        if self.sandbox_max_output_chars < 256 or self.sandbox_max_tool_steps < 1:
            raise ValueError("SANDBOX_MAX_OUTPUT_CHARS >= 256 and SANDBOX_MAX_TOOL_STEPS >= 1 required")
        if self.ram_context_min_prompt_tokens < 256 or self.ram_context_max_prompt_tokens < self.ram_context_min_prompt_tokens:
            raise ValueError("Expected 256 <= RAM_CONTEXT_MIN_PROMPT_TOKENS <= RAM_CONTEXT_MAX_PROMPT_TOKENS")
        if self.steward_digest_timeout_seconds <= 0.0 or self.steward_quiet_gap_seconds < 0.0:
            raise ValueError("STEWARD_DIGEST_TIMEOUT_SECONDS > 0 and STEWARD_QUIET_GAP_SECONDS >= 0 required")

    @classmethod
    def from_env(cls, dotenv_path: Optional[str] = None) -> "GemmaOSConfig":
        file_vars = _load_dotenv_dict(dotenv_path)

        def get_str(key: str, default: str) -> str:
            if key in os.environ:
                return os.environ[key]
            return file_vars.get(key, default)

        storage_root = get_str(
            "GEMMA_OS_STORAGE_ROOT",
            "/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f",
        )
        data_dir = get_str("GEMMA_OS_DATA_DIR", os.path.join(storage_root, "gemma-os", "data"))
        log_dir = get_str("GEMMA_OS_LOG_DIR", os.path.join(storage_root, "gemma-os", "logs"))
        tmp_dir = get_str("GEMMA_OS_TMP_DIR", os.path.join(storage_root, "dexter-work-20260912", "tmp"))
        if os.path.isdir(storage_root):
            os.environ["TMPDIR"] = tmp_dir

        cfg = cls(
            storage_root=storage_root,
            data_dir=data_dir,
            log_dir=log_dir,
            tmp_dir=tmp_dir,
            memory_graph_db_path=get_str(
                "MEMORY_GRAPH_DB_PATH", os.path.join(data_dir, "memorable_graph.sqlite3")
            ),
            lora_dataset_export_dir=get_str(
                "LORA_DATASET_EXPORT_DIR", os.path.join(data_dir, "consolidation_jsonl")
            ),
            llama_server_bin=get_str(
                "LLAMA_SERVER_BIN", os.path.join(storage_root, "runtime", "llama-sm72", "bin", "llama-server")
            ),
            llama_cli_bin=get_str(
                "LLAMA_CLI_BIN", os.path.join(storage_root, "runtime", "llama-sm72", "bin", "llama-cli")
            ),
            executive_model_gguf=get_str(
                "EXECUTIVE_MODEL_GGUF",
                os.path.join(storage_root, "models", "gemma-4-26b-a4b-it", "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"),
            ),
            executive_mmproj_gguf=get_str(
                "EXECUTIVE_MMPROJ_GGUF",
                os.path.join(storage_root, "models", "gemma-4-26b-a4b-it", "mmproj-F16.gguf"),
            ),
            executive_host=get_str("EXECUTIVE_HOST", "127.0.0.1"),
            executive_port=int(get_str("EXECUTIVE_PORT", "8090")),
            executive_ctx_tokens=int(get_str("EXECUTIVE_CTX_TOKENS", "32768")),
            executive_gpu_layers=int(get_str("EXECUTIVE_GPU_LAYERS", "99")),
            executive_kv_cache_type=get_str("EXECUTIVE_KV_CACHE_TYPE", "q8_0"),
            steward_model_gguf=get_str(
                "STEWARD_MODEL_GGUF",
                os.path.join(storage_root, "models", "gemma-4-e4b-it", "gemma-4-E4B-it-Q4_K_M.gguf"),
            ),
            steward_mmproj_gguf=get_str(
                "STEWARD_MMPROJ_GGUF",
                os.path.join(storage_root, "models", "gemma-4-e4b-it", "mmproj-F16.gguf"),
            ),
            steward_host=get_str("STEWARD_HOST", "127.0.0.1"),
            steward_port=int(get_str("STEWARD_PORT", "8091")),
            steward_ctx_tokens=int(get_str("STEWARD_CTX_TOKENS", "16384")),
            steward_gpu_layers=int(get_str("STEWARD_GPU_LAYERS", "99")),
            steward_kv_cache_type=get_str("STEWARD_KV_CACHE_TYPE", "q8_0"),
            gpu_arbitration_enabled=_parse_bool(get_str("GPU_ARBITRATION_ENABLED", "true")),
            steward_preturn_budget_ms=int(get_str("STEWARD_PRETURN_BUDGET_MS", "350")),
            idle_consolidation_quiet_seconds=float(get_str("IDLE_CONSOLIDATION_QUIET_SECONDS", "45")),
            http_request_timeout_seconds=float(get_str("HTTP_REQUEST_TIMEOUT_SECONDS", "120")),
            healthcheck_interval_seconds=float(get_str("HEALTHCHECK_INTERVAL_SECONDS", "15")),
            salience_weight_prediction_error=float(get_str("SALIENCE_WEIGHT_PREDICTION_ERROR", "0.25")),
            salience_weight_consequence=float(get_str("SALIENCE_WEIGHT_CONSEQUENCE", "0.25")),
            salience_weight_user_correction=float(get_str("SALIENCE_WEIGHT_USER_CORRECTION", "0.25")),
            salience_weight_commitment_loop=float(get_str("SALIENCE_WEIGHT_COMMITMENT_LOOP", "0.15")),
            salience_weight_rule_touch=float(get_str("SALIENCE_WEIGHT_RULE_TOUCH", "0.10")),
            working_window_seconds=float(get_str("WORKING_WINDOW_SECONDS", "1200")),
            episodic_window_seconds=float(get_str("EPISODIC_WINDOW_SECONDS", "86400")),
            base_decay_half_life_hours=float(get_str("BASE_DECAY_HALF_LIFE_HOURS", "72.0")),
            low_salience_prune_threshold=float(get_str("LOW_SALIENCE_PRUNE_THRESHOLD", "0.18")),
            high_salience_lock_threshold=float(get_str("HIGH_SALIENCE_LOCK_THRESHOLD", "0.82")),
            recall_reinforcement_alpha=float(get_str("RECALL_REINFORCEMENT_ALPHA", "0.20")),
            proprioceptive_match_beta=float(get_str("PROPRIOCEPTIVE_MATCH_BETA", "0.35")),
            salience_llm_subjective_cap=float(get_str("SALIENCE_LLM_SUBJECTIVE_CAP", "0.45")),
            attention_frame_max_recall_slots=int(get_str("ATTENTION_FRAME_MAX_RECALL_SLOTS", "6")),
            attention_frame_max_rules=int(get_str("ATTENTION_FRAME_MAX_RULES", "12")),
            attention_frame_max_tokens=int(get_str("ATTENTION_FRAME_MAX_TOKENS", "1536")),
            architect_read_only_default=_parse_bool(get_str("ARCHITECT_READ_ONLY_DEFAULT", "true")),
            block_main_branch_push=_parse_bool(get_str("BLOCK_MAIN_BRANCH_PUSH", "true")),
            enforce_storage_boundary=_parse_bool(get_str("ENFORCE_STORAGE_BOUNDARY", "true")),
            subagent_require_work_order_contract=_parse_bool(
                get_str("SUBAGENT_REQUIRE_WORK_ORDER_CONTRACT", "true")
            ),
            subagent_verify_diff_at_gate=_parse_bool(get_str("SUBAGENT_VERIFY_DIFF_AT_GATE", "true")),
            socket_path=get_str(
                "GEMMA_OS_SOCKET_PATH", os.path.join(data_dir, "gos.sock")
            ),
            socket_request_timeout_seconds=float(get_str("SOCKET_REQUEST_TIMEOUT_SECONDS", "150")),
            frontier_default_provider=get_str("FRONTIER_DEFAULT_PROVIDER", "agy"),
            agy_cli_bin=get_str("AGY_CLI_BIN", "/home/robot/.local/bin/agy"),
            gemini_cli_bin=get_str("GEMINI_CLI_BIN", "/usr/local/bin/gemini"),
            subagent_timeout_seconds=float(get_str("SUBAGENT_TIMEOUT_SECONDS", "300")),
            trainer_python_bin=get_str(
                "TRAINER_PYTHON_BIN",
                os.path.join(storage_root, "miniforge3", "envs", "mother", "bin", "python"),
            ),
            online_learning_rate=float(get_str("ONLINE_LEARNING_RATE", "0.25")),
            online_contrastive_margin=float(get_str("ONLINE_CONTRASTIVE_MARGIN", "0.20")),
            online_weight_decay=float(get_str("ONLINE_WEIGHT_DECAY", "0.01")),
            online_metric_min_weight=float(get_str("ONLINE_METRIC_MIN_WEIGHT", "0.25")),
            online_metric_max_weight=float(get_str("ONLINE_METRIC_MAX_WEIGHT", "4.00")),
            lora_crystallize_threshold=int(get_str("LORA_CRYSTALLIZE_THRESHOLD", "8")),
            lora_active_scale=float(get_str("LORA_ACTIVE_SCALE", "1.00")),
            consolidation_check_interval_seconds=float(
                get_str("CONSOLIDATION_CHECK_INTERVAL_SECONDS", "15")
            ),
            chat_history_max_turns=int(get_str("CHAT_HISTORY_MAX_TURNS", "10")),
            powerconf_card_name=get_str("POWERCONF_CARD_NAME", "PowerConf"),
            powerconf_usb_vendor_hex=get_str("POWERCONF_USB_VENDOR_HEX", "291a"),
            powerconf_usb_product_hex=get_str("POWERCONF_USB_PRODUCT_HEX", "3301"),
            audio_sample_rate_hz=int(get_str("AUDIO_SAMPLE_RATE_HZ", "48000")),
            asr_sample_rate_hz=int(get_str("ASR_SAMPLE_RATE_HZ", "16000")),
            asr_language=get_str("ASR_LANGUAGE", "en"),
            asr_backend=get_str("ASR_BACKEND", "parakeet").strip().lower(),
            asr_num_threads=int(get_str("ASR_NUM_THREADS", "2")),
            audio_preroll_ms=int(get_str("AUDIO_PREROLL_MS", "450")),
            audio_digital_pregain=float(get_str("AUDIO_DIGITAL_PREGAIN", "1.75")),
            audio_wavelet_denoise_enabled=_parse_bool(get_str("AUDIO_WAVELET_DENOISE_ENABLED", "false")),
            kokoro_sample_rate_hz=int(get_str("KOKORO_SAMPLE_RATE_HZ", "24000")),
            audio_capture_latency_ms=int(get_str("AUDIO_CAPTURE_LATENCY_MS", "40")),
            vad_speech_threshold=float(get_str("VAD_SPEECH_THRESHOLD", "0.35")),
            vad_min_silence_seconds=float(get_str("VAD_MIN_SILENCE_SECONDS", "0.70")),
            vad_min_speech_seconds=float(get_str("VAD_MIN_SPEECH_SECONDS", "0.18")),
            vad_max_speech_seconds=float(get_str("VAD_MAX_SPEECH_SECONDS", "20.0")),
            tts_voice_name=get_str("TTS_VOICE_NAME", "af_heart"),
            tts_speed=float(get_str("TTS_SPEED", "1.05")),
            tts_num_threads=int(get_str("TTS_NUM_THREADS", "4")),
            voice_wakeword_enabled=_parse_bool(get_str("VOICE_WAKEWORD_ENABLED", "true")),
            voice_wakeword_phrase=get_str("VOICE_WAKEWORD_PHRASE", "Hello Gemma-Prime").strip(),
            voice_conversation_window_seconds=float(get_str("VOICE_CONVERSATION_WINDOW_SECONDS", "45.0")),
            wakeword_backend=get_str("WAKEWORD_BACKEND", "auto").strip().lower(),
            microwakeword_model_path=get_str(
                "MICROWAKEWORD_MODEL_PATH",
                os.path.join(storage_root, "models", "wakeword", "hello_gemma_prime.json"),
            ),
            microwakeword_prob_cutoff=float(get_str("MICROWAKEWORD_PROB_CUTOFF", "0.82")),
            microwakeword_sliding_window=int(get_str("MICROWAKEWORD_SLIDING_WINDOW", "5")),
            kws_model_dir=get_str(
                "KWS_MODEL_DIR",
                os.path.join(storage_root, "models", "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"),
            ),
            kws_keywords_score=float(get_str("KWS_KEYWORDS_SCORE", "2.0")),
            kws_keywords_threshold=float(get_str("KWS_KEYWORDS_THRESHOLD", "0.20")),
            moonshine_model_dir=get_str(
                "MOONSHINE_MODEL_DIR",
                os.path.join(storage_root, "models", "sherpa-onnx-moonshine-base-en-int8"),
            ),
            parakeet_model_dir=get_str(
                "PARAKEET_MODEL_DIR",
                os.path.join(storage_root, "models", "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"),
            ),
            sensevoice_model_dir=get_str(
                "SENSEVOICE_MODEL_DIR",
                os.path.join(storage_root, "models", "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"),
            ),
            kokoro_model_dir=get_str(
                "KOKORO_MODEL_DIR",
                os.path.join(storage_root, "models", "kokoro-multi-lang-v1_0"),
            ),
            silero_vad_model_path=get_str(
                "SILERO_VAD_MODEL_PATH",
                os.path.join(storage_root, "models", "silero_vad.onnx"),
            ),
            cpu_pinning_enabled=_parse_bool(get_str("CPU_PINNING_ENABLED", "true")),
            safety_reserved_cpu_cores=get_str("SAFETY_RESERVED_CPU_CORES", "0,1").strip(),
            llm_cpu_range=get_str("LLM_CPU_RANGE", "0-3").strip(),
            llm_num_threads=int(get_str("LLM_NUM_THREADS", "4")),
            voice_asr_cpu_cores=get_str("VOICE_ASR_CPU_CORES", "4,5").strip(),
            voice_stt_precedence_cores=get_str("VOICE_STT_PRECEDENCE_CORES", "2,3,4,5,6,7").strip(),
            voice_stt_precedence_threads=int(get_str("VOICE_STT_PRECEDENCE_THREADS", "6")),
            voice_realtime_nice=int(get_str("VOICE_REALTIME_NICE", "-14")),
            voice_background_nice=int(get_str("VOICE_BACKGROUND_NICE", "10")),
            voice_tts_cpu_cores=get_str("VOICE_TTS_CPU_CORES", "4,5,6,7").strip(),
            dashboard_enabled=_parse_bool(get_str("DASHBOARD_ENABLED", "true")),
            dashboard_host=get_str("DASHBOARD_HOST", "127.0.0.1"),
            dashboard_port=int(get_str("DASHBOARD_PORT", "8095")),
            dashboard_poll_interval_ms=int(get_str("DASHBOARD_POLL_INTERVAL_MS", "2000")),
            bwrap_bin=get_str("BWRAP_BIN", "/usr/bin/bwrap"),
            sandbox_home_dir=get_str("SANDBOX_HOME_DIR", os.path.join(data_dir, "gemma_sandbox_home")),
            sandbox_tmp_dir=get_str("SANDBOX_TMP_DIR", os.path.join(tmp_dir, "gemma_sandbox_tmp")),
            sandbox_tools_enabled=_parse_bool(get_str("SANDBOX_TOOLS_ENABLED", "true")),
            sandbox_net_enabled=_parse_bool(get_str("SANDBOX_NET_ENABLED", "true")),
            sandbox_cmd_timeout_seconds=float(get_str("SANDBOX_CMD_TIMEOUT_SECONDS", "25")),
            sandbox_net_timeout_seconds=float(get_str("SANDBOX_NET_TIMEOUT_SECONDS", "12")),
            sandbox_max_output_chars=int(get_str("SANDBOX_MAX_OUTPUT_CHARS", "8000")),
            sandbox_max_tool_steps=int(get_str("SANDBOX_MAX_TOOL_STEPS", "5")),
            free_ram_reserve_mib=int(get_str("FREE_RAM_RESERVE_MIB", "8192")),
            ram_context_cache_max_mib=int(get_str("RAM_CONTEXT_CACHE_MAX_MIB", "256")),
            ram_context_min_prompt_tokens=int(get_str("RAM_CONTEXT_MIN_PROMPT_TOKENS", "2048")),
            ram_context_max_prompt_tokens=int(get_str("RAM_CONTEXT_MAX_PROMPT_TOKENS", "20480")),
            steward_preturn_sync=_parse_bool(get_str("STEWARD_PRETURN_SYNC", "false")),
            steward_postturn_digest_enabled=_parse_bool(get_str("STEWARD_POSTTURN_DIGEST_ENABLED", "true")),
            steward_digest_timeout_seconds=float(get_str("STEWARD_DIGEST_TIMEOUT_SECONDS", "18.0")),
            steward_quiet_gap_seconds=float(get_str("STEWARD_QUIET_GAP_SECONDS", "5.5")),
        )
        cfg.validate()
        return cfg
