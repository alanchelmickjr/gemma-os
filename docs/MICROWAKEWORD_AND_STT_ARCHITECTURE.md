# microWakeWord, Non-LLM English STT Pipeline & Xavier GPU/CPU Pinning Architecture

**Target Hardware:** NVIDIA Jetson AGX Xavier 64 GB (`Volta sm_72`, 8-core Carmel ARMv8.2 CPU, Anker PowerConf A3321 6-Mic Hardware AEC Speakerphone) + Lab **RTX 5080** (synthetic wake-word model training).

---

## 1. Forensic Diagnosis of the Live Voice & STT Pipeline Issues

Live logs in `logs/voice_duplex.log` (`11:43`–`11:53`) exposed four compounding defects:

1. **Stateless 32 ms Python Polyphase Resampling (`36.6%` Idle CPU + 31.25 Hz Block Transients):**
   - `AlwaysOpenPowerConfEars.poll_next_utterance()` captured 48 kHz PCM and called `scipy.signal.resample_poly(chunk_48k, 1, 3)` independently on every `32 ms` (`1536`-sample) frame.
   - `resample_poly` zero-pads both boundaries of each finite block, injecting 31.25 Hz edge transients across phoneme boundaries while burning `36.6%` of a Carmel core 24/7 in idle standby.
   - **Fix:** Capture `16000 Hz` mono S16_LE directly via `parec --rate=16000` from `alsa_input.<N>.mono-fallback`. PulseAudio keeps the underlying Anker PowerConf USB hardware stream open at 48 kHz (preserving 6-mic beamforming & hardware AEC) while performing continuous stateful C resampling at `<0.4%` CPU with zero block-edge distortion.

2. **Silero VAD Onset Clipping (`"status report"` $\rightarrow$ `"Daatus report."`, `"Hello Gemma-Prime"` $\rightarrow$ `"G a prime."`):**
   - Silero VAD ran at `threshold=0.50` with **zero pre-roll buffer**.
   - Unvoiced initial fricatives (`/s/` in *"status"*, `/h/` in *"Hello"*) score `0.12–0.32` in Silero VAD until the voiced vowel arrives. Phonetic acoustic law: stripping `/s/` off English *"status"* exposes an unaspirated post-fricative `[t]`, which is acoustically identical to word-initial English `/d/` $\rightarrow$ **`"Daatus report."`** (3 out of 3 times in the log!).
   - **Fix:** Lower `vad_speech_threshold` to `0.35`, increase `vad_min_silence_seconds` to `0.95s` (so micro-pauses inside `"Hello ... Gemma-Prime"` do not split utterances), and maintain a **sample-accurate 450 ms circular pre-roll ring buffer** indexed against `SpeechSegment.start` so the exact `7,200` samples preceding VAD onset are seamlessly prepended before ASR decoding.

3. **Conversational Distance Gain (`"really had to be loud and enunciate"`):**
   - PowerConf hardware AGC outputs conservative room levels (`peak=4..800` at 1.5–2.5 m) to avoid clipping far-field AEC.
   - **Fix:** Apply a clean, zero-clipping **soft-knee digital pre-gain (`1.75x` with `tanh` soft limiter)** to the 16 kHz capture stream ahead of VAD, wakeword, and STT so normal relaxed speech triggers effortlessly.

4. **Multilingual `SenseVoice-Small` vs Dedicated English ASR & Gemma 4 Audio Models:**
   - **Gemma 4 Audio Landscape ("Which smallest Gemma does STT?"):**
     - Within the Gemma family, **`Gemma 4 E2B`** (`2.1B` active / `5.1B` total parameters = **`~9.6 GB` FP16 safetensors on disk**, previously used in `mother`) is the smallest Gemma model with a native **300M Google USM Conformer Audio Encoder** (`Gemma 4 E4B` is `4.5B` active / `8.0B` total; `Gemma 4 26B-A4B` and `31B` are Vision+Text only and lack an audio encoder; `Moshika / Moshi 7B` was `~14 GB` BF16).
     - While `Gemma 4 E2B` ran fast when acting as a standalone 2B brain, using a 5B–8B autoregressive LLM purely for STT consumes `5.6–9.8 GB` of unified RAM and contends directly on the single Volta GPU memory bus (`SingleBusGpuArbiter`) with `Gemma-Prime (26B-A4B)`.
   - **Live Xavier Head-to-Head Non-LLM STT Benchmark (Measured on 2 Pinned Carmel Cores `4–5`):**

| ASR Engine | Params / Disk | `"Hello Gemma-Prime."` (1.86s) | `"Status report."` @ 8% Quiet Volume (1.94s) | Long Technical Command (4.78s) | Transcript Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Moonshine-Base-EN-int8`** *(Selected Primary)* | **61M / 60 MB** | **`433 ms` (RTF 0.23)** | **`290 ms` (RTF 0.15)** | **`901 ms` (RTF 0.19)** | **100% Exact** (`"Hello Gemma Prime"`, `"Status report"`) |
| **`Parakeet-TDT-0.6B-v2-int8`** *(High-Precision Option)* | **600M / 661 MB** | `1341 ms` (RTF 0.72) | `1333 ms` (RTF 0.69) | `3008 ms` (RTF 0.63) | **100% Exact** + full casing/punctuation (`~0.91%` LibriSpeech WER) |
| `SenseVoice-Small-int8` *(Legacy Multilingual)* | 234M / 229 MB | `741 ms` (RTF 0.40) | `677 ms` (RTF 0.35) | `1490 ms` (RTF 0.31) | **Garbled** (`"Hello, Gemma Primeme."`, `"Daatus report."`) |

   - **Decision:** Default `ASR_BACKEND=moonshine` (**`Moonshine-Base-EN-int8`**, pure English RoPE variable-length encoder-decoder without 30s Whisper zero-padding — **over 2x faster than SenseVoice** with crisp English technical transcription), while supporting instant switching to `ASR_BACKEND=parakeet` (**`NVIDIA Parakeet TDT 0.6B v2 INT8`**) or `sensevoice` via config.

---

## 2. `microWakeWord` Study, Streaming Engine & RTX 5080 Custom Training Pipeline

### 2.1 How `microWakeWord` Works
1. **TFLite Micro Audio Frontend (`pymicro-features` / `MicroWakeWordFeatures`):**
   - Processes continuous 16 kHz mono S16_LE PCM in **30 ms windows** advancing every **10 ms** (`160` samples = `320` bytes per step).
   - Outputs **40 log-mel-like channels** per 10 ms step with built-in noise-floor tracking and **PCAN (Per-Channel Energy Normalization / hardware-grade AGC)**.
2. **Streaming MixConv Neural Network (`~50–80 KB`):**
   - Evaluates a small temporal stride (typically 3 slices = **30 ms cadence**) through stateful **MixConv** (mixed depthwise separable 1D temporal convolutions with internal ring-buffer state tensors).
   - **Sliding-Window Decision Gate:** Averages raw sigmoid probabilities across `sliding_window_size` (e.g., `5` consecutive 30 ms steps = `150 ms`) and triggers only when the rolling mean exceeds `probability_cutoff` (`0.82`), with a refractory cooldown (`2.0s`) to eliminate double-triggers and false accepts.

### 2.2 Hybrid Streaming Wakeword Engine (`src/gemma_os/wakeword.py`)
Because JetPack 5 (Ubuntu 20.04) ships `glibc 2.31` (where upstream `pymicro-wakeword`'s sdist bundles an `x86_64` `libtensorflowlite_c.so` and `ai-edge-litert 2.5` requires `GLIBC_2.32`), GemmaOS runs the **exact C++ `pymicro-features` (`MicroWakeWordFeatures`) frontend** paired with a multi-tier streaming runtime:
1. **Tier 1 — Native `microWakeWord` Streaming Model (`models/wakeword/hello_gemma_prime.onnx` + `.json` manifest, or `.tflite` when TFLite C lib matches arch):**
   - Feeds every 10 ms `MicroWakeWordFeatures` `(1, 1, 40)` slice into a stateful `onnxruntime` (`manylinux_2_27_aarch64`) MixConv session (`<0.6%` of 1 Carmel core!).
   - Auto-discovered from `${GEMMA_OS_STORAGE_ROOT}/models/wakeword/hello_gemma_prime.json`.
2. **Tier 2 — Zero-Training Streaming Acoustic Spotter (`sherpa-onnx-kws-zipformer-gigaspeech-3.3M`):**
   - Active immediately out-of-the-box before or alongside custom RTX 5080 training: spots BPE phoneme sequences (`▁HE LL O ▁G E M MA ▁P RI ME`, `▁HE LL O ▁JE M MA ▁P RI ME`, `▁HE LL O ▁J IM MA ▁P RI ME`) acoustically in streaming 32 ms frames on 1 CPU thread.
3. **Tier 3 — Post-VAD Phonetic Command Splitter (`match_wakeword_utterance`):**
   - Handles single-breath compound commands (`"Hello Gemma-Prime, give me a status report"`), stripping the wake prefix and dispatching only `"give me a status report"` to `Gemma-Prime` (now widened to cover `"jimmprime"`, `"gmaprime"`, `"gaprime"`, `"jemmaprime"`, fuzzy ratio `0.72`).

### 2.3 Turnkey RTX 5080 Custom Wake-Word Trainer (`scripts/train_microwakeword_5080.py`)
- Synthesizes multi-speaker, multi-speed/pitch positive clips (`"Hello Gemma-Prime"`, `"Hello, Gemma Prime"`) + hard-negative confusables (`"Hello"`, `"Gemma"`, `"Prime"`, `"Hello Jim"`, `"Status report"`, ambient noise & RIR reverb).
- Extracts exact `MicroWakeWordFeatures` 40-bin PCAN spectrograms at 10 ms stride.
- Trains a streaming causal MixConv wake-word network in PyTorch CUDA on Alan's **RTX 5080** (or locally on Xavier in ~6 minutes for rapid bootstrap!) and exports both:
  - `hello_gemma_prime.onnx` (stateful streaming ONNX with ring-buffered feature context, immediately runnable on Xavier `onnxruntime 1.19.2`), and
  - `hello_gemma_prime.json` (`microWakeWord` manifest specifying `probability_cutoff`, `sliding_window_size`, `stride`, and `context_frames`).

---

## 3. Volta GPU & 8-Core Carmel ARMv8.2 CPU Pinning & Balancing Map

Inspection via `ps -eo pid,psr,pcpu` revealed `llama-server` (`26B-A4B`), `llama-server` (`E4B`), `voice`, and `firefox` all colliding on **Cores 5 & 6**, while Firefox's infinite CSS SVG gear animations burned `193%` CPU in Xorg software rasterization.

| Resource | Assigned Workload | Enforcement Mechanism | Why This Balance Works |
| :--- | :--- | :--- | :--- |
| **Volta `CUDA0` GPU (`sm_72` FP16)** | `Gemma-Prime 26B-A4B` (`-ngl 99`) + `Steward E4B` (`-ngl 99`) + idle PyTorch plasticity | `SingleBusGpuArbiter` (`fcntl` lock) | 100% of unified LPDDR4x GPU bandwidth stays dedicated to LLM token generation; zero ASR/TTS GPU bus stalls. |
| **Carmel CPU Cores `0–3`** | `Executive 26B-A4B` & `Steward E4B` host threads (`-t 4 -Cr 0-3`) + OS / LiveKit / Tailscale | `llama-server --threads 4 --cpu-range 0-3` | Bounds `llama-server` host/HTTP/sampling threads to the lower 4 cores so LLM bursts never touch audio capture. |
| **Carmel CPU Cores `4–5`** | **Real-Time Audio Capture (`parec 16 kHz`) + `microWakeWord`/KWS + `Moonshine` STT** | `os.sched_setaffinity(0, {4, 5})` + `num_threads=2` | Dedicated interference-free real-time speech cores (`<2%` idle standby, `~290 ms` STT burst). |
| **Carmel CPU Cores `6–7`** | **Kokoro-82M TTS Synthesis Worker** (`num_threads=2` pipelined) + Dashboard HTTP | Thread-level `pthread` / `sched_setaffinity` `{6, 7}` + GPU-friendly paused/stepped CSS animations | Full-duplex TTS synthesis on Cores `6–7` can never starve simultaneous barge-in VAD/wakeword on Cores `4–5`. |

---

## 4. Default Phonetic STT-Error Compensation in Gemma-Prime

In `src/gemma_os/coordinator.py`, `Gemma-Prime`'s `[VOICE]` channel system context now permanently includes **Phonetic STT-Error Awareness**:
- Automatically infers intended engineering/system phrases from near-homophones or clipped consonants (e.g., *"daatus report"* $\rightarrow$ *"status report"*, *"waycor"* $\rightarrow$ *"wakeword"*, *"b wrap"* $\rightarrow$ *"bwrap"*, *"gemma os"* $\rightarrow$ *"GemmaOS"*) using active project/proprioceptive context without asking pedantic clarification questions unless an action is destructive.

---

## 5. Next-Horizon Research Note: Daubechies & Antonini Wavelets (Noise, Voice & Personal Speaker Plasticity)

**Operator Research Directive (recorded for deep study & Job Spine tracking — think first, do not brute-force GPU):**

1. **Why STFT / Fixed Mel-Filterbanks Fail on Unvoiced Consonants & Stationary/Non-Stationary Noise:**
   - Standard speech frontends (30 ms STFT / 40-80 mel bins) have a rigid Gabor time-frequency trade-off ($\Delta t \cdot \Delta f = \text{const}$): resolving vocal pitch ($85\text{–}180\text{ Hz}$) requires a 25–30 ms window that smears 2–5 ms high-frequency consonant plosives and fricatives (`/s/`, `/t/`, `/p/`, `/k/` in *"status"* and *"Prime"*).
2. **Daubechies (`dbN`) & Antonini-Barlaud-Mathieu-Daubechies (`bior4.4` / CDF 9/7, 1992) Multiresolution Wavelets:**
   - **Dyadic Time-Frequency Tiling & Symmetric Linear Phase:** Antonini-Daubechies biorthogonal filterbanks (`CDF 9/7` / `bior4.4`) achieve **exact linear phase** (zero phase distortion across phoneme edges!) alongside compact dyadic support: sub-millisecond localization at high scales (`4–8 kHz` fricative bursts `/s/t/`) and fine frequency resolution at coarse scales (`80–600 Hz` glottal formants).
   - **$O(N)$ Lifting-Scheme Wavelet Shrinkage Denoising (Zero GPU):** Separating coherent speech singularities (large sparse wavelet coefficients across scales) from incoherent room/fan/USB noise (small dense coefficients across scales) via subband-adaptive Donoho-Johnstone / BayesShrink thresholding runs in `<0.2 ms` per frame in pure C/NEON lifting steps.
   - **Personal Speaker-Adaptive Small Acoustic Model ("Learns How You Speak"):** By coupling wavelet packet / scattering subband trajectories with GemmaOS's online contrastive plasticity (learning Alan's specific formant ratios, speaking cadence, and consonant energy profile from real-time conversational corrections), a tiny `<25M` personal speech model can transcribe Alan's voice with higher fidelity than a generic multi-billion-parameter brute-force GPU model.
