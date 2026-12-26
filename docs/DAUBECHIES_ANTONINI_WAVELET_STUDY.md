# Daubechies & Antonini Biorthogonal Lifting Wavelets for Speech Clarity & Personal Speaker Adaptation

> **Architectural Premise (Alan's Principle):** *"Dubachies and Antonini (Noise and Voice) — I think we can supplant large LLM dependency for a small model that learns how you speak also (think, don't just jump) ... not brute GPU."*

---

## 1. Why Fixed-Window STFT Frontends Lose Leading Consonants (`"status"` $\rightarrow$ `"daatus"`)

Conventional neural ASR pipelines (Whisper, Conformer, SenseVoice) project raw `16 kHz` audio through a fixed `25 ms` Hann-windowed Short-Time Fourier Transform (`400` samples, `10 ms` hop) into `80` log-Mel bins.

By the Gabor–Heisenberg time-frequency uncertainty bound ($\Delta t \cdot \Delta f \ge \frac{1}{4\pi}$), a fixed `25 ms` window has two structural blind spots on conversational speech:

1. **Temporal Smearing of Unvoiced Plosives & Sibilants (`/s/`, `/t/`, `/k/`):**
   In `"status report"`, the initial `/s/` fricative (`4.5–7.8 kHz`) and `/t/` alveolar stop release burst (`2.5–6.5 kHz`) span `4–12 ms` at low acoustic energy compared to the following `/æ/` vowel (`120–900 Hz`). Integrating over `25 ms` smears the sharp `/s/t/` transient into the high-energy vowel onset, causing acoustic decoders to misclassify the unvoiced cluster `/st/` as voiced `/d/` (`"daatus"`).
2. **Phase Distortion in Asymmetric Orthogonal Filters:**
   By Daubechies' theorem, no non-trivial real compactly supported *orthogonal* wavelet (other than discontinuous Haar) can be symmetric (linear-phase). Non-linear phase shifts disperse sharp broadband transient edges across time.

---

## 2. Antonini–Barlaud–Mathieu–Daubechies (`CDF 9/7` / `bior4.4`) Lifting Formulation

Antonini, Barlaud, Mathieu, and Daubechies (*IEEE Trans. Image Processing*, 1992) resolved the symmetry-vs-regularity barrier by decoupling analysis $(\tilde{h}, \tilde{g})$ (9-tap / 7-tap) and synthesis $(h, g)$ (7-tap / 9-tap) into a **symmetric biorthogonal spline wavelet pair (`CDF 9/7` / `bior4.4`)** with:
- **Exact linear phase** (zero phase distortion under whole-sample symmetric reflection),
- **4 vanishing moments** (annihilating smooth background drift and polynomial hum),
- **Exact perfect reconstruction**, and
- **$O(N)$ lifting factorization** (Daubechies & Sweldens, *J. Fourier Anal. Appl.*, 1998) requiring only **4 scalar lifting passes + scaling (~6 FLOPs/sample/level, `<0.4 ms` per second of `16 kHz` audio on one Carmel ARMv8.2 core — zero GPU)**.

### 2.1 Four-Step Lifting Equations (Whole-Sample Symmetric Boundary)

Splitting $x[0 \dots N-1]$ into even polyphase $s^{(0)}[n] = x[2n]$ and odd polyphase $d^{(0)}[n] = x[2n+1]$:

$$
\begin{aligned}
d^{(1)}[n] &= d^{(0)}[n] + \alpha \bigl(s^{(0)}[n] + s^{(0)}[n+1]\bigr), & \alpha &= -1.586134342059924 \\
s^{(1)}[n] &= s^{(0)}[n] + \beta \bigl(d^{(1)}[n-1] + d^{(1)}[n]\bigr), & \beta &= -0.052980118572961 \\
d^{(2)}[n] &= d^{(1)}[n] + \gamma \bigl(s^{(1)}[n] + s^{(1)}[n+1]\bigr), & \gamma &= +0.882911075530934 \\
s^{(2)}[n] &= s^{(1)}[n] + \delta \bigl(d^{(2)}[n-1] + d^{(2)}[n]\bigr), & \delta &= +0.443506852043971 \\
a[n] &= K \cdot s^{(2)}[n], \qquad d[n] = \frac{1}{K} \cdot d^{(2)}[n], & K &= +1.149604398860241
\end{aligned}
$$

Because every step is an upper/lower triangular shear on $(s, d)$, the inverse transform reverses the 5 steps algebraically with machine-epsilon perfect reconstruction for **any** even or odd signal length $N \ge 2$.

### 2.2 4-Level `16 kHz` Articulatory Dyadic Partition

```mermaid
flowchart LR
    X["16 kHz Speech x[n]"] --> L1["CDF 9/7 Level 1"]
    L1 -->|"d1: 4000-8000 Hz (0.125 ms)"| S1["Sibilants & Plosive Bursts (/s/, /t/, /k/)"]
    L1 -->|"a1: 0-4000 Hz"| L2["CDF 9/7 Level 2"]
    L2 -->|"d2: 2000-4000 Hz (0.25 ms)"| S2["F2/F3 Locus Transitions (/t/ vs /d/)"]
    L2 -->|"a2: 0-2000 Hz"| L3["CDF 9/7 Level 3"]
    L3 -->|"d3: 1000-2000 Hz (0.5 ms)"| S3["F2 Vowel & Liquid Trajectories"]
    L3 -->|"a3: 0-1000 Hz"| L4["CDF 9/7 Level 4"]
    L4 -->|"d4: 500-1000 Hz (1.0 ms)"| S4["F1 Vowel Openness & Nasals"]
    L4 -->|"a4: 0-500 Hz (1.0 ms)"| S5["Pitch F0 & Voicing Bar (Untouched)"]
```

---

## 3. Noise vs. Voice: Non-Negative Garrote BayesShrink

1. **Robust Subband Noise Estimation:** In each detail subband $d_j$ ($j \in \{1,2,3,4\}$), stationary room/fan noise distributes as dense low-amplitude Gaussian coefficients while speech transients concentrate into sparse high-kurtosis spikes. Noise scale $\hat{\sigma}_j$ is estimated via Median Absolute Deviation:
   $$\hat{\sigma}_j = \frac{\operatorname{median}(|d_j|)}{0.67448975}$$
2. **Data-Driven BayesShrink Threshold:**
   $$\hat{\sigma}_{s,j} = \sqrt{\max\!\bigl(\operatorname{Var}(d_j) - \hat{\sigma}_j^2,\; \epsilon\bigr)}, \qquad T_j = \frac{\hat{\sigma}_j^2}{\hat{\sigma}_{s,j}}$$
3. **Why Non-Negative Garrote Preserves `/s/t/` Transients (`d1`, `d2`):**
   Classical soft thresholding ($\operatorname{sign}(w)\max(|w|-T, 0)$) subtracts a constant bias $T$ even from large consonant spikes, dulling `/s/` and `/t/`. Hard thresholding introduces discontinuities and Gibbs ringing. Gao's (1998) **non-negative Garrote**:
   $$\eta_{\text{garrote}}(w, T) = \begin{cases} 0, & |w| \le T \\ w - \dfrac{T^2}{w}, & |w| > T \end{cases}$$
   is continuous at $|w| = T$, annihilates stationary hiss below $T$, and converges asymptotically to the **unbiased** spike amplitude ($\eta(w, T) \to w$ as $|w|/T \gg 1$), keeping plosive bursts crisp while leaves $a_4$ (`0–500 Hz` fundamental pitch) untouched.

---

## 4. Personal Speaker-Adaptive Small Model (Without Brute GPU)

Rather than throwing a multi-gigabyte GPU LLM at acoustic variation, `src/gemma_os/wavelets.py` pairs the CDF 9/7 decomposition with a compact **20-parameter dyadic vocal signature** and online EMA speaker profile (`PersonalSpeakerWaveletAdapter`, persisted at `${GEMMA_OS_DATA_DIR}/speaker_wavelet_profile.json`):

1. **5 Relative Subband Log-Energies** $(a_4, d_4, d_3, d_2, d_1)$: personal vocal timbre & chest-to-sibilant spectral tilt.
2. **5 Subband Log-Kurtosis Sparsity Measures**: consonant burst sharpness vs soft/relaxed articulation.
3. **5 16-ms Dyadic Envelope Modulation Ratios**: personal syllable cadence.
4. **4 Cross-Scale Parent-Child Persistence Correlations + 1 Consonant/Vowel Ratio**: glottal impulse coherence across $(d_1 \leftrightarrow d_2 \leftrightarrow d_3 \leftrightarrow d_4 \leftrightarrow a_4)$.

### Staged Roadmap in GemmaOS
- **Stage A (Implemented & Verified in `src/gemma_os/wavelets.py`):** Vectorized $O(N)$ CDF 9/7 lifting DWT/IDWT, Garrote BayesShrink `wavelet_denoise_speech_16k`, 20-D dyadic speaker signature, and SSD-backed `PersonalSpeakerWaveletAdapter` (opt-in via `AUDIO_WAVELET_DENOISE_ENABLED=false` so the live verified PowerConf hardware-AEC pipeline stays untouched until explicitly enabled for noisy/far-field environments).
- **Stage B (Next Calibration Experiment):** Collect 20–30 natural utterances from Alan on the Anker PowerConf to calibrate `PersonalSpeakerWaveletAdapter` subband consonant restoration gains and pair with Moonshine-Base-EN (`60 MB` INT8) on Carmel `Cores 4,5`.
