# Phase 2 — Audio Exploratory Analysis & Preprocessing Documentation

**Project:** Evaluating Automatic Speech Recognition Models for Regional Bangla Speech  
**Scripts:** `src/preprocess_audio.py`, `src/exploratory_audio_analysis.py`  
**Notebook:** `notebooks/01_audio_exploratory_analysis.ipynb`  
**Metrics CSVs:** `results/metrics/preprocessing_16k_mono_log.csv`, `results/metrics/audio_eda_statistics.csv`  
**Figures:** `results/figures/fig01_*.{png,pdf}` – `fig04_*.{png,pdf}`  

---

## 1. Data Preservation Principle

In accordance with reproducible speech recognition methodology:
1. **Original Audio Immutability:** All 8 raw participant recordings in `dataset/raw_audio/S01.wav`–`S08.wav` (`48,000 Hz`, 2-channel stereo, 16-bit PCM, `~807 MB` total) are kept **100% untouched**.
2. **Minimal Necessary Transformation Only:** Working copies in `dataset/audio_16k_mono/S01.wav`–`S08.wav` (`16,000 Hz`, 1-channel mono, 16-bit PCM, `~128.4 MB` total) undergo **only** phase-checked stereo downmixing and anti-aliased resampling required by all three target ASR models (`openai/whisper-small`, `bengaliAI/BanglaConformer`, and `arijitx/wav2vec2-large-xlsr-bengali`).

---

## 2. Summary of Exploratory Acoustic Findings

### 2.1 Duration and Speech Activity Distribution
- **Total Corpus Duration:** `4,207.00 s` (`70.12 minutes`) across 8 recordings (`Mean = 525.88 s`, `SD = 99.13 s`, range `326.68 s` [`S08` Chandpur] to `657.56 s` [`S07` Jhenaidah]).
- **Active Speech vs. Silence:** Adaptive frame-energy Voice Activity Detection (`25 ms` frame, `10 ms` hop, merging intra-phrase gaps `< 350 ms`) identifies **`3,215.59 s` (`53.59 min`, `76.4%`) of active speech** and **`991.41 s` (`16.52 min`, `23.6%`) of pauses/silence**.
- **Speaker Pacing Differences:**
  - `S03` (Narayanganj) has the highest pause proportion (`42.1%` silence; `98.0` overall WPM vs. `169.3` active-speech WPM), reflecting frequent turn-taking and conversational pauses (`median pause = 0.96 s`).
  - `S07` (Jhenaidah, `90.9%` speech) and `S08` (Chandpur, `90.7%` speech) deliver rapid, continuous narrative monologues with minimal pausing (`< 9.5%` silence).

### 2.2 Amplitude, Clipping, Hum, and Noise Profiles
- **Zero Clipping:** Both hard clipping (`|x| >= 0.999`) and near-clipping (`|x| >= 0.950`) are **`0.0000%` across all 8 files** (peak levels range from `-4.71 dBFS` [`S06`] to `-1.33 dBFS` [`S07`]).
- **Zero Mains Hum / DC Drift:** DC offset is negligible (`|DC| <= 5.3e-5`), and sub-80 Hz spectral power share (`low_freq_lt80hz_pct`, covering 50 Hz AC mains hum and room rumble) is `0.00%`–`0.04%`.
- **Three Distinct Noise-Floor Regimes ($L_{10}$ vs. $L_{90}$):**
  1. *Hardware/Software Noise-Gated Recordings (`S03`, `S04` — Narayanganj):* 10th-percentile noise floor drops to `-89.56` and `-89.01 dBFS` (digital silence during pauses, yielding `~75 dB` dynamic range between speech and muted silence).
  2. *Quiet Ungated Indoor Rooms (`S02` Rangpur, `S07` Jhenaidah):* Clean room tone (`L10 = -51.29` and `-49.13 dBFS`; estimated SNR `33.5 dB` and `31.8 dB`).
  3. *Moderate Ambient Background Noise (`S01` Kushtia, `S05` Bhola, `S06` Khulna, `S08` Chandpur):* Ambient room noise floor between `-41.74` and `-34.23 dBFS`, yielding estimated SNRs of **`15.6 dB` (`S01`) to `22.8 dB` (`S08`)**. In Phase 5–6, we will explicitly check whether `S01`'s lower SNR (`15.6 dB`) or `S06`'s quieter RMS (`-25.71 dBFS`) correlates with elevated ASR error rates.

### 2.3 Stereo Channel Investigation (Testing the Dual-Mic Hypothesis)
- `S03`, `S04`, and `S08` are bit-identical **dual-mono** recordings (`r_LR = 1.000`, `L - R = 0.00 dB`).
- `S01`, `S02`, `S05`, `S06`, and `S07` contain **distinct stereo channels** (`r_LR = 0.145` to `0.722`). Windowed `0.5 s` active-speech energy comparisons (`fig04_stereo_channel_dynamics.pdf`) show narrow variance (`SD = 1.20` to `2.27 dB`) around a stable spatial offset (e.g., `+2.69 dB` Left-leaning on `S01`; `-1.80 dB` Right-leaning on `S06`) rather than $\pm 20\text{ dB}$ alternating channel dominance.
- **Implication:** These 5 recordings were captured on a **single stereo microphone array** (capturing room stereo image for both participants) rather than isolated per-speaker lavalier transmitters. Consequently:
  1. Balanced averaging $y_{\text{mono}}[n] = 0.5\,(y_L[n] + y_R[n])$ is optimal and preserves all speech energy without phase cancellation (`r_LR > 0` everywhere).
  2. Interviewer vs. regional-participant separation in Phase 4 must use **transcript-aligned turn segmentation** rather than raw Left/Right channel splitting.

### 2.4 Natural Speech Bursts vs. Model Context Limits
- Splitting on natural pauses ($\ge 350\text{ ms}$) produces **1,218 speech bursts** corpus-wide (`median burst = 1.33–3.83 s`, `median pause = 0.65 s`).
- `S01`–`S07` have **`0.0%` of bursts exceeding Whisper's 30 s limit**, while `S08` has 3 rapid monologue bursts exceeding 30 s (`max = 39.75 s`).
- **Implication for Phase 4 Alignment:** Grouping adjacent bursts at natural pause boundaries ($\ge 350\text{ ms}$) into **5–15 second** segments (and splitting `S08`'s three `>15 s` bursts at shorter `150–250 ms` breath pauses) will satisfy every model's memory and token-length ceiling without cutting mid-syllable.

---

## 3. Exact Preprocessing Lineage & Why Other Transformations Were Omitted

### Applied Transformation (`src/preprocess_audio.py`)
1. **Precision Conversion:** Read raw 16-bit integer stereo PCM into 64-bit floating point (`[-1.0, 1.0]`).
2. **Phase-Safe Downmix:** Verified non-silent channels and positive correlation ($r_{LR} > 0$), then computed $x_{\text{mono}} = \frac{1}{2}(x_L + x_R)$.
3. **Polyphase Anti-Aliased Resampling:** Applied exact $1:3$ decimation (`48,000 Hz -> 16,000 Hz`) via `scipy.signal.resample_poly(x_mono, up=1, down=3)` using a Kaiser-windowed FIR anti-aliasing low-pass filter below the `8,000 Hz` Nyquist frequency.
4. **Quantization:** Wrote 16-bit PCM WAV (`PCM_16`) to `dataset/audio_16k_mono/` after verifying no filter overshoot exceeded full scale (`overshoot_clip_guard = False` on all 8 files).

### Transformations Deliberately NOT Applied (Scientific Justification)
- **No Spectral Denoising / Noise Suppression:** Off-the-shelf spectral subtraction or neural denoisers introduce non-linear "musical noise" and attenuate weak fricatives/aspirated stops (*খ, ঘ, ছ, ঝ, ঠ, ঢ, থ, ধ, ফ, ভ*), which are phonemically contrastive in Bangla and frequently altered in regional dialects (e.g., Chandpur `/p/` $\rightarrow$ `/h/`). Modern pretrained encoders (`Whisper`, `Conformer`, `Wav2Vec2-XLSR`) are trained on noisy conditions and degrade when fed artificially denoised audio.
- **No Global Peak/LUFS Normalization:** Pretrained ASR frontends perform **model-specific internal normalization** (`Wav2Vec2Processor` applies per-utterance zero-mean unit-variance standardization; `WhisperFeatureExtractor` clamps dynamic range to `max - 8.0` log-Mel units). Modifying global gain beforehand is redundant and can amplify pause-region quantization noise on gated files (`S03`, `S04`).
- **No Destructive Silence Stripping:** Complete time-aligned working copies are preserved intact so timestamps during forced alignment map $1:1$ back to the original interview timeline.
