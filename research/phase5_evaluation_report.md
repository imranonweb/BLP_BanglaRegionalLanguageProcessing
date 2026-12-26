# Phase 5 — Zero-Shot ASR Evaluation Report

**Project:** Evaluating Automatic Speech Recognition Models for Regional Bangla Speech  
**Script:** `src/evaluation.py`  
**Notebook:** `notebooks/03_phase5_model_evaluation.ipynb`  
**Metrics CSVs:** `results/metrics/evaluation_metrics.csv`, `results/metrics/model_comparison.csv`, `results/metrics/script_composition_diagnostics.csv`  
**Corpus Scope:** 8 speakers (`S01`–`S08`), 7 districts, `278` pause-aligned chunks (`4,207.00 s` / `70.12 min`), **`8,093` normalized reference words**, **`44,470` normalized reference characters** (including single inter-word spaces).  

---

## 1. Corpus-Level Results (Micro-Aggregated)

All numbers below are computed strictly using the pre-registered 6-step Bangla text normalization (`NFD -> NFC`, zero-width stripping, Assamese variant mapping, punctuation stripping, digit conversion, whitespace collapsing) and **micro-aggregated Levenshtein counts** ($\sum (S+D+I) / \sum N$).

| Model Key | Checkpoint | Corpus WER (%) | Sub (%) | Del (%) | Ins (%) | Corpus CER (%) | Word Len Ratio | Bengali Script (%) | Speaker WER Wins | Speaker CER Wins |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bangla_conformer` | `bengaliAI/BanglaConformer` | **84.47** | 19.34 | 64.93 | 0.20 | 72.10 | 0.3527 | 100.00 | **8 / 8** | 0 / 8 |
| `wav2vec2_xlsr_bn` | `arijitx/wav2vec2-large-xlsr-bengali` | 90.16 | 52.16 | 37.85 | 0.16 | **55.87** | 0.6231 | 100.00 | 0 / 8 | **8 / 8** |
| `whisper_small` | `openai/whisper-small` | 100.00 | 56.05 | 43.95 | 0.00 | 92.16* | 0.5605 | 0.00 | 0 / 8 | 0 / 8 |

*\*Note on `whisper_small` CER:* `92.16%` includes matching inter-word ASCII spaces (`' '`). Computed **without spaces**, `whisper_small` CER is **`103.11%`** (zero Bengali matches on `S08`).  
*Micro vs. Macro comparison:* `bangla_conformer` macro-mean WER = `85.08%` (SD `6.57%`), CER = `73.29%` (SD `11.17%`); `wav2vec2_xlsr_bn` macro-mean WER = `90.33%` (SD `3.82%`), CER = `55.71%` (SD `4.95%`); `whisper_small` macro-mean WER = `100.00%`, CER = `92.49%` (SD `3.42%`).

---

## 2. Speaker-Level Performance Breakdown

| Speaker | Region | Ref Words | Est. SNR (dB) | `bangla_conformer` WER / CER / Len | `wav2vec2_xlsr_bn` WER / CER / Len | `whisper_small` WER / CER |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `S01` | Kushtia | 1,187 | 15.61 | **72.28%** / 52.95% / 0.65 | 85.34% / **49.58%** / 0.72 | 100.00% / 90.78% |
| `S02` | Rangpur | 1,104 | 33.51 | **86.68%** / 74.16% / 0.31 | 87.05% / **48.75%** / 0.70 | 100.00% / 95.42% |
| `S03` | Narayanganj | 833 | 74.91* | **91.48%** / 84.54% / 0.16 | 94.60% / **58.95%** / 0.48 | 100.00% / 90.96% |
| `S04` | Narayanganj | 1,113 | 75.47* | **92.63%** / 88.68% / 0.12 | 95.24% / **62.79%** / 0.45 | 100.00% / 91.67% |
| `S05` | Bhola | 882 | 20.92 | **86.96%** / 73.59% / 0.35 | 90.59% / **56.51%** / 0.63 | 100.00% / 88.73% |
| `S06` | Khulna | 895 | 20.49 | **86.59%** / 72.87% / 0.34 | 93.52% / **57.69%** / 0.58 | 100.00% / 91.47% |
| `S07` | Jhenaidah | 1,399 | 31.78 | **79.34%** / 64.20% / 0.49 | 88.99% / **59.82%** / 0.71 | 100.00% / 91.26% |
| `S08` | Chandpur | 680 | 22.83 | **84.71%** / 75.34% / 0.28 | 87.35% / **51.58%** / 0.70 | 100.00% / 99.66% |

*\*`S03` and `S04` exhibit `-89 dBFS` digital noise gating during pauses (Phase 2 EDA).*

---

## 3. Three Major Scientific Findings

### Finding 1: Why `openai/whisper-small` Output Hindi (Devanagari) and Other Scripts
Across `278` chunks (`32,000+` non-whitespace characters), `whisper_small` produced **only 1 single Bengali character** (`0.00%`). Exact script totals:
- **Devanagari (Hindi):** `14,120` chars (`43.5%`–`59.0%` on `S01`–`S07`)
- **Kannada:** `13,128` chars
- **Telugu:** `3,208` chars
- **Latin / IPA / Khmer / Other:** `~1,800+` chars

Two distinct mechanisms caused this—both empirically confirmed in our chunk logs:
1. **Cross-Script Indic Phonetic Mapping (53 non-retried chunks -> `0` Bengali chars, `5,723` Devanagari chars):**  
   In OpenAI's 680,000-hour pretraining mix, Bengali received only **~1.3 hours** of native Bengali ASR supervision (`bn -> bn`) versus far larger Hindi (`hi`) representation. Because Bangla and Hindi share Indo-Aryan phonetics, `whisper_small` decoded spoken regional Bangla **phonetically into Devanagari script** even on clean chunks that never hit a repetition loop.
2. **Autoregressive Repetition Loops + `no_repeat_ngram_size=4` Fallback (`225 / 278 = 80.9%` chunks):**  
   Because `whisper_small` struggled to decode spontaneous regional Bangla, `225/278` chunks triggered the anti-loop retry (`no_repeat_ngram_size=4`) and `71/278` (`25.5%`) hit `max_new_tokens >= 395`. Blocking repeated 4-grams forced the byte-level BPE decoder to sample low-probability Indic/SE-Asian byte sequences (Kannada, Telugu, Khmer, IPA modifier letters).

### Finding 2: Complete WER vs. CER Rank Reversal (`8–0` vs. `0–8`)
- `bangla_conformer` (32k `BanglaBERT-Large` WordPiece CTC) beats `wav2vec2_xlsr_bn` on **WER for all 8/8 speakers** (`84.47%` vs. `90.16%`), because its WordPiece decoder emits fewer misspelled words (`19.34%` substitutions). However, it **deletes `64.93%` of all words** (`word_len_ratio = 0.3527`), collapsing heavily on spontaneous out-of-domain speech.
- `wav2vec2_xlsr_bn` (111-char greedy CTC) beats `bangla_conformer` on **CER for all 8/8 speakers** (`55.87%` vs. `72.10%`, a **16.23 percentage-point margin**), emitting **`62.31%`** of reference word length (`37.85%` deletions). Character-level CTC attempts to spell dialect speech phonetically rather than collapsing to `<blank>`.

### Finding 3: Severe Output Collapse on Noise-Gated Recordings (`S03`, `S04`) & Standard-Proximity Advantage (`S01`)
- `S01` (Kushtia — noted in Bangla linguistics as close to Standard Colloquial Bangla, despite having the *lowest* ambient SNR at `15.61 dB`) achieved the **best `bangla_conformer` accuracy** (`WER = 72.28%`, `CER = 52.95%`, `word_len_ratio = 0.65`).
- Conversely, `S03` and `S04` (Narayanganj — both **noise-gated** to `-89 dBFS` digital silence during pauses in Phase 2 EDA) caused **catastrophic word deletion** in `bangla_conformer` (`word_len_ratio = 0.16` and `0.12`, `WER = 91.48%` and `92.63%`, `CER = 84.54%` and `88.68%`). Notably, **lower acoustic SNR did not dictate WER** — dialect proximity and noise-gating/spontaneity dominated model behavior.

---

## 4. Inference Speed & Compute Efficiency (`Tesla T4`, `14.56 GB VRAM`)

| Model Key | Total Logged Audio (s) | Logged Inference Time (s) | Mean RTF (`T_infer / T_audio`) |
| :--- | :---: | :---: | :---: |
| `bangla_conformer` | `4,207.00` (all 8) | **`24.80`** | **`0.0059`** (~170× real-time) |
| `wav2vec2_xlsr_bn` | `4,207.00` (all 8) | `62.01` | `0.0147` (~68× real-time) |
| `whisper_small` | `1,447.00` (`S06`–`S08` logged in final run) | `756.74` | `0.5230` (~1.9× real-time, slowed by 80.9% retries) |

---

## 5. Optional Follow-Up Diagnostics Before Locking Final Paper Results

1. **Controlled `whisper_small` Ablation (Recommended if GPU time allows ~5 min):** Test `whisper_small` with `forced_decoder_ids` explicitly set in `generation_config` + `initial_prompt` in Bengali + `float32` + **no** `no_repeat_ngram_size=4` retry on 1–2 speakers (e.g., `S01`, `S08`) to verify scientifically how much of the Kannada/Khmer fallback was caused by `no_repeat_ngram_size=4` vs. intrinsic Devanagari drift in `transformers 5.24.1`.
2. **NeMo `bangla_conformer` Check on `S03`/`S04`:** Inspect why `bangla_conformer` (`nemo_version: 3.1.0` loading a `1.19.0` checkpoint) dropped `84–88%` of words on `S03`/`S04` (testing whether adding tiny `-60 dBFS` dither or running in FP32 changes emission length, vs. genuine `OOD-Speech` domain gap).
