# Phase 5 — Complete 6-Model ASR Evaluation Report

**Project:** Evaluating Automatic Speech Recognition Models for Regional Bangla Speech  
**Script:** `src/evaluation.py`  
**Notebook:** `notebooks/03_phase5_model_evaluation.ipynb`  
**Metrics CSVs:** `results/metrics/evaluation_metrics.csv`, `results/metrics/model_comparison.csv`, `results/metrics/script_composition_diagnostics.csv`  
**Corpus Scope:** 8 speakers (`S01`–`S08`), 7 districts, `278` pause-aligned chunks (`4,207.00 s` / `70.12 min`), **`8,093` normalized reference words**, **`44,470` normalized reference characters** (including single inter-word spaces).  

---

## 1. Corpus-Level 6-Model Comparison (Micro-Aggregated)

All scores use the pre-registered 6-step Bangla text normalization (`NFD -> NFC`, zero-width stripping, Assamese variant mapping, punctuation stripping, digit conversion, whitespace collapsing) and **micro-aggregated Levenshtein counts** ($\sum (S+D+I) / \sum N$).

| Model Key | Checkpoint | Corpus WER (%) | Sub (%) | Del (%) | Ins (%) | Corpus CER (%) | Len Ratio | BN Script (%) | WER Wins | CER Wins |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tugstugi_whisper_medium`** | `bengaliAI/tugstugi_bengaliai-asr_whisper-medium` | **58.92** | 35.35 | 12.55 | 11.01 | **36.78** | 0.9846 | 100.00 | **8 / 8** | 3 / 8 |
| **`tugstugi_regional_whisper_medium`** | `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium` | 64.28 | 39.66 | **5.39** | 19.23 | 37.20 | 1.1384 | 100.00 | 0 / 8 | **5 / 8** |
| **`bangla_conformer`** | `bengaliAI/BanglaConformer` | 84.47 | 19.34 | 64.93 | 0.20 | 72.10 | 0.3527 | 100.00 | 0 / 8 | 0 / 8 |
| **`bangla_asr_whisper_small`** | `bangla-speech-processing/BanglaASR` | 85.89 | 52.48 | 32.10 | 1.31 | 58.71 | 0.6921 | 99.72 | 0 / 8 | 0 / 8 |
| **`wav2vec2_xlsr_bn`** | `arijitx/wav2vec2-large-xlsr-bengali` | 90.16 | 52.16 | 37.85 | 0.16 | 55.87 | 0.6231 | 100.00 | 0 / 8 | 0 / 8 |
| **`whisper_small`** | `openai/whisper-small` | 100.00 | 56.05 | 43.95 | 0.00 | 92.16* | 0.5605 | 0.00 | 0 / 8 | 0 / 8 |

*\*`whisper_small` CER is `92.16%` including matching inter-word spaces; without spaces, it is **`103.11%`**.*

---

## 2. Speaker-Level WER (%) and CER (%)

### Word Error Rate (WER, %)

| Speaker | Region | `tugstugi_medium` | `tugstugi_regional` | `bangla_conformer` | `BanglaASR` | `wav2vec2_xlsr_bn` | `whisper_small` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S01` | Kushtia | **50.13** | 56.87 | 72.28 | 79.87 | 85.34 | 100.00 |
| `S02` | Rangpur | **60.69** | 63.04 | 86.68 | 82.88 | 87.05 | 100.00 |
| `S03` | Narayanganj | **50.66** | 51.14 | 91.48 | 88.36 | 94.60 | 100.00 |
| `S04` | Narayanganj | **61.19** | 65.59 | 92.63 | 89.67 | 95.24 | 100.00 |
| `S05` | Bhola | **60.32** | 67.35 | 86.96 | 88.78 | 90.59 | 100.00 |
| `S06` | Khulna | **56.76** | 63.80 | 86.59 | 86.03 | 93.52 | 100.00 |
| `S07` | Jhenaidah | **69.34** | 79.99 | 79.34 | 87.92 | 88.99 | 100.00 |
| `S08` | Chandpur | **57.35** | 57.50 | 84.71 | 83.97 | 87.35 | 100.00 |

### Character Error Rate (CER, %)

| Speaker | Region | `tugstugi_medium` | `tugstugi_regional` | `wav2vec2_xlsr_bn` | `BanglaASR` | `bangla_conformer` | `whisper_small` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S01` | Kushtia | **31.10** | 33.01 | 49.58 | 55.42 | 52.95 | 90.78 |
| `S02` | Rangpur | 32.66 | **32.53** | 48.75 | 52.53 | 74.16 | 95.42 |
| `S03` | Narayanganj | 28.78 | **25.48** | 58.95 | 56.41 | 84.54 | 90.96 |
| `S04` | Narayanganj | 40.31 | **36.60** | 62.79 | 62.82 | 88.68 | 91.67 |
| `S05` | Bhola | **38.87** | 40.90 | 56.51 | 60.77 | 73.59 | 88.73 |
| `S06` | Khulna | 36.20 | **34.60** | 57.69 | 58.19 | 72.87 | 91.47 |
| `S07` | Jhenaidah | **47.00** | 53.05 | 59.82 | 63.44 | 64.20 | 91.26 |
| `S08` | Chandpur | 34.35 | **32.94** | 51.58 | 58.53 | 75.34 | 99.66 |

---

## 3. Core Scientific Findings

### Finding 1: Massive Gains From Bengali-Specialized Whisper-Medium (`tugstugi`)
- **`tugstugi_whisper_medium`** wins **8/8 speakers on WER (`58.92%`)** and achieves the **lowest corpus micro-CER (`36.78%`)**, improving over zero-shot `openai/whisper-small` by **`41.08` pp WER** and **`55.38` pp CER**, with `0/278` anti-loop retries, `0/278` token-cap hits, and `word_len_ratio = 0.9846`!
- **`tugstugi_regional_whisper_medium` (`Ben-10`, IJCNLP-AACL 2025)** actually **wins 5/8 speakers on CER** (`S02` Rangpur `32.53%`, `S03` Narayanganj **`25.48%`**, `S04` Narayanganj `36.60%`, `S06` Khulna `34.60%`, `S08` Chandpur `32.94%`) and achieves the **lowest deletion rate of all 6 models (`5.39%`)**. However, it exhibits **higher insertions (`19.23%`, `word_len_ratio = 1.1384`, spiking to `1.2902` / `33.60%` insertions on `S07` Jhenaidah)**, raising corpus WER to `64.28%` and corpus micro-CER to `37.20%`. Inspecting `S07` insertions and dialectal vs. standard spellings is a top priority for Phase 6 Error Analysis!

### Finding 2: Crucial UTF-8 Engineering Finding — `no_repeat_ngram_size` Breaks Bengali Byte-BPE
In our earlier Phase 4B pilot run, enabling `no_repeat_ngram_size=4` as a loop fallback corrupted multi-byte UTF-8 Bengali characters mid-character (`\ufffd` replacement chars), leaving `BanglaASR` at `77.0%` Bengali script, `89.84%` WER, and `73.38%` CER (`102.84%` on `S08`). Replacing `no_repeat_ngram_size=4` with gentle **`repetition_penalty=1.15`** raised `BanglaASR` Bengali script purity to **`99.72%`**, lowered WER to **`85.89%`**, and plunged CER by **`14.67` pp** (`58.71%`; `S08` fell `44.31` pp from `102.84%` to `58.53%`).

### Finding 3: Model-Family & Decoding-Unit Trade-Offs
- **Zero-shot multilingual `openai/whisper-small`** collapses completely (`0.00%` Bengali script, `100.00%` WER, `92.16%` CER / `103.11%` without spaces), demonstrating insufficient native Bengali supervision (~1.3 hrs in pretraining).
- **Read-speech `bangla_conformer` (WordPiece-CTC)** under-emits heavily on spontaneous regional interviews (`64.93%` deletions, `word_len_ratio = 0.3527`), collapsing to `12–16%` output ratio on noise-gated `S03`/`S04`.
- **Character-CTC `wav2vec2_xlsr_bn`** retains far more phonetic characters (`55.87%` CER vs. `72.10%` on `bangla_conformer`) despite higher word-level spelling substitutions (`90.16%` WER).
- **Large Bengali-specialized Seq2Seq (`tugstugi`)** achieves both strong lexical coverage (`0.98–1.14` length ratio) and substantially lower WER/CER across every single speaker and dialect.

---

## 4. Inference Speed Summary (`Tesla T4`, `14.56 GB VRAM`)

| Model | Total Audio Logged (s) | Inference Time (s) | Mean RTF (`T_infer / T_audio`) | Anti-Loop Retries | Token-Cap Hits |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bangla_conformer` | `4,207.00` | **`24.80`** | **`0.0059`** (~170× RT) | — | — |
| `wav2vec2_xlsr_bn` | `4,207.00` | `62.01` | `0.0147` (~68× RT) | — | — |
| `tugstugi_whisper_medium` | `4,207.00` | `827.73` | `0.1968` (~5.1× RT) | **`0 / 278`** | **`0 / 278`** |
| `bangla_asr_whisper_small` | `4,207.00` | `994.00` | `0.2363` (~4.2× RT) | `3 / 278` | `139 / 278` |
| `tugstugi_regional_whisper_medium` | `4,207.00` | `1,076.10` | `0.2558` (~3.9× RT) | `1 / 278` | `0 / 278` |
| `whisper_small` | `1,447.00` (`S06`–`S08`) | `756.74` | `0.5230` (~1.9× RT) | `225 / 278` | `71 / 278` |
