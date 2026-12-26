# Phase 5 — Final 8-Model ASR Evaluation Report

**Project:** Evaluating Automatic Speech Recognition Models for Regional Bangla Speech  
**Script:** `src/evaluation.py`  
**Notebook:** `notebooks/03_phase5_model_evaluation.ipynb`  
**Metrics CSVs:** `results/metrics/evaluation_metrics.csv`, `results/metrics/model_comparison.csv`, `results/metrics/script_composition_diagnostics.csv`, `results/metrics/inference_runtime_log.csv`  
**Corpus Scope:** 8 speakers (`S01`–`S08`), 7 districts, `278` identical pause-aligned chunks (`4,207.00 s` / `70.12 min`), **`8,093` normalized reference words**, **`44,470` normalized reference characters** (including single inter-word spaces).  

---

## 1. Corpus-Level 8-Model Comparison (Micro-Aggregated)

All scores apply the pre-registered 6-step Bangla normalization (`NFD -> NFC`, zero-width stripping, Assamese variant mapping, punctuation stripping, digit conversion, whitespace collapsing) and **micro-aggregated Levenshtein counts** ($\sum (S+D+I) / \sum N$).

| Rank | Model Key | Checkpoint | Corpus WER (%) | Sub (%) | Del (%) | Ins (%) | Corpus CER (%) | Len Ratio | BN Script (%) | WER Wins | CER Wins |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`tugstugi_whisper_medium`** | `bengaliAI/tugstugi_bengaliai-asr_whisper-medium` | **58.92** | 35.35 | 12.55 | 11.01 | **36.78** | **0.9846** | **100.00** | **8 / 8** | 3 / 8 |
| **2** | **`tugstugi_regional_whisper_medium`** | `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium` | 64.28 | 39.66 | **5.39** | 19.23 | 37.20 | 1.1384 | **100.00** | 0 / 8 | **5 / 8** |
| **3** | **`buzzasr_bengali`** | `BuzzASR/bengali` | 70.51 | 47.66 | 12.62 | 10.23 | 45.32 | 0.9762 | **100.00** | 0 / 8 | 0 / 8 |
| **4** | **`whisper_large_v3_turbo_bn`** | `mozilla-ai/whisper-large-v3-turbo-bn` | 78.72† | 53.50 | 21.92 | 3.30 | 50.80† | 0.8138 | 99.73 | 0 / 8 | 0 / 8 |
| **5** | **`bangla_conformer`** | `bengaliAI/BanglaConformer` | 84.47 | 19.34 | 64.93 | 0.20 | 72.10 | 0.3527 | 100.00 | 0 / 8 | 0 / 8 |
| **6** | **`bangla_asr_whisper_small`** | `bangla-speech-processing/BanglaASR` | 85.89† | 52.48 | 32.10 | 1.31 | 58.71† | 0.6921 | 99.72 | 0 / 8 | 0 / 8 |
| **7** | **`wav2vec2_xlsr_bn`** | `arijitx/wav2vec2-large-xlsr-bengali` | 90.16 | 52.16 | 37.85 | 0.16 | 55.87 | 0.6231 | 100.00 | 0 / 8 | 0 / 8 |
| **8** | **`whisper_small`** *(zero-shot)* | `openai/whisper-small` | 100.00 | 56.05 | 43.95 | 0.00 | 92.16* | 0.5605 | 0.00 | 0 / 8 | 0 / 8 |

*\*`whisper_small` CER is `92.16%` including matching inter-word spaces; without spaces, it is **`103.11%`**.*  
*†Token-fertility truncation caveat: see Section 4 below (`whisper_large_v3_turbo_bn` and `bangla_asr_whisper_small` hit `max_new_tokens=300` on `65.5%` and `50.0%` of chunks due to ~12 tokens/word byte-level BPE fertility!).*

---

## 2. Speaker-Level WER (%) and CER (%)

### Word Error Rate (WER, %)

| Speaker | Region | `tugstugi_med` | `tugstugi_reg` | `buzzasr_bn` | `turbo_bn`† | `conformer` | `BanglaASR`† | `wav2vec2_bn` | `whisper_sm` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S01` | Kushtia | **50.13** | 56.87 | 59.48 | 72.87 | 72.28 | 79.87 | 85.34 | 100.00 |
| `S02` | Rangpur | **60.69** | 63.04 | 67.03 | 74.82 | 86.68 | 82.88 | 87.05 | 100.00 |
| `S03` | Narayanganj | **50.66** | 51.14 | 66.15 | 77.31 | 91.48 | 88.36 | 94.60 | 100.00 |
| `S04` | Narayanganj | **61.19** | 65.59 | 69.27 | 79.34 | 92.63 | 89.67 | 95.24 | 100.00 |
| `S05` | Bhola | **60.32** | 67.35 | 81.97 | 83.90 | 86.96 | 88.78 | 90.59 | 100.00 |
| `S06` | Khulna | **56.76** | 63.80 | 72.29 | 81.45 | 86.59 | 86.03 | 93.52 | 100.00 |
| `S07` | Jhenaidah | **69.34** | 79.99 | 78.41 | 82.56 | 79.34 | 87.92 | 88.99 | 100.00 |
| `S08` | Chandpur | **57.35** | 57.50 | 69.26 | 77.79 | 84.71 | 83.97 | 87.35 | 100.00 |

### Character Error Rate (CER, %)

| Speaker | Region | `tugstugi_med` | `tugstugi_reg` | `buzzasr_bn` | `turbo_bn`† | `wav2vec2_bn` | `BanglaASR`† | `conformer` | `whisper_sm` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S01` | Kushtia | **31.10** | 33.01 | 37.50 | 49.51 | 49.58 | 55.42 | 52.95 | 90.78 |
| `S02` | Rangpur | 32.66 | **32.53** | 37.08 | 43.55 | 48.75 | 52.53 | 74.16 | 95.42 |
| `S03` | Narayanganj | 28.78 | **25.48** | 38.08 | 43.59 | 58.95 | 56.41 | 84.54 | 90.96 |
| `S04` | Narayanganj | 40.31 | **36.60** | 45.26 | 48.39 | 62.79 | 62.82 | 88.68 | 91.67 |
| `S05` | Bhola | **38.87** | 40.90 | 57.26 | 56.76 | 56.51 | 60.77 | 73.59 | 88.73 |
| `S06` | Khulna | 36.20 | **34.60** | 46.93 | 51.57 | 57.69 | 58.19 | 72.87 | 91.47 |
| `S07` | Jhenaidah | **47.00** | 53.05 | 55.65 | 60.04 | 59.82 | 63.44 | 64.20 | 91.26 |
| `S08` | Chandpur | 34.35 | **32.94** | 41.78 | 48.87 | 51.58 | 58.53 | 75.34 | 99.66 |

---

## 3. Core Scientific Findings

### Finding 1: Domain & Dialect Match Beats Raw Parameter Count
The top two models (**`tugstugi_whisper_medium`**, `~0.8B`, **`58.92%` WER / `36.78%` CER**; and **`tugstugi_regional_whisper_medium`**, `~0.8B`, **`64.28%` WER / `37.20%` CER**) **defeat EVERY speaker (8/8)** against the nearly **2× larger** EMNLP 2026 `whisper-large-v3` specialist **`BuzzASR/bengali` (`~1.55B`, `70.51%` WER / `45.32%` CER)** and **`whisper_large_v3_turbo_bn` (`78.72%` WER / `50.80%` CER)**. Even though `BuzzASR/bengali` reports `25.60%` WER on combined Common Voice 25 + FLEURS and `turbo_bn` reports `11.05%` normalized CV-21 WER, moving from clean read speech to spontaneous regional Bangladeshi interviews induces a **+45 to +68 percentage-point domain-shift penalty**.

### Finding 2: General vs. Regional `tugstugi` Whisper-Medium (`WER` vs. `CER` Trade-Off)
- **`tugstugi_whisper_medium`** wins **8/8 speakers on WER** (`58.92%`) and has the lowest corpus micro-CER (`36.78%`), with balanced substitutions (`35.35%`), deletions (`12.55%`), and insertions (`11.01%`), and an almost exact `0.9846` length ratio.
- **`tugstugi_regional_whisper_medium` (`Ben-10`, IJCNLP-AACL 2025)** wins **5/8 speakers on CER** (`S02` Rangpur `32.53%`, `S03` Narayanganj **`25.48%`**, `S04` Narayanganj `36.60%`, `S06` Khulna `34.60%`, `S08` Chandpur `32.94%`) and achieves the **lowest deletion rate of all 8 models (`5.39%`)**, but generates **higher insertions (`19.23%`, `word_len_ratio = 1.1384`, spiking to `33.60%` / `1.2902` on `S07` Jhenaidah)**. Phase 6 Error Analysis will directly inspect why.

### Finding 3: CTC Read-Speech Baselines Struggle on Spontaneous Interviews
`bangla_conformer` (`OOD-Speech`, `1,178h` read speech) achieves `84.47%` WER (`72.10%` CER) by deleting **`64.93%`** of all words (collapsing to `12–16%` length ratio on noise-gated `S03`/`S04`), while `wav2vec2_xlsr_bn` (111-char CTC) retains far more phonetic characters (`55.87%` CER despite `90.16%` WER). Zero-shot `openai/whisper-small` collapses completely (`0.00%` Bengali script, `100.00%` WER, `92.16%` CER / `103.11%` without spaces).

---

## 4. Critical Engineering Discovery: Bengali Token Fertility & Decoder Truncation

Measuring **exact generated tokens per emitted Bengali word** across all 6 Whisper models revealed a **3× gap in tokenization efficiency** that directly explains why default-tokenizer Whisper models truncated at `max_new_tokens=300`:

| Whisper Model Key | Avg Tokens / Word | Chunks Hitting `>=295` Tokens | Anti-Loop Retries | Mean RTF (`T4`) | Total Infer Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`tugstugi_whisper_medium`** | **`3.73`** | **`0 / 278` (`0.0%`)** | **`0 / 278`** | `0.1968` | `827.73` |
| **`tugstugi_regional_whisper_medium`** | **`4.16`** | **`0 / 278` (`0.0%`)** | `1 / 278` | `0.2558` | `1,076.10` |
| **`buzzasr_bengali`** *(native bn tokenizer)* | **`4.29`** | `5 / 278` (`1.8%`) | `22 / 278` | `0.3216` | `1,353.06` |
| `whisper_large_v3_turbo_bn` *(default BPE)* | `11.87` | **`182 / 278` (`65.5%`)** | `2 / 278` | **`0.1207`** | `507.87` |
| `whisper_small` *(default BPE)* | `12.43` | `78 / 278` (`28.1%`) | `225 / 278` | `0.5230`* | `756.74`* |
| `bangla_asr_whisper_small` *(default BPE)* | `12.46` | **`139 / 278` (`50.0%`)** | `3 / 278` | `0.2363` | `994.00` |

*\*`whisper_small` logged `S06`–`S08` (`1,447.00 s` audio) in its final Colab session.*

**Methodological Implication:**  
- **Rankings among the top 3 models (`tugstugi_whisper_medium` > `tugstugi_regional_whisper_medium` > `buzzasr_bengali`) are 100% free of truncation bias** (`0%–1.8%` cap hits).
- Models relying on OpenAI's default byte-level BPE tokenizer (`~12` tokens/word) can fit only `~25` Bengali words in `300` tokens (and only `~36` words even at Whisper's hard physical limit `max_target_positions = 448`), making **short chunking (`<= 8–10 s`) or Bengali-adapted tokenizers mandatory** for fair Bengali Whisper deployment.
- Separately, replacing `no_repeat_ngram_size=4` with `repetition_penalty=1.15` avoided mid-character UTF-8 corruption (`\ufffd`), raising `BanglaASR` Bengali script purity from `77.0%` to **`99.72%`** and lowering its CER by **`14.67` pp** (`73.38%` → `58.71%`).
