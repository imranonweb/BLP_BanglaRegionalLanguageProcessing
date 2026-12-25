# Evaluating Automatic Speech Recognition Models for Regional Bangla Speech

An empirical evaluation and benchmarking study investigating how modern pretrained Automatic Speech Recognition (ASR) architectures perform on spontaneous regional Bangla speech across diverse Bangladeshi districts.

---

## 1. Research Overview

Most open-source Bangla ASR benchmarks rely on clean, read-aloud Standard Colloquial Bangla prompts. In real-world conversational settings, regional speakers exhibit substantial phonological shifts, dialect-specific vocabulary, conversational disfluencies, and Bangla–English code-switching.

This repository contains the reproducible validation, preprocessing, alignment, inference, evaluation, and error-analysis pipeline for benchmarking three distinct pretrained ASR paradigms:
1. **`openai/whisper-small`** — Multilingual Transformer Encoder–Decoder (byte-level BPE, 244M parameters).
2. **`bengaliAI/BanglaConformer`** — Native Bangla Conformer-CTC (`banglaBERT-large` 32k WordPiece subwords, ~121M parameters, trained on 1,177.94 hours of `OOD-Speech`).
3. **`arijitx/wav2vec2-large-xlsr-bengali`** — Self-supervised multilingual Wav2Vec 2.0 Large fine-tuned with a 111-character Bengali CTC head (~315M parameters, trained on OpenSLR `SLR53`).

---

## 2. Repository Structure

```text
BLP-Research/
├── dataset/                  # Local-only private dataset (excluded from Git via .gitignore)
│   ├── raw_audio/            # Untouched original 48 kHz stereo WAV recordings (S01–S08)
│   ├── audio_16k_mono/       # Anti-aliased 16 kHz mono PCM-16 working copies for ASR
│   ├── transcripts/          # Untouched UTF-8 human transcriptions (S01–S08)
│   └── metadata/             # Anonymized speaker & regional metadata
├── notebooks/                # Exploratory audio analysis & evaluation notebooks
├── src/                      # Modular reproducible Python pipelines
│   ├── validate_dataset.py   # Phase 1: Integrity, pairing, acoustic & transcript validation
│   └── preprocess_audio.py   # Safe 48 kHz stereo -> 16 kHz mono conversion
├── results/
│   ├── predictions/          # Model outputs (excluded from Git to protect participant text)
│   ├── metrics/              # Aggregate non-PII validation & WER/CER CSV reports
│   └── figures/              # Publication-grade figures for IEEE manuscript
├── research/
│   ├── model_selection.md            # Cited investigation of candidate checkpoints & alignment
│   ├── dataset_validation_report.md  # Phase 1 dataset validation summary
│   └── progress_log.md               # Milestone & methodological decision log
├── Paper/                    # IEEE conference LaTeX manuscript & references
├── requirements.txt          # Documented Python dependencies
└── README.md
```

---

## 3. Data Privacy & Research Ethics

All participant voice recordings and raw transcripts are treated as **private participant data**:
- Raw audio (`dataset/raw_audio/`), processed audio (`dataset/audio_16k_mono/`), human transcripts (`dataset/transcripts/`), metadata (`dataset/metadata/`), and raw ASR prediction transcripts (`results/predictions/`) are strictly excluded from Git commits via `.gitignore`.
- Speakers are referenced exclusively through anonymized identifiers (`S01`–`S08`).

---

## 4. Reproducible Local Setup

```powershell
# 1. Create virtual environment (CPython 3.12 or 3.13)
uv venv .venv
.venv\Scripts\activate

# 2. Install documented dependencies
uv pip install -r requirements.txt

# 3. Run Phase 1 Dataset Validation
.venv\Scripts\python.exe src/validate_dataset.py

# 4. Generate 16 kHz Mono Working Copies (leaves raw_audio untouched)
.venv\Scripts\python.exe src/preprocess_audio.py
```
