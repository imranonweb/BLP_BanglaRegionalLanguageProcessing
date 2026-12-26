# Evaluating Pretrained Automatic Speech Recognition Models on Spontaneous Regional Bangla Speech

An end-to-end, reproducible empirical benchmarking and diagnostic error-analysis study evaluating eight pretrained Automatic Speech Recognition (ASR) models across three neural paradigms (Whisper sequence-to-sequence, Conformer-CTC, and Wav2Vec 2.0 character-CTC) on spontaneous regional Bangla interviews across seven Bangladeshi districts.

**Authors:** Md. Al-Imran Emon and Ovick Sarkar (*Department of Computer Science and Engineering, Green University of Bangladesh, Dhaka, Bangladesh*)

---

## 1. Research Overview & Key Findings

Open-source Bangla ASR models are trained predominantly on clean, read-aloud Standard Colloquial Bangla (SCB). To evaluate their real-world robustness on spontaneous regional speech, we benchmark **8 pretrained checkpoints** on **8 regional interviews** (`70.12 min`, `8,093` normalized words, `44,470` normalized characters across Kushtia, Rangpur, Narayanganj, Bhola, Khulna, Jhenaidah, and Chandpur) segmented into **278 identical, contiguous pause-aligned chunks** (`<= 17.99 s`, `0%` dropped samples).

### Corpus-Level Micro-Aggregated Benchmark Summary (`8,093` Words)

| Rank | Paper Alias | Hugging Face Checkpoint | Params | WER (%) | CER (%) | Len. Ratio | BN Script (%) | T4 RTF | Wins (WER / CER) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Tugstugi-Med** | `bengaliAI/tugstugi_bengaliai-asr_whisper-medium` | ~0.8B | **58.92** | **36.78** | **0.985** | 100.0 | 0.197 | **8/8** / 3/8 |
| **2** | **Tugstugi-Reg** | `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium` | ~0.8B | 64.28 | 37.20 | 1.138 | 100.0 | 0.256 | 0/8 / **5/8** |
| **3** | **BuzzASR-BN** | `BuzzASR/bengali` (Whisper-Large-v3, native `bn` tok.) | ~1.55B | 70.51 | 45.32 | 0.976 | 100.0 | 0.322 | 0/8 / 0/8 |
| **4** | **Turbo-BN** | `mozilla-ai/whisper-large-v3-turbo-bn` | ~0.8B | 78.72 | 50.80 | 0.814 | 99.7 | 0.121 | 0/8 / 0/8 |
| **5** | **BanglaConformer** | `bengaliAI/BanglaConformer` (NeMo Conformer-CTC) | ~121M | 84.47 | 72.10 | 0.353 | 100.0 | **0.006** | 0/8 / 0/8 |
| **6** | **BanglaASR** | `bangla-speech-processing/BanglaASR` | ~244M | 85.89 | 58.71 | 0.692 | 99.7 | 0.236 | 0/8 / 0/8 |
| **7** | **Wav2Vec2-BN** | `arijitx/wav2vec2-large-xlsr-bengali` | ~315M | 90.16 | 55.87 | 0.623 | 100.0 | 0.015 | 0/8 / 0/8 |
| **8** | **Whisper-Sm** | `openai/whisper-small` (zero-shot multilingual) | ~244M | 100.00 | 92.16 | 0.561 | 0.0 | 0.523 | 0/8 / 0/8 |

**Core Scientific Takeaways:**
1. **Bangladeshi Domain Alignment Beats 2x Parameter Scale:** `Tugstugi-Med` (~0.8B) significantly outperforms the ~1.55B read-speech Whisper-Large-v3 specialist `BuzzASR-BN` on all 8/8 speakers (Holm-adjusted exact Wilcoxon $p = 0.03125$, $r_{\text{rb}} = 1.00$).
2. **Dialect Erasure vs. Faithfulness Trade-Off:** `Tugstugi-Reg` (Ben-10 regional model) wins 5/8 speakers on CER (reaching `25.48%` on `S03`), matches 231 more exact words (`4,447` vs. `4,216`), and cuts word deletions by 57% (`5.39%` vs. `12.55%`), showing no statistically significant CER difference vs. `Tugstugi-Med` ($p = 0.945$).
3. **3x Bengali Token-Fertility Divide & UTF-8 Decoding Safety:** Default OpenAI byte-BPE Whisper models consume `11.87–12.46` tokens/word (vs. `3.73–4.29` for Bengali-adapted tokenizers), truncating `50.0–65.5%` of chunks at `max_new_tokens=300`, while `no_repeat_ngram_size` severs multi-byte Bengali UTF-8 sequences (resolved via `repetition_penalty=1.15`, cutting `BanglaASR` CER by `14.67 pp`).

---

## 2. Repository Structure

```text
BLP-Research/
├── dataset/                  # Local-only private participant data (gitignored)
│   ├── raw_audio/            # Untouched original 48 kHz stereo WAV interviews (S01–S08)
│   ├── audio_16k_mono/       # Anti-aliased 16 kHz mono PCM-16 working copies
│   ├── transcripts/          # Untouched UTF-8 human transcriptions (S01–S08)
│   └── metadata/             # Anonymized speaker & district metadata
├── notebooks/
│   ├── 01_audio_exploratory_analysis.ipynb     # Phase 2 acoustic EDA notebook
│   ├── 02_colab_asr_inference.ipynb            # Phase 4 baseline Colab T4 GPU runner
│   ├── 03_phase5_model_evaluation.ipynb        # Phase 5 locked 8-model evaluation notebook
│   ├── 04_colab_upgraded_whisper_models.ipynb  # Phase 4B Bangla/regional Whisper runner
│   └── 05_colab_final_large_models.ipynb       # Phase 4C Large-v3/Turbo Colab runner
├── src/
│   ├── validate_dataset.py           # Phase 1: WAV-TXT pairing, hashes, acoustic & text checks
│   ├── preprocess_audio.py           # Phase 2: Phase-safe downmix & 48->16 kHz polyphase decimation
│   ├── exploratory_audio_analysis.py # Phase 2: VAD, SNR, clipping, stereo regimes & fig01-fig04
│   ├── build_eda_notebook.py         # Reproducible generator for notebook 01
│   ├── pause_chunker.py              # Phase 4: Deterministic 278-chunk pause-guided segmentation
│   ├── run_asr_inference.py          # Phase 4: Fault-tolerant multi-model ASR inference engine
│   ├── evaluation.py                 # Phase 5: Two-pass NFD->NFC normalizer & micro-WER/CER scorer
│   ├── build_evaluation_notebook.py  # Reproducible generator for notebook 03
│   ├── error_analysis.py             # Phase 6: Word/char edit-distance & insertion-burst profiler
│   ├── statistical_analysis.py       # Phase 7: Friedman, Kendall's W, exact Wilcoxon + Holm tests
│   ├── generate_paper_figures.py     # Phase 7: Publication figures fig05-fig08 (300-DPI PNG + PDF)
│   └── final_technical_audit.py      # Phase 11: 25-point mathematical, citation, layout & privacy audit
├── results/
│   ├── predictions/          # Local-only raw ASR transcript outputs (gitignored for privacy)
│   ├── metrics/              # Tracked aggregate non-PII CSV tables & statistical outputs
│   └── figures/              # Tracked 300-DPI PNG & vector PDF figures (fig01–fig08)
├── research/                 # Full methodological & phase reports (literature, RQs, audits, logs)
├── Paper/                    # Self-contained 6-page IEEE Conference Overleaf package (pdflatex)
│   ├── main.tex              # Official two-column IEEEtran manuscript (6 pages with references)
│   ├── references.bib        # 21 verified BibTeX citations
│   ├── figures/              # Bundled vector PDFs (fig05–fig08)
│   └── README.md             # 30-second Overleaf compilation instructions
├── requirements.txt          # Documented Python dependencies
└── README.md
```

---

## 3. Data Privacy & Research Ethics

Participants provided informed consent under the BLP data collection protocol. All voice recordings and complete transcriptions are treated strictly as **private participant data**:
- Raw audio (`dataset/raw_audio/`), resampled working audio (`dataset/audio_16k_mono/`), human transcripts (`dataset/transcripts/`), speaker metadata (`dataset/metadata/`), and raw model predictions (`results/predictions/`) are excluded from Git via `.gitignore` (verified automatically by `src/final_technical_audit.py`).
- Participants are identified solely by anonymized speaker codes (`S01`–`S08`), and qualitative error examples use brief, strictly de-identified phrases.

---

## 4. Reproducing the Pipeline Locally

```powershell
# 1. Create virtual environment (CPython 3.12+) and install dependencies
uv venv .venv
uv pip install -r requirements.txt

# 2. Phase 1 & 2: Validate dataset, create 16 kHz mono working copies, and run acoustic EDA
.venv\Scripts\python.exe src/validate_dataset.py
.venv\Scripts\python.exe src/preprocess_audio.py
.venv\Scripts\python.exe src/exploratory_audio_analysis.py

# 3. Phase 4: Generate deterministic 278-chunk pause-aligned manifest (GPU inference via notebooks 02, 04, 05)
.venv\Scripts\python.exe src/pause_chunker.py

# 4. Phase 5–7: Run locked 8-model evaluation, error diagnostics, non-parametric stats, and IEEE figures
.venv\Scripts\python.exe src/evaluation.py
.venv\Scripts\python.exe src/error_analysis.py
.venv\Scripts\python.exe src/statistical_analysis.py
.venv\Scripts\python.exe src/generate_paper_figures.py

# 5. Phase 11: Execute independent 25-check technical, numerical, citation & privacy audit
.venv\Scripts\python.exe src/final_technical_audit.py
```

---

## 5. Compiling the IEEE Conference Paper on Overleaf

The `Paper/` folder is completely self-contained and pre-verified to compile cleanly to **strictly 6 pages (including all 21 references)** with zero Overleaf warnings or column overflows:
1. Zip the contents of `Paper/` (`main.tex`, `references.bib`, and `figures/`).
2. Upload to Overleaf (**New Project → Upload Project**) with **Compiler = `pdfLaTeX`** and **Main document = `main.tex`**.
3. Click **Recompile**.
