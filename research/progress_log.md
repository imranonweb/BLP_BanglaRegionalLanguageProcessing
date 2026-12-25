# Research Progress & Milestone Log

**Project:** Evaluating Automatic Speech Recognition Models for Regional Bangla Speech  
**Target Manuscript Venue Format:** Official Two-Column IEEE Conference LaTeX (`IEEEtran`)  

---

## Milestone Status Overview

| Phase | Milestone | Status | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Initial Workspace & Privacy Inspection | Completed | `.gitignore`, `README.md`, Git remote setup |
| **Phase 1** | Dataset Organization & Validation | Completed | `src/validate_dataset.py`, `results/metrics/dataset_validation_report.csv`, `research/dataset_validation_report.md` |
| **Phase 2** | Audio Exploratory Analysis & 16 kHz Mono Working Copies | Completed | `src/preprocess_audio.py`, `src/exploratory_audio_analysis.py`, `notebooks/01_audio_exploratory_analysis.ipynb`, `results/metrics/audio_eda_statistics.csv`, `results/figures/fig01`–`fig04`, `research/preprocessing_documentation.md` |
| **Phase 3** | Literature Review, Model Selection & Alignment Strategy | Completed (Model Selection Report) | `research/model_selection.md` |
| **Phase 4** | Audio–Transcript Alignment & Reproducible ASR Inference | Pending (After Phase 2 EDA) | Segment alignment pipeline + Colab/GPU inference runner |
| **Phase 5** | Bangla Text Normalization & WER/CER Evaluation | Pending | `src/evaluation.py`, `results/metrics/evaluation_metrics.csv` |
| **Phase 6** | Qualitative & Linguistic Error Analysis | Pending | Dialect, code-switching, and disfluency error taxonomy |
| **Phase 7** | Statistical Analysis & Publication Visualizations | Pending | `results/figures/` charts & statistical comparisons |
| **Phase 8–10** | Research Interpretation & IEEE Conference Paper (`IEEEtran`) | Pending | `Paper/main.tex`, `Paper/references.bib` |

---

## Chronological Research Log

### Entry 1 — 2026-12-26: Workspace Audit, Candidate Model Investigation & Metadata Correction
- **Workspace Audit:** Inspected 8 WAV recordings (`S01.wav`–`S08.wav`, 48 kHz, 2-channel stereo, 16-bit PCM; total 4,207.00 seconds = 70 min 7.0 s) and 8 UTF-8 `.txt` transcriptions across 7 districts (Kushtia, Rangpur, Narayanganj $\times 2$, Bhola, Khulna, Jhenaidah, Chandpur).
- **Discourse Discovery:** Verified that every `.txt` file contains spontaneous multi-turn dialogue including both interviewer prompts and regional participant responses without timestamps or speaker tags.
- **Metadata Correction:** Updated `S07` duration in `dataset/metadata/metadata - Sheet1.csv` from `10m 0s` to the actual WAV duration `10m 58s` (`657.56 s`).
- **Model Selection & Alignment Design:** Completed cited technical investigation of `openai/whisper-small`, `bengaliAI/BanglaConformer`, and `arijitx/wav2vec2-large-xlsr-bengali` in `research/model_selection.md`, establishing CTC-Segmentation / forced alignment + interviewer-turn separation and speaker-independent evaluation protocols.
- **Data Privacy & Reproducibility:** Configured `.gitignore` to prevent private participant audio, transcripts, and metadata from being uploaded to GitHub (`https://github.com/imranonweb/BLP_BanglaRegionalLanguageProcessing.git`), created isolated `.venv`, and implemented `src/validate_dataset.py` and `src/preprocess_audio.py`.
- **Phase 1 Validation Executed:** Verified 100% pairing across `S01`–`S08` (total duration `4,207.00 s` = `70.12 min`; `8,093` words; mean speaking rate `115.5 WPM`; `0.0%` digital clipping; 8 unique audio & transcript SHA-256 hashes; max pairwise vocabulary Jaccard similarity `0.181` between `S03` and `S04`). Discovered two stereo recording modes: identical dual-mono (`r = 1.000`) on `S03`, `S04`, `S08`, and distinct stereo channels (`r = 0.145`–`0.722`) on `S01`, `S02`, `S05`, `S06`, `S07`.
- **16 kHz Mono Working Copies Generated:** Safely downmixed and polyphase-resampled all 8 recordings to `dataset/audio_16k_mono/S01.wav`–`S08.wav` (`16,000 Hz`, 1-channel `PCM_16`, exact duration match, logged in `results/metrics/preprocessing_16k_mono_log.csv`) while keeping `dataset/raw_audio/` untouched.

### Entry 2 — 2026-12-26: Phase 2 Audio Exploratory Analysis & Sample Paper Cleanup
- **Acoustic EDA Executed (`src/exploratory_audio_analysis.py`):** Analyzed all 8 speakers (`results/metrics/audio_eda_statistics.csv`). Corpus comprises `3,215.59 s` (`53.59 min`, `76.4%`) active speech and `991.41 s` (`16.52 min`, `23.6%`) pauses (`>=350 ms`). Verified `0.0%` hard/near clipping, negligible DC offset (`<= 5.3e-5`), and `<= 0.04%` sub-80 Hz hum.
- **Noise & Stereo Regimes Identified:** Discovered digital noise gating during pauses on `S03` and `S04` (`L10 ~ -89 dBFS`), clean quiet indoor tone on `S02` and `S07` (`SNR ~ 32–34 dB`), and moderate ambient background noise on `S01` (`SNR ~ 15.6 dB`), `S05`, `S06`, and `S08`. Windowed `0.5 s` stereo `L - R` analysis (`SD = 1.20–2.27 dB`) confirmed single stereo microphone capture rather than per-speaker isolated lavaliers, validating `(L + R) / 2` downmixing and motivating transcript-based speaker-turn alignment.
- **Deliverables & Cleanup:** Generated 300-DPI PNG + vector PDF IEEE figures (`fig01`–`fig04`), populated `notebooks/01_audio_exploratory_analysis.ipynb`, documented signal lineage in `research/preprocessing_documentation.md`, and removed the unused `Paper/Sample_IEEE_Paper.pdf` per project decision to use official two-column IEEE `IEEEtran` LaTeX.
