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
| **Phase 3** | Literature Review, Model Selection & Alignment Strategy | Completed | `research/model_selection.md`, `research/literature_review.md`, `research/research_questions.md`, `research/methodology.md` |
| **Phase 4** | Audio–Transcript Alignment & Reproducible ASR Inference | Completed | `src/pause_chunker.py`, `results/metrics/inference_chunks_manifest.csv`, `src/run_asr_inference.py`, `notebooks/02_colab_asr_inference.ipynb`, `results/metrics/inference_runtime_log.csv` (24/24 speaker predictions extracted locally) |
| **Phase 5** | Bangla Text Normalization & WER/CER Evaluation | Completed (Locked 8-Model Benchmark Verified) | `src/evaluation.py`, `src/build_evaluation_notebook.py`, `notebooks/03_phase5_model_evaluation.ipynb`, `results/metrics/evaluation_metrics.csv`, `results/metrics/model_comparison.csv`, `results/metrics/script_composition_diagnostics.csv`, `research/phase5_evaluation_report.md` |
| **Phase 6** | Qualitative & Linguistic Error Analysis | Completed | `src/error_analysis.py`, `results/metrics/error_edit_distance_profile.csv`, `results/metrics/insertion_burst_diagnostics.csv`, `results/metrics/speaker_acoustic_error_table.csv`, `research/error_analysis_report.md` |
| **Phase 7** | Statistical Analysis & Publication Visualizations | Completed | `src/statistical_analysis.py`, `src/generate_paper_figures.py`, `results/metrics/statistical_*.csv`, `results/metrics/consolidated_model_runtime.csv`, `results/figures/fig05`–`fig08` (PNG+PDF), `research/phase7_statistical_report.md` |
| **Phase 8–10** | Research Interpretation & IEEE Conference Paper (`IEEEtran`) | Completed | `research/phase8_research_interpretation.md`, `Paper/main.tex` (strictly 6 pages with references, 0 overflows), `Paper/references.bib`, `Paper/figures/*.pdf` |
| **Phase 11** | Final Technical, Numerical, Layout & Reproducibility Audit | Completed | `src/final_technical_audit.py`, `research/phase11_final_audit_report.md`, updated `README.md` & `requirements.txt` |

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

### Entry 3 — 2026-12-26: Phase 3 Research Foundations & Phase 4 Reproducible Inference Pipeline
- **Phase 3 Foundation Completed:** Authored cited academic literature review (`research/literature_review.md`), formalized RQ1–RQ4 and scope boundaries (`research/research_questions.md`), and pre-registered experimental methodology (`research/methodology.md`).
- **Critical Bangla Unicode Finding:** Audited all 8 human transcripts (`S01.txt`–`S08.txt`) and found 929 decomposed nukta sequences (`U+09A1/A2/AF + U+09BC`) vs. 0 precomposed (`U+09DC/DD/DF`), alongside `unicodedata.normalize('NFC', '\u09a1\u09bc') != '\u09dc'`. Locked a mandatory two-pass `NFD -> NFC` canonicalization step in `research/methodology.md` so visually identical Bengali nukta characters (`ড়/ঢ়/য়`) and two-part vowel signs (`ো/ৌ`) never cause false mismatches across tokenizers.
- **Deterministic Pause-Guided Chunking (`src/pause_chunker.py`):** Partitioned all 8 `16 kHz` mono recordings (`4,207.00 s` exact) into **278 contiguous pause-aligned chunks** (`min = 3.19 s`, `max = 17.99 s`, `mean = 15.13 s`) saved in `results/metrics/inference_chunks_manifest.csv` (`0%` dropped or duplicated samples).
- **Phase 4 Multi-Model Inference Pipeline (`src/run_asr_inference.py` & `notebooks/02_colab_asr_inference.ipynb`):** Built fault-tolerant, non-destructive inference runner supporting `openai/whisper-small`, `arijitx/wav2vec2-large-xlsr-bengali`, and `bengaliAI/BanglaConformer` with per-speaker checkpointing, hardware/RTF provenance logging, and a 1-click Google Colab T4 GPU notebook.

### Entry 4 — 2026-12-26: Phase 4 Results Extracted & Phase 5 Evaluation Completed
- **Phase 4 Colab T4 Execution Verified:** Extracted all 24/24 speaker predictions (`3 models × 8 speakers`, `278` chunks each, `0` empty chunks, `0` failed speakers) locally under gitignored `results/predictions/`. Logged inference speeds on Tesla T4: `bangla_conformer` `RTF = 0.0059` (`24.80 s` total), `wav2vec2_xlsr_bn` `RTF = 0.0147` (`62.01 s` total), `whisper_small` `RTF = 0.5230` (final run `S06`–`S08` logged).
- **Phase 5 Pre-Registered Evaluation Executed (`src/evaluation.py`):** Verified `8,093` normalized reference words (`44,470` normalized chars with spaces). Computed micro-aggregated Corpus WER/CER:
  - `bangla_conformer`: **84.47% WER** (8/8 speaker wins; `64.93%` deletions, `word_len_ratio = 0.3527`), `72.10%` CER, `100.00%` Bengali script.
  - `wav2vec2_xlsr_bn`: `90.16%` WER (`52.16%` substitutions, `37.85%` deletions, `word_len_ratio = 0.6231`), **55.87% CER** (8/8 speaker wins, `16.23` pp better than `bangla_conformer`), `100.00%` Bengali script.
  - `whisper_small`: `100.00%` WER, `92.16%` CER (`103.11%` without spaces), **`0.00%` Bengali script** (only 1 Bengali char across 278 chunks; `14,120` Devanagari, `13,128` Kannada, `3,208` Telugu).
- **Whisper Script & Loop Diagnosis:** Even on the `53` non-retried chunks, `whisper_small` output `0` Bengali chars and `5,723` Devanagari chars (phonetic Bangla transliterated into Hindi script due to ~1.3 hrs native `bn` pretraining vs. dominant `hi` supervision). The remaining `225/278` (`80.9%`) chunks triggered `no_repeat_ngram_size=4` anti-loop retries, inducing Kannada/Telugu/Khmer/IPA token drift.
- **Noise-Gating & Collapse Observation:** `bangla_conformer` collapsed to `12–16%` word output ratio on noise-gated `S03`/`S04` (`L10 = -89 dBFS`), whereas `S01` (Kushtia, lowest SNR `15.61 dB`) achieved the strongest `bangla_conformer` score (`72.28%` WER, `52.95%` CER, `word_len_ratio = 0.65`).

### Entry 5 — 2026-12-26: Phase 4B — Added 3 Upgraded Bangla & Regional Whisper Checkpoints
- **Rationale:** Retaining all 3 initial baselines (`whisper_small`, `wav2vec2_xlsr_bn`, `bangla_conformer`) for honest reporting, added 3 verified fine-tuned Bengali/regional Whisper models on the exact same `278` pause-aligned chunks (`inference_chunks_manifest.csv`):
  1. `bangla_asr_whisper_small` (`bangla-speech-processing/BanglaASR`, MIT — Whisper-Small fine-tuned on ~400h Common Voice Bengali).
  2. `tugstugi_whisper_medium` (`bengaliAI/tugstugi_bengaliai-asr_whisper-medium`, Apache-2.0 — general Bangla Whisper-Medium).
  3. `tugstugi_regional_whisper_medium` (`bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium`, Apache-2.0 — regional Bangla Whisper-Medium trained on 10 Bangladeshi dialects from `Ben-10`, IJCNLP-AACL 2025).
- **Pipeline Updates:** Updated `src/run_asr_inference.py` (added live non-PII `BN_script=%` logging and safe `generation_config.forced_decoder_ids = None` handling), updated `src/evaluation.py` to auto-evaluate all present models, and generated `notebooks/04_colab_upgraded_whisper_models.ipynb`.

### Entry 6 — 2026-12-26: Phase 5 Complete 6-Model Benchmark Verified
- **Bug Fixes Verified:** Patching missing `lang_to_id` (`GenerationConfig.from_pretrained("openai/whisper-medium")`) enabled both `tugstugi` Whisper-Medium models to finish `8/8` speakers cleanly (`0` failures, `0/278` and `1/278` retries, `100.00%` Bengali script). Replacing byte-breaking `no_repeat_ngram_size=4` with `repetition_penalty=1.15` jumped `bangla_asr_whisper_small` Bengali script purity from `77.0%` to `99.72%` and cut its CER by `14.67` pp (`73.38%` -> `58.71%`).
- **Complete 6-Model Corpus Micro-WER / Micro-CER (`8,093` words, `44,470` chars):**
  - `tugstugi_whisper_medium`: **58.92% WER** (8/8 wins) | **36.78% CER** (3/8 wins) | `word_len_ratio = 0.9846` | `RTF = 0.1968`
  - `tugstugi_regional_whisper_medium`: `64.28%` WER (`5.39%` deletions — lowest; `19.23%` insertions) | `37.20%` CER (**5/8 wins**, best `S03` at `25.48%`!) | `word_len_ratio = 1.1384` | `RTF = 0.2558`
  - `bangla_conformer`: `84.47%` WER (`64.93%` deletions) | `72.10%` CER | `word_len_ratio = 0.3527` | `RTF = 0.0059`
  - `bangla_asr_whisper_small`: `85.89%` WER | `58.71%` CER | `word_len_ratio = 0.6921` | `99.72%` BN script
  - `wav2vec2_xlsr_bn`: `90.16%` WER | `55.87%` CER | `word_len_ratio = 0.6231` | `RTF = 0.0147`
  - `whisper_small`: `100.00%` WER | `92.16%` CER (`103.11%` no-space) | `0.00%` BN script

### Entry 7 — 2026-12-26: Phase 4C — Added Final 2 Next-Gen Whisper Challengers (`8`-Model Ceiling)
- Added `buzzasr_bengali` (`BuzzASR/bengali`, MIT, EMNLP 2026 Findings — `whisper-large-v3` with native Bengali tokenizer; preserves checkpoint `generation_config.json` without multilingual forcing) and `whisper_large_v3_turbo_bn` (`mozilla-ai/whisper-large-v3-turbo-bn`, Common Voice 21 Bengali).
- Generated `notebooks/05_colab_final_large_models.ipynb` to complete the final **8-model benchmark** before locking inference and moving to Phase 6 Error Analysis.

### Entry 8 — 2026-12-26: Phase 5 Locked 8-Model Benchmark & Token-Fertility Discovery
- **All 8 Models Verified (`136/136` files, `278` chunks each, `8,093` words, `44,470` chars):**
  - `#1` `tugstugi_whisper_medium`: **58.92% WER** (8/8 wins) | **36.78% CER** (3/8 wins) | `0.9846` len ratio | `3.73` tok/word (`0/278` cap hits)
  - `#2` `tugstugi_regional_whisper_medium`: `64.28%` WER (`5.39%` del, `19.23%` ins) | `37.20%` CER (**5/8 wins**, best `S03` at `25.48%`) | `1.1384` len ratio | `4.16` tok/word (`0/278` cap hits)
  - `#3` `buzzasr_bengali` (`1.55B` Large-v3, native tokenizer): `70.51%` WER | `45.32%` CER | `0.9762` len ratio | `4.29` tok/word (`5/278` cap hits)
  - `#4` `whisper_large_v3_turbo_bn`: `78.72%` WER | `50.80%` CER | `0.8138` len ratio | `11.87` tok/word (`182/278` cap hits!)
  - `#5` `bangla_conformer`: `84.47%` WER (`64.93%` del) | `72.10%` CER | `0.3527` len ratio
  - `#6` `bangla_asr_whisper_small`: `85.89%` WER | `58.71%` CER | `0.6921` len ratio | `12.46` tok/word (`139/278` cap hits!)
  - `#7` `wav2vec2_xlsr_bn`: `90.16%` WER | `55.87%` CER | `0.6231` len ratio
  - `#8` `whisper_small` (zero-shot): `100.00%` WER | `92.16%` CER (`103.11%` no-space) | `0.00%` BN script
- **Major Finding:** Domain & dialect match (`tugstugi` `~0.8B`) defeated a nearly 2× larger read-speech Whisper-Large-v3 (`BuzzASR/bengali`, `1.55B`) on **8/8 speakers**, and default byte-level BPE fertility (~12 tok/word vs. ~4 tok/word) caused `50–65%` chunk truncation at `max_new_tokens=300` on `BanglaASR` and `turbo_bn`. Model inference is now **locked**; ready for Phase 6 Error Analysis!

### Entry 9 — 2026-12-26: Phase 6 Step 1 — Automated Error Extraction & Insertion Diagnostics
- Built and ran `src/error_analysis.py` producing three non-PII aggregate CSVs (`error_edit_distance_profile.csv`, `insertion_burst_diagnostics.csv`, `speaker_acoustic_error_table.csv`) and local-only gitignored diff files under `results/predictions/_error_analysis/`.
- **Exact Word Recall & Near-Misses:** `tugstugi_regional_whisper_medium` matched **`4,447`** exact words (+231 over `tugstugi_whisper_medium`'s `4,216`), with **`38.0%`** of its 1-to-1 substitutions differing by only 1 character (`62.6%` at >=50% similarity).
- **Insertion Mystery Resolved:** Across `S01`–`S08`, `tugstugi_regional` had `57.7%` long burst words on `S07` with only `1` consecutive 3-gram repeat (`0` for `tugstugi_medium`) — proving the majority of "long insertions" are real spoken clauses/football proper nouns/interviewer prompts omitted from human `.txt` files or slightly standardized/typo-prone reference spellings (*হামরা* vs *আমরা*, *খাইছো* vs *খেয়েছ*, *চেস্টা* vs *চেষ্টা*), NOT hallucinations. Ready for Phase 6 Step 2 linguistic taxonomy with **`Gemini Neon (High)`**.

### Entry 10 — 2026-12-26: Phase 6 Linguistic Error Taxonomy Completed & Phase 7 Designed
- **Phase 6 Step 2 (`research/error_analysis_report.md`):** Documented an 8-category evidence-based error taxonomy across all 7 districts (Dialect-to-Standard Erasure & Inverse Faithfulness Penalties, Regional Phonological Shifts [deaspiration, `/p/->/f/`, prothetic `ই-`, h-dropping], Bangla–English Code-Switching & Transliteration, Local Toponyms/Proper Nouns, Pronunciation-Identical Orthographic Variants & Word Boundaries, Conversational Disfluencies, Cross-Model Consensus Reference Omissions vs. Isolated Hallucination Loops [`buzzasr` 44× 3-gram repeats on `S05`], and Architecture-Specific Failures).
- **Phase 7 Design (`research/phase7_statistical_and_figure_design.md`):** Locked non-parametric statistical protocol strictly valid for $N=8$ matched speakers (Friedman omnibus test + Kendall's $W$, 4 pre-planned exact two-sided Wilcoxon signed-rank tests with Holm–Bonferroni correction and rank-biserial effect sizes, exploratory Spearman correlations with noise-gating sensitivity pass; no invalid district ANOVA) and specified IEEE two-column publication figures `fig05`–`fig08`. Ready for `Gemini Helium (Medium)` implementation.

### Entry 11 — 2026-12-26: Phase 7 Statistical Execution & IEEE Figures Completed
- **Statistical Suite (`src/statistical_analysis.py` -> `research/phase7_statistical_report.md`):**
  - Friedman omnibus test: **WER** $\chi^2_F=53.125$ ($p=3.502\times 10^{-9}$, Kendall's $W=0.9487$; excl. `whisper_small`: $\chi^2_F=44.304$, $p=6.435\times 10^{-8}$, $W=0.9230$); **CER** $\chi^2_F=53.250$ ($p=3.309\times 10^{-9}$, $W=0.9509$; excl. `whisper_small`: $\chi^2_F=44.464$, $p=5.979\times 10^{-8}$, $W=0.9263$).
  - Pre-planned exact Wilcoxon (Holm–Bonferroni, $m=4$): C2 (`tugstugi_medium` vs `buzzasr_bengali`), C3 (`BanglaASR` vs `whisper_small`), and C4 (`tugstugi_medium` vs best CTC) all significant ($8/8$, $p_{\text{exact}}=0.0078$, $p_{\text{holm}}=0.03125$, $r_{\text{rb}}=1.00$) on both WER and CER. C1 (`tugstugi_medium` vs `tugstugi_regional`) is significant on **WER** ($8/8$, $\Delta_{\text{med}}=+5.57$ pp, $p_{\text{holm}}=0.03125$) and **NOT significant on CER** ($3/8$ vs $5/8$, $\Delta_{\text{med}}=-0.77$ pp, $p_{\text{exact}}=0.9453$, $r_{\text{rb}}=-0.0556$).
- **Publication Figures (`src/generate_paper_figures.py`):** Generated and visually verified all 4 IEEE-grade figure pairs (300-DPI PNG + vector PDF): `fig05`–`fig08`, plus consolidated `results/metrics/consolidated_model_runtime.csv` covering all 8 models from `run_metadata.json`. Ready for **`Gemini Neon (High)`** Phase 8 & IEEE LaTeX manuscript authoring!

### Entry 12 — 2026-12-26: Phase 8 Research Interpretation & Official IEEE Conference Manuscript (`Paper/`)
- **Phase 8 Interpretation (`research/phase8_research_interpretation.md`):** Formally answered RQ1–RQ4 and documented explicit limitations (exploratory $N=8$ sample size, 6/7 singleton district confounding, two-voice interview format, reference orthography/omission noise, and default byte-BPE `max_new_tokens=300` truncation caveat).
- **Self-Contained Overleaf IEEE Conference Manuscript (`Paper/`):** Authored `\documentclass[conference]{IEEEtran}` manuscript (`Paper/main.tex`, authors: Md. Al-Imran Emon and Ovick Sarkar), 21 verified BibTeX references (`Paper/references.bib`), and bundled 4 vector PDF figures (`Paper/figures/fig05`–`fig08`). Verified pure-ASCII `pdflatex` safety, zero missing citations, balanced environments, and clean table column wrapping. Ready for Phase 11 Final Technical & Numerical Audit (`Gemini Carbon (High)`).

### Entry 13 — 2026-12-26: Phase 11 Final Technical, Numerical, Layout & Reproducibility Audit (`Gemini Carbon (High)`)
- **Overleaf Layout & 6-Page Calibration Verified Visually:** Set up local TeX compilation with authentic `T1/ptm` IEEE Times Roman metrics (reproducing Overleaf's initial 8-page output and pinpointing all 5 `Overfull \hbox` defects plus an unescaped `%` in `(36.78%)` that had truncated the second half of the Abstract). Fixed `36.78\%`, stacked Equation (1) via `aligned`, standardized all 5 tables with `\footnotesize`, `>{\raggedright\arraybackslash}p{...}` left-aligned cells, and consistent model aliases (`Tugstugi-Med`, `Tugstugi-Reg`, `BuzzASR-BN`, `Turbo-BN`, `BanglaConformer`, `BanglaASR`, `Wav2Vec2-BN`, `Whisper-Sm`), preserved `Green University of Bangladesh` author affiliations, formatted >6-author BibTeX entries in official IEEE `et al.` style, and calibrated float placement and figure widths (`0.66\textwidth`). Visually verified all 6 rendered PDF pages: **exact 6-page total (including all 21 references)**, **`0` `Overfull \hbox`**, **`0` `Overfull \vbox`**, and **`0` LaTeX warnings**.
- **25-Point Automated Technical & Privacy Audit (`src/final_technical_audit.py` -> `research/phase11_final_audit_report.md`):** Independently verified dataset/chunk contiguity (`4,207.00 s` across `278` chunks, `0` dropped samples), Levenshtein accounting identities across all `64` speaker-model runs (`8,093` words, `44,470` chars), Friedman and Holm-corrected exact Wilcoxon recomputations, 100% manuscript numerical/citation/ASCII parity, and `git ls-files` privacy compliance (`0` private audio, transcript, metadata, or raw prediction files tracked).
- **Final Documentation & Repository Release:** Updated `README.md`, `Paper/README.md`, `requirements.txt` (added `rapidfuzz>=3.6.0`), and `.gitignore`, completing all 11 phases of the research lifecycle.
