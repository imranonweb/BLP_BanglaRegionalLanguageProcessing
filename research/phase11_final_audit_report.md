# Phase 11: Final Technical, Numerical, Layout, and Reproducibility Audit Report

**Project:** Evaluating Pretrained Automatic Speech Recognition Models on Spontaneous Regional Bangla Speech  
**Authors:** Md. Al-Imran Emon and Ovick Sarkar (*Department of Computer Science and Engineering, Green University of Bangladesh, Dhaka, Bangladesh*)  
**Audit Execution Script:** `src/final_technical_audit.py`  
**Audit Model Tier:** `Gemini Carbon (High)`  
**Audit Verdict:** **PASS (25/25 Automated Invariants Verified; 6-Page IEEE PDF Visually Inspected with 0 Overfull Boxes)**

---

## 1. Overleaf IEEE Manuscript Layout & Compilation Audit (`Paper/`)

### 1.1 Root Causes Identified in Initial 8-Page Draft
Compiling the initial `Paper/main.tex` draft against official `IEEEtran.cls` (`\documentclass[conference]{IEEEtran}`, Times Roman `T1/ptm` font metrics matching Overleaf `texlive-full:2026.1` `pdflatex`) reproduced the exact 8-page count and exposed six concrete defects:
1. **Unescaped `%` Comment Truncation in Abstract (Line 37):** Writing `(36.78%)` instead of `(36.78\%)` on a single unwrapped paragraph line commented out the entire second half of the Abstract on Overleaf and local TeX engines.
2. **Equation (1) Single-Column Overflow (`+73.86 pt`):** Placing both $\text{WER}_{\text{corpus}}$ and $\text{CER}_{\text{corpus}}$ fraction summations side-by-side on one line exceeded the `252.0 pt` (`3.5 in`) IEEE column width by `73.86 pt`, colliding with equation number `(1)` and bleeding off the right margin.
3. **Single-Column & Double-Column Table Overflows (Tables I–IV):** Tables I–V lacked IEEE-standard `\footnotesize` (rendering in 10pt instead of 8pt), and long unbroken monospace keys (e.g., `\texttt{tugstugi\_regional\_whisper\_medium}`) caused severe column overflows:
   - Table I (`tab:dataset`): `+8.20 pt` over `\columnwidth`.
   - Table II (`tab:models`): `+156.30 pt` (`2.17 in`) across the center gutter onto right-column text.
   - Table III (`tab:main_results`): `+66.94 pt` over `\textwidth` (plus a 12-column spec on an 11-column header).
   - Table IV (`tab:stats`): `+52.18 pt` across the center gutter onto right-column text.
4. **Table V Narrow-Column Justification Gaps:** Justified `p{...}` cells without `>{\raggedright\arraybackslash}` produced severe `Underfull \hbox (badness 10000)` inter-word gaps on Romanized Bangla arrow pairs.
5. **Inline Monospace Wrapping Gaps:** 16 unbroken `\texttt{>=26 chars}` technical strings inhibited hyphenation in narrow `252 pt` columns.
6. **Float Backlog & 8-Page Spillover:** Late declaration of four wide `figure*` (`0.95–0.96\textwidth`) and two `table*` environments queued double-column floats onto Pages 6–7 and pushed References onto Page 8.

### 1.2 Surgical Fixes Applied & Verified
- **Abstract Fix & Regression Guard:** Escaped `36.78\%` so 100% of the Abstract renders cleanly on Page 1, and added an automated unescaped-`%` scanner to `src/final_technical_audit.py`.
- **Equation (1) Stacked `aligned` Layout:** Reformatted Equation (1) using `\begin{aligned} ... \\ ... \end{aligned}` inside `\begin{equation}`, centering cleanly within `~145 pt` (`0.0 pt` overflow).
- **IEEE Table Standardization (`\footnotesize` + Consistent Display Aliases):**
  - Enforced `\footnotesize` across all 5 tables and replaced trailing `\\[2pt]` caption/footnote hacks with left-aligned `\par\vspace{2pt}{\raggedright\scriptsize ...\par}` notes.
  - Standardized model names across Tables II–V, prose, and Figures 1–4 (`Tugstugi-Med`, `Tugstugi-Reg`, `BuzzASR-BN`, `Turbo-BN`, `BanglaConformer`, `BanglaASR`, `Wav2Vec2-BN`, `Whisper-Sm`), retaining exact citations and license disclosures in Table II.
  - Applied `\usepackage{array}` with `>{\raggedright\arraybackslash}p{...}` to Table V and `\allowbreak` inside technical parameter names (`\texttt{no\_repeat\_\allowbreak ngram\_size}`, `\texttt{max\_\allowbreak new\_\allowbreak tokens=\allowbreak 300}`).
- **Exact 6-Page Calibration (Including All 21 References):**
  - Scaled double-column vector PDFs (`fig05`–`fig08`) to `0.66\textwidth` (`4.73 in` wide, preserving complete visual clarity), moved float declarations sequentially across Sections III–VI, tuned standard float glue (`\textfloatsep`, `\dbltextfloatsep`), formatted >6-author BibTeX entries (`rakib2023oodspeech`, `dipto2025ben10`, `pratap2024mms`, `gulati2020conformer`, `javed2022indicwav2vec`, `bhattacharjee2022banglabert`, `hu2022lora`) with official IEEE `et al.` (`and others`), and tightened redundant paragraph tails without omitting a single experimental number, statistical contrast, citation, or limitation.
- **Compiled TeX Log & Visual Page Verification:**
  - **Compiled Page Count:** **`6` pages exact** (Pages 1–6, ending cleanly at ~88% down both columns of Page 6 with a ~1.1-inch safety buffer against TeX Live version drift).
  - **`Overfull \hbox`:** **`0`**
  - **`Overfull \vbox`:** **`0`**
  - **LaTeX / BibTeX Warnings:** **`0`** undefined references or missing citations (`21` cited == `21` defined; `0` non-ASCII bytes across `Paper/main.tex` and `Paper/references.bib`).

---

## 2. Dataset, Preprocessing & Chunking Invariants

Verified programmatically via `src/final_technical_audit.py`:
- **Speaker Count & Pairing:** 8/8 validated WAV–TXT pairs (`S01`–`S08`) across 7 Bangladeshi districts (Kushtia, Rangpur, Narayanganj $\times 2$, Bhola, Khulna, Jhenaidah, Chandpur).
- **Duration Conservation:** Raw 48 kHz stereo duration $= 4,207.00\text{ s}$ (`70.12 min`); 16 kHz mono working copies $= 4,207.00\text{ s}$; sum of all 278 pause-aligned chunks $= 4,207.00\text{ s}$.
- **Sample-Level Contiguity:** Across every speaker `S01`–`S08`, chunk 0 begins at sample `0`, `start_sample[k] == end_sample[k-1]` for all consecutive chunks, `max(duration_sec) = 17.99 s <= 18.00 s`, and `0` audio samples were dropped or duplicated.

---

## 3. Evaluation Accounting & Numerical Parity (64 Model-Speaker Runs)

Across all `8 models × 8 speakers = 64` rows in `results/metrics/evaluation_metrics.csv` and `8` rows in `results/metrics/model_comparison.csv`:
- **Reference Consistency:** Every model is evaluated against the exact same **`8,093`** normalized reference words and **`44,470`** normalized reference characters (with single inter-word spaces) under the pre-registered six-step Bangla `NFD -> NFC` normalizer.
- **Levenshtein Identities:** $N_{\text{ref}} = H + S + D$ and $N_{\text{hyp}} = H + S + I$ hold exactly on `64/64` rows.
- **Micro-Aggregation Parity (`Paper/main.tex` vs. `model_comparison.csv`):**

| Rank | Manuscript Alias | Internal `model_key` | CSV WER (%) | Paper WER (%) | CSV CER (%) | Paper CER (%) | Audit |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `Tugstugi-Med` | `tugstugi_whisper_medium` | 58.92 | 58.92 | 36.78 | 36.78 | PASS |
| 2 | `Tugstugi-Reg` | `tugstugi_regional_whisper_medium` | 64.28 | 64.28 | 37.20 | 37.20 | PASS |
| 3 | `BuzzASR-BN` | `buzzasr_bengali` | 70.51 | 70.51 | 45.32 | 45.32 | PASS |
| 4 | `Turbo-BN` | `whisper_large_v3_turbo_bn` | 78.72 | 78.72 | 50.80 | 50.80 | PASS |
| 5 | `BanglaConformer` | `bangla_conformer` | 84.47 | 84.47 | 72.10 | 72.10 | PASS |
| 6 | `BanglaASR` | `bangla_asr_whisper_small` | 85.89 | 85.89 | 58.71 | 58.71 | PASS |
| 7 | `Wav2Vec2-BN` | `wav2vec2_xlsr_bn` | 90.16 | 90.16 | 55.87 | 55.87 | PASS |
| 8 | `Whisper-Sm` | `whisper_small` | 100.00 | 100.00 | 92.16 | 92.16 | PASS |

---

## 4. Non-Parametric Statistical Recomputation ($N = 8$ Matched Speakers)

Independently recomputed using `scipy.stats`:
- **Friedman Omnibus WER ($K=8$):** $\chi_F^2 = 53.1250, df = 7, p = 3.502\times 10^{-9}, W = 0.9487$ ($K=7$ excl. `Whisper-Sm`: $\chi_F^2 = 44.3036, df = 6, p = 6.435\times 10^{-8}, W = 0.9230$). Matches Table IV(a) exactly.
- **Friedman Omnibus CER ($K=8$):** $\chi_F^2 = 53.2500, df = 7, p = 3.309\times 10^{-9}, W = 0.9509$ ($K=7$ excl. `Whisper-Sm`: $\chi_F^2 = 44.4643, df = 6, p = 5.979\times 10^{-8}, W = 0.9263$). Matches Table IV(a) exactly.
- **Exact Two-Sided Wilcoxon Contrasts (Holm–Bonferroni $m = 4$):**
  - C1 (`Tugstugi-Med` vs. `Tugstugi-Reg`): WER `8/0` wins ($\Delta_{\text{med}} = +5.57\text{ pp}, p_{\text{holm}} = 0.03125, r_{\text{rb}} = 1.00$); CER `3/5` wins ($\Delta_{\text{med}} = -0.77\text{ pp}, p_{\text{exact}} = 0.945312, p_{\text{holm}} = 0.945312, r_{\text{rb}} = -0.0556$).
  - C2 (`Tugstugi-Med` vs. `BuzzASR-BN`), C3 (`BanglaASR` vs. `Whisper-Sm`), and C4 (`Tugstugi-Med` vs. best CTC): all `8/0` wins ($p_{\text{exact}} = 0.0078125, p_{\text{holm}} = 0.03125, r_{\text{rb}} = 1.00$). Matches Table IV(b) exactly.

---

## 5. Ethics, Participant Privacy & Repository Reproducibility Audit

- **Git Tracked-File Privacy Scan (`git ls-files`):** `0` audio files (`.wav`), `0` human transcript files (`dataset/transcripts/`), `0` raw metadata files (`dataset/metadata/`), `0` raw ASR prediction files (`results/predictions/`), and `0` model weight binaries are tracked in Git.
- **De-Identification:** All examples in `Paper/main.tex` (Table V) and `research/*.md` use strictly de-identified short linguistic phrases and speaker codes (`S01`–`S08`), with zero personally identifying participant data.
- **End-to-End Pipeline Reproducibility:** All dependencies are pinned with minimum versions in `requirements.txt` (`numpy`, `pandas`, `scipy`, `soundfile`, `librosa`, `matplotlib`, `seaborn`, `jiwer`, `rapidfuzz`), all pipeline stages (`Phase 1` through `Phase 11`) are documented in `README.md`, and `Paper/` is ready for immediate 1-click upload and `pdfLaTeX` compilation on Overleaf.
