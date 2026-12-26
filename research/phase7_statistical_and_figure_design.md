# Phase 7 — Statistical Analysis Protocol & Publication Figure Design Blueprint

**Project:** Evaluating Automatic Speech Recognition Models for Regional Bangla Speech  
**Designed by:** Research Methodology & Statistical Design Pass (Phase 7 Design)  
**Target Execution Script:** `src/statistical_analysis.py` & `src/generate_paper_figures.py` (to be implemented cleanly by `Gemini Helium (Medium)`).  

---

## 1. Statistical Assumptions & Validity Boundaries ($N = 8$ Speakers)

Our evaluation dataset consists of **$N = 8$ speakers (`S01`–`S08`)** evaluated under identical acoustic conditions across **$K = 8$ pretrained models** (`278` deterministic chunks, `8,093` words).

### Strict Statistical Rules
1. **Non-Parametric Repeated-Measures Only:** With $N = 8$ speakers, normality cannot be verified reliably for parametric repeated-measures ANOVA or paired $t$-tests. All inferential tests **must** be exact or rank-based non-parametric tests over matched speaker blocks (`S01`–`S08`).
2. **NO District-Level Significance Tests:** Six of seven districts have **$N = 1$ speaker** (only Narayanganj has $N = 2$: `S03`, `S04`). Performing ANOVA or Kruskal–Wallis across districts is **statistically invalid** and strictly prohibited. Regional comparisons will be reported **descriptively at the speaker level**, explicitly noting speaker–region confounding.
3. **Explicit Distinction Between Confirmatory Model Comparisons and Exploratory Covariate Correlations:**
   - **Confirmatory Inference:** Model-vs-model differences across the 8 matched speakers (Friedman omnibus test + pre-planned exact Wilcoxon signed-rank tests with Holm–Bonferroni correction).
   - **Exploratory / Descriptive Only:** Acoustic-covariate correlations (Spearman $\rho$ vs. SNR, RMS, WPM, speech ratio), because $N = 8$ has low power (two-sided $p < 0.05$ requires $|\rho| \ge 0.738$) and `S03`/`S04` exhibit a `-89 dBFS` digital noise-gating artifact.

---

## 2. Pre-Specified Statistical Test Suite (`src/statistical_analysis.py`)

### Test Suite A — Omnibus Model Ranking Test (Friedman Test)
- **Method:** `scipy.stats.friedmanchisquare` across all $K = 8$ models over $N = 8$ speaker blocks, computed separately for:
  1. Speaker-level **WER (%)**
  2. Speaker-level **CER (%)**
- **Also compute Kendall's Coefficient of Concordance ($W$):**
  $$W = \frac{\chi_F^2}{N (K - 1)}$$
  where $W \in [0, 1]$ measures inter-speaker agreement on model ranking (`W ≈ 1` confirms models rank almost identically across every speaker!).
- **Sensitivity Check:** Repeat the Friedman test excluding the zero-shot script-collapsed outlier `whisper_small` ($K = 7$ Bengali-producing models) to verify that global significance is NOT merely driven by `whisper_small = 100%`.

### Test Suite B — Four Pre-Planned Pairwise Exact Wilcoxon Signed-Rank Tests
At $N = 8$, the exact minimum two-sided Wilcoxon signed-rank $p$-value (when all 8/8 paired differences have the same sign) is $p_{\min} = 2 / 2^8 = \mathbf{0.0078125}$. Testing all $\binom{8}{2} = 28$ pairs would destroy power under multiplicity control; instead, we pre-specify **4 hypothesis-driven contrasts** directly tied to RQ2, applying **Holm–Bonferroni step-down correction** ($m = 4$ tests per metric, $\alpha = 0.05$; note $0.0078125 \times 4 = 0.03125 < 0.05$!):

| ID | Research Contrast | Model A vs. Model B | Tested Metrics |
| :---: | :--- | :--- | :--- |
| **C1** | General vs. Regional Bangla Whisper-Medium | `tugstugi_whisper_medium` vs. `tugstugi_regional_whisper_medium` | WER & CER |
| **C2** | Bangladeshi Domain Match (`0.8B`) vs. Large-v3 Scale (`1.55B`) | `tugstugi_whisper_medium` vs. `buzzasr_bengali` | WER & CER |
| **C3** | 400h Bengali Fine-Tuning Effect at `244M` Scale | `bangla_asr_whisper_small` vs. `whisper_small` | WER & CER |
| **C4** | Best Seq2Seq vs. Best CTC Paradigm | `tugstugi_whisper_medium` vs. `bangla_conformer` (WER) & vs. `wav2vec2_xlsr_bn` (CER) | WER & CER |

For each contrast report:
- Median paired difference ($\Delta_{\text{med}} = \text{median}(B_i - A_i)$) and IQR of paired differences,
- Win/loss sign count (`n_A_better / 8`),
- Exact two-sided Wilcoxon $p$-value (`scipy.stats.wilcoxon(x, y, method="exact")`),
- Holm–Bonferroni adjusted $p_{\text{adj}}$, and
- **Matched-pairs rank-biserial correlation ($r_{\text{rb}} \in [-1, 1]$)** as a non-parametric effect size.

### Test Suite C — Exploratory Acoustic-Covariate Spearman Correlations
- Compute `scipy.stats.spearmanr` across $N = 8$ speakers between acoustic features (`estimated_snr_db`, `rms_dbfs`, `overall_wpm`, `active_speech_wpm`, `speech_ratio_pct`, `duration_sec`) and model metrics (`wer_pct`, `cer_pct`, `word_len_ratio`) for:
  - `tugstugi_whisper_medium`, `tugstugi_regional_whisper_medium`, `buzzasr_bengali`, `bangla_conformer`, `wav2vec2_xlsr_bn`.
- Compute a **second sensitivity pass excluding noise-gated `S03` & `S04` ($N = 6$)** for `estimated_snr_db` so the `-89 dBFS` digital silence floor (`SNR ≈ 75 dB`) does not create a spurious correlation!
- **Explicit Reporting Requirement:** Label all Test Suite C results **"Exploratory Descriptive Associations (Unadjusted, $N = 8$)"** — never claim causal or confirmatory significance.

### Deliverables to Generate in `results/metrics/`
1. `statistical_friedman_results.csv`
2. `statistical_pairwise_wilcoxon.csv`
3. `statistical_exploratory_correlations.csv`
4. `research/phase7_statistical_report.md` (auto-summarizing exact computed test statistics, $p$-values, Holm adjustments, and honest interpretations).

---

## 3. IEEE Publication Figure Blueprint (`src/generate_paper_figures.py`)

All figures must be saved as **both 300-DPI `.png` (for Markdown/GitHub review) and vector `.pdf` (for crisp LaTeX `\includegraphics` in two-column `IEEEtran`)**, using serif typography, colorblind-safe palettes (Okabe–Ito / ColorBrewer), zero overlapping labels, and clean external/below-axis legends.

| Figure File Stem | IEEE Column Width | Visualization Specification | Key Takeaway Illustrated |
| :--- | :--- | :--- | :--- |
| **`fig05_model_wer_cer_and_sdi`** | Double-column (`figsize=(9.6, 4.4)`) | **2-panel horizontal bar figure:** `(a)` Grouped Corpus Micro-WER (%) & Micro-CER (%) across all **8 models** (sorted best → worst, exact numeric labels, `†` footnote marker on token-truncated default-BPE models); `(b)` Stacked horizontal error composition (**Substitutions / Deletions / Insertions %**) showing `bangla_conformer`'s `64.9%` deletion wall vs. `tugstugi_regional`'s `5.4%` deletions & `19.2%` insertions. | Answers **RQ1 & RQ2** in one visual glance. |
| **`fig06_speaker_model_heatmaps`** | Double-column (`figsize=(10.2, 4.5)`) | **2-panel annotated heatmap (`S01`–`S08` with District names × all `8` Models):** `(a)` Speaker WER (%), `(b)` Speaker CER (%). Bold star (`*`) or white outline marks the winning model per speaker row! | Answers **RQ3** — visually reveals `S01`/`S03` accuracy peaks, `S07` reference-omission spike, `S03`/`S04` `bangla_conformer` gating collapse, and `tugstugi_regional`'s 5/8 CER wins. |
| **`fig07_fertility_and_pareto`** | Double-column (`figsize=(9.5, 4.2)`) | **2-panel engineering figure:** `(a)` Grouped/dual-annotated bar chart of **Bengali Token Fertility (`avg tokens/word`) & Truncation Rate (`% chunks >= 295 tok`)** across the 6 Whisper models (`3.7–4.3` vs. `11.9–12.5` tok/word!); `(b)` **Speed–Accuracy Pareto Scatter** (`Corpus CER %` vs. `log10(Mean RTF)` on Tesla T4 across all 8 models with annotated Pareto frontier from `bangla_conformer` → `wav2vec2_xlsr_bn` → `tugstugi_whisper_medium`). | Highlights our **Token Fertility engineering discovery** and practical deployment trade-off. |
| **`fig08_error_profile_and_insertions`** | Double-column (`figsize=(9.6, 4.3)`) | **2-panel Phase 6 Error Analysis figure:** `(a)` 100%-stacked horizontal bar of **1-to-1 Substitution Closeness** (`1-char near-miss` / `close >=50% sim` / `distant <50%`) across the 7 Bengali-producing models; `(b)` Grouped speaker-wise **Long Insertion Burst Rate (`>=4`-word burst words)** across `tugstugi_medium`, `tugstugi_regional`, and `buzzasr_bengali` — clearly separating `S07` cross-model consensus (omitted speech) from `S05` `buzzasr` hallucination spike (`44` 3-gram repeats). | Answers **RQ4** quantitatively with visual clarity. |

---

## 4. Handoff Specification for Implementation (`Gemini Helium (Medium)`)

To follow our **Neon (Design) → Helium (Implement) → Carbon (Final Audit)** policy cleanly:
1. `Gemini Helium (Medium)` implements `src/statistical_analysis.py` (computing Test Suites A, B, C and saving the 3 CSVs + `research/phase7_statistical_report.md`).
2. `Gemini Helium (Medium)` implements `src/generate_paper_figures.py` (generating `fig05`–`fig08` in both 300-DPI `.png` and vector `.pdf` under `results/figures/`), visually inspects every PNG to guarantee zero overlapping text/legends, and pushes all non-PII outputs to GitHub.
3. Then we switch back to **`Gemini Neon (High)`** for **Phase 8 (Research Interpretation) & Phase 10 (Official Two-Column IEEE `IEEEtran` Conference Manuscript)**.
