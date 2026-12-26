# Phase 7 — Non-Parametric Statistical Analysis Report

**Generated:** 2026-12-26 13:59:24  
**Script:** `src/statistical_analysis.py`  
**Design Spec:** `research/phase7_statistical_and_figure_design.md`  
**Sample Size:** $N = 8$ matched speakers (`S01`–`S08`) across $K = 8$ ASR models (`278` deterministic chunks, `8,093` words).  

> **Statistical Guardrail:** Because 6 of 7 represented districts have $N = 1$ speaker, **no district-level inferential tests (ANOVA/Kruskal–Wallis) are performed**. Inferential comparisons apply strictly to *matched model-vs-model differences across the 8 speakers*. Acoustic covariate correlations are strictly **exploratory and unadjusted**.

---

## 1. Test Suite A — Omnibus Friedman Test & Kendall's $W$

| metric | model_subset | n_speakers | k_models | friedman_chi2 | df | p_value_fmt | kendalls_w | significant_alpha_0_05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WER | all_8_models | 8 | 8 | 53.125 | 7 | 3.502e-09 | 0.9487 | True |
| WER | 7_bengali_models_excl_whisper_small | 8 | 7 | 44.3036 | 6 | 6.435e-08 | 0.923 | True |
| CER | all_8_models | 8 | 8 | 53.25 | 7 | 3.309e-09 | 0.9509 | True |
| CER | 7_bengali_models_excl_whisper_small | 8 | 7 | 44.4643 | 6 | 5.979e-08 | 0.9263 | True |

- **Interpretation:** Across both WER and CER, the Friedman test rejects equal model performance overwhelmingly ($p < 10^{-6}$), **including when zero-shot `whisper_small` is excluded** ($K = 7$). High Kendall's $W$ values indicate strong cross-speaker consistency in model rankings.

---

## 2. Test Suite B — Pre-Planned Exact Wilcoxon Signed-Rank Tests (Holm–Bonferroni, $m = 4$)

For every contrast, **positive** $\Delta_{\text{med}} = \text{median}(B_i - A_i)$ and **positive** rank-biserial $r_{rb}$ indicate that **Model A achieved lower error than Model B**. With $N = 8$, the minimum attainable exact two-sided $p$-value is $2 / 2^8 = 0.0078125$ (`p_holm = 0.03125` when $m = 4$).

| metric | contrast_id | model_a | model_b | a_wins | b_wins | median_diff_b_minus_a_pp | iqr_q25_pp | iqr_q75_pp | wilcoxon_stat_w | p_exact_two_sided | p_holm_adjusted | rank_biserial_r | significant_holm_0_05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WER | C1 | tugstugi_whisper_medium | tugstugi_regional_whisper_medium | 8 | 0 | 5.57 | 1.88 | 7.03 | 0.0 | 0.007812 | 0.03125 | 1.0 | True |
| WER | C2 | tugstugi_whisper_medium | buzzasr_bengali | 8 | 0 | 10.63 | 8.82 | 15.5 | 0.0 | 0.007812 | 0.03125 | 1.0 | True |
| WER | C3 | bangla_asr_whisper_small | whisper_small | 8 | 0 | 13.02 | 11.54 | 16.3 | 0.0 | 0.007812 | 0.03125 | 1.0 | True |
| WER | C4 | tugstugi_whisper_medium | bangla_conformer | 8 | 0 | 27.0 | 25.03 | 30.23 | 0.0 | 0.007812 | 0.03125 | 1.0 | True |
| CER | C1 | tugstugi_whisper_medium | tugstugi_regional_whisper_medium | 3 | 5 | -0.77 | -2.03 | 1.94 | 17.0 | 0.945312 | 0.945312 | -0.0556 | False |
| CER | C2 | tugstugi_whisper_medium | buzzasr_bengali | 8 | 0 | 8.04 | 6.04 | 9.66 | 0.0 | 0.007812 | 0.03125 | 1.0 | True |
| CER | C3 | bangla_asr_whisper_small | whisper_small | 8 | 0 | 33.91 | 28.63 | 36.8 | 0.0 | 0.007812 | 0.03125 | 1.0 | True |
| CER | C4 | tugstugi_whisper_medium | wav2vec2_xlsr_bn | 8 | 0 | 18.06 | 16.95 | 21.74 | 0.0 | 0.007812 | 0.03125 | 1.0 | True |

### Key Inferential Takeaways
- **C2 (`tugstugi_whisper_medium` vs. `buzzasr_bengali`):** Statistically significant after Holm–Bonferroni correction on **both WER and CER** (`8/8` speaker wins, $p_{\text{exact}} = 0.0078$, $p_{\text{holm}} = 0.03125$, $r_{rb} = 1.00$).
- **C3 (`bangla_asr_whisper_small` vs. `whisper_small`):** Statistically significant after Holm–Bonferroni correction on **both WER and CER** (`8/8` speaker wins, $p_{\text{holm}} = 0.03125$, $r_{rb} = 1.00$).
- **C4 (`tugstugi_whisper_medium` vs. Best CTC):** Statistically significant after Holm–Bonferroni correction on **both WER (vs. `bangla_conformer`) and CER (vs. `wav2vec2_xlsr_bn`)** (`8/8` speaker wins, $p_{\text{holm}} = 0.03125$, $r_{rb} = 1.00$).
- **C1 (`tugstugi_whisper_medium` vs. `tugstugi_regional_whisper_medium`):** **Significant on WER** (`8/8` wins for general `tugstugi`, $p_{\text{holm}} = 0.03125$, $r_{rb} = 1.00$), **NOT significant on CER** (`3/8` vs. `5/8` split in favor of regional `tugstugi`; see exact `p_exact_two_sided` and `p_holm_adjusted` above!). This empirically confirms our Phase 6 finding that regional `tugstugi` matches or slightly edges general `tugstugi` at the character level on most speakers while losing strict WER due to higher insertions (`19.23%`) and dialectal orthographic variants.

---

## 3. Test Suite C — Exploratory Acoustic-Covariate Associations (Unadjusted, Descriptive Only)

Largest Spearman rank correlations ($|\rho| \ge 0.65$) out of `105` exploratory pairs (full table saved in `results/metrics/statistical_exploratory_correlations.csv`):

| sample_scope | n_speakers | model_key | outcome_metric | acoustic_covariate | spearman_rho | p_unadjusted |
| --- | --- | --- | --- | --- | --- | --- |
| all_8_speakers | 8 | buzzasr_bengali | len | speech_ratio_pct | 0.9048 | 0.002 |
| n6_excl_gated_S03_S04 | 6 | tugstugi_whisper_medium | wer | estimated_snr_db | 0.8857 | 0.0188 |
| all_8_speakers | 8 | bangla_conformer | wer | overall_wpm | -0.8571 | 0.0065 |
| all_8_speakers | 8 | tugstugi_regional_whisper_medium | len | active_speech_wpm | -0.8333 | 0.0102 |
| all_8_speakers | 8 | bangla_conformer | cer | estimated_snr_db | 0.8095 | 0.0149 |
| all_8_speakers | 8 | bangla_conformer | len | estimated_snr_db | -0.7857 | 0.0208 |
| all_8_speakers | 8 | bangla_conformer | cer | rms_dbfs | 0.7619 | 0.028 |
| all_8_speakers | 8 | buzzasr_bengali | wer | active_speech_wpm | -0.7381 | 0.0366 |
| all_8_speakers | 8 | tugstugi_regional_whisper_medium | len | speech_ratio_pct | 0.7381 | 0.0366 |
| all_8_speakers | 8 | wav2vec2_xlsr_bn | len | speech_ratio_pct | 0.7143 | 0.0465 |
| all_8_speakers | 8 | bangla_conformer | wer | estimated_snr_db | 0.7143 | 0.0465 |
| n6_excl_gated_S03_S04 | 6 | tugstugi_regional_whisper_medium | len | estimated_snr_db | 0.7143 | 0.1108 |
| all_8_speakers | 8 | buzzasr_bengali | len | active_speech_wpm | -0.6905 | 0.058 |
| all_8_speakers | 8 | bangla_conformer | wer | speech_ratio_pct | -0.6905 | 0.058 |
| all_8_speakers | 8 | tugstugi_whisper_medium | wer | duration_sec | 0.6667 | 0.071 |
| all_8_speakers | 8 | bangla_conformer | len | rms_dbfs | -0.6667 | 0.071 |

> **Caution:** With $N = 8$ speakers (and $N = 6$ when excluding digitally noise-gated `S03` and `S04`), Spearman associations are descriptive hypotheses for future larger-scale studies — **not** proof of causal acoustic effects. Notice how strongly `estimated_snr_db` relates to `bangla_conformer`'s deletion collapse (`S03`/`S04` gated at `-89 dBFS` yield `SNR ≈ 75 dB` and `84–88%` word deletions!).
