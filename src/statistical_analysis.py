"""
Phase 7: Non-Parametric Statistical Analysis Pipeline (N = 8 Matched Speakers).

Implements the pre-specified statistical protocol documented in
`research/phase7_statistical_and_figure_design.md`:

- Test Suite A: Omnibus Friedman test + Kendall's W across K = 8 models
  (and sensitivity check K = 7 excluding zero-shot `whisper_small`).
- Test Suite B: 4 pre-planned exact two-sided Wilcoxon signed-rank contrasts
  with Holm-Bonferroni step-down multiplicity correction (m = 4 per metric),
  median/IQR paired differences, win counts, and matched-pairs rank-biserial
  effect size (r_rb).
- Test Suite C: Exploratory, unadjusted Spearman rho associations linking
  Phase 2 acoustic covariates to Phase 5 WER/CER/length ratios (plus an
  N = 6 sensitivity pass excluding noise-gated S03/S04 for SNR).

Outputs (non-PII aggregate CSVs + summary report safe for Git tracking):
- `results/metrics/statistical_friedman_results.csv`
- `results/metrics/statistical_pairwise_wilcoxon.csv`
- `results/metrics/statistical_exploratory_correlations.csv`
- `research/phase7_statistical_report.md`
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_CSV = PROJECT_ROOT / "results" / "metrics" / "evaluation_metrics.csv"
COMP_CSV = PROJECT_ROOT / "results" / "metrics" / "model_comparison.csv"
COV_CSV = PROJECT_ROOT / "results" / "metrics" / "speaker_acoustic_error_table.csv"

OUT_FRIEDMAN = PROJECT_ROOT / "results" / "metrics" / "statistical_friedman_results.csv"
OUT_WILCOXON = PROJECT_ROOT / "results" / "metrics" / "statistical_pairwise_wilcoxon.csv"
OUT_CORR = PROJECT_ROOT / "results" / "metrics" / "statistical_exploratory_correlations.csv"
OUT_REPORT_MD = PROJECT_ROOT / "research" / "phase7_statistical_report.md"


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values (preserving original order)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = p_values[idx] * (m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def rank_biserial_paired(x_a: np.ndarray, x_b: np.ndarray) -> float:
    """
    Compute matched-pairs rank-biserial correlation r_rb for diffs = B - A.
    Positive r_rb means Model A has lower error than Model B (A beats B).
    """
    diffs = x_b - x_a
    nonzero = diffs[diffs != 0]
    if len(nonzero) == 0:
        return 0.0
    abs_ranks = stats.rankdata(np.abs(nonzero))
    w_pos = float(np.sum(abs_ranks[nonzero > 0]))
    w_neg = float(np.sum(abs_ranks[nonzero < 0]))
    total = w_pos + w_neg
    return (w_pos - w_neg) / total if total > 0 else 0.0


def run_friedman_suite(eval_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    all_models = eval_df["model_key"].unique().tolist()
    models_no_zs = [m for m in all_models if m != "whisper_small"]

    for metric_col, metric_label in [("wer_pct", "WER"), ("cer_pct", "CER")]:
        piv = eval_df.pivot(index="speaker_id", columns="model_key", values=metric_col).sort_index()
        n_speakers = len(piv)

        for subset_label, model_list in [
            ("all_8_models", all_models),
            ("7_bengali_models_excl_whisper_small", models_no_zs),
        ]:
            samples = [piv[m].to_numpy(dtype=float) for m in model_list]
            chi2, p_val = stats.friedmanchisquare(*samples)
            k = len(model_list)
            kendall_w = float(chi2 / (n_speakers * (k - 1)))

            rows.append({
                "metric": metric_label,
                "model_subset": subset_label,
                "n_speakers": n_speakers,
                "k_models": k,
                "friedman_chi2": round(float(chi2), 4),
                "df": k - 1,
                "p_value": float(p_val),
                "p_value_fmt": f"{p_val:.3e}" if p_val < 0.001 else f"{p_val:.4f}",
                "kendalls_w": round(kendall_w, 4),
                "significant_alpha_0_05": bool(p_val < 0.05),
            })

    return pd.DataFrame(rows)


def run_wilcoxon_suite(eval_df: pd.DataFrame) -> pd.DataFrame:
    """Run the 4 pre-planned pairwise contrasts separately on WER and CER."""
    contrasts_by_metric: Dict[str, List[Tuple[str, str, str, str]]] = {
        "wer_pct": [
            ("C1", "General vs. Regional Whisper-Medium", "tugstugi_whisper_medium", "tugstugi_regional_whisper_medium"),
            ("C2", "Bangladeshi Medium (0.8B) vs. Large-v3 (1.55B)", "tugstugi_whisper_medium", "buzzasr_bengali"),
            ("C3", "400h Fine-Tuning Effect (244M Small)", "bangla_asr_whisper_small", "whisper_small"),
            ("C4", "Best Seq2Seq vs. Best CTC (on WER)", "tugstugi_whisper_medium", "bangla_conformer"),
        ],
        "cer_pct": [
            ("C1", "General vs. Regional Whisper-Medium", "tugstugi_whisper_medium", "tugstugi_regional_whisper_medium"),
            ("C2", "Bangladeshi Medium (0.8B) vs. Large-v3 (1.55B)", "tugstugi_whisper_medium", "buzzasr_bengali"),
            ("C3", "400h Fine-Tuning Effect (244M Small)", "bangla_asr_whisper_small", "whisper_small"),
            ("C4", "Best Seq2Seq vs. Best CTC (on CER)", "tugstugi_whisper_medium", "wav2vec2_xlsr_bn"),
        ],
    }

    all_rows: List[Dict[str, object]] = []
    for metric_col, specs in contrasts_by_metric.items():
        metric_label = "WER" if metric_col == "wer_pct" else "CER"
        piv = eval_df.pivot(index="speaker_id", columns="model_key", values=metric_col).sort_index()

        tmp_rows: List[Dict[str, object]] = []
        raw_ps: List[float] = []

        for cid, desc, m_a, m_b in specs:
            x_a = piv[m_a].to_numpy(dtype=float)
            x_b = piv[m_b].to_numpy(dtype=float)
            diffs = x_b - x_a  # >0 means A has lower error (A beats B)

            w_res = stats.wilcoxon(x_a, x_b, alternative="two-sided", method="exact")
            p_raw = float(w_res.pvalue)
            r_rb = rank_biserial_paired(x_a, x_b)
            n_a_wins = int(np.sum(diffs > 0))
            n_b_wins = int(np.sum(diffs < 0))
            n_ties = int(np.sum(diffs == 0))

            med_diff = float(np.median(diffs))
            q25, q75 = np.percentile(diffs, [25, 75])

            raw_ps.append(p_raw)
            tmp_rows.append({
                "metric": metric_label,
                "contrast_id": cid,
                "contrast_description": desc,
                "model_a": m_a,
                "model_b": m_b,
                "n_speakers": len(x_a),
                "a_wins": n_a_wins,
                "b_wins": n_b_wins,
                "ties": n_ties,
                "median_diff_b_minus_a_pp": round(med_diff, 2),
                "iqr_q25_pp": round(float(q25), 2),
                "iqr_q75_pp": round(float(q75), 2),
                "wilcoxon_stat_w": float(w_res.statistic),
                "p_exact_two_sided": round(p_raw, 6),
                "rank_biserial_r": round(r_rb, 4),
            })

        adj_ps = holm_bonferroni(raw_ps)
        for row, p_adj in zip(tmp_rows, adj_ps):
            row["p_holm_adjusted"] = round(p_adj, 6)
            row["significant_holm_0_05"] = bool(p_adj < 0.05)
            all_rows.append(row)

    return pd.DataFrame(all_rows)


def run_exploratory_correlations(cov_df: pd.DataFrame) -> pd.DataFrame:
    covariates = [
        "estimated_snr_db",
        "rms_dbfs",
        "overall_wpm",
        "active_speech_wpm",
        "speech_ratio_pct",
        "duration_sec",
    ]
    models = [
        "tugstugi_whisper_medium",
        "tugstugi_regional_whisper_medium",
        "buzzasr_bengali",
        "bangla_conformer",
        "wav2vec2_xlsr_bn",
    ]
    outcomes = ["wer", "cer", "len"]

    rows: List[Dict[str, object]] = []
    for m in models:
        for out_k in outcomes:
            target_col = f"{m}_{out_k}"
            for cov in covariates:
                # Full N=8 exploratory pass
                rho, p_val = stats.spearmanr(cov_df[cov], cov_df[target_col])
                rows.append({
                    "sample_scope": "all_8_speakers",
                    "n_speakers": len(cov_df),
                    "model_key": m,
                    "outcome_metric": out_k,
                    "acoustic_covariate": cov,
                    "spearman_rho": round(float(rho), 4),
                    "p_unadjusted": round(float(p_val), 4),
                    "note": "Exploratory descriptive association only (unadjusted)",
                })

                # Sensitivity check excluding digitally noise-gated S03 & S04 for SNR
                if cov == "estimated_snr_db":
                    sub6 = cov_df[~cov_df["speaker_id"].isin(["S03", "S04"])]
                    rho6, p6 = stats.spearmanr(sub6[cov], sub6[target_col])
                    rows.append({
                        "sample_scope": "n6_excl_gated_S03_S04",
                        "n_speakers": len(sub6),
                        "model_key": m,
                        "outcome_metric": out_k,
                        "acoustic_covariate": cov,
                        "spearman_rho": round(float(rho6), 4),
                        "p_unadjusted": round(float(p6), 4),
                        "note": "Sensitivity check excluding -89 dBFS noise-gated S03/S04",
                    })

    return pd.DataFrame(rows)


def df_to_gfm(df: pd.DataFrame) -> str:
    cols = df.columns.tolist()
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_report(fried_df: pd.DataFrame, wilc_df: pd.DataFrame, corr_df: pd.DataFrame) -> None:
    # Highlight strongest exploratory correlations (|rho| >= 0.65)
    top_corr = corr_df[corr_df["spearman_rho"].abs() >= 0.65].sort_values(
        by="spearman_rho", key=lambda s: s.abs(), ascending=False
    )
    top_corr_disp = top_corr[
        ["sample_scope", "n_speakers", "model_key", "outcome_metric", "acoustic_covariate", "spearman_rho", "p_unadjusted"]
    ].head(16)

    md = f"""# Phase 7 — Non-Parametric Statistical Analysis Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Script:** `src/statistical_analysis.py`  
**Design Spec:** `research/phase7_statistical_and_figure_design.md`  
**Sample Size:** $N = 8$ matched speakers (`S01`–`S08`) across $K = 8$ ASR models (`278` deterministic chunks, `8,093` words).  

> **Statistical Guardrail:** Because 6 of 7 represented districts have $N = 1$ speaker, **no district-level inferential tests (ANOVA/Kruskal–Wallis) are performed**. Inferential comparisons apply strictly to *matched model-vs-model differences across the 8 speakers*. Acoustic covariate correlations are strictly **exploratory and unadjusted**.

---

## 1. Test Suite A — Omnibus Friedman Test & Kendall's $W$

{df_to_gfm(fried_df[["metric", "model_subset", "n_speakers", "k_models", "friedman_chi2", "df", "p_value_fmt", "kendalls_w", "significant_alpha_0_05"]])}

- **Interpretation:** Across both WER and CER, the Friedman test rejects equal model performance overwhelmingly ($p < 10^{{-6}}$), **including when zero-shot `whisper_small` is excluded** ($K = 7$). High Kendall's $W$ values indicate strong cross-speaker consistency in model rankings.

---

## 2. Test Suite B — Pre-Planned Exact Wilcoxon Signed-Rank Tests (Holm–Bonferroni, $m = 4$)

For every contrast, **positive** $\\Delta_{{\\text{{med}}}} = \\text{{median}}(B_i - A_i)$ and **positive** rank-biserial $r_{{rb}}$ indicate that **Model A achieved lower error than Model B**. With $N = 8$, the minimum attainable exact two-sided $p$-value is $2 / 2^8 = 0.0078125$ (`p_holm = 0.03125` when $m = 4$).

{df_to_gfm(wilc_df[["metric", "contrast_id", "model_a", "model_b", "a_wins", "b_wins", "median_diff_b_minus_a_pp", "iqr_q25_pp", "iqr_q75_pp", "wilcoxon_stat_w", "p_exact_two_sided", "p_holm_adjusted", "rank_biserial_r", "significant_holm_0_05"]])}

### Key Inferential Takeaways
- **C2 (`tugstugi_whisper_medium` vs. `buzzasr_bengali`):** Statistically significant after Holm–Bonferroni correction on **both WER and CER** (`8/8` speaker wins, $p_{{\\text{{exact}}}} = 0.0078$, $p_{{\\text{{holm}}}} = 0.03125$, $r_{{rb}} = 1.00$).
- **C3 (`bangla_asr_whisper_small` vs. `whisper_small`):** Statistically significant after Holm–Bonferroni correction on **both WER and CER** (`8/8` speaker wins, $p_{{\\text{{holm}}}} = 0.03125$, $r_{{rb}} = 1.00$).
- **C4 (`tugstugi_whisper_medium` vs. Best CTC):** Statistically significant after Holm–Bonferroni correction on **both WER (vs. `bangla_conformer`) and CER (vs. `wav2vec2_xlsr_bn`)** (`8/8` speaker wins, $p_{{\\text{{holm}}}} = 0.03125$, $r_{{rb}} = 1.00$).
- **C1 (`tugstugi_whisper_medium` vs. `tugstugi_regional_whisper_medium`):** **Significant on WER** (`8/8` wins for general `tugstugi`, $p_{{\\text{{holm}}}} = 0.03125$, $r_{{rb}} = 1.00$), **NOT significant on CER** (`3/8` vs. `5/8` split in favor of regional `tugstugi`; see exact `p_exact_two_sided` and `p_holm_adjusted` above!). This empirically confirms our Phase 6 finding that regional `tugstugi` matches or slightly edges general `tugstugi` at the character level on most speakers while losing strict WER due to higher insertions (`19.23%`) and dialectal orthographic variants.

---

## 3. Test Suite C — Exploratory Acoustic-Covariate Associations (Unadjusted, Descriptive Only)

Largest Spearman rank correlations ($|\\rho| \\ge 0.65$) out of `{len(corr_df)}` exploratory pairs (full table saved in `results/metrics/statistical_exploratory_correlations.csv`):

{df_to_gfm(top_corr_disp)}

> **Caution:** With $N = 8$ speakers (and $N = 6$ when excluding digitally noise-gated `S03` and `S04`), Spearman associations are descriptive hypotheses for future larger-scale studies — **not** proof of causal acoustic effects. Notice how strongly `estimated_snr_db` relates to `bangla_conformer`'s deletion collapse (`S03`/`S04` gated at `-89 dBFS` yield `SNR ≈ 75 dB` and `84–88%` word deletions!).
"""
    OUT_REPORT_MD.write_text(md, encoding="utf-8")


def main() -> None:
    print("=" * 78)
    print("PHASE 7: Non-Parametric Statistical Analysis Pipeline")
    print("=" * 78)

    eval_df = pd.read_csv(EVAL_CSV)
    cov_df = pd.read_csv(COV_CSV)

    fried_df = run_friedman_suite(eval_df)
    wilc_df = run_wilcoxon_suite(eval_df)
    corr_df = run_exploratory_correlations(cov_df)

    fried_df.to_csv(OUT_FRIEDMAN, index=False, encoding="utf-8")
    wilc_df.to_csv(OUT_WILCOXON, index=False, encoding="utf-8")
    corr_df.to_csv(OUT_CORR, index=False, encoding="utf-8")
    write_report(fried_df, wilc_df, corr_df)

    print("\n=== TEST SUITE A: FRIEDMAN OMNIBUS TEST ===")
    print(fried_df[["metric", "model_subset", "friedman_chi2", "df", "p_value_fmt", "kendalls_w"]].to_string(index=False))

    print("\n=== TEST SUITE B: PRE-PLANNED EXACT WILCOXON (HOLM-BONFERRONI, m=4) ===")
    print(wilc_df[["metric", "contrast_id", "a_wins", "b_wins", "median_diff_b_minus_a_pp", "p_exact_two_sided", "p_holm_adjusted", "rank_biserial_r", "significant_holm_0_05"]].to_string(index=False))

    print("\n=== TEST SUITE C: STRONGEST EXPLORATORY SPEARMAN ASSOCIATIONS (|rho| >= 0.70) ===")
    strong = corr_df[corr_df["spearman_rho"].abs() >= 0.70].sort_values(
        by="spearman_rho", key=lambda s: s.abs(), ascending=False
    )
    print(strong[["sample_scope", "model_key", "outcome_metric", "acoustic_covariate", "spearman_rho", "p_unadjusted"]].head(15).to_string(index=False))

    print("\n[OK] Saved:", OUT_FRIEDMAN)
    print("[OK] Saved:", OUT_WILCOXON)
    print("[OK] Saved:", OUT_CORR)
    print("[OK] Saved:", OUT_REPORT_MD)


if __name__ == "__main__":
    main()
