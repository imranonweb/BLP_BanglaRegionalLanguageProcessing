"""
Phase 6 (Step 1): Quantitative & Qualitative Error Analysis Extraction Pipeline.

Strictly Privacy-Safe Separation:
- Local-ONLY private diff dumps containing participant speech examples are written
  to `results/predictions/_error_analysis/` (strictly excluded from Git via `.gitignore`).
- Aggregate, non-PII quantitative tables are written to `results/metrics/`:
  1. `error_edit_distance_profile.csv` — Word substitution character-edit-distance
     breakdown (`d=1`, `d>=2 & sim>=0.50`, `sim<0.50`), compound word split/merge
     rate, filler/repetition share, and insertion burst lengths.
  2. `s07_insertion_diagnostic.csv` — Per-speaker & chunk-level insertion profile
     explaining `tugstugi_regional_whisper_medium`'s `19.23%` insertion rate
     (and `33.60%` spike on `S07`).
  3. `speaker_acoustic_error_table.csv` — Combined Phase 2 acoustic covariates
     and Phase 5 WER/CER across all 8 speakers (input for Phase 7 statistics).

Important Scientific Note:
Automated tags below are deterministic, transparent quantitative proxies
(e.g., character Levenshtein distance and closed filler lists), NOT substitutes
for human linguistic labeling. Qualitative examples for Phase 6 Step 2
(`Gemini Neon (High)`) are exported locally to
`results/predictions/_error_analysis/representative_diffs_PRIVATE.md`.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import jiwer
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

# Reuse exact locked Phase 5 normalizer
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from evaluation import MODEL_LABELS, normalize_bangla_text  # noqa: E402


PROJECT_ROOT = SCRIPT_DIR.parent
TRANSCRIPTS_DIR = PROJECT_ROOT / "dataset" / "transcripts"
METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata" / "metadata - Sheet1.csv"
PREDICTIONS_DIR = PROJECT_ROOT / "results" / "predictions"
EDA_CSV_PATH = PROJECT_ROOT / "results" / "metrics" / "audio_eda_statistics.csv"
EVAL_CSV_PATH = PROJECT_ROOT / "results" / "metrics" / "evaluation_metrics.csv"

PRIVATE_OUT_DIR = PREDICTIONS_DIR / "_error_analysis"
EDIT_DIST_CSV = PROJECT_ROOT / "results" / "metrics" / "error_edit_distance_profile.csv"
INS_DIAG_CSV = PROJECT_ROOT / "results" / "metrics" / "insertion_burst_diagnostics.csv"
COVARIATE_CSV = PROJECT_ROOT / "results" / "metrics" / "speaker_acoustic_error_table.csv"

# Core comparison models: top 3 Whisper + read-speech Turbo + both CTC paradigms
ANALYSIS_MODELS = [
    "tugstugi_whisper_medium",
    "tugstugi_regional_whisper_medium",
    "buzzasr_bengali",
    "whisper_large_v3_turbo_bn",
    "bangla_conformer",
    "bangla_asr_whisper_small",
    "wav2vec2_xlsr_bn",
]

# Transparent closed list of common Bangla conversational fillers/discourse markers
BANGLA_FILLERS = {
    "আচ্ছা", "হ্যাঁ", "হ্যা", "না", "তো", "মানে", "ও", "ওহ", "হুম", "উম",
    "এ", "এই", "যে", "ইয়ে", "ইয়ে", "জি", "জ্বী", "জ্বি", "আর", "কি", "কী",
    "হচ্ছে", "আসলে", "তাহলে", "তাইলে", "নাকি", "ঠিক", "আছে",
}


def analyze_word_alignment(norm_ref: str, norm_hyp: str) -> Tuple[Dict[str, int], List[Dict[str, object]]]:
    """
    Align reference and hypothesis word sequences via `jiwer.process_words`
    and extract deterministic error-category proxy counts plus concrete spans.
    """
    out = jiwer.process_words(norm_ref, norm_hyp)
    ref_toks = out.references[0]
    hyp_toks = out.hypotheses[0]

    counts = Counter()
    examples: List[Dict[str, object]] = []

    for chunk in out.alignments[0]:
        ctype = chunk.type
        if ctype == "equal":
            counts["equal_words"] += (chunk.ref_end_idx - chunk.ref_start_idx)
            continue

        r_span = ref_toks[chunk.ref_start_idx : chunk.ref_end_idx]
        h_span = hyp_toks[chunk.hyp_start_idx : chunk.hyp_end_idx]
        r_str = " ".join(r_span)
        h_str = " ".join(h_span)

        if ctype == "substitute":
            counts["sub_spans"] += 1
            n_r, n_h = len(r_span), len(h_span)
            counts["sub_ref_words"] += n_r

            if n_r == 1 and n_h == 1:
                counts["sub_1to1"] += 1
                dist = Levenshtein.distance(r_span[0], h_span[0])
                max_len = max(len(r_span[0]), len(h_span[0]), 1)
                sim = 1.0 - (dist / max_len)
                if dist == 1:
                    counts["sub_1to1_dist1"] += 1
                    tag = "1to1_near_miss_1char"
                elif sim >= 0.50:
                    counts["sub_1to1_close_ge50pct"] += 1
                    tag = "1to1_morph_or_phonetic_close"
                else:
                    counts["sub_1to1_distant"] += 1
                    tag = "1to1_distant_lexical_or_oov"
            else:
                # Multi-word replacement span (often compound-word split/merge or clustered phrase mismatch)
                r_nospace = "".join(r_span)
                h_nospace = "".join(h_span)
                ns_dist = Levenshtein.distance(r_nospace, h_nospace)
                ns_sim = 1.0 - (ns_dist / max(len(r_nospace), len(h_nospace), 1))
                if ns_dist == 0:
                    counts["sub_exact_word_boundary_only"] += 1
                    tag = "exact_word_boundary_split_merge"
                elif ns_sim >= 0.70:
                    counts["sub_multi_near_boundary"] += 1
                    tag = "multi_word_near_boundary"
                else:
                    counts["sub_multi_phrase_mismatch"] += 1
                    tag = "multi_word_phrase_mismatch"

            examples.append({"type": "SUB", "tag": tag, "ref": r_str, "hyp": h_str})

        elif ctype == "delete":
            n_r = len(r_span)
            counts["del_spans"] += 1
            counts["del_words"] += n_r
            filler_n = sum(1 for w in r_span if w in BANGLA_FILLERS)
            counts["del_filler_words"] += filler_n
            if n_r >= 4:
                counts["del_long_burst_ge4w"] += 1
                counts["del_long_burst_words"] += n_r
            examples.append({"type": "DEL", "tag": f"del_{n_r}w", "ref": r_str, "hyp": ""})

        elif ctype == "insert":
            n_h = len(h_span)
            counts["ins_spans"] += 1
            counts["ins_words"] += n_h
            filler_n = sum(1 for w in h_span if w in BANGLA_FILLERS)
            counts["ins_filler_words"] += filler_n

            # Detect immediate repeated words (stutter / ASR repetition inside insertion)
            rep_n = sum(1 for k in range(1, len(h_span)) if h_span[k] == h_span[k - 1])
            # Also check if single inserted word equals the preceding aligned hyp word
            if n_h == 1 and chunk.hyp_start_idx > 0 and hyp_toks[chunk.hyp_start_idx - 1] == h_span[0]:
                rep_n += 1
            counts["ins_immediate_repeats"] += rep_n

            if n_h >= 4:
                counts["ins_long_burst_ge4w"] += 1
                counts["ins_long_burst_words"] += n_h
                tag = f"ins_long_burst_{n_h}w"
            elif filler_n == n_h:
                tag = "ins_pure_filler"
            elif rep_n > 0:
                tag = "ins_repeat"
            else:
                tag = f"ins_short_{n_h}w"

            examples.append({"type": "INS", "tag": tag, "ref": "", "hyp": h_str})

    return dict(counts), examples


def inspect_internal_ngram_repeats(norm_text: str, n: int = 3) -> int:
    """Count total repeated consecutive n-gram occurrences (hallucination-loop check)."""
    toks = norm_text.split()
    if len(toks) < 2 * n:
        return 0
    repeats = 0
    for i in range(n, len(toks) - n + 1):
        if toks[i : i + n] == toks[i - n : i]:
            repeats += 1
    return repeats


def main() -> None:
    print("=" * 78)
    print("PHASE 6 (STEP 1): Error Analysis Extraction & Insertion Diagnostics")
    print("=" * 78)

    PRIVATE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta_df = pd.read_csv(METADATA_PATH)
    meta_df["speaker_id"] = meta_df["speaker_id"].astype(str).str.strip()
    speakers = sorted(meta_df["speaker_id"].tolist())
    region_map = meta_df.set_index("speaker_id")["region"].to_dict()

    edit_rows: List[Dict[str, object]] = []
    ins_rows: List[Dict[str, object]] = []
    private_md_lines: List[str] = [
        "# PRIVATE LOCAL-ONLY ERROR ANALYSIS DIFF EXAMPLES",
        "",
        "> **DO NOT COMMIT OR SHARE.** This file resides in gitignored `results/predictions/_error_analysis/`",
        "> and contains real participant transcript segments strictly for qualitative Phase 6 linguistic analysis.",
        "",
    ]

    for model_key in ANALYSIS_MODELS:
        model_totals = Counter()
        consec_3gram_rep_total = 0
        consec_1gram_rep_total = 0
        ref_1gram_rep_total = 0

        for sid in speakers:
            ref_raw = (TRANSCRIPTS_DIR / f"{sid}.txt").read_text(encoding="utf-8")
            hyp_raw = (PREDICTIONS_DIR / model_key / f"{sid}.txt").read_text(encoding="utf-8")
            norm_ref = normalize_bangla_text(ref_raw)
            norm_hyp = normalize_bangla_text(hyp_raw)

            counts, examples = analyze_word_alignment(norm_ref, norm_hyp)
            model_totals.update(counts)

            ref_rep1 = inspect_internal_ngram_repeats(norm_ref, n=1)
            hyp_rep1 = inspect_internal_ngram_repeats(norm_hyp, n=1)
            hyp_rep3 = inspect_internal_ngram_repeats(norm_hyp, n=3)
            ref_1gram_rep_total += ref_rep1
            consec_1gram_rep_total += hyp_rep1
            consec_3gram_rep_total += hyp_rep3

            if model_key in ("tugstugi_whisper_medium", "tugstugi_regional_whisper_medium", "buzzasr_bengali"):
                ins_rows.append({
                    "model_key": model_key,
                    "speaker_id": sid,
                    "region": str(region_map[sid]).strip(),
                    "ref_words": len(norm_ref.split()),
                    "hyp_words": len(norm_hyp.split()),
                    "ins_words": counts.get("ins_words", 0),
                    "ins_filler_words": counts.get("ins_filler_words", 0),
                    "ins_filler_pct": round(
                        100.0 * counts.get("ins_filler_words", 0) / max(counts.get("ins_words", 0), 1), 1
                    ),
                    "ins_immediate_repeats": counts.get("ins_immediate_repeats", 0),
                    "ins_long_burst_ge4w_spans": counts.get("ins_long_burst_ge4w", 0),
                    "ins_long_burst_words": counts.get("ins_long_burst_words", 0),
                    "ins_long_burst_pct": round(
                        100.0 * counts.get("ins_long_burst_words", 0) / max(counts.get("ins_words", 0), 1), 1
                    ),
                    "del_words": counts.get("del_words", 0),
                    "del_long_burst_ge4w_spans": counts.get("del_long_burst_ge4w", 0),
                    "del_long_burst_words": counts.get("del_long_burst_words", 0),
                    "ref_1gram_repeats": ref_rep1,
                    "hyp_1gram_repeats": hyp_rep1,
                    "hyp_3gram_repeats": hyp_rep3,
                })

            # Save private structured diff sample for top 2 models + BuzzASR
            if model_key in ("tugstugi_whisper_medium", "tugstugi_regional_whisper_medium"):
                json_out = PRIVATE_OUT_DIR / f"diffs_{model_key}_{sid}.json"
                json_out.write_text(
                    json.dumps(
                        {
                            "model_key": model_key,
                            "speaker_id": sid,
                            "region": str(region_map[sid]).strip(),
                            "counts": counts,
                            "examples": examples,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                if model_key == "tugstugi_regional_whisper_medium" and sid in ("S01", "S02", "S03", "S07", "S08"):
                    private_md_lines.append(f"## `{model_key}` — {sid} ({region_map[sid]})")
                    long_ins = [e for e in examples if e["type"] == "INS" and e["tag"].startswith("ins_long_burst_")][:6]
                    near_sub = [e for e in examples if e["type"] == "SUB" and e["tag"] in ("1to1_near_miss_1char", "1to1_morph_or_phonetic_close")][:12]
                    dist_sub = [e for e in examples if e["type"] == "SUB" and e["tag"] == "1to1_distant_lexical_or_oov"][:10]
                    bndry = [e for e in examples if e["type"] == "SUB" and e["tag"] in ("exact_word_boundary_split_merge", "multi_word_near_boundary")][:8]

                    if long_ins:
                        private_md_lines.append("\n### Top Long Insertion Bursts (>=4 words)")
                        for e in long_ins:
                            private_md_lines.append(f"- **[{e['tag']}]** HYP: `{e['hyp']}`")
                    if near_sub:
                        private_md_lines.append("\n### Sample Close 1-to-1 Substitutions (Inflection / Phonetic / Spelling)")
                        for e in near_sub:
                            private_md_lines.append(f"- `{e['ref']}` → `{e['hyp']}` *({e['tag']})*")
                    if dist_sub:
                        private_md_lines.append("\n### Sample Distant 1-to-1 Substitutions (Dialect / Loanword / Proper Noun)")
                        for e in dist_sub:
                            private_md_lines.append(f"- `{e['ref']}` → `{e['hyp']}`")
                    if bndry:
                        private_md_lines.append("\n### Sample Word-Boundary Split/Merge Spans")
                        for e in bndry:
                            private_md_lines.append(f"- `{e['ref']}` → `{e['hyp']}` *({e['tag']})*")
                    private_md_lines.append("")

        tot_1to1 = model_totals.get("sub_1to1", 0)
        tot_ins = model_totals.get("ins_words", 0)
        tot_del = model_totals.get("del_words", 0)
        tot_sub_spans = model_totals.get("sub_spans", 0)

        edit_rows.append({
            "model_key": model_key,
            "checkpoint": MODEL_LABELS[model_key],
            "equal_words": model_totals.get("equal_words", 0),
            "sub_spans": tot_sub_spans,
            "sub_1to1": tot_1to1,
            "sub_1to1_dist1": model_totals.get("sub_1to1_dist1", 0),
            "sub_1to1_dist1_pct": round(100.0 * model_totals.get("sub_1to1_dist1", 0) / max(tot_1to1, 1), 1),
            "sub_1to1_close_ge50": model_totals.get("sub_1to1_close_ge50pct", 0),
            "sub_1to1_close_ge50_pct": round(100.0 * model_totals.get("sub_1to1_close_ge50pct", 0) / max(tot_1to1, 1), 1),
            "sub_1to1_distant": model_totals.get("sub_1to1_distant", 0),
            "sub_1to1_distant_pct": round(100.0 * model_totals.get("sub_1to1_distant", 0) / max(tot_1to1, 1), 1),
            "sub_exact_word_boundary_spans": model_totals.get("sub_exact_word_boundary_only", 0),
            "sub_multi_near_boundary_spans": model_totals.get("sub_multi_near_boundary", 0),
            "sub_multi_phrase_spans": model_totals.get("sub_multi_phrase_mismatch", 0),
            "del_words": tot_del,
            "del_filler_pct": round(100.0 * model_totals.get("del_filler_words", 0) / max(tot_del, 1), 1),
            "del_long_burst_word_pct": round(100.0 * model_totals.get("del_long_burst_words", 0) / max(tot_del, 1), 1),
            "ins_words": tot_ins,
            "ins_filler_pct": round(100.0 * model_totals.get("ins_filler_words", 0) / max(tot_ins, 1), 1),
            "ins_immediate_repeats": model_totals.get("ins_immediate_repeats", 0),
            "ins_long_burst_word_pct": round(100.0 * model_totals.get("ins_long_burst_words", 0) / max(tot_ins, 1), 1),
            "ref_1gram_repeats": ref_1gram_rep_total,
            "hyp_1gram_repeats": consec_1gram_rep_total,
            "hyp_3gram_repeats": consec_3gram_rep_total,
        })

    edit_df = pd.DataFrame(edit_rows)
    ins_df = pd.DataFrame(ins_rows)

    edit_df.to_csv(EDIT_DIST_CSV, index=False, encoding="utf-8")
    ins_df.to_csv(INS_DIAG_CSV, index=False, encoding="utf-8")
    (PRIVATE_OUT_DIR / "representative_diffs_PRIVATE.md").write_text(
        "\n".join(private_md_lines), encoding="utf-8"
    )

    # Combined speaker-level acoustic + error covariate table for Phase 7 statistics
    eda_df = pd.read_csv(EDA_CSV_PATH)
    eval_df = pd.read_csv(EVAL_CSV_PATH)
    cov_cols = [
        "speaker_id", "region", "duration_sec", "speech_ratio_pct",
        "rms_dbfs", "noise_floor_l10_dbfs", "estimated_snr_db",
        "overall_wpm", "active_speech_wpm", "raw_stereo_mode", "word_count",
    ]
    top_models = ["tugstugi_whisper_medium", "tugstugi_regional_whisper_medium", "buzzasr_bengali", "bangla_conformer", "wav2vec2_xlsr_bn"]
    cov_df = eda_df[cov_cols].copy()
    for m in top_models:
        sub = eval_df[eval_df["model_key"] == m][["speaker_id", "wer_pct", "cer_pct", "word_len_ratio", "del_rate_pct", "ins_rate_pct"]]
        sub = sub.rename(columns={
            "wer_pct": f"{m}_wer",
            "cer_pct": f"{m}_cer",
            "word_len_ratio": f"{m}_len",
            "del_rate_pct": f"{m}_del",
            "ins_rate_pct": f"{m}_ins",
        })
        cov_df = cov_df.merge(sub, on="speaker_id", how="left")
    cov_df.to_csv(COVARIATE_CSV, index=False, encoding="utf-8")

    print("\n=== AUTOMATED EDIT-DISTANCE & ERROR PROFILE (NON-PII) ===")
    disp = [
        "model_key", "equal_words", "sub_1to1_dist1_pct", "sub_1to1_close_ge50_pct",
        "sub_1to1_distant_pct", "sub_exact_word_boundary_spans", "ins_words",
        "ins_filler_pct", "ins_long_burst_word_pct", "hyp_3gram_repeats",
    ]
    print(edit_df[disp].to_string(index=False))

    print("\n=== TOP 3 MODELS INSERTION BREAKDOWN ON ALL SPEAKERS ===")
    print(ins_df[ins_df["model_key"].isin(["tugstugi_whisper_medium", "tugstugi_regional_whisper_medium"])][
        ["model_key", "speaker_id", "region", "ins_words", "ins_filler_pct", "ins_long_burst_ge4w_spans", "ins_long_burst_pct", "hyp_1gram_repeats", "hyp_3gram_repeats"]
    ].to_string(index=False))

    print("\n[OK] Saved non-PII CSVs:")
    print("  -", EDIT_DIST_CSV)
    print("  -", INS_DIAG_CSV)
    print("  -", COVARIATE_CSV)
    print("[OK] Saved LOCAL-ONLY private diff dumps ->", PRIVATE_OUT_DIR)


if __name__ == "__main__":
    main()
