"""
Phase 5: Pre-Registered Bangla Text Normalization and ASR Evaluation Pipeline.

Implements the exact locked evaluation protocol documented in
`research/methodology.md`:
1. Two-pass Unicode canonicalization (NFD -> NFC) so visually identical Bengali
   nukta consonants (ড়/ঢ়/য়) and split vowel signs (ো/ৌ) match reliably.
2. Zero-width format character removal (ZWJ U+200D, ZWNJ U+200C, BOM U+FEFF).
3. Assamese variant character hygiene (ৰ -> র, ৱ -> ব); preserves ৎ and ং.
4. Punctuation stripping (including Bengali dari ।, double dari ॥, and Unicode
   punctuation categories) replaced with spaces.
5. Numeral & Latin consistency (ASCII 0-9 -> Bengali ০-৯; lowercase Latin).
6. Single-space whitespace collapsing and trimming.

Metrics (computed via `jiwer` Levenshtein alignment):
- Speaker-level WER & CER with exact H (hits), S (substitutions),
  D (deletions), I (insertions), and reference lengths (N_w, N_c).
- Corpus-level WER & CER computed strictly via micro-aggregation:
      WER_corpus = sum(S_i + D_i + I_i) / sum(N_i)
  (NEVER an unweighted mean of speaker WERs.)
- Speaker-level descriptive stats (mean, SD, median, min, max).
- Diagnostic script composition breakdown (Bengali vs. Devanagari vs. Kannada
  vs. Telugu vs. Latin vs. Other) to explain cross-script failures transparently
  WITHOUT modifying scores or transliterating model outputs.

Outputs (aggregate non-PII CSVs safe for Git tracking):
- `results/metrics/evaluation_metrics.csv`
- `results/metrics/model_comparison.csv`
- `results/metrics/script_composition_diagnostics.csv`
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import jiwer
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = PROJECT_ROOT / "dataset" / "transcripts"
METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata" / "metadata - Sheet1.csv"
PREDICTIONS_DIR = PROJECT_ROOT / "results" / "predictions"
EDA_CSV_PATH = PROJECT_ROOT / "results" / "metrics" / "audio_eda_statistics.csv"
RUNTIME_CSV_PATH = PROJECT_ROOT / "results" / "metrics" / "inference_runtime_log.csv"

EVAL_CSV_PATH = PROJECT_ROOT / "results" / "metrics" / "evaluation_metrics.csv"
COMP_CSV_PATH = PROJECT_ROOT / "results" / "metrics" / "model_comparison.csv"
SCRIPT_CSV_PATH = PROJECT_ROOT / "results" / "metrics" / "script_composition_diagnostics.csv"

MODELS = [
    "whisper_small",
    "wav2vec2_xlsr_bn",
    "bangla_conformer",
    "bangla_asr_whisper_small",
    "tugstugi_whisper_medium",
    "tugstugi_regional_whisper_medium",
    "buzzasr_bengali",
    "whisper_large_v3_turbo_bn",
]
MODEL_LABELS = {
    "whisper_small": "openai/whisper-small",
    "wav2vec2_xlsr_bn": "arijitx/wav2vec2-large-xlsr-bengali",
    "bangla_conformer": "bengaliAI/BanglaConformer",
    "bangla_asr_whisper_small": "bangla-speech-processing/BanglaASR",
    "tugstugi_whisper_medium": "bengaliAI/tugstugi_bengaliai-asr_whisper-medium",
    "tugstugi_regional_whisper_medium": "bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium",
    "buzzasr_bengali": "BuzzASR/bengali",
    "whisper_large_v3_turbo_bn": "mozilla-ai/whisper-large-v3-turbo-bn",
}

ZERO_WIDTH_CHARS = ("\u200d", "\u200c", "\ufeff")
ASCII_TO_BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def normalize_bangla_text(text: str) -> str:
    """
    Apply the pre-registered 6-step deterministic Bangla text normalization.
    Does NOT stem words or alter regional dialect spellings.
    """
    if not text:
        return ""

    # Step 1: Two-pass Unicode canonicalization (NFD -> NFC)
    out = unicodedata.normalize("NFC", unicodedata.normalize("NFD", text))

    # Step 2: Remove zero-width format characters (ZWJ, ZWNJ, BOM)
    for zw in ZERO_WIDTH_CHARS:
        out = out.replace(zw, "")

    # Step 3: Assamese variant character equivalence
    out = out.replace("\u09f0", "\u09b0").replace("\u09f1", "\u09ac")

    # Step 4: Replace punctuation (including Bengali dari/double-dari) with spaces
    chars: List[str] = []
    for ch in out:
        cp = ord(ch)
        if cp in (0x0964, 0x0965) or unicodedata.category(ch).startswith("P"):
            chars.append(" ")
        else:
            chars.append(ch)
    out = "".join(chars)

    # Step 5: Convert ASCII digits to Bengali digits & lowercase Latin letters
    out = out.translate(ASCII_TO_BN_DIGITS).lower()

    # Step 6: Collapse all whitespace to a single ASCII space and trim
    out = " ".join(out.split())
    return out


def classify_char_script(ch: str) -> str:
    """Classify a non-whitespace character into its Unicode script bucket."""
    cp = ord(ch)
    if 0x0980 <= cp <= 0x09FF:
        return "bengali"
    if cp in (0x0964, 0x0965):
        return "danda_punct"
    if 0x0900 <= cp <= 0x097F:
        return "devanagari"
    if 0x0C80 <= cp <= 0x0CFF:
        return "kannada"
    if 0x0C00 <= cp <= 0x0C7F:
        return "telugu"
    if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A):
        return "latin"
    if 0x09E6 <= cp <= 0x09EF or ch.isdigit():
        return "digit"
    if unicodedata.category(ch).startswith("P"):
        return "punct"
    return "other"


def analyze_script_composition(raw_text: str) -> Dict[str, object]:
    """Compute character counts and percentage per script (excluding whitespace and punctuation)."""
    counts = Counter(classify_char_script(ch) for ch in raw_text if not ch.isspace())
    alpha_keys = ("bengali", "devanagari", "kannada", "telugu", "latin", "other")
    alpha_total = sum(counts[k] for k in alpha_keys)

    def pct(k: str) -> float:
        return round((100.0 * counts[k] / alpha_total), 2) if alpha_total > 0 else 0.0

    return {
        "total_non_ws_chars": sum(counts.values()),
        "alpha_chars": alpha_total,
        "bengali_chars": counts["bengali"],
        "devanagari_chars": counts["devanagari"],
        "kannada_chars": counts["kannada"],
        "telugu_chars": counts["telugu"],
        "latin_chars": counts["latin"],
        "other_chars": counts["other"],
        "bengali_pct": pct("bengali"),
        "devanagari_pct": pct("devanagari"),
        "kannada_pct": pct("kannada"),
        "telugu_pct": pct("telugu"),
        "latin_pct": pct("latin"),
        "other_pct": pct("other"),
    }


def self_test_normalizer() -> None:
    """Verify critical Unicode edge cases before running evaluation."""
    # Precomposed U+09DC (ড়) vs decomposed U+09A1 + U+09BC (ড়)
    s_pre = "\u09dc \u09dd \u09df \u0995\u09cb\u09a8\u09c7"
    s_dec = "\u09a1\u09bc \u09a2\u09bc \u09af\u09bc \u0995\u09c7\u09be\u09a8\u09c7"
    assert normalize_bangla_text(s_pre) == normalize_bangla_text(s_dec), (
        "NFD->NFC canonicalization failed on Bengali nukta/vowel signs!"
    )
    # Punctuation, ZWJ, Assamese Ra, ASCII digits, Latin case
    assert normalize_bangla_text("ৰাম\u200d, 123। Hello?") == "রাম ১২৩ hello", (
        f"Normalization mismatch: {normalize_bangla_text('ৰাম\u200d, 123। Hello?')!r}"
    )
    # Confirm regional forms remain untouched
    assert normalize_bangla_text("কদু কোনে লাইছিস") == "কদু কোনে লাইছিস"


def inspect_whisper_retry_stats(model_key: str, speaker_id: str) -> Tuple[int, int, int]:
    """Return (num_chunks, retry_count, max_tok_cap_hits) from chunk JSONL."""
    jpath = PREDICTIONS_DIR / model_key / f"chunks_{speaker_id}.jsonl"
    if not jpath.exists():
        return 0, 0, 0
    n_chunks = 0
    retries = 0
    tok_hits = 0
    for ln in jpath.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        n_chunks += 1
        if obj.get("anti_loop_retry"):
            retries += 1
        if obj.get("generated_tokens", 0) >= 395:
            tok_hits += 1
    return n_chunks, retries, tok_hits


def main() -> None:
    print("=" * 78)
    print("PHASE 5: Bangla Text Normalization & Multi-Model WER/CER Evaluation")
    print("=" * 78)

    self_test_normalizer()
    print("[OK] Normalizer self-tests passed (NFD->NFC nukta, vowels, punct, ZWJ, digits).")

    meta_df = pd.read_csv(METADATA_PATH)
    meta_df["speaker_id"] = meta_df["speaker_id"].astype(str).str.strip()
    meta_map = meta_df.set_index("speaker_id").to_dict(orient="index")

    eda_map: Dict[str, Dict[str, object]] = {}
    if EDA_CSV_PATH.exists():
        eda_df = pd.read_csv(EDA_CSV_PATH)
        eda_map = eda_df.set_index("speaker_id").to_dict(orient="index")

    rt_map: Dict[Tuple[str, str], Dict[str, object]] = {}
    if RUNTIME_CSV_PATH.exists():
        rt_df = pd.read_csv(RUNTIME_CSV_PATH)
        for _, r in rt_df.iterrows():
            rt_map[(str(r["model_key"]), str(r["speaker_id"]))] = r.to_dict()

    speakers = sorted(meta_df["speaker_id"].tolist())
    eval_rows: List[Dict[str, object]] = []
    script_rows: List[Dict[str, object]] = []

    for model_key in MODELS:
        model_dir = PREDICTIONS_DIR / model_key
        if not model_dir.exists():
            print(f"[WARN] Prediction directory missing for {model_key}: {model_dir}")
            continue
        missing_hyps = [s for s in speakers if not (model_dir / f"{s}.txt").exists()]
        if missing_hyps:
            print(f"[WARN] Skipping incomplete model '{model_key}' (missing predictions: {missing_hyps})")
            continue

        for sid in speakers:
            ref_path = TRANSCRIPTS_DIR / f"{sid}.txt"
            hyp_path = model_dir / f"{sid}.txt"
            if not ref_path.exists() or not hyp_path.exists():
                raise FileNotFoundError(f"Missing ref or hyp for {model_key}/{sid}")

            raw_ref = ref_path.read_text(encoding="utf-8")
            raw_hyp = hyp_path.read_text(encoding="utf-8")

            norm_ref = normalize_bangla_text(raw_ref)
            norm_hyp = normalize_bangla_text(raw_hyp)

            # Word-level alignment via jiwer
            w_out = jiwer.process_words(norm_ref, norm_hyp)
            ref_words = w_out.hits + w_out.substitutions + w_out.deletions
            hyp_words = w_out.hits + w_out.substitutions + w_out.insertions
            w_errs = w_out.substitutions + w_out.deletions + w_out.insertions
            wer = w_errs / ref_words if ref_words > 0 else 0.0

            # Character-level alignment via jiwer (includes inter-word spaces)
            c_out = jiwer.process_characters(norm_ref, norm_hyp)
            ref_chars = c_out.hits + c_out.substitutions + c_out.deletions
            hyp_chars = c_out.hits + c_out.substitutions + c_out.insertions
            c_errs = c_out.substitutions + c_out.deletions + c_out.insertions
            cer = c_errs / ref_chars if ref_chars > 0 else 0.0

            n_chunks, retry_cnt, tok_cap_hits = inspect_whisper_retry_stats(model_key, sid)

            region = str(meta_map[sid]["region"]).strip()
            eda_info = eda_map.get(sid, {})
            rt_info = rt_map.get((model_key, sid), {})

            sc = analyze_script_composition(raw_hyp)
            script_row = {
                "model_key": model_key,
                "speaker_id": sid,
                "region": region,
                "anti_loop_retries": retry_cnt,
                "max_token_cap_hits": tok_cap_hits,
                "num_chunks": n_chunks,
                **sc,
            }
            script_rows.append(script_row)

            eval_rows.append({
                "model_key": model_key,
                "checkpoint": MODEL_LABELS[model_key],
                "speaker_id": sid,
                "region": region,
                "duration_sec": eda_info.get("duration_sec", None),
                "estimated_snr_db": eda_info.get("estimated_snr_db", None),
                "overall_wpm": eda_info.get("overall_wpm", None),
                "ref_words": int(ref_words),
                "hyp_words": int(hyp_words),
                "word_len_ratio": round(hyp_words / ref_words, 4) if ref_words > 0 else 0.0,
                "word_hits": int(w_out.hits),
                "word_subs": int(w_out.substitutions),
                "word_dels": int(w_out.deletions),
                "word_ins": int(w_out.insertions),
                "word_errors": int(w_errs),
                "wer_pct": round(wer * 100.0, 2),
                "sub_rate_pct": round((w_out.substitutions / ref_words) * 100.0, 2) if ref_words else 0.0,
                "del_rate_pct": round((w_out.deletions / ref_words) * 100.0, 2) if ref_words else 0.0,
                "ins_rate_pct": round((w_out.insertions / ref_words) * 100.0, 2) if ref_words else 0.0,
                "ref_chars": int(ref_chars),
                "hyp_chars": int(hyp_chars),
                "char_hits": int(c_out.hits),
                "char_subs": int(c_out.substitutions),
                "char_dels": int(c_out.deletions),
                "char_ins": int(c_out.insertions),
                "char_errors": int(c_errs),
                "cer_pct": round(cer * 100.0, 2),
                "bengali_script_pct": sc["bengali_pct"],
                "inference_time_sec": rt_info.get("inference_time_sec", None),
                "real_time_factor": rt_info.get("real_time_factor", None),
            })

    eval_df = pd.DataFrame(eval_rows)
    script_df = pd.DataFrame(script_rows)

    # Corpus-level micro-aggregated model comparison table
    comp_rows: List[Dict[str, object]] = []
    for model_key in MODELS:
        mdf = eval_df[eval_df["model_key"] == model_key]
        if mdf.empty:
            continue

        tot_ref_w = int(mdf["ref_words"].sum())
        tot_hyp_w = int(mdf["hyp_words"].sum())
        tot_hits_w = int(mdf["word_hits"].sum())
        tot_sub_w = int(mdf["word_subs"].sum())
        tot_del_w = int(mdf["word_dels"].sum())
        tot_ins_w = int(mdf["word_ins"].sum())
        tot_err_w = int(mdf["word_errors"].sum())

        corpus_wer = (tot_err_w / tot_ref_w) * 100.0 if tot_ref_w > 0 else 0.0
        corpus_sub = (tot_sub_w / tot_ref_w) * 100.0 if tot_ref_w > 0 else 0.0
        corpus_del = (tot_del_w / tot_ref_w) * 100.0 if tot_ref_w > 0 else 0.0
        corpus_ins = (tot_ins_w / tot_ref_w) * 100.0 if tot_ref_w > 0 else 0.0

        tot_ref_c = int(mdf["ref_chars"].sum())
        tot_hyp_c = int(mdf["hyp_chars"].sum())
        tot_err_c = int(mdf["char_errors"].sum())
        corpus_cer = (tot_err_c / tot_ref_c) * 100.0 if tot_ref_c > 0 else 0.0

        sdf = script_df[script_df["model_key"] == model_key]
        tot_alpha = int(sdf["alpha_chars"].sum())
        bn_pct_corpus = (100.0 * int(sdf["bengali_chars"].sum()) / tot_alpha) if tot_alpha else 0.0
        dev_pct_corpus = (100.0 * int(sdf["devanagari_chars"].sum()) / tot_alpha) if tot_alpha else 0.0
        kn_pct_corpus = (100.0 * int(sdf["kannada_chars"].sum()) / tot_alpha) if tot_alpha else 0.0
        te_pct_corpus = (100.0 * int(sdf["telugu_chars"].sum()) / tot_alpha) if tot_alpha else 0.0

        # Speaker win counts computed below
        comp_rows.append({
            "model_key": model_key,
            "checkpoint": MODEL_LABELS[model_key],
            "num_speakers": int(len(mdf)),
            "total_ref_words": tot_ref_w,
            "total_hyp_words": tot_hyp_w,
            "word_len_ratio": round(tot_hyp_w / tot_ref_w, 4) if tot_ref_w else 0.0,
            "total_word_hits": tot_hits_w,
            "total_word_subs": tot_sub_w,
            "total_word_dels": tot_del_w,
            "total_word_ins": tot_ins_w,
            "total_word_errors": tot_err_w,
            "corpus_wer_pct": round(corpus_wer, 2),
            "corpus_sub_rate_pct": round(corpus_sub, 2),
            "corpus_del_rate_pct": round(corpus_del, 2),
            "corpus_ins_rate_pct": round(corpus_ins, 2),
            "speaker_wer_mean_pct": round(float(mdf["wer_pct"].mean()), 2),
            "speaker_wer_sd_pct": round(float(mdf["wer_pct"].std(ddof=1)), 2),
            "speaker_wer_median_pct": round(float(mdf["wer_pct"].median()), 2),
            "speaker_wer_min_pct": round(float(mdf["wer_pct"].min()), 2),
            "speaker_wer_max_pct": round(float(mdf["wer_pct"].max()), 2),
            "total_ref_chars": tot_ref_c,
            "total_hyp_chars": tot_hyp_c,
            "total_char_errors": tot_err_c,
            "corpus_cer_pct": round(corpus_cer, 2),
            "speaker_cer_mean_pct": round(float(mdf["cer_pct"].mean()), 2),
            "speaker_cer_sd_pct": round(float(mdf["cer_pct"].std(ddof=1)), 2),
            "speaker_cer_median_pct": round(float(mdf["cer_pct"].median()), 2),
            "speaker_cer_min_pct": round(float(mdf["cer_pct"].min()), 2),
            "speaker_cer_max_pct": round(float(mdf["cer_pct"].max()), 2),
            "corpus_bengali_script_pct": round(bn_pct_corpus, 2),
            "corpus_devanagari_pct": round(dev_pct_corpus, 2),
            "corpus_kannada_pct": round(kn_pct_corpus, 2),
            "corpus_telugu_pct": round(te_pct_corpus, 2),
            "mean_rtf_logged": round(float(mdf["real_time_factor"].dropna().mean()), 4)
            if mdf["real_time_factor"].notna().any()
            else None,
            "runtime_speakers_logged": int(mdf["real_time_factor"].notna().sum()),
        })

    comp_df = pd.DataFrame(comp_rows)

    # Compute speaker-level WER and CER win counts
    wer_wins = Counter()
    cer_wins = Counter()
    for sid in speakers:
        sub = eval_df[eval_df["speaker_id"] == sid]
        if not sub.empty:
            wer_wins[sub.loc[sub["wer_pct"].idxmin(), "model_key"]] += 1
            cer_wins[sub.loc[sub["cer_pct"].idxmin(), "model_key"]] += 1
    comp_df["speaker_wer_wins"] = comp_df["model_key"].map(lambda k: wer_wins.get(k, 0))
    comp_df["speaker_cer_wins"] = comp_df["model_key"].map(lambda k: cer_wins.get(k, 0))

    # Sort model comparison by corpus WER ascending (best first)
    comp_df = comp_df.sort_values("corpus_wer_pct", ascending=True).reset_index(drop=True)

    EVAL_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(EVAL_CSV_PATH, index=False, encoding="utf-8")
    comp_df.to_csv(COMP_CSV_PATH, index=False, encoding="utf-8")
    script_df.to_csv(SCRIPT_CSV_PATH, index=False, encoding="utf-8")

    print("\n=== CORPUS-LEVEL MODEL COMPARISON (MICRO-AGGREGATED) ===")
    disp_cols = [
        "model_key",
        "corpus_wer_pct",
        "corpus_sub_rate_pct",
        "corpus_del_rate_pct",
        "corpus_ins_rate_pct",
        "corpus_cer_pct",
        "word_len_ratio",
        "corpus_bengali_script_pct",
        "speaker_wer_wins",
        "speaker_cer_wins",
    ]
    print(comp_df[disp_cols].to_string(index=False))

    print("\n=== SPEAKER-LEVEL WER (%) & CER (%) ===")
    present_models = [m for m in MODELS if m in set(eval_df["model_key"].tolist())]
    piv_wer = eval_df.pivot(index=["speaker_id", "region"], columns="model_key", values="wer_pct")
    piv_cer = eval_df.pivot(index=["speaker_id", "region"], columns="model_key", values="cer_pct")
    print("\n-- WER (%) --")
    print(piv_wer[present_models].to_string())
    print("\n-- CER (%) --")
    print(piv_cer[present_models].to_string())

    print("\n[OK] Saved:", EVAL_CSV_PATH)
    print("[OK] Saved:", COMP_CSV_PATH)
    print("[OK] Saved:", SCRIPT_CSV_PATH)


if __name__ == "__main__":
    main()
