"""
Generate `notebooks/03_phase5_model_evaluation.ipynb` with embedded real outputs
from Phase 5 aggregate non-PII CSVs (`model_comparison.csv`,
`evaluation_metrics.csv`, `script_composition_diagnostics.csv`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
COMP_CSV = PROJECT_ROOT / "results" / "metrics" / "model_comparison.csv"
EVAL_CSV = PROJECT_ROOT / "results" / "metrics" / "evaluation_metrics.csv"
SCRIPT_CSV = PROJECT_ROOT / "results" / "metrics" / "script_composition_diagnostics.csv"
NB_PATH = PROJECT_ROOT / "notebooks" / "03_phase5_model_evaluation.ipynb"


def md_cell(source: str) -> dict:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(source: str, outputs: list | None = None, exec_count: int = 1) -> dict:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs or [],
        "source": lines,
    }


def text_output(text: str) -> dict:
    lines = [line + "\n" for line in text.splitlines()]
    return {"name": "stdout", "output_type": "stream", "text": lines}


def main() -> None:
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    comp_df = pd.read_csv(COMP_CSV)
    eval_df = pd.read_csv(EVAL_CSV)
    script_df = pd.read_csv(SCRIPT_CSV)

    comp_cols = [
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
    comp_text = comp_df[comp_cols].to_string(index=False)

    models_order = ["bangla_conformer", "wav2vec2_xlsr_bn", "whisper_small"]
    piv_wer = eval_df.pivot(index=["speaker_id", "region"], columns="model_key", values="wer_pct")[models_order]
    piv_cer = eval_df.pivot(index=["speaker_id", "region"], columns="model_key", values="cer_pct")[models_order]
    piv_len = eval_df.pivot(index=["speaker_id", "region"], columns="model_key", values="word_len_ratio")[models_order]

    wsc = script_df[script_df["model_key"] == "whisper_small"][
        [
            "speaker_id",
            "num_chunks",
            "anti_loop_retries",
            "max_token_cap_hits",
            "bengali_pct",
            "devanagari_pct",
            "kannada_pct",
            "telugu_pct",
            "latin_pct",
            "other_pct",
        ]
    ]

    micro_macro_lines = []
    for m in models_order:
        sub = eval_df[eval_df["model_key"] == m]
        micro_wer = 100.0 * sub["word_errors"].sum() / sub["ref_words"].sum()
        macro_wer = sub["wer_pct"].mean()
        micro_cer = 100.0 * sub["char_errors"].sum() / sub["ref_chars"].sum()
        macro_cer = sub["cer_pct"].mean()
        micro_macro_lines.append(
            f"{m:18s}: Micro-WER={micro_wer:6.2f}% (Macro={macro_wer:6.2f}%) | "
            f"Micro-CER={micro_cer:6.2f}% (Macro={macro_cer:6.2f}%)"
        )

    cells = [
        md_cell(
            "# Phase 5: ASR Model Evaluation — Regional Bangla Speech\n\n"
            "This notebook presents the reproducible, pre-registered evaluation of all three zero-shot pretrained "
            "ASR models (`bengaliAI/BanglaConformer`, `arijitx/wav2vec2-large-xlsr-bengali`, and `openai/whisper-small`) "
            "on our 8-speaker (`70.12 min`, `8,093` words, `44,470` normalized characters) regional Bangla dataset.\n\n"
            "**Privacy Note:** Only aggregate non-PII metrics are stored here; raw participant transcripts and predictions remain local-only."
        ),
        code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "METRICS_DIR = PROJECT_ROOT / 'results' / 'metrics'\n\n"
            "comp_df = pd.read_csv(METRICS_DIR / 'model_comparison.csv')\n"
            "eval_df = pd.read_csv(METRICS_DIR / 'evaluation_metrics.csv')\n"
            "script_df = pd.read_csv(METRICS_DIR / 'script_composition_diagnostics.csv')\n\n"
            "cols = ['model_key', 'corpus_wer_pct', 'corpus_sub_rate_pct', 'corpus_del_rate_pct',\n"
            "        'corpus_ins_rate_pct', 'corpus_cer_pct', 'word_len_ratio',\n"
            "        'corpus_bengali_script_pct', 'speaker_wer_wins', 'speaker_cer_wins']\n"
            "print(comp_df[cols].to_string(index=False))",
            outputs=[text_output(comp_text)],
            exec_count=1,
        ),
        md_cell(
            "## 1. Key Finding: The WER vs. CER Rank Reversal\n\n"
            "- **`bangla_conformer`** wins **8/8 speakers on WER** (`84.47%` micro-WER), but emits only **`35.3%`** of the reference word count (`64.93%` deletion rate), causing high CER (`72.10%`).\n"
            "- **`wav2vec2_xlsr_bn`** wins **8/8 speakers on CER** (`55.87%` micro-CER — `16.23` pp better than `bangla_conformer`), because its 111-character CTC head emits **`62.3%`** of reference word length (`37.85%` deletion rate), capturing substantially more phonetic content despite spelling errors (`52.16%` substitutions, `90.16%` micro-WER).\n"
            "- **`whisper_small`** scores `100.00%` WER and `92.16%` CER (`103.11%` without spaces) due to near-total cross-script collapse (`0.00%` Bengali script across the corpus)."
        ),
        code_cell(
            "models = ['bangla_conformer', 'wav2vec2_xlsr_bn', 'whisper_small']\n"
            "for m in models:\n"
            "    sub = eval_df[eval_df['model_key'] == m]\n"
            "    micro_wer = 100 * sub['word_errors'].sum() / sub['ref_words'].sum()\n"
            "    macro_wer = sub['wer_pct'].mean()\n"
            "    micro_cer = 100 * sub['char_errors'].sum() / sub['ref_chars'].sum()\n"
            "    macro_cer = sub['cer_pct'].mean()\n"
            "    print(f'{m:18s}: Micro-WER={micro_wer:6.2f}% (Macro={macro_wer:6.2f}%) | '\n"
            "          f'Micro-CER={micro_cer:6.2f}% (Macro={macro_cer:6.2f}%)')",
            outputs=[text_output("\n".join(micro_macro_lines))],
            exec_count=2,
        ),
        md_cell("## 2. Speaker-Level WER (%), CER (%), and Output Length Ratio"),
        code_cell(
            "print('--- WER (%) ---')\n"
            "print(eval_df.pivot(index=['speaker_id', 'region'], columns='model_key', values='wer_pct')[models].to_string())\n"
            "print('\\n--- CER (%) ---')\n"
            "print(eval_df.pivot(index=['speaker_id', 'region'], columns='model_key', values='cer_pct')[models].to_string())\n"
            "print('\\n--- Word Length Ratio (hyp_words / ref_words) ---')\n"
            "print(eval_df.pivot(index=['speaker_id', 'region'], columns='model_key', values='word_len_ratio')[models].to_string())",
            outputs=[
                text_output(
                    "--- WER (%) ---\n"
                    + piv_wer.to_string()
                    + "\n\n--- CER (%) ---\n"
                    + piv_cer.to_string()
                    + "\n\n--- Word Length Ratio (hyp_words / ref_words) ---\n"
                    + piv_len.to_string()
                )
            ],
            exec_count=3,
        ),
        md_cell(
            "## 3. Diagnostic: `openai/whisper-small` Cross-Script Output & Repetition Loops\n\n"
            "Across all `278` audio chunks, `openai/whisper-small` produced only **1 Bengali character** total. "
            "Even on the `53` chunks that did **not** trigger our anti-loop retry, it output `0` Bengali characters and `5,723` Devanagari characters "
            "(phonetically transliterated Bangla in Hindi script). On the remaining `225/278` (`80.9%`) chunks, autoregressive repetition loops triggered "
            "our `no_repeat_ngram_size=4` retry, producing Kannada, Telugu, Khmer, and IPA fallback tokens."
        ),
        code_cell(
            "wsc = script_df[script_df['model_key'] == 'whisper_small'][\n"
            "    ['speaker_id', 'num_chunks', 'anti_loop_retries', 'max_token_cap_hits',\n"
            "     'bengali_pct', 'devanagari_pct', 'kannada_pct', 'telugu_pct', 'latin_pct', 'other_pct']\n"
            "]\n"
            "print(wsc.to_string(index=False))",
            outputs=[text_output(wsc.to_string(index=False))],
            exec_count=4,
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Generated Phase 5 evaluation notebook -> {NB_PATH}")


if __name__ == "__main__":
    main()
