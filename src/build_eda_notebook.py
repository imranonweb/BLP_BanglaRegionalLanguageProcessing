"""
Generate a clean, self-contained, pre-populated Jupyter Notebook for Phase 2:
`notebooks/01_audio_exploratory_analysis.ipynb`.

Embeds real outputs from `results/metrics/audio_eda_statistics.csv` so the
notebook renders immediately on GitHub and VS Code while remaining 100%
re-executable locally.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDA_CSV = PROJECT_ROOT / "results" / "metrics" / "audio_eda_statistics.csv"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
NB_PATH = PROJECT_ROOT / "notebooks" / "01_audio_exploratory_analysis.ipynb"


def md_cell(source: str) -> dict:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(source: str, outputs: list | None = None, exec_count: int | None = 1) -> dict:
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


def image_output(png_path: Path) -> dict:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return {
        "data": {"image/png": b64, "text/plain": [f"<Figure: {png_path.name}>"]},
        "metadata": {},
        "output_type": "display_data",
    }


def main() -> None:
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(EDA_CSV)

    summary_cols = [
        "speaker_id",
        "region",
        "duration_sec",
        "speech_ratio_pct",
        "silence_ratio_pct",
        "rms_dbfs",
        "noise_floor_l10_dbfs",
        "estimated_snr_db",
        "num_speech_bursts",
        "median_burst_sec",
        "max_burst_sec",
    ]
    summary_text = df[summary_cols].to_string(index=False)

    corpus_stats_text = (
        f"Total Speakers: {len(df)} across {df['region'].nunique()} districts\n"
        f"Total Duration: {df['duration_sec'].sum():.2f} s ({df['duration_sec'].sum()/60:.2f} min)\n"
        f"Active Speech : {df['active_speech_sec'].sum():.2f} s ({df['active_speech_sec'].sum()/60:.2f} min, "
        f"{100*df['active_speech_sec'].sum()/df['duration_sec'].sum():.1f}%)\n"
        f"Total Silence : {df['silence_sec'].sum():.2f} s ({df['silence_sec'].sum()/60:.2f} min, "
        f"{100*df['silence_sec'].sum()/df['duration_sec'].sum():.1f}%)\n"
        f"Hard Clipping : {df['hard_clipping_pct'].max():.4f}% max across all files\n"
        f"Total Bursts  : {df['num_speech_bursts'].sum()} natural speech bursts (>=350 ms pause split)"
    )

    cells = [
        md_cell(
            "# Phase 2: Exploratory Audio Analysis (EDA) — Regional Bangla Speech\n\n"
            "This notebook examines the acoustic, dynamic-range, silence, and stereo-channel properties of our "
            "8 regional Bangla interview recordings (`S01`–`S08`) prior to forced alignment and ASR inference.\n\n"
            "**Scientific Rules Observed:**\n"
            "- Original `48 kHz` stereo recordings (`dataset/raw_audio/`) remain completely untouched.\n"
            "- Analysis inspects both raw stereo properties and the `16 kHz` mono working copies (`dataset/audio_16k_mono/`).\n"
            "- No automatic denoising, gain normalization, or destructive silence stripping is applied."
        ),
        code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "EDA_CSV = PROJECT_ROOT / 'results' / 'metrics' / 'audio_eda_statistics.csv'\n"
            "FIG_DIR = PROJECT_ROOT / 'results' / 'figures'\n\n"
            "eda_df = pd.read_csv(EDA_CSV)\n"
            "print(eda_df[['speaker_id', 'region', 'duration_sec', 'speech_ratio_pct', 'silence_ratio_pct',\n"
            "              'rms_dbfs', 'noise_floor_l10_dbfs', 'estimated_snr_db',\n"
            "              'num_speech_bursts', 'median_burst_sec', 'max_burst_sec']].to_string(index=False))",
            outputs=[text_output(summary_text)],
            exec_count=1,
        ),
        md_cell("## 1. Corpus-Level Acoustic Summary"),
        code_cell(
            "print(f\"Total Speakers: {len(eda_df)} across {eda_df['region'].nunique()} districts\")\n"
            "print(f\"Total Duration: {eda_df['duration_sec'].sum():.2f} s ({eda_df['duration_sec'].sum()/60:.2f} min)\")\n"
            "print(f\"Active Speech : {eda_df['active_speech_sec'].sum():.2f} s ({eda_df['active_speech_sec'].sum()/60:.2f} min, \"\n"
            "      f\"{100*eda_df['active_speech_sec'].sum()/eda_df['duration_sec'].sum():.1f}%)\")\n"
            "print(f\"Total Silence : {eda_df['silence_sec'].sum():.2f} s ({eda_df['silence_sec'].sum()/60:.2f} min, \"\n"
            "      f\"{100*eda_df['silence_sec'].sum()/eda_df['duration_sec'].sum():.1f}%)\")\n"
            "print(f\"Hard Clipping : {eda_df['hard_clipping_pct'].max():.4f}% max across all files\")\n"
            "print(f\"Total Bursts  : {eda_df['num_speech_bursts'].sum()} natural speech bursts (>=350 ms pause split)\")",
            outputs=[text_output(corpus_stats_text)],
            exec_count=2,
        ),
        md_cell(
            "## 2. Duration & Speech Activity Breakdown\n\n"
            "`S03` (Narayanganj) exhibits the highest pause ratio (`42.1%` silence), whereas `S07` (Jhenaidah) and "
            "`S08` (Chandpur) contain continuous monologues (`>90%` active speech)."
        ),
        code_cell(
            "display(Image(filename=str(FIG_DIR / 'fig01_duration_and_speech_activity.png')))",
            outputs=[image_output(FIG_DIR / "fig01_duration_and_speech_activity.png")],
            exec_count=3,
        ),
        md_cell(
            "## 3. Signal Levels, Noise Floor, and Estimated SNR\n\n"
            "- **Zero clipping** occurs across all 8 files.\n"
            "- `S03` and `S04` exhibit `-89 dBFS` 10th-percentile noise floors, indicating hardware/software noise gating during pauses.\n"
            "- `S01` (Kushtia) has the highest ambient background noise floor (`-35.12 dBFS`, `SNR ~ 15.6 dB`), while `S06` (Khulna) has the lowest average speech volume (`RMS = -25.71 dBFS`)."
        ),
        code_cell(
            "display(Image(filename=str(FIG_DIR / 'fig02_acoustic_level_and_snr_profile.png')))",
            outputs=[image_output(FIG_DIR / "fig02_acoustic_level_and_snr_profile.png")],
            exec_count=4,
        ),
        md_cell(
            "## 4. Speech Burst & Pause Distributions vs. ASR Context Windows\n\n"
            "Natural pauses (`>= 350 ms`, median `0.65 s`) divide the recordings into short phrases (median `1.3–3.8 s`). "
            "Only `S08` (Chandpur) has bursts exceeding Whisper's `30 s` window (`max = 39.75 s`), confirming that pause-guided "
            "grouping into `5–15 s` segments will safely fit all three candidate ASR models."
        ),
        code_cell(
            "display(Image(filename=str(FIG_DIR / 'fig03_utterance_and_pause_distributions.png')))",
            outputs=[image_output(FIG_DIR / "fig03_utterance_and_pause_distributions.png")],
            exec_count=5,
        ),
        md_cell(
            "## 5. Stereo Channel Energy Balance (Testing Dual-Mic vs. Single Stereo Array)\n\n"
            "While `S03`, `S04`, and `S08` are identical dual-mono (`L - R = 0 dB`), the five distinct-stereo files "
            "(`S01`, `S02`, `S05`, `S06`, `S07`) show tight `L - R` standard deviations (`1.2–2.3 dB`) rather than alternating "
            "`+/- 20 dB` channel switching. This confirms a single stereo microphone array capturing room acoustics for both voices, "
            "validating balanced `(L + R) / 2` downmixing and motivating transcript-aligned speaker-turn segmentation in Phase 4."
        ),
        code_cell(
            "display(Image(filename=str(FIG_DIR / 'fig04_stereo_channel_dynamics.png')))",
            outputs=[image_output(FIG_DIR / "fig04_stereo_channel_dynamics.png")],
            exec_count=6,
        ),
    ]

    nb_json = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    NB_PATH.write_text(json.dumps(nb_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Generated populated notebook -> {NB_PATH}")


if __name__ == "__main__":
    main()
