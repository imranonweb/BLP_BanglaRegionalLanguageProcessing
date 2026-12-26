"""
Generate `notebooks/05_colab_final_large_models.ipynb`:
Runs the final 2 next-generation Bengali Whisper challengers on Colab T4 GPU
to complete our 8-model benchmark on the exact same 278 pause-aligned chunks:
1. `buzzasr_bengali` (`BuzzASR/bengali`, MIT — Whisper-Large-v3 with native Bengali tokenizer)
2. `whisper_large_v3_turbo_bn` (`mozilla-ai/whisper-large-v3-turbo-bn`, Common Voice 21 Bengali)
"""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = PROJECT_ROOT / "notebooks" / "05_colab_final_large_models.ipynb"


def md_cell(source: str) -> dict:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(source: str) -> dict:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def main() -> None:
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)

    cells = [
        md_cell(
            "# Phase 4C: Final 2 Next-Gen Bangla Whisper Challengers (Colab T4 GPU)\n\n"
            "**Project:** *Evaluating Automatic Speech Recognition Models for Regional Bangla Speech*\n\n"
            "Completes our **final 8-model benchmark** on the **exact same 278 pause-aligned chunks** "
            "(`results/metrics/inference_chunks_manifest.csv`):\n"
            "1. **`buzzasr_bengali`** (`BuzzASR/bengali`, MIT, EMNLP 2026 Findings — `whisper-large-v3` with native Bengali tokenizer replacement)\n"
            "2. **`whisper_large_v3_turbo_bn`** (`mozilla-ai/whisper-large-v3-turbo-bn` — `whisper-large-v3-turbo` fine-tuned on Common Voice 21 Bengali)\n\n"
            "Your existing `My Drive/BLP_ASR_Audio_16k/` folder is already ready! "
            "Select **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**."
        ),
        md_cell("## Step 1: Verify GPU Hardware"),
        code_cell(
            "!nvidia-smi\n"
            "import torch\n"
            "assert torch.cuda.is_available(), 'No GPU detected! Go to Runtime -> Change runtime type -> T4 GPU.'\n"
            "print('Active GPU:', torch.cuda.get_device_name(0))"
        ),
        md_cell("## Step 2: Mount Google Drive & Clone Latest Pipeline"),
        code_cell(
            "from pathlib import Path\n"
            "from google.colab import drive\n\n"
            "drive.mount('/content/drive')\n\n"
            "DRIVE_AUDIO_DIR = Path('/content/drive/MyDrive/BLP_ASR_Audio_16k')\n"
            "DRIVE_RESULTS_DIR = Path('/content/drive/MyDrive/BLP_ASR_Results')\n"
            "DRIVE_PRED_DIR = DRIVE_RESULTS_DIR / 'predictions'\n"
            "DRIVE_RUNTIME_CSV = DRIVE_RESULTS_DIR / 'inference_runtime_log.csv'\n\n"
            "DRIVE_PRED_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "wavs = sorted(DRIVE_AUDIO_DIR.glob('S0*.wav'))\n"
            "print(f'Found {len(wavs)} WAV files:', [w.name for w in wavs])\n"
            "assert len(wavs) == 8, f'Expected 8 WAV files in {DRIVE_AUDIO_DIR}, found {len(wavs)}'\n\n"
            "%cd /content\n"
            "!rm -rf BLP_BanglaRegionalLanguageProcessing\n"
            "!git clone https://github.com/imranonweb/BLP_BanglaRegionalLanguageProcessing.git\n"
            "%cd /content/BLP_BanglaRegionalLanguageProcessing"
        ),
        md_cell(
            "## Step 3: Run `BuzzASR/bengali` & `mozilla-ai/whisper-large-v3-turbo-bn`\n\n"
            "Note: `BuzzASR/bengali` automatically keeps its native monolingual Bengali tokenizer & `generation_config.json`."
        ),
        code_cell(
            "!pip install -q soundfile librosa transformers accelerate\n\n"
            "!python src/run_asr_inference.py \\\n"
            "    --models buzzasr_bengali whisper_large_v3_turbo_bn \\\n"
            "    --audio-dir \"/content/drive/MyDrive/BLP_ASR_Audio_16k\" \\\n"
            "    --output-dir \"/content/drive/MyDrive/BLP_ASR_Results/predictions\" \\\n"
            "    --runtime-csv \"/content/drive/MyDrive/BLP_ASR_Results/inference_runtime_log.csv\" \\\n"
            "    --device cuda"
        ),
        md_cell(
            "## Step 4: Verify All 16 New Predictions & Download Results Bundle\n\n"
            "Extract **`BLP_Phase4C_Final2_Predictions.zip`** directly into **`d:\\BLP-Research\\results\\`**. "
            "Your 6 previous model folders remain completely untouched!"
        ),
        code_cell(
            "import shutil\n"
            "import zipfile\n"
            "import pandas as pd\n"
            "from pathlib import Path\n"
            "from google.colab import files\n\n"
            "RES_ROOT = Path('/content/drive/MyDrive/BLP_ASR_Results')\n"
            "PRED_DIR = RES_ROOT / 'predictions'\n"
            "RT_CSV = RES_ROOT / 'inference_runtime_log.csv'\n\n"
            "new_models = ['buzzasr_bengali', 'whisper_large_v3_turbo_bn']\n"
            "expected_speakers = [f'S0{i}' for i in range(1, 9)]\n\n"
            "missing = []\n"
            "for m in new_models:\n"
            "    for s in expected_speakers:\n"
            "        p = PRED_DIR / m / f'{s}.txt'\n"
            "        if not p.exists() or p.stat().st_size == 0:\n"
            "            missing.append(f'{m}/{s}.txt')\n\n"
            "print('Missing or empty new prediction files:', missing if missing else 'NONE (All 16/16 complete!)')\n\n"
            "if RT_CSV.exists():\n"
            "    rt_df = pd.read_csv(RT_CSV)\n"
            "    print('\\n=== Runtime & Speed Summary (All Logged Models) ===')\n"
            "    print(rt_df.groupby('model_key')[['audio_duration_sec', 'inference_time_sec', 'real_time_factor', 'predicted_word_count']].agg({\n"
            "        'audio_duration_sec': 'sum',\n"
            "        'inference_time_sec': 'sum',\n"
            "        'real_time_factor': 'mean',\n"
            "        'predicted_word_count': 'sum',\n"
            "    }))\n\n"
            "zip_path = Path('/content/BLP_Phase4C_Final2_Predictions.zip')\n"
            "with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:\n"
            "    for m in new_models:\n"
            "        m_dir = PRED_DIR / m\n"
            "        if m_dir.exists():\n"
            "            for file_p in sorted(m_dir.rglob('*')):\n"
            "                if file_p.is_file():\n"
            "                    zf.write(file_p, arcname=str(Path('predictions') / file_p.relative_to(PRED_DIR)))\n"
            "    if RT_CSV.exists():\n"
            "        zf.write(RT_CSV, arcname='metrics/inference_runtime_log.csv')\n\n"
            "shutil.copy2(zip_path, RES_ROOT / zip_path.name)\n"
            "print(f'\\nSaved backup ZIP to Google Drive: {RES_ROOT / zip_path.name}')\n"
            "files.download(str(zip_path))"
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    NB_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Generated final 2-model Colab notebook -> {NB_PATH}")


if __name__ == "__main__":
    main()
