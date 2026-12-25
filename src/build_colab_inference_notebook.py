"""
Generate `notebooks/02_colab_asr_inference.ipynb`:
A reproducible, beginner-friendly Google Colab T4 GPU notebook to run Phase 4
ASR inference across all 3 selected Bangla models on our 8 private 16 kHz mono
recordings without exposing private participant data publicly.
"""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = PROJECT_ROOT / "notebooks" / "02_colab_asr_inference.ipynb"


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
            "# Phase 4: Reproducible Multi-Model ASR Inference (Google Colab T4 GPU)\n\n"
            "**Project:** *Evaluating Automatic Speech Recognition Models for Regional Bangla Speech*\n\n"
            "This notebook executes our deterministic, pause-aligned ASR inference pipeline (`src/run_asr_inference.py`) "
            "across all **3 pretrained candidate models** on our **8 speakers (`S01`–`S08`, `278` pause-aligned chunks, `70.12` minutes)**:\n"
            "1. `openai/whisper-small` (`whisper_small`)\n"
            "2. `arijitx/wav2vec2-large-xlsr-bengali` (`wav2vec2_xlsr_bn`)\n"
            "3. `bengaliAI/BanglaConformer` (`bangla_conformer`)\n\n"
            "---\n"
            "### Quick Preparation Before Running (Takes 2 Minutes)\n"
            "1. On your computer, open `d:\\BLP-Research\\dataset\\audio_16k_mono\\` (the 8 resampled 16 kHz mono WAV files, ~128 MB total).\n"
            "2. Upload those 8 files (`S01.wav` through `S08.wav`) into a **private folder** in your Google Drive named:\n"
            "   `My Drive/BLP_ASR_Audio_16k/`\n"
            "3. In Google Colab, click **Runtime → Change runtime type → Hardware accelerator: T4 GPU → Save**.\n"
            "4. Run the cells below from top to bottom (**Runtime → Run all**)."
        ),
        md_cell("## Step 1: Verify GPU Hardware"),
        code_cell(
            "!nvidia-smi\n"
            "import torch\n"
            "assert torch.cuda.is_available(), 'No GPU detected! Go to Runtime -> Change runtime type -> T4 GPU.'\n"
            "print('Active GPU:', torch.cuda.get_device_name(0))"
        ),
        md_cell("## Step 2: Mount Private Google Drive & Clone Latest Research Pipeline"),
        code_cell(
            "from pathlib import Path\n"
            "from google.colab import drive\n\n"
            "drive.mount('/content/drive')\n\n"
            "# Adjust this path ONLY if you named your Drive folder differently\n"
            "DRIVE_AUDIO_DIR = Path('/content/drive/MyDrive/BLP_ASR_Audio_16k')\n"
            "DRIVE_RESULTS_DIR = Path('/content/drive/MyDrive/BLP_ASR_Results')\n"
            "DRIVE_PRED_DIR = DRIVE_RESULTS_DIR / 'predictions'\n"
            "DRIVE_RUNTIME_CSV = DRIVE_RESULTS_DIR / 'inference_runtime_log.csv'\n\n"
            "DRIVE_PRED_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "wavs = sorted(DRIVE_AUDIO_DIR.glob('S0*.wav'))\n"
            "print(f'Found {len(wavs)} WAV files in {DRIVE_AUDIO_DIR}:', [w.name for w in wavs])\n"
            "assert len(wavs) == 8, f'Expected 8 WAV files (S01.wav..S08.wav) in {DRIVE_AUDIO_DIR}, found {len(wavs)}'\n\n"
            "%cd /content\n"
            "!rm -rf BLP_BanglaRegionalLanguageProcessing\n"
            "!git clone https://github.com/imranonweb/BLP_BanglaRegionalLanguageProcessing.git\n"
            "%cd /content/BLP_BanglaRegionalLanguageProcessing"
        ),
        md_cell(
            "## Step 3 (Stage A): Run Hugging Face Models (`whisper_small` & `wav2vec2_xlsr_bn`)\n\n"
            "We run the two Hugging Face `transformers` models first in Colab's clean default PyTorch environment "
            "before installing NVIDIA NeMo dependencies. Predictions are saved directly to Google Drive after every speaker."
        ),
        code_cell(
            "!pip install -q soundfile librosa transformers accelerate\n\n"
            "!python src/run_asr_inference.py \\\n"
            "    --models whisper_small wav2vec2_xlsr_bn \\\n"
            "    --audio-dir \"/content/drive/MyDrive/BLP_ASR_Audio_16k\" \\\n"
            "    --output-dir \"/content/drive/MyDrive/BLP_ASR_Results/predictions\" \\\n"
            "    --runtime-csv \"/content/drive/MyDrive/BLP_ASR_Results/inference_runtime_log.csv\" \\\n"
            "    --device cuda"
        ),
        md_cell(
            "## Step 4 (Stage B): Install NVIDIA NeMo & Run `bengaliAI/BanglaConformer`\n\n"
            "`bengaliAI/BanglaConformer` uses NVIDIA NeMo (`EncDecCTCModelBPE` with the `banglaBERT-large` 32k WordPiece vocabulary). "
            "Running `src/run_asr_inference.py` via `!python` launches a fresh subprocess that immediately sees the newly installed NeMo toolkit."
        ),
        code_cell(
            "!apt-get update -qq && apt-get install -y -qq libsndfile1 ffmpeg sox\n"
            "!pip install -q --upgrade pip wheel setuptools cython pybind11\n"
            "# Install youtokentome without build isolation first so Cython is visible on Python 3.11/3.12\n"
            "!pip install -q --no-build-isolation youtokentome || pip install -q git+https://github.com/gburlet/YouTokenToMe.git@dependencies\n"
            "!pip install -q \"nemo_toolkit[asr]\"\n\n"
            "!python src/run_asr_inference.py \\\n"
            "    --models bangla_conformer \\\n"
            "    --audio-dir \"/content/drive/MyDrive/BLP_ASR_Audio_16k\" \\\n"
            "    --output-dir \"/content/drive/MyDrive/BLP_ASR_Results/predictions\" \\\n"
            "    --runtime-csv \"/content/drive/MyDrive/BLP_ASR_Results/inference_runtime_log.csv\" \\\n"
            "    --device cuda"
        ),
        md_cell(
            "## Step 5: Verify All 24 Predictions & Download Results Bundle\n\n"
            "Once downloaded (`BLP_Phase4_Predictions.zip`), extract its contents into `d:\\BLP-Research\\results\\` on your local PC:\n"
            "- `results/predictions/whisper_small/S01.txt` ... `S08.txt`\n"
            "- `results/predictions/wav2vec2_xlsr_bn/S01.txt` ... `S08.txt`\n"
            "- `results/predictions/bangla_conformer/S01.txt` ... `S08.txt`\n"
            "- `results/metrics/inference_runtime_log.csv`"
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
            "expected_models = ['whisper_small', 'wav2vec2_xlsr_bn', 'bangla_conformer']\n"
            "expected_speakers = [f'S0{i}' for i in range(1, 9)]\n\n"
            "missing = []\n"
            "for m in expected_models:\n"
            "    for s in expected_speakers:\n"
            "        p = PRED_DIR / m / f'{s}.txt'\n"
            "        if not p.exists() or p.stat().st_size == 0:\n"
            "            missing.append(f'{m}/{s}.txt')\n\n"
            "print('Missing or empty prediction files:', missing if missing else 'NONE (All 24/24 complete!)')\n\n"
            "if RT_CSV.exists():\n"
            "    rt_df = pd.read_csv(RT_CSV)\n"
            "    print('\\n=== Runtime & Speed Summary by Model ===')\n"
            "    print(rt_df.groupby('model_key')[['audio_duration_sec', 'inference_time_sec', 'real_time_factor', 'predicted_word_count']].agg({\n"
            "        'audio_duration_sec': 'sum',\n"
            "        'inference_time_sec': 'sum',\n"
            "        'real_time_factor': 'mean',\n"
            "        'predicted_word_count': 'sum',\n"
            "    }))\n\n"
            "zip_path = Path('/content/BLP_Phase4_Predictions.zip')\n"
            "with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:\n"
            "    for file_p in sorted(PRED_DIR.rglob('*')):\n"
            "        if file_p.is_file():\n"
            "            zf.write(file_p, arcname=str(Path('predictions') / file_p.relative_to(PRED_DIR)))\n"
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
    print(f"[OK] Generated Colab GPU inference notebook -> {NB_PATH}")


if __name__ == "__main__":
    main()
