"""
Generate `notebooks/04_colab_upgraded_whisper_models.ipynb`:
A fast, dedicated Google Colab T4 GPU notebook to run the 3 upgraded
Bengali/Regional Whisper checkpoints on the exact same 278 pause-aligned
chunks (`inference_chunks_manifest.csv`) without touching our 3 initial
baseline predictions.
"""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = PROJECT_ROOT / "notebooks" / "04_colab_upgraded_whisper_models.ipynb"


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
            "# Phase 4B: Upgraded Bangla & Regional Whisper Inference (Google Colab T4 GPU)\n\n"
            "**Project:** *Evaluating Automatic Speech Recognition Models for Regional Bangla Speech*\n\n"
            "Runs **3 fine-tuned Bengali & Regional Whisper models** on the **exact same 278 pause-aligned chunks** "
            "(`results/metrics/inference_chunks_manifest.csv`) as our 3 initial baselines:\n"
            "1. **`bangla_asr_whisper_small`** (`bangla-speech-processing/BanglaASR`, MIT — Whisper-Small fine-tuned on ~400h Common Voice Bengali)\n"
            "2. **`tugstugi_whisper_medium`** (`bengaliAI/tugstugi_bengaliai-asr_whisper-medium`, Apache-2.0 — General Bangla Whisper-Medium)\n"
            "3. **`tugstugi_regional_whisper_medium`** (`bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium`, Apache-2.0 — Regional Bangla Whisper-Medium, Ben-10 / IJCNLP-AACL 2025)\n\n"
            "---\n"
            "**No NeMo needed!** All 3 models run cleanly with Hugging Face `transformers` on a free **T4 GPU**.\n"
            "Your existing Google Drive folder `My Drive/BLP_ASR_Audio_16k/` is already ready — just select **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**!"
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
            "## Step 3: Run All 3 Upgraded Bangla & Regional Whisper Models\n\n"
            "Watch the `BN_script=` column printed after every speaker — it should be close to **`100.0%`** "
            "(fixing the `0.0%` Bengali script issue from zero-shot `openai/whisper-small`!)."
        ),
        code_cell(
            "!pip install -q soundfile librosa transformers accelerate\n\n"
            "!python src/run_asr_inference.py \\\n"
            "    --models bangla_asr_whisper_small tugstugi_whisper_medium tugstugi_regional_whisper_medium \\\n"
            "    --audio-dir \"/content/drive/MyDrive/BLP_ASR_Audio_16k\" \\\n"
            "    --output-dir \"/content/drive/MyDrive/BLP_ASR_Results/predictions\" \\\n"
            "    --runtime-csv \"/content/drive/MyDrive/BLP_ASR_Results/inference_runtime_log.csv\" \\\n"
            "    --device cuda \\\n"
            "    --overwrite"
        ),
        md_cell(
            "## Step 4: Verify All 24 New Predictions & Download Results Bundle\n\n"
            "Extract **`BLP_Phase4B_Upgraded_Predictions.zip`** directly into **`d:\\BLP-Research\\results\\`**. "
            "It contains only the 3 new model folders plus the updated `inference_runtime_log.csv`, so your previous 3 baseline predictions remain untouched."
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
            "new_models = ['bangla_asr_whisper_small', 'tugstugi_whisper_medium', 'tugstugi_regional_whisper_medium']\n"
            "expected_speakers = [f'S0{i}' for i in range(1, 9)]\n\n"
            "missing = []\n"
            "for m in new_models:\n"
            "    for s in expected_speakers:\n"
            "        p = PRED_DIR / m / f'{s}.txt'\n"
            "        if not p.exists() or p.stat().st_size == 0:\n"
            "            missing.append(f'{m}/{s}.txt')\n\n"
            "print('Missing or empty new prediction files:', missing if missing else 'NONE (All 24/24 complete!)')\n\n"
            "if RT_CSV.exists():\n"
            "    rt_df = pd.read_csv(RT_CSV)\n"
            "    print('\\n=== Runtime & Speed Summary (All Logged Models) ===')\n"
            "    print(rt_df.groupby('model_key')[['audio_duration_sec', 'inference_time_sec', 'real_time_factor', 'predicted_word_count']].agg({\n"
            "        'audio_duration_sec': 'sum',\n"
            "        'inference_time_sec': 'sum',\n"
            "        'real_time_factor': 'mean',\n"
            "        'predicted_word_count': 'sum',\n"
            "    }))\n\n"
            "zip_path = Path('/content/BLP_Phase4B_Upgraded_Predictions.zip')\n"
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
    print(f"[OK] Generated upgraded Colab notebook -> {NB_PATH}")


if __name__ == "__main__":
    main()
