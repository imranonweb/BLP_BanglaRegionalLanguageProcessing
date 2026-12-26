"""
Phase 4: Reproducible Multi-Model ASR Inference Pipeline for Regional Bangla Speech.

Supported Pretrained Checkpoints:
1. `whisper_small`    -> `openai/whisper-small` (Hugging Face transformers)
2. `wav2vec2_xlsr_bn` -> `arijitx/wav2vec2-large-xlsr-bengali` (Hugging Face transformers)
3. `bangla_conformer` -> `bengaliAI/BanglaConformer` (NVIDIA NeMo EncDecCTCModelBPE)

Design Guarantees:
- Deterministic Chunk Input: Reads `results/metrics/inference_chunks_manifest.csv`
  so all 3 models transcribe the exact same sample-aligned 16 kHz mono windows.
- Fault-Tolerant & Non-Destructive: Never overwrites existing speaker `.txt`
  predictions unless `--overwrite` is passed; commits each speaker's `.txt` and
  timestamped `.jsonl` immediately to disk so partial runs are never lost.
- Full Provenance Logging: Captures execution wall-clock time, Real-Time Factor
  (RTF), GPU/CPU hardware specs, library versions, and decoding hyperparameters
  in `results/predictions/<model_key>/run_metadata.json` and
  `results/metrics/inference_runtime_log.csv`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIO_DIR = PROJECT_ROOT / "dataset" / "audio_16k_mono"
DEFAULT_MANIFEST = PROJECT_ROOT / "results" / "metrics" / "inference_chunks_manifest.csv"
DEFAULT_PRED_DIR = PROJECT_ROOT / "results" / "predictions"
DEFAULT_RUNTIME_CSV = PROJECT_ROOT / "results" / "metrics" / "inference_runtime_log.csv"

MODEL_REGISTRY: Dict[str, str] = {
    "whisper_small": "openai/whisper-small",
    "wav2vec2_xlsr_bn": "arijitx/wav2vec2-large-xlsr-bengali",
    "bangla_conformer": "bengaliAI/BanglaConformer",
    "bangla_asr_whisper_small": "bangla-speech-processing/BanglaASR",
    "tugstugi_whisper_medium": "bengaliAI/tugstugi_bengaliai-asr_whisper-medium",
    "tugstugi_regional_whisper_medium": "bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium",
    "buzzasr_bengali": "BuzzASR/bengali",
    "whisper_large_v3_turbo_bn": "mozilla-ai/whisper-large-v3-turbo-bn",
}

WHISPER_MODELS = {
    "whisper_small",
    "bangla_asr_whisper_small",
    "tugstugi_whisper_medium",
    "tugstugi_regional_whisper_medium",
    "buzzasr_bengali",
    "whisper_large_v3_turbo_bn",
}

# Monolingual checkpoints with replaced native tokenizers (do NOT overwrite generation_config or force multilingual tags)
MONOLINGUAL_CUSTOM_TOKENIZER_WHISPER = {
    "buzzasr_bengali",
}


def get_hardware_info(requested_device: str = "auto") -> Dict[str, object]:
    """Resolve PyTorch device and collect hardware/software provenance metadata."""
    import torch

    if requested_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = requested_device

    gpu_name = None
    gpu_vram_gb = None
    if device.startswith("cuda") and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        gpu_vram_gb = round(props.total_memory / (1024 ** 3), 2)

    return {
        "device": device,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
    }


def has_excessive_ngram_repetition(text: str, n: int = 4, max_repeats: int = 4) -> bool:
    """Detect degenerate autoregressive repetition loops in Seq2Seq outputs."""
    words = text.split()
    if len(words) < n * max_repeats:
        return False
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    most_common_cnt = Counter(ngrams).most_common(1)[0][1]
    return most_common_cnt > max_repeats


def bengali_script_ratio_pct(text: str) -> float:
    """Compute share of alphabetic characters in the Bengali Unicode block (no PII logged)."""
    alpha = [c for c in text if not c.isspace() and (c.isalpha() or 0x0900 <= ord(c) <= 0x0DFF)]
    if not alpha:
        return 0.0
    bn = sum(1 for c in alpha if 0x0980 <= ord(c) <= 0x09FF)
    return round(100.0 * bn / len(alpha), 1)


def build_whisper_transcriber(
    checkpoint: str, device: str, model_key: str = ""
) -> Tuple[Callable[[List[np.ndarray]], List[Tuple[str, Dict[str, object]]]], Dict[str, object]]:
    """
    Initialize a Whisper checkpoint in deterministic Bengali transcription mode.

    Important Notes:
    - Do NOT use `no_repeat_ngram_size` on Whisper for multi-byte UTF-8 scripts
      like Bengali: banning repeated BPE tokens blocks valid UTF-8 continuation
      bytes mid-character, producing corrupted `\\ufffd` replacement characters.
    - `BuzzASR/bengali` replaces the multilingual tokenizer with a native
      monolingual Bengali tokenizer (custom `decoder_start_token_id=51866`);
      preserve its own `generation_config.json` and call `generate()` directly
      without passing multilingual `language`/`task` token arguments.
    - Standard multilingual checkpoints missing `lang_to_id` in `transformers 5.x`
      fall back to their matching official OpenAI `GenerationConfig`.
    """
    import torch
    import transformers
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, GenerationConfig

    is_custom_mono = model_key in MONOLINGUAL_CUSTOM_TOKENIZER_WHISPER
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(checkpoint)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(checkpoint, torch_dtype=dtype)
    model.to(device)
    model.eval()

    if not is_custom_mono:
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is None or getattr(gen_cfg, "lang_to_id", None) is None:
            ckpt_low = checkpoint.lower()
            if "turbo" in ckpt_low:
                base_gen_id = "openai/whisper-large-v3-turbo"
            elif "large-v3" in ckpt_low:
                base_gen_id = "openai/whisper-large-v3"
            elif "medium" in ckpt_low:
                base_gen_id = "openai/whisper-medium"
            else:
                base_gen_id = "openai/whisper-small"
            print(f"[INFO] Patching missing lang_to_id using GenerationConfig from {base_gen_id}")
            model.generation_config = GenerationConfig.from_pretrained(base_gen_id)

        try:
            model.generation_config.forced_decoder_ids = None
            model.generation_config.language = "bn"
            model.generation_config.task = "transcribe"
        except Exception:
            pass

    def run_generate(input_features: "torch.Tensor", **extra_kwargs) -> "torch.Tensor":
        kwargs = {
            "max_new_tokens": 300,
            "num_beams": 1,
            "do_sample": False,
            **extra_kwargs,
        }
        if is_custom_mono:
            return model.generate(input_features, **kwargs)
        try:
            return model.generate(input_features, language="bn", task="transcribe", **kwargs)
        except (TypeError, ValueError, AttributeError):
            try:
                forced_ids = processor.get_decoder_prompt_ids(language="bn", task="transcribe")
                return model.generate(input_features, forced_decoder_ids=forced_ids, **kwargs)
            except Exception:
                return model.generate(input_features, **kwargs)

    config_meta = {
        "framework": "transformers",
        "transformers_version": transformers.__version__,
        "dtype": str(dtype),
        "custom_monolingual_tokenizer": is_custom_mono,
        "language": "bn",
        "task": "transcribe",
        "num_beams": 1,
        "do_sample": False,
        "max_new_tokens": 300,
        "no_repeat_ngram_size": None,
        "anti_loop_fallback_repetition_penalty": 1.15,
    }

    def transcribe_chunks(chunks: List[np.ndarray]) -> List[Tuple[str, Dict[str, object]]]:
        results: List[Tuple[str, Dict[str, object]]] = []
        for wav in chunks:
            inputs = processor(
                wav.astype(np.float32),
                sampling_rate=16_000,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(device=device, dtype=dtype)

            with torch.no_grad():
                gen_ids = run_generate(input_features)

            text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
            retried = False

            # Safe anti-loop fallback using gentle repetition_penalty (preserves valid UTF-8 byte sequences!)
            if has_excessive_ngram_repetition(text):
                retried = True
                with torch.no_grad():
                    gen_ids = run_generate(input_features, repetition_penalty=1.15)
                text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

            results.append((text, {"generated_tokens": int(gen_ids.shape[-1]), "anti_loop_retry": retried}))
        return results

    return transcribe_chunks, config_meta


def build_wav2vec2_transcriber(
    checkpoint: str, device: str
) -> Tuple[Callable[[List[np.ndarray]], List[Tuple[str, Dict[str, object]]]], Dict[str, object]]:
    """Initialize `arijitx/wav2vec2-large-xlsr-bengali` greedy character-CTC decoder."""
    import torch
    import transformers
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    processor = Wav2Vec2Processor.from_pretrained(checkpoint)
    model = Wav2Vec2ForCTC.from_pretrained(checkpoint)
    model.to(device)
    model.eval()

    config_meta = {
        "framework": "transformers",
        "transformers_version": transformers.__version__,
        "decoding": "greedy_ctc_argmax",
        "vocab_size": int(model.config.vocab_size),
    }

    def transcribe_chunks(chunks: List[np.ndarray]) -> List[Tuple[str, Dict[str, object]]]:
        results: List[Tuple[str, Dict[str, object]]] = []
        for wav in chunks:
            inputs = processor(
                wav.astype(np.float32),
                sampling_rate=16_000,
                return_tensors="pt",
                padding=True,
            )
            input_values = inputs.input_values.to(device)
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            with torch.no_grad():
                logits = model(input_values, attention_mask=attention_mask).logits

            pred_ids = torch.argmax(logits, dim=-1)
            raw_text = processor.batch_decode(pred_ids)[0]
            clean_text = raw_text.replace("[PAD]", "").replace("[UNK]", " ").strip()
            clean_text = " ".join(clean_text.split())
            results.append((clean_text, {"num_frames": int(logits.shape[1])}))
        return results

    return transcribe_chunks, config_meta


def build_bangla_conformer_transcriber(
    checkpoint: str, device: str
) -> Tuple[Callable[[List[np.ndarray]], List[Tuple[str, Dict[str, object]]]], Dict[str, object]]:
    """Initialize `bengaliAI/BanglaConformer` via NVIDIA NeMo (`EncDecCTCModelBPE`)."""
    import nemo
    import nemo.collections.asr as nemo_asr
    import torch

    try:
        asr_model = nemo_asr.models.EncDecCTCModelBPE.from_pretrained(checkpoint)
    except Exception as primary_exc:
        print(f"[INFO] `from_pretrained` raised ({primary_exc}); falling back to direct `.nemo` download + `restore_from`...")
        from huggingface_hub import hf_hub_download, list_repo_files

        repo_files = list_repo_files(checkpoint)
        nemo_files = [f for f in repo_files if f.endswith(".nemo")]
        if not nemo_files:
            raise FileNotFoundError(f"No .nemo checkpoint found in Hugging Face repo {checkpoint}") from primary_exc
        chosen_nemo = "BanglaConformer.nemo" if "BanglaConformer.nemo" in nemo_files else nemo_files[0]
        local_nemo_path = hf_hub_download(repo_id=checkpoint, filename=chosen_nemo)
        asr_model = nemo_asr.models.ASRModel.restore_from(restore_path=local_nemo_path)

    asr_model = asr_model.to(device)
    asr_model.eval()

    config_meta = {
        "framework": "nemo_toolkit",
        "nemo_version": nemo.__version__,
        "model_class": "EncDecCTCModelBPE",
        "decoding": "greedy_ctc_bpe",
    }

    def extract_text(item: object) -> str:
        if isinstance(item, str):
            return item.strip()
        if hasattr(item, "text"):
            return str(getattr(item, "text")).strip()
        return str(item).strip()

    def transcribe_chunks(chunks: List[np.ndarray]) -> List[Tuple[str, Dict[str, object]]]:
        with tempfile.TemporaryDirectory(prefix="nemo_bn_chunks_") as tmp_dir:
            tmp_paths: List[str] = []
            for idx, wav in enumerate(chunks):
                p = Path(tmp_dir) / f"chunk_{idx:04d}.wav"
                sf.write(str(p), wav, 16_000, subtype="PCM_16")
                tmp_paths.append(str(p))

            with torch.no_grad():
                try:
                    raw_preds = asr_model.transcribe(paths2audio_files=tmp_paths, batch_size=8)
                except TypeError:
                    raw_preds = asr_model.transcribe(tmp_paths, batch_size=8)

            # In some NeMo versions with RNNT/CTC tuple outputs, raw_preds may be a tuple (texts, ...)
            if isinstance(raw_preds, tuple):
                raw_preds = raw_preds[0]

            results: List[Tuple[str, Dict[str, object]]] = []
            for pred in raw_preds:
                results.append((extract_text(pred), {}))
            return results

    return transcribe_chunks, config_meta


def run_single_model(
    model_key: str,
    audio_dir: Path,
    manifest_df: pd.DataFrame,
    pred_root: Path,
    runtime_csv: Path,
    device_arg: str = "auto",
    speakers_filter: Optional[List[str]] = None,
    overwrite: bool = False,
) -> None:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key '{model_key}'. Valid keys: {list(MODEL_REGISTRY)}")

    checkpoint = MODEL_REGISTRY[model_key]
    hw_info = get_hardware_info(device_arg)
    device = str(hw_info["device"])

    print("=" * 72)
    print(f"MODEL INFERENCE: {model_key} ({checkpoint}) on {device.upper()}")
    if hw_info["gpu_name"]:
        print(f"GPU Detected   : {hw_info['gpu_name']} ({hw_info['gpu_vram_gb']} GB VRAM)")
    print("=" * 72)

    model_out_dir = pred_root / model_key
    model_out_dir.mkdir(parents=True, exist_ok=True)

    all_speakers = sorted(manifest_df["speaker_id"].unique().tolist())
    target_speakers = (
        [s for s in all_speakers if s in set(speakers_filter)]
        if speakers_filter
        else all_speakers
    )

    # Check if all target speakers are already completed before loading heavy model weights
    pending_speakers = [
        sid for sid in target_speakers
        if overwrite or not (model_out_dir / f"{sid}.txt").exists()
    ]
    if not pending_speakers:
        print(f"[SKIP] All target speakers already have predictions in {model_out_dir}. Pass --overwrite to re-run.")
        return

    t_load_start = time.perf_counter()
    if model_key in WHISPER_MODELS:
        transcribe_fn, model_cfg = build_whisper_transcriber(checkpoint, device, model_key=model_key)
    elif model_key == "wav2vec2_xlsr_bn":
        transcribe_fn, model_cfg = build_wav2vec2_transcriber(checkpoint, device)
    elif model_key == "bangla_conformer":
        transcribe_fn, model_cfg = build_bangla_conformer_transcriber(checkpoint, device)
    else:
        raise RuntimeError(f"Unhandled model key: {model_key}")
    model_load_sec = round(time.perf_counter() - t_load_start, 2)
    print(f"[LOAD] Loaded {checkpoint} in {model_load_sec:.2f}s")

    runtime_rows: List[Dict[str, object]] = []
    speaker_failures: Dict[str, str] = {}

    for sid in target_speakers:
        out_txt_path = model_out_dir / f"{sid}.txt"
        out_jsonl_path = model_out_dir / f"chunks_{sid}.jsonl"

        if out_txt_path.exists() and not overwrite:
            print(f"[SKIP] {sid}: {out_txt_path.name} already exists (preserving previous result).")
            continue

        wav_path = audio_dir / f"{sid}.wav"
        if not wav_path.exists():
            speaker_failures[sid] = f"Missing audio file: {wav_path}"
            print(f"[ERROR] {sid}: {speaker_failures[sid]}")
            continue

        try:
            y, sr = sf.read(str(wav_path), dtype="float32")
            if sr != 16_000:
                raise ValueError(f"{wav_path.name} sample rate is {sr} Hz, expected 16000 Hz")

            sp_manifest = manifest_df[manifest_df["speaker_id"] == sid].sort_values("chunk_index")
            chunk_arrays: List[np.ndarray] = []
            chunk_records: List[Dict[str, object]] = []

            for _, crow in sp_manifest.iterrows():
                s_idx = int(crow["start_sample"])
                e_idx = int(crow["end_sample"])
                chunk_arrays.append(y[s_idx:e_idx])
                chunk_records.append({
                    "speaker_id": sid,
                    "chunk_id": str(crow["chunk_id"]),
                    "chunk_index": int(crow["chunk_index"]),
                    "start_sec": float(crow["start_sec"]),
                    "end_sec": float(crow["end_sec"]),
                    "duration_sec": float(crow["duration_sec"]),
                })

            audio_dur_sec = float(len(y) / 16_000.0)
            t0 = time.perf_counter()
            preds = transcribe_fn(chunk_arrays)
            infer_sec = time.perf_counter() - t0
            rtf = infer_sec / audio_dur_sec if audio_dur_sec > 0 else 0.0

            chunk_texts: List[str] = []
            with out_jsonl_path.open("w", encoding="utf-8") as jf:
                for rec, (hyp_text, extra) in zip(chunk_records, preds):
                    rec_out = dict(rec)
                    rec_out["prediction"] = hyp_text
                    rec_out.update(extra)
                    jf.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                    if hyp_text:
                        chunk_texts.append(hyp_text)

            full_transcript = " ".join(chunk_texts).strip()
            out_txt_path.write_text(full_transcript + "\n", encoding="utf-8")

            pred_words = len(full_transcript.split())
            bn_pct = bengali_script_ratio_pct(full_transcript)
            runtime_rows.append({
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "model_key": model_key,
                "checkpoint": checkpoint,
                "speaker_id": sid,
                "num_chunks": len(chunk_arrays),
                "audio_duration_sec": round(audio_dur_sec, 2),
                "inference_time_sec": round(infer_sec, 2),
                "real_time_factor": round(rtf, 4),
                "predicted_word_count": pred_words,
                "device": device,
                "gpu_name": hw_info["gpu_name"] or "CPU",
            })

            print(
                f"[OK] {sid}: {len(chunk_arrays):2d} chunks | audio={audio_dur_sec:6.2f}s | "
                f"infer={infer_sec:5.2f}s (RTF={rtf:.3f}) | words={pred_words:4d} | BN_script={bn_pct:5.1f}%"
            )
        except Exception as exc:
            speaker_failures[sid] = str(exc)
            print(f"[FAIL] {sid} failed without affecting previous results: {exc}")

    # Persist model run metadata JSON (no participant transcript text stored here)
    meta_payload = {
        "model_key": model_key,
        "checkpoint": checkpoint,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_load_sec": model_load_sec,
        "hardware": hw_info,
        "decoding_config": model_cfg,
        "completed_speakers": [r["speaker_id"] for r in runtime_rows],
        "failed_speakers": speaker_failures,
        "total_audio_sec": round(sum(float(r["audio_duration_sec"]) for r in runtime_rows), 2),
        "total_inference_sec": round(sum(float(r["inference_time_sec"]) for r in runtime_rows), 2),
    }
    if meta_payload["total_audio_sec"] > 0:
        meta_payload["overall_rtf"] = round(
            meta_payload["total_inference_sec"] / meta_payload["total_audio_sec"], 4
        )

    meta_json_path = model_out_dir / "run_metadata.json"
    meta_json_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Append/update aggregate runtime log CSV (non-PII metrics safe for Git tracking)
    if runtime_rows:
        runtime_csv.parent.mkdir(parents=True, exist_ok=True)
        new_df = pd.DataFrame(runtime_rows)
        if runtime_csv.exists():
            existing_df = pd.read_csv(runtime_csv)
            # Deduplicate on (model_key, speaker_id) keeping latest run
            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
            combined_df = combined_df.drop_duplicates(
                subset=["model_key", "speaker_id"], keep="last"
            )
        else:
            combined_df = new_df
        combined_df.sort_values(["model_key", "speaker_id"]).to_csv(
            runtime_csv, index=False, encoding="utf-8"
        )
        print(f"[LOG] Updated runtime metrics -> {runtime_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reproducible Regional Bangla ASR inference.")
    # Sort CLI choices cleanly; keep backward compatibility with `all`
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=["all", *MODEL_REGISTRY.keys()],
        help="Model key(s) to run.",
    )
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PRED_DIR)
    parser.add_argument("--runtime-csv", type=Path, default=DEFAULT_RUNTIME_CSV)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--speakers", nargs="*", default=None, help="Optional speaker subset (e.g. S01 S02)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing prediction files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(
            f"Chunk manifest not found at {args.manifest}. Run `python src/pause_chunker.py` first."
        )

    manifest_df = pd.read_csv(args.manifest)
    selected_models = (
        list(MODEL_REGISTRY.keys()) if "all" in args.models else args.models
    )

    for m_key in selected_models:
        run_single_model(
            model_key=m_key,
            audio_dir=args.audio_dir,
            manifest_df=manifest_df,
            pred_root=args.output_dir,
            runtime_csv=args.runtime_csv,
            device_arg=args.device,
            speakers_filter=args.speakers,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
