"""
Safe Audio Format Conversion: 48 kHz Stereo -> 16 kHz Mono Working Copies.

Scientific Rationale:
- All three target ASR architectures (`openai/whisper-small`,
  `bengaliAI/BanglaConformer`, and `arijitx/wav2vec2-large-xlsr-bengali`)
  strictly require 16,000 Hz, single-channel (mono) audio inputs.
- Original recordings in `dataset/raw_audio/` are preserved 100% untouched.
- No automatic denoising, amplitude normalization, silence trimming, or dynamic
  compression is applied so the authentic acoustic signal is preserved.
- Before stereo-to-mono averaging, Left and Right channels are checked for
  dead/silent channels and phase inversion (`r < -0.5`) to prevent amplitude
  loss or destructive phase cancellation.
- Downsampling from 48,000 Hz to 16,000 Hz uses an exact 3:1 polyphase FIR
  anti-aliasing filter (`scipy.signal.resample_poly(x, up=1, down=3)`),
  preventing spectral aliasing above the 8 kHz Nyquist limit.

Outputs:
- `dataset/audio_16k_mono/S01.wav` ... `S08.wav` (16 kHz, 1-channel, PCM_16)
- `results/metrics/preprocessing_16k_mono_log.csv`
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_AUDIO_DIR = PROJECT_ROOT / "dataset" / "raw_audio"
OUTPUT_AUDIO_DIR = PROJECT_ROOT / "dataset" / "audio_16k_mono"
LOG_CSV_PATH = PROJECT_ROOT / "results" / "metrics" / "preprocessing_16k_mono_log.csv"

TARGET_SR = 16_000


def safe_stereo_to_mono(data: np.ndarray) -> tuple[np.ndarray, str]:
    """
    Convert a 2D audio array (frames, channels) to 1D float64 mono safely.
    Checks channel energy balance and Pearson correlation first.
    """
    if data.ndim == 1 or data.shape[1] == 1:
        return data.squeeze(), "already_mono"

    if data.shape[1] != 2:
        return np.mean(data, axis=1), f"mean_{data.shape[1]}ch"

    left = data[:, 0]
    right = data[:, 1]
    rms_l = float(np.sqrt(np.mean(np.square(left))))
    rms_r = float(np.sqrt(np.mean(np.square(right))))

    # Check if one channel is effectively dead (>30 dB quieter than the other)
    if rms_l > 1e-7 and rms_r < rms_l * 0.0316:
        return left.copy(), "selected_left_active_channel"
    if rms_r > 1e-7 and rms_l < rms_r * 0.0316:
        return right.copy(), "selected_right_active_channel"

    corr = float(np.corrcoef(left, right)[0, 1]) if (rms_l > 1e-9 and rms_r > 1e-9) else 1.0
    if corr < -0.5:
        # Prevent destructive cancellation if one microphone leg was phase-inverted
        return 0.5 * (left - right), f"phase_corrected_average(r={corr:.3f})"

    return 0.5 * (left + right), f"standard_average(r={corr:.3f})"


def convert_all() -> None:
    print("=" * 72)
    print("Audio Format Conversion: 48 kHz Stereo -> 16 kHz Mono Working Copies")
    print("=" * 72)

    OUTPUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    LOG_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    wav_paths = sorted(RAW_AUDIO_DIR.glob("*.wav"))
    if not wav_paths:
        raise FileNotFoundError(f"No WAV files found in {RAW_AUDIO_DIR}")

    logs: List[Dict[str, object]] = []

    for src_path in wav_paths:
        data, orig_sr = sf.read(str(src_path), dtype="float64", always_2d=True)
        orig_frames, orig_channels = data.shape
        orig_dur = orig_frames / float(orig_sr)

        mono, mix_method = safe_stereo_to_mono(data)

        if orig_sr != TARGET_SR:
            ratio = Fraction(TARGET_SR, orig_sr)
            resampled = resample_poly(mono, up=ratio.numerator, down=ratio.denominator)
        else:
            resampled = mono

        # Guard against minor filter overshoot exceeding [-1.0, 1.0] before PCM_16 write
        peak_after = float(np.max(np.abs(resampled))) if resampled.size > 0 else 0.0
        clipped_guard_applied = False
        if peak_after > 0.999969:
            resampled = np.clip(resampled, -0.999969, 0.999969)
            clipped_guard_applied = True

        dst_path = OUTPUT_AUDIO_DIR / src_path.name
        sf.write(str(dst_path), resampled, TARGET_SR, subtype="PCM_16")

        # Verify written file header & readability
        out_info = sf.info(str(dst_path))
        out_dur = out_info.frames / float(out_info.samplerate)
        dur_delta = abs(out_dur - orig_dur)
        rms_after = float(np.sqrt(np.mean(np.square(resampled)))) if resampled.size > 0 else 0.0
        rms_dbfs = 20.0 * math.log10(max(rms_after, 1e-12))

        assert out_info.samplerate == TARGET_SR, f"Expected {TARGET_SR} Hz, got {out_info.samplerate}"
        assert out_info.channels == 1, f"Expected 1 channel, got {out_info.channels}"
        assert dur_delta < 0.02, f"Duration drift too large on {src_path.name}: {dur_delta}s"

        log_row = {
            "speaker_id": src_path.stem,
            "source_file": f"dataset/raw_audio/{src_path.name}",
            "output_file": f"dataset/audio_16k_mono/{dst_path.name}",
            "orig_sr_hz": orig_sr,
            "orig_channels": orig_channels,
            "target_sr_hz": out_info.samplerate,
            "target_channels": out_info.channels,
            "subtype": out_info.subtype,
            "downmix_strategy": mix_method,
            "orig_duration_sec": round(orig_dur, 3),
            "output_duration_sec": round(out_dur, 3),
            "peak_amplitude": round(min(peak_after, 1.0), 4),
            "rms_dbfs": round(rms_dbfs, 2),
            "overshoot_clip_guard": clipped_guard_applied,
            "output_size_mb": round(dst_path.stat().st_size / (1024 * 1024), 2),
        }
        logs.append(log_row)
        print(
            f"[OK] {src_path.name} -> 16kHz mono ({out_dur:.2f}s, {log_row['output_size_mb']} MB, "
            f"{mix_method}, RMS={rms_dbfs:.2f} dBFS)"
        )

    log_df = pd.DataFrame(logs)
    log_df.to_csv(LOG_CSV_PATH, index=False, encoding="utf-8")
    print("-" * 72)
    print(f"[OK] Conversion log saved -> {LOG_CSV_PATH}")


if __name__ == "__main__":
    convert_all()
