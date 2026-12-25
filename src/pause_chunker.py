"""
Phase 4 Prerequisite: Deterministic Pause-Guided Long-Audio Chunker.

Why this exists:
- Our 8 regional Bangla interview recordings last 5.4 to 11.0 minutes each.
- Feeding unsegmented 10-minute waveforms into Wav2Vec2-Large or Conformer-CTC
  triggers quadratic self-attention O(T^2) Out-Of-Memory errors, while feeding
  30-second dense Bengali clips into Whisper-Small risks hitting its hard
  `max_target_positions = 448` byte-level BPE token truncation limit.
- Naive fixed-length slicing (e.g., every 15.0s) cuts words mid-syllable.

Algorithm:
1. Detect natural speech bursts separated by pauses >= 350 ms using our Phase 2
   adaptive energy Voice Activity Detector (25 ms window, 10 ms hop).
2. If any single continuous speech burst exceeds `max_single_burst_sec` (18.0 s),
   recursively subdivide it at the deepest 120 ms local RMS energy valley
   (breath pause) inside [start + 8.0 s, min(end - 2.0 s, start + 18.0 s)].
3. Greedily group consecutive bursts into chunks up to `target_max_sec` (18.0 s),
   placing cut boundaries strictly at the midpoint of inter-burst silence gaps.
4. Merge any tiny trailing chunk (< 2.5 s) into its predecessor if combined
   duration <= `hard_max_sec` (22.0 s).
5. Enforce an exact sample-level partition invariant:
   sum(chunk_samples) == total_recording_samples (0% audio dropped or duplicated).

Output:
- `results/metrics/inference_chunks_manifest.csv` (contains only speaker IDs
  and sample/time boundaries — zero PII, safe to commit to Git so local and
  Google Colab environments use identical chunk boundaries).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import pandas as pd
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIO_DIR = PROJECT_ROOT / "dataset" / "audio_16k_mono"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "results" / "metrics" / "inference_chunks_manifest.csv"

EXPECTED_SR = 16_000


def detect_speech_bursts(
    y: np.ndarray,
    sr: int = EXPECTED_SR,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    min_pause_sec: float = 0.35,
    min_speech_sec: float = 0.20,
) -> List[Tuple[float, float]]:
    """Detect contiguous speech bursts separated by pauses >= min_pause_sec."""
    frame_len = int(round(sr * frame_ms / 1000.0))
    hop_len = int(round(sr * hop_ms / 1000.0))

    rms_frames = librosa.feature.rms(
        y=y, frame_length=frame_len, hop_length=hop_len, center=True
    )[0]
    rms_db = 20.0 * np.log10(np.maximum(rms_frames, 1e-10))

    l10_db = float(np.percentile(rms_db, 10))
    l95_db = float(np.percentile(rms_db, 95))
    thresh_db = max(l10_db + 7.5, l95_db - 32.0)

    is_speech = rms_db >= thresh_db
    hop_sec = hop_len / float(sr)
    total_dur = len(y) / float(sr)

    raw_intervals: List[List[float]] = []
    in_seg = False
    seg_start = 0.0
    for idx, active in enumerate(is_speech):
        t = idx * hop_sec
        if active and not in_seg:
            in_seg = True
            seg_start = t
        elif not active and in_seg:
            in_seg = False
            raw_intervals.append([seg_start, min(t, total_dur)])
    if in_seg:
        raw_intervals.append([seg_start, total_dur])

    merged: List[List[float]] = []
    for start, end in raw_intervals:
        if not merged:
            merged.append([start, end])
        elif (start - merged[-1][1]) < min_pause_sec:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    bursts = [(s, e) for s, e in merged if (e - s) >= min_speech_sec]
    if not bursts:
        return [(0.0, total_dur)]
    return bursts


def find_quietest_breath_point(
    y: np.ndarray,
    sr: int,
    search_start_sec: float,
    search_end_sec: float,
    window_ms: float = 120.0,
    step_ms: float = 20.0,
) -> float:
    """Find the timestamp of minimum RMS energy (breath pause) in [search_start_sec, search_end_sec]."""
    s_idx = max(0, int(round(search_start_sec * sr)))
    e_idx = min(len(y), int(round(search_end_sec * sr)))
    win = max(1, int(round(sr * window_ms / 1000.0)))
    step = max(1, int(round(sr * step_ms / 1000.0)))

    if (e_idx - s_idx) <= win:
        return 0.5 * (search_start_sec + search_end_sec)

    sub = y[s_idx:e_idx]
    best_offset = 0
    best_energy = float("inf")
    for offset in range(0, len(sub) - win, step):
        seg = sub[offset : offset + win]
        energy = float(np.mean(np.square(seg)))
        if energy < best_energy:
            best_energy = energy
            best_offset = offset + (win // 2)

    return (s_idx + best_offset) / float(sr)


def subdivide_long_bursts(
    bursts: List[Tuple[float, float]],
    y: np.ndarray,
    sr: int,
    max_single_burst_sec: float = 18.0,
) -> List[Tuple[float, float, str]]:
    """
    Ensure no elementary burst exceeds `max_single_burst_sec` by splitting ultra-long
    monologues at local energy minima (breath pauses).
    Returns list of (start_sec, end_sec, boundary_origin).
    """
    refined: List[Tuple[float, float, str]] = []
    for b_start, b_end in bursts:
        cur_start = b_start
        origin = "vad_pause"
        while (b_end - cur_start) > max_single_burst_sec:
            win_low = cur_start + 8.0
            win_high = min(b_end - 2.5, cur_start + max_single_burst_sec)
            if win_high <= win_low:
                split_t = cur_start + max_single_burst_sec
            else:
                split_t = find_quietest_breath_point(y, sr, win_low, win_high)
            refined.append((cur_start, split_t, origin))
            cur_start = split_t
            origin = "breath_valley"
        refined.append((cur_start, b_end, origin))
    return refined


def build_chunks_for_recording(
    y: np.ndarray,
    sr: int = EXPECTED_SR,
    target_max_sec: float = 18.0,
    hard_max_sec: float = 22.0,
    min_tail_sec: float = 2.5,
) -> List[Dict[str, object]]:
    """Partition an entire waveform [0, N) into pause-aligned contiguous chunks."""
    total_samples = len(y)
    total_sec = total_samples / float(sr)

    raw_bursts = detect_speech_bursts(y, sr=sr)
    elem_bursts = subdivide_long_bursts(raw_bursts, y, sr=sr, max_single_burst_sec=target_max_sec)

    # Precompute candidate cut midpoints between consecutive elementary bursts
    # cut_points[0] = 0.0, cut_points[m] = midpoint between burst m-1 and burst m, cut_points[M] = total_sec
    m_count = len(elem_bursts)
    cut_points = [0.0]
    cut_types = ["recording_start"]
    for i in range(1, m_count):
        prev_end = elem_bursts[i - 1][1]
        curr_start = elem_bursts[i][0]
        mid_t = 0.5 * (prev_end + curr_start)
        cut_points.append(mid_t)
        cut_types.append(elem_bursts[i][2])
    cut_points.append(total_sec)
    cut_types.append("recording_end")

    # Greedily accumulate elementary intervals [cut_points[i], cut_points[i+1]]
    chunks_time: List[Tuple[float, float, str]] = []
    chunk_start_t = cut_points[0]
    chunk_start_type = cut_types[0]

    for i in range(m_count):
        next_cut_t = cut_points[i + 1]
        # If even a single elementary interval exceeds target_max_sec (due to leading/trailing silence),
        # sub-slice inside the long silence cleanly
        if (next_cut_t - chunk_start_t) > target_max_sec and i > 0 and cut_points[i] > chunk_start_t:
            chunks_time.append((chunk_start_t, cut_points[i], chunk_start_type))
            chunk_start_t = cut_points[i]
            chunk_start_type = cut_types[i]

        # Guard if leading/trailing silence alone pushed a single interval above hard_max_sec
        while (next_cut_t - chunk_start_t) > hard_max_sec:
            forced_split = find_quietest_breath_point(
                y, sr, chunk_start_t + 10.0, min(next_cut_t - 2.0, chunk_start_t + target_max_sec)
            )
            chunks_time.append((chunk_start_t, forced_split, chunk_start_type))
            chunk_start_t = forced_split
            chunk_start_type = "silence_subsplit"

    if chunk_start_t < total_sec:
        chunks_time.append((chunk_start_t, total_sec, chunk_start_type))

    # Merge tiny final tail chunk if safe
    if len(chunks_time) >= 2:
        last_s, last_e, _ = chunks_time[-1]
        prev_s, prev_e, prev_type = chunks_time[-2]
        if (last_e - last_s) < min_tail_sec and (last_e - prev_s) <= hard_max_sec:
            chunks_time[-2] = (prev_s, last_e, prev_type)
            chunks_time.pop()

    # Convert timestamps to exact contiguous sample indices
    chunks: List[Dict[str, object]] = []
    prev_end_sample = 0
    for idx, (_, end_t, b_type) in enumerate(chunks_time):
        if idx == len(chunks_time) - 1:
            end_sample = total_samples
        else:
            end_sample = int(round(end_t * sr))
            end_sample = max(prev_end_sample + 1, min(end_sample, total_samples))

        start_sample = prev_end_sample
        prev_end_sample = end_sample

        chunks.append({
            "chunk_index": idx + 1,
            "start_sample": start_sample,
            "end_sample": end_sample,
            "start_sec": round(start_sample / float(sr), 3),
            "end_sec": round(end_sample / float(sr), 3),
            "duration_sec": round((end_sample - start_sample) / float(sr), 3),
            "boundary_type": b_type,
        })

    # Verify strict sample-level partition invariant
    assert chunks[0]["start_sample"] == 0
    assert chunks[-1]["end_sample"] == total_samples
    assert sum(c["end_sample"] - c["start_sample"] for c in chunks) == total_samples
    return chunks


def generate_manifest(audio_dir: Path, manifest_path: Path) -> pd.DataFrame:
    print("=" * 72)
    print("PHASE 4 PREP: Deterministic Pause-Guided Audio Chunking")
    print("=" * 72)

    wav_files = sorted(audio_dir.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No 16 kHz mono WAV files found in {audio_dir}")

    all_rows: List[Dict[str, object]] = []

    for wav_path in wav_files:
        sid = wav_path.stem
        y, sr = sf.read(str(wav_path), dtype="float64")
        if sr != EXPECTED_SR:
            raise ValueError(f"{wav_path.name} has sample rate {sr}, expected {EXPECTED_SR} Hz")
        if y.ndim != 1:
            raise ValueError(f"{wav_path.name} is not mono (shape={y.shape})")

        chunks = build_chunks_for_recording(y, sr=sr)
        durs = [float(c["duration_sec"]) for c in chunks]

        for c in chunks:
            idx = int(c["chunk_index"])
            row = {
                "speaker_id": sid,
                "chunk_index": idx,
                "chunk_id": f"{sid}_chunk{idx:03d}",
                "start_sample": c["start_sample"],
                "end_sample": c["end_sample"],
                "start_sec": c["start_sec"],
                "end_sec": c["end_sec"],
                "duration_sec": c["duration_sec"],
                "boundary_type": c["boundary_type"],
            }
            all_rows.append(row)

        print(
            f"[CHUNK] {sid}: {len(chunks):2d} chunks | total={sum(durs):6.2f}s | "
            f"mean={np.mean(durs):5.2f}s | min={np.min(durs):4.2f}s | max={np.max(durs):5.2f}s"
        )

    manifest_df = pd.DataFrame(all_rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8")

    print("-" * 72)
    print(
        f"[OK] Total Chunks: {len(manifest_df)} | Total Audio Covered: "
        f"{manifest_df['duration_sec'].sum():.2f}s | Max Chunk: {manifest_df['duration_sec'].max():.2f}s"
    )
    print(f"[OK] Saved chunk manifest -> {manifest_path}")
    return manifest_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic pause-aligned chunk manifest.")
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_manifest(args.audio_dir, args.manifest)
