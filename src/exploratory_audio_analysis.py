"""
Phase 2: Exploratory Audio Analysis (EDA) and Publication Visualization Pipeline.

Objectives:
1. Analyze raw 48 kHz stereo recordings (`dataset/raw_audio/`) alongside 16 kHz mono
   working copies (`dataset/audio_16k_mono/`) without modifying any audio files.
2. Quantify key acoustic & quality properties for every speaker (S01-S08):
   - Exact duration, sample rate, stereo configuration.
   - Amplitude & dynamic range: Peak dBFS, overall RMS dBFS, Crest Factor (dB),
     DC offset, hard clipping (|x| >= 0.999), and near-clipping (|x| >= 0.95).
   - Noise & SNR profile (computed on 25 ms frames, 10 ms hop):
     10th-percentile noise floor (L10 dBFS), 50th-percentile median (L50 dBFS),
     90th-percentile active speech level (L90 dBFS), and estimated SNR (L90 - L10 dB).
   - Low-frequency (<80 Hz) energy ratio to detect mains hum (50 Hz) or rumble.
   - Silence & speech burst distribution: energy-adaptive Voice Activity Detection
     splitting on natural pauses (>= 350 ms) to measure active speech ratio,
     silence ratio, speech burst durations, and % bursts exceeding 15s / 30s.
   - Stereo Left-vs-Right channel dynamics (0.5 s windows) to determine whether
     distinct stereo channels reflect dual speaker lavaliers (alternating dominance)
     or a single stereo microphone capsule (stationary spatial pan).
3. Generate 300-DPI PNG and vector PDF figures suitable for IEEE conference papers.

Outputs:
- `results/metrics/audio_eda_statistics.csv`
- `results/figures/fig01_duration_and_speech_activity.{png,pdf}`
- `results/figures/fig02_acoustic_level_and_snr_profile.{png,pdf}`
- `results/figures/fig03_utterance_and_pause_distributions.{png,pdf}`
- `results/figures/fig04_stereo_channel_dynamics.{png,pdf}`
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import welch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_AUDIO_DIR = PROJECT_ROOT / "dataset" / "raw_audio"
MONO_16K_DIR = PROJECT_ROOT / "dataset" / "audio_16k_mono"
METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata" / "metadata - Sheet1.csv"
VAL_CSV_PATH = PROJECT_ROOT / "results" / "metrics" / "dataset_validation_report.csv"

EDA_CSV_PATH = PROJECT_ROOT / "results" / "metrics" / "audio_eda_statistics.csv"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


# Publication-friendly matplotlib defaults (IEEE style)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})


def amp_to_dbfs(val: float, floor: float = 1e-12) -> float:
    return 20.0 * math.log10(max(float(val), floor))


def detect_speech_and_pauses(
    y_16k: np.ndarray,
    sr: int = 16_000,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    min_pause_sec: float = 0.35,
    min_speech_sec: float = 0.20,
) -> Tuple[List[Tuple[float, float]], List[float], np.ndarray, float]:
    """
    Adaptive frame-energy speech activity detector.

    Uses 25 ms frames / 10 ms hop on 16 kHz mono signal. Sets an adaptive speech
    threshold 8 dB above the 10th-percentile noise floor (bounded below by
    35 dB below peak so completely clean recordings do not over-trigger on room tone).
    Merges micro-gaps shorter than `min_pause_sec` (350 ms) and filters bursts
    shorter than `min_speech_sec` (200 ms).
    """
    frame_len = int(round(sr * frame_ms / 1000.0))
    hop_len = int(round(sr * hop_ms / 1000.0))

    rms_frames = librosa.feature.rms(
        y=y_16k, frame_length=frame_len, hop_length=hop_len, center=True
    )[0]
    rms_db = 20.0 * np.log10(np.maximum(rms_frames, 1e-10))

    l10_noise_db = float(np.percentile(rms_db, 10))
    l95_peak_db = float(np.percentile(rms_db, 95))
    # Adaptive threshold positioned above background noise floor
    thresh_db = max(l10_noise_db + 7.5, l95_peak_db - 32.0)

    is_speech = rms_db >= thresh_db
    hop_sec = hop_len / float(sr)
    total_dur = len(y_16k) / float(sr)

    # Extract raw contiguous speech intervals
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

    # Merge pauses shorter than min_pause_sec (350 ms)
    merged: List[List[float]] = []
    for start, end in raw_intervals:
        if not merged:
            merged.append([start, end])
        else:
            gap = start - merged[-1][1]
            if gap < min_pause_sec:
                merged[-1][1] = end
            else:
                merged.append([start, end])

    # Filter transient clicks shorter than min_speech_sec (200 ms)
    speech_bursts: List[Tuple[float, float]] = [
        (s, e) for s, e in merged if (e - s) >= min_speech_sec
    ]

    pauses: List[float] = []
    if speech_bursts:
        if speech_bursts[0][0] >= min_pause_sec:
            pauses.append(speech_bursts[0][0])
        for i in range(1, len(speech_bursts)):
            pauses.append(speech_bursts[i][0] - speech_bursts[i - 1][1])
        if (total_dur - speech_bursts[-1][1]) >= min_pause_sec:
            pauses.append(total_dur - speech_bursts[-1][1])

    return speech_bursts, pauses, rms_db, thresh_db


def compute_low_freq_ratio(y_16k: np.ndarray, sr: int = 16_000, cutoff_hz: float = 80.0) -> float:
    """Compute fraction of total power spectral density below 80 Hz (mains hum / rumble indicator)."""
    freqs, psd = welch(y_16k, fs=sr, nperseg=4096)
    total_power = float(np.sum(psd))
    if total_power <= 1e-18:
        return 0.0
    lf_power = float(np.sum(psd[freqs <= cutoff_hz]))
    return lf_power / total_power


def analyze_stereo_dynamics(raw_wav_path: Path, win_sec: float = 0.5) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Compute 0.5-second windowed Left minus Right energy (dB) on active windows
    to test dual-lavalier speaker separation vs. stationary stereo capsule panning.
    """
    data, sr = sf.read(str(raw_wav_path), dtype="float64", always_2d=True)
    win_samples = int(round(sr * win_sec))
    n_wins = data.shape[0] // win_samples
    trimmed = data[: n_wins * win_samples, :]
    blocks = trimmed.reshape(n_wins, win_samples, 2)

    rms_l = np.sqrt(np.mean(np.square(blocks[:, :, 0]), axis=1))
    rms_r = np.sqrt(np.mean(np.square(blocks[:, :, 1]), axis=1))
    rms_mid = 0.5 * (rms_l + rms_r)

    # Keep only active speech windows (top 65% energy windows) so background room silence doesn't skew L-R diff
    active_mask = rms_mid >= np.percentile(rms_mid, 35)
    db_l = 20.0 * np.log10(np.maximum(rms_l[active_mask], 1e-9))
    db_r = 20.0 * np.log10(np.maximum(rms_r[active_mask], 1e-9))
    diff_lr_db = db_l - db_r

    # Dominance switching: fraction of active windows where L dominates by >3 dB vs R dominates by >3 dB
    l_dom_pct = float(np.mean(diff_lr_db > 3.0) * 100.0)
    r_dom_pct = float(np.mean(diff_lr_db < -3.0) * 100.0)

    stats = {
        "stereo_lr_diff_mean_db": round(float(np.mean(diff_lr_db)), 2),
        "stereo_lr_diff_std_db": round(float(np.std(diff_lr_db)), 2),
        "stereo_left_dom_gt3db_pct": round(l_dom_pct, 1),
        "stereo_right_dom_gt3db_pct": round(r_dom_pct, 1),
    }
    return diff_lr_db, stats


def save_fig(fig: plt.Figure, stem: str) -> None:
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(str(png_path), bbox_inches="tight", dpi=300)
    fig.savefig(str(pdf_path), bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {png_path.name} & {pdf_path.name}")


def main() -> None:
    print("=" * 72)
    print("PHASE 2: Exploratory Audio Analysis & Visualization Pipeline")
    print("=" * 72)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    EDA_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    meta_df = pd.read_csv(METADATA_PATH)
    meta_df["speaker_id"] = meta_df["speaker_id"].astype(str).str.strip()
    val_df = pd.read_csv(VAL_CSV_PATH)
    val_map = val_df.set_index("speaker_id").to_dict(orient="index")

    rows: List[Dict[str, object]] = []
    burst_lengths_by_speaker: Dict[str, List[float]] = {}
    pause_lengths_by_speaker: Dict[str, List[float]] = {}
    stereo_diffs_by_speaker: Dict[str, np.ndarray] = {}

    for _, m in meta_df.sort_values("speaker_id").iterrows():
        sid = m["speaker_id"]
        region = str(m["region"]).strip()
        raw_path = RAW_AUDIO_DIR / f"{sid}.wav"
        mono_path = MONO_16K_DIR / f"{sid}.wav"

        if not raw_path.exists() or not mono_path.exists():
            raise FileNotFoundError(f"Missing audio files for {sid}")

        # Load 16 kHz mono working copy for ASR-aligned signal metrics
        y_16k, sr_16k = sf.read(str(mono_path), dtype="float64")
        dur_sec = len(y_16k) / float(sr_16k)

        peak_amp = float(np.max(np.abs(y_16k)))
        peak_dbfs = amp_to_dbfs(peak_amp)
        rms_amp = float(np.sqrt(np.mean(np.square(y_16k))))
        rms_dbfs = amp_to_dbfs(rms_amp)
        crest_factor_db = peak_dbfs - rms_dbfs
        dc_offset = float(np.mean(y_16k))

        hard_clip_pct = float(np.mean(np.abs(y_16k) >= 0.999) * 100.0)
        near_clip_pct = float(np.mean(np.abs(y_16k) >= 0.950) * 100.0)

        speech_bursts, pauses, rms_db_frames, vad_thresh_db = detect_speech_and_pauses(
            y_16k, sr=sr_16k
        )
        burst_durs = [e - s for s, e in speech_bursts]
        burst_lengths_by_speaker[sid] = burst_durs
        pause_lengths_by_speaker[sid] = pauses

        speech_dur_sec = float(np.sum(burst_durs)) if burst_durs else 0.0
        silence_dur_sec = max(0.0, dur_sec - speech_dur_sec)
        speech_ratio_pct = (speech_dur_sec / dur_sec) * 100.0
        silence_ratio_pct = 100.0 - speech_ratio_pct

        l10_db = float(np.percentile(rms_db_frames, 10))
        l50_db = float(np.percentile(rms_db_frames, 50))
        l90_db = float(np.percentile(rms_db_frames, 90))
        est_snr_db = l90_db - l10_db

        lf_hum_ratio_pct = compute_low_freq_ratio(y_16k, sr=sr_16k) * 100.0

        # Stereo dynamics on raw 48 kHz 2-channel recording
        diff_lr_db, stereo_stats = analyze_stereo_dynamics(raw_path)
        stereo_diffs_by_speaker[sid] = diff_lr_db

        v_info = val_map.get(sid, {})
        word_count = int(v_info.get("word_count", 0))
        active_speech_wpm = (
            round(word_count / (speech_dur_sec / 60.0), 1) if speech_dur_sec > 0 else 0.0
        )

        pct_bursts_gt15s = (
            float(np.mean(np.array(burst_durs) > 15.0) * 100.0) if burst_durs else 0.0
        )
        pct_bursts_gt30s = (
            float(np.mean(np.array(burst_durs) > 30.0) * 100.0) if burst_durs else 0.0
        )

        row = {
            "speaker_id": sid,
            "region": region,
            "duration_sec": round(dur_sec, 2),
            "active_speech_sec": round(speech_dur_sec, 2),
            "silence_sec": round(silence_dur_sec, 2),
            "speech_ratio_pct": round(speech_ratio_pct, 1),
            "silence_ratio_pct": round(silence_ratio_pct, 1),
            "peak_dbfs": round(peak_dbfs, 2),
            "rms_dbfs": round(rms_dbfs, 2),
            "crest_factor_db": round(crest_factor_db, 2),
            "noise_floor_l10_dbfs": round(l10_db, 2),
            "median_level_l50_dbfs": round(l50_db, 2),
            "speech_level_l90_dbfs": round(l90_db, 2),
            "estimated_snr_db": round(est_snr_db, 2),
            "vad_threshold_dbfs": round(vad_thresh_db, 2),
            "dc_offset": round(dc_offset, 6),
            "hard_clipping_pct": round(hard_clip_pct, 4),
            "near_clipping_gt95_pct": round(near_clip_pct, 4),
            "low_freq_lt80hz_pct": round(lf_hum_ratio_pct, 2),
            "num_speech_bursts": len(burst_durs),
            "mean_burst_sec": round(float(np.mean(burst_durs)), 2) if burst_durs else 0.0,
            "median_burst_sec": round(float(np.median(burst_durs)), 2) if burst_durs else 0.0,
            "max_burst_sec": round(float(np.max(burst_durs)), 2) if burst_durs else 0.0,
            "bursts_gt15s_pct": round(pct_bursts_gt15s, 1),
            "bursts_gt30s_pct": round(pct_bursts_gt30s, 1),
            "mean_pause_sec": round(float(np.mean(pauses)), 2) if pauses else 0.0,
            "median_pause_sec": round(float(np.median(pauses)), 2) if pauses else 0.0,
            "word_count": word_count,
            "overall_wpm": round(float(v_info.get("words_per_minute", 0.0)), 1),
            "active_speech_wpm": active_speech_wpm,
            "raw_stereo_mode": v_info.get("stereo_mode", ""),
            "raw_lr_correlation": v_info.get("lr_correlation", None),
        }
        row.update(stereo_stats)
        rows.append(row)

        print(
            f"[EDA] {sid} ({region:11s}): dur={dur_sec:6.2f}s | speech={speech_ratio_pct:4.1f}% | "
            f"SNR~{est_snr_db:4.1f} dB | bursts={len(burst_durs):3d} (med={row['median_burst_sec']:.1f}s, "
            f"max={row['max_burst_sec']:.1f}s) | L-R std={stereo_stats['stereo_lr_diff_std_db']:.2f} dB"
        )

    eda_df = pd.DataFrame(rows)
    eda_df.to_csv(EDA_CSV_PATH, index=False, encoding="utf-8")
    print(f"[OK] Saved EDA statistics -> {EDA_CSV_PATH}")

    # ==========================================================================
    # FIGURE 1: Recording Duration Breakdown (Active Speech vs. Silence) & WPM
    # ==========================================================================
    fig1, ax1 = plt.subplots(figsize=(8.2, 4.4))
    y_pos = np.arange(len(eda_df))
    labels = [f"{r.speaker_id} ({r.region})" for _, r in eda_df.iterrows()]

    speech_mins = eda_df["active_speech_sec"] / 60.0
    silence_mins = eda_df["silence_sec"] / 60.0

    ax1.barh(y_pos, speech_mins, color="#1f77b4", edgecolor="black", linewidth=0.5, label="Active Speech")
    ax1.barh(
        y_pos,
        silence_mins,
        left=speech_mins,
        color="#d9d9d9",
        edgecolor="black",
        linewidth=0.5,
        hatch="//",
        label="Silence / Pauses (>=350 ms)",
    )

    for idx, r in eda_df.iterrows():
        tot_m = r["duration_sec"] / 60.0
        ax1.text(
            tot_m + 0.12,
            idx,
            f"{tot_m:.2f} min ({r['speech_ratio_pct']:.0f}% speech, {r['overall_wpm']:.0f} WPM)",
            va="center",
            fontsize=8.3,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 16.6)
    ax1.set_xlabel("Duration (minutes)")
    ax1.set_title("Speaker Recording Duration Breakdown: Active Speech vs. Silence", pad=26)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=True)
    save_fig(fig1, "fig01_duration_and_speech_activity")

    # ==========================================================================
    # FIGURE 2: Acoustic Amplitude Profile (Noise Floor L10, RMS, Speech L90, Peak) & SNR
    # ==========================================================================
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    x = np.arange(len(eda_df))
    sids = eda_df["speaker_id"].tolist()

    # Range bar from L10 noise floor to L90 active speech level
    for i, r in eda_df.iterrows():
        ax2a.plot(
            [i, i],
            [r["noise_floor_l10_dbfs"], r["speech_level_l90_dbfs"]],
            color="#4c78a8",
            linewidth=3.0,
            zorder=2,
        )

    ax2a.scatter(x, eda_df["peak_dbfs"], marker="^", color="#d62728", s=45, zorder=4, label="Peak Level")
    ax2a.scatter(x, eda_df["speech_level_l90_dbfs"], marker="o", color="#1f77b4", s=45, zorder=4, label="Active Speech ($L_{90}$)")
    ax2a.scatter(x, eda_df["rms_dbfs"], marker="s", color="#2ca02c", s=40, zorder=4, label="Overall RMS")
    ax2a.scatter(x, eda_df["noise_floor_l10_dbfs"], marker="v", color="#7f7f7f", s=45, zorder=4, label="Noise Floor ($L_{10}$)")
    ax2a.axhline(0.0, color="#d62728", linestyle=":", linewidth=1.0, label="0 dBFS Clipping Ceiling")

    ax2a.set_xticks(x)
    ax2a.set_xticklabels(sids)
    ax2a.set_ylabel("Amplitude Level (dBFS)")
    ax2a.set_ylim(-96, 8)
    ax2a.set_title("(a) Dynamic Range & Signal Levels", pad=28)
    ax2a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.17),
        ncol=3,
        fontsize=7.4,
        frameon=True,
        columnspacing=0.8,
    )

    bars = ax2b.bar(x, eda_df["estimated_snr_db"], color="#54a24b", edgecolor="black", linewidth=0.6)
    for bar, snr_v in zip(bars, eda_df["estimated_snr_db"]):
        ax2b.text(
            bar.get_x() + bar.get_width() / 2.0,
            snr_v + 0.6,
            f"{snr_v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2b.set_xticks(x)
    ax2b.set_xticklabels(sids)
    ax2b.set_ylabel("Estimated SNR ($L_{90} - L_{10}$, dB)")
    ax2b.set_ylim(0, max(eda_df["estimated_snr_db"].max() + 6, 40))
    ax2b.set_title("(b) Estimated Signal-to-Noise Ratio")

    fig2.tight_layout()
    save_fig(fig2, "fig02_acoustic_level_and_snr_profile")

    # ==========================================================================
    # FIGURE 3: Natural Speech Burst & Pause Length Distributions vs. ASR Limits
    # ==========================================================================
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(9.5, 4.2))

    burst_data = [burst_lengths_by_speaker[sid] for sid in sids]
    bp = ax3a.boxplot(
        burst_data,
        tick_labels=sids,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": ".", "markersize": 4, "alpha": 0.5},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#9ecae1")
        patch.set_edgecolor("#1f77b4")

    ax3a.axhline(15.0, color="#ff7f0e", linestyle="--", linewidth=1.1, label="15 s CTC Sweet-Spot Ceiling")
    ax3a.axhline(30.0, color="#d62728", linestyle="-.", linewidth=1.1, label="30 s Whisper Hard Window")
    ax3a.set_ylim(-1, 44)
    ax3a.set_xlabel("Speaker ID")
    ax3a.set_ylabel("Contiguous Speech Burst Duration (s)")
    ax3a.set_title("(a) Speech Bursts Between >=350 ms Pauses")
    ax3a.legend(loc="upper right", fontsize=8, frameon=True)

    all_pauses = [p for sid in sids for p in pause_lengths_by_speaker[sid]]
    ax3b.hist(all_pauses, bins=28, color="#8c564b", edgecolor="black", alpha=0.82)
    ax3b.axvline(np.median(all_pauses), color="#1f77b4", linestyle="--", linewidth=1.3,
                 label=f"Median Pause = {np.median(all_pauses):.2f} s")
    ax3b.set_xlabel("Pause Duration (s)")
    ax3b.set_ylabel("Count Across Corpus")
    ax3b.set_title(f"(b) Corpus Inter-Utterance Pause Distribution (n={len(all_pauses)})")
    ax3b.legend(loc="upper right", frameon=True)

    fig3.tight_layout()
    save_fig(fig3, "fig03_utterance_and_pause_distributions")

    # ==========================================================================
    # FIGURE 4: Stereo Left-Right Energy Difference Distribution (Dual-Mic Test)
    # ==========================================================================
    fig4, ax4 = plt.subplots(figsize=(8.6, 4.1))
    diff_list = [stereo_diffs_by_speaker[sid] for sid in sids]

    vp = ax4.boxplot(
        diff_list,
        tick_labels=[f"{r.speaker_id}\n({r.region})" for _, r in eda_df.iterrows()],
        patch_artist=True,
        showfliers=False,
    )
    for idx, patch in enumerate(vp["boxes"]):
        mode = eda_df.iloc[idx]["raw_stereo_mode"]
        if mode == "dual_mono_identical":
            patch.set_facecolor("#d9d9d9")
        else:
            patch.set_facecolor("#fdd0a2")

    ax4.axhline(0.0, color="black", linestyle="-", linewidth=0.9)
    ax4.axhline(3.0, color="#1f77b4", linestyle=":", linewidth=1.0, label="+3 dB Left-Channel Dominance")
    ax4.axhline(-3.0, color="#d62728", linestyle=":", linewidth=1.0, label="-3 dB Right-Channel Dominance")
    ax4.set_ylabel("Windowed Energy Difference $L - R$ (dB)")
    ax4.set_title("Stereo Channel Energy Balance ($L - R$ dB over 0.5 s Active Speech Windows)")
    ax4.legend(loc="upper right", frameon=True)

    fig4.tight_layout()
    save_fig(fig4, "fig04_stereo_channel_dynamics")

    print("=" * 72)
    print("Phase 2 EDA pipeline completed successfully.")


if __name__ == "__main__":
    main()
