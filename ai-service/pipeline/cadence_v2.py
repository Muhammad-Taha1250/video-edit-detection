#!/usr/bin/env python3
"""
ai-service/pipeline/cadence_v2.py

Periodic frame deletion and cadence artifact detector (v2).
Fixes false alarms from mpeg4 re-encode keyframe intervals (e.g. GOP=12) by:
1. Decoding at original frame rate (passthrough timestamps, no fps decimation filter),
   scaled to long side 160, grayscale, autorotate.
2. Extracting frame types (pict_type) via ffprobe and masking every pair that ENDS at an I-frame.
3. Interpolating masked pair samples with neighbour medians and computing autocorrelation
   and phase statistics exclusively on candidate periods p in 2..8.
4. For each candidate period p:
   - Evaluates harmonics r[p], r[2p], r[3p] (lags up to 24 where clip is long enough).
   - Computes comb = mean of those harmonics.
   - Computes peakiness = r[p] - max(r[p-1], r[p+1]).
   - Computes phase contrast = max phase mean minus median phase mean of u.
5. Returns best p by comb, its comb, peakiness, phase contrast, expected_drop_fraction = 1/(p+1),
   and a keyframe-only score (period 12 without masking) for side-by-side comparison.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import scipy.ndimage


def decode_video_original_rate_160(
    video_path: str | Path,
    max_seconds: Optional[float] = None,
) -> tuple[np.ndarray, float]:
    """
    Decodes video frames using ffmpeg at original frame rate (passthrough timestamps, no fps filter),
    scaled to long side 160, grayscale, with autorotate enabled.
    If max_seconds is set, decodes at most the first max_seconds of the video.
    Returns: (gray_frames [N, H, W] float32, orig_fps float).
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    orig_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    vf = "scale=160:160:force_original_aspect_ratio=decrease"

    # Probe dimensions
    probe_cmd = [
        "nice", "-n", "19", "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-vframes", "1", "-f", "image2", "-vcodec", "png", "-"
    ]
    png_bytes = subprocess.check_output(probe_cmd)
    probe_frame = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if probe_frame is None:
        raise RuntimeError(f"FFmpeg probe failed for {video_path}")
    h, w = probe_frame.shape

    # Read rawvideo grayscale frames
    read_cmd = ["nice", "-n", "19", "ffmpeg", "-v", "error"]
    if max_seconds is not None and max_seconds > 0:
        read_cmd += ["-t", str(max_seconds)]
    read_cmd += [
        "-i", str(video_path),
        "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"
    ]
    raw_bytes = subprocess.check_output(read_cmd)
    frame_size = h * w
    n_frames = len(raw_bytes) // frame_size
    frames = np.frombuffer(raw_bytes[:n_frames * frame_size], dtype=np.uint8).reshape((n_frames, h, w))
    return frames.astype(np.float32), orig_fps


def get_frame_types_ffprobe(
    video_path: str | Path,
    max_seconds: Optional[float] = None,
) -> list[str]:
    """
    Extracts frame picture types ('I', 'P', 'B') for each video frame using ffprobe.
    Uses packet=flags (fast demuxer scan, 50ms) with fallback to frame=pict_type.
    """
    # Fast path: packet flags (reads packet headers without decoding, ~50ms)
    cmd_fast = [
        "nice", "-n", "19", "ffprobe",
        "-v", "error",
    ]
    if max_seconds is not None and max_seconds > 0:
        cmd_fast += ["-read_intervals", f"%+{max_seconds}"]
    cmd_fast += [
        "-select_streams", "v:0",
        "-show_entries", "packet=flags",
        "-of", "csv=p=0",
        str(video_path),
    ]
    try:
        out = subprocess.check_output(cmd_fast, text=True)
        lines = [line.strip() for line in out.strip().splitlines() if line.strip()]
        if lines:
            return ["I" if "K" in l else "P" for l in lines]
    except Exception:
        pass

    # Fallback path: frame pict_type
    cmd_fallback = [
        "nice", "-n", "19", "ffprobe",
        "-v", "error",
    ]
    if max_seconds is not None and max_seconds > 0:
        cmd_fallback += ["-read_intervals", f"%+{max_seconds}"]
    cmd_fallback += [
        "-select_streams", "v:0",
        "-show_entries", "frame=pict_type",
        "-of", "csv=p=0",
        str(video_path),
    ]
    try:
        out = subprocess.check_output(cmd_fallback, text=True)
        return [line.strip().upper() for line in out.strip().splitlines() if line.strip()]
    except Exception:
        return []


def compute_cadence_v2_metrics(
    frames: np.ndarray,
    pict_types: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Computes cadence v2 metrics with keyframe masking and candidate periods p in 2..8.

    Args:
        frames: Grayscale float32 video frames [N, H, W].
        pict_types: Optional list of frame types from ffprobe. If frame t+1 is 'I',
                    pair t (which ends at frame t+1) is masked.

    Returns:
        Dictionary containing best_p, comb, peakiness, phase_contrast,
        expected_drop_fraction, keyframe_score, all_periods, and diagnostic arrays.
    """
    n_frames = len(frames)
    if n_frames < 4:
        return {
            "best_p": 4,
            "comb": 0.0,
            "peakiness": 0.0,
            "phase_contrast": 0.0,
            "expected_drop_fraction": 0.20,
            "r_p": 0.0,
            "r_2p": None,
            "r_3p": None,
            "n_pairs": max(0, n_frames - 1),
            "keyframe_score": {
                "period": 12,
                "comb": 0.0,
                "peakiness": 0.0,
                "phase_contrast": 0.0,
                "r_12": 0.0,
            },
            "all_periods": {},
            "autocorr_1_24": [0.0] * 24,
            "masked_pairs": [],
        }

    # Step 1: d[t] = mean |frame[t+1] - frame[t]|
    d = np.mean(np.abs(frames[1:] - frames[:-1]), axis=(1, 2))
    n_pairs = len(d)

    # Step 2: Detrended log motion signal u[t]
    s = np.log(d + 0.05)
    win = 21 if n_pairs >= 21 else (n_pairs if n_pairs % 2 == 1 else max(3, n_pairs - 1))
    if win < 3:
        win = 3
    roll_med = scipy.ndimage.median_filter(s, size=win, mode="reflect")
    u_raw = s - roll_med

    # Step 3: Mask pairs ending at an I-frame
    # Pair t connects frame[t] -> frame[t+1]. Thus pair t ends at frame[t+1].
    is_masked = np.zeros(n_pairs, dtype=bool)
    if pict_types:
        for t in range(n_pairs):
            if t + 1 < len(pict_types) and pict_types[t + 1] == "I":
                is_masked[t] = True

    masked_indices = [int(idx) for idx in np.where(is_masked)[0]]

    # Step 4: Clean signal u_clean with neighbour median interpolation for masked pairs
    u_clean = u_raw.copy()
    for t in masked_indices:
        nb = [u_raw[j] for j in range(max(0, t - 3), min(n_pairs, t + 4)) if not is_masked[j]]
        if nb:
            u_clean[t] = float(np.median(nb))
        else:
            valid = u_raw[~is_masked]
            u_clean[t] = float(np.median(valid)) if len(valid) > 0 else 0.0

    # Step 5: Autocorrelation r[k] for lags 1..25 on masked/interpolated signal
    u_mean = float(np.mean(u_clean))
    u_var = float(np.var(u_clean))
    r: dict[int, float] = {}

    for k in range(1, 26):
        if k < n_pairs and u_var > 1e-12:
            r[k] = float(np.sum((u_clean[:-k] - u_mean) * (u_clean[k:] - u_mean)) / ((n_pairs - k) * u_var))
        else:
            r[k] = 0.0

    # Step 6: Candidate periods p in 2..8 only
    p_results: dict[int, dict[str, Any]] = {}
    for p in range(2, 9):
        # Harmonics up to 3p (lags up to 24 where clip is long enough)
        candidate_lags = [p, 2 * p, 3 * p]
        valid_lags = [l for l in candidate_lags if l <= 24 and l < n_pairs]
        comb = float(np.mean([r[l] for l in valid_lags])) if valid_lags else 0.0

        r_p = r.get(p, 0.0)
        r_2p = r.get(2 * p, None) if 2 * p <= 24 and 2 * p < n_pairs else None
        r_3p = r.get(3 * p, None) if 3 * p <= 24 and 3 * p < n_pairs else None

        # Peakiness = r[p] - max(r[p-1], r[p+1])
        left = r.get(p - 1, 0.0)
        right = r.get(p + 1, 0.0)
        peakiness = float(r_p - max(left, right))

        # Phase contrast = max phase mean minus median phase mean of u
        phase_means: list[float] = []
        for phi in range(p):
            sub = [u_clean[t] for t in range(n_pairs) if t % p == phi]
            phase_means.append(float(np.mean(sub)) if sub else 0.0)

        phase_contrast = float(np.max(phase_means) - np.median(phase_means)) if phase_means else 0.0

        p_results[p] = {
            "period": p,
            "r_p": round(r_p, 4),
            "r_2p": round(r_2p, 4) if r_2p is not None else None,
            "r_3p": round(r_3p, 4) if r_3p is not None else None,
            "comb": round(comb, 4),
            "peakiness": round(peakiness, 4),
            "phase_contrast": round(phase_contrast, 4),
            "phase_means": [round(m, 4) for m in phase_means],
            "expected_drop_fraction": round(1.0 / (p + 1), 4),
        }

    # Step 7: Best period p* selected by comb
    best_p = max(range(2, 9), key=lambda p: p_results[p]["comb"])
    best_res = p_results[best_p]

    # Step 8: Keyframe-only score (period 12 on raw unmasked u)
    u_raw_mean = float(np.mean(u_raw))
    u_raw_var = float(np.var(u_raw))
    r_raw: dict[int, float] = {}
    for k in [11, 12, 13, 24]:
        if k < n_pairs and u_raw_var > 1e-12:
            r_raw[k] = float(np.sum((u_raw[:-k] - u_raw_mean) * (u_raw[k:] - u_raw_mean)) / ((n_pairs - k) * u_raw_var))
        else:
            r_raw[k] = 0.0

    kf_lags = [l for l in [12, 24] if l < n_pairs]
    kf_comb = float(np.mean([r_raw[l] for l in kf_lags])) if kf_lags else 0.0
    kf_peak = float(r_raw.get(12, 0.0) - max(r_raw.get(11, 0.0), r_raw.get(13, 0.0)))

    kf_phase_means: list[float] = []
    for phi in range(12):
        sub_kf = [u_raw[t] for t in range(n_pairs) if t % 12 == phi]
        kf_phase_means.append(float(np.mean(sub_kf)) if sub_kf else 0.0)
    kf_contrast = float(np.max(kf_phase_means) - np.median(kf_phase_means)) if kf_phase_means else 0.0

    keyframe_score = {
        "period": 12,
        "comb": round(kf_comb, 4),
        "peakiness": round(kf_peak, 4),
        "phase_contrast": round(kf_contrast, 4),
        "r_12": round(r_raw.get(12, 0.0), 4),
        "r_24": round(r_raw.get(24, 0.0), 4) if 24 < n_pairs else None,
    }

    autocorr_list = [round(r[k], 4) for k in range(1, 25)]

    return {
        "best_p": best_p,
        "comb": best_res["comb"],
        "peakiness": best_res["peakiness"],
        "phase_contrast": best_res["phase_contrast"],
        "expected_drop_fraction": best_res["expected_drop_fraction"],
        "r_p": best_res["r_p"],
        "r_2p": best_res["r_2p"],
        "r_3p": best_res["r_3p"],
        "n_pairs": n_pairs,
        "keyframe_score": keyframe_score,
        "all_periods": p_results,
        "autocorr_1_24": autocorr_list,
        "masked_pairs": masked_indices,
    }


def cadence_report(
    video_path: str | Path,
    thresholds: Optional[dict[str, float]] = None,
    max_seconds: Optional[float] = None,
) -> dict[str, Any]:
    """
    Main entry point: cadence_report(video_path) -> dict.
    Returns cadence v2 analysis report and classification if thresholds are supplied
    or loaded from ai-service/models/cadence_v2_thresholds.json.
    If max_seconds is set, evaluates at most the first max_seconds of the video.
    """
    video_path = Path(video_path)
    frames, fps = decode_video_original_rate_160(video_path, max_seconds=max_seconds)
    pict_types = get_frame_types_ffprobe(video_path, max_seconds=max_seconds)

    report = compute_cadence_v2_metrics(frames, pict_types)
    report["filename"] = video_path.name
    report["fps"] = fps

    # Load default v2 thresholds if available
    if thresholds is None:
        default_th_path = Path(__file__).resolve().parent.parent / "models" / "cadence_v2_thresholds.json"
        if default_th_path.exists():
            try:
                with open(default_th_path, "r") as f:
                    thresholds = json.load(f)
            except Exception:
                thresholds = None

    if thresholds is not None:
        th_comb = float(thresholds.get("comb", 0.20))
        th_peak = float(thresholds.get("peakiness", 0.15))
        th_contrast = float(thresholds.get("phase_contrast", 0.10))

        is_detected = (
            report["comb"] >= th_comb
            and report["peakiness"] >= th_peak
            and report["phase_contrast"] >= th_contrast
        )
        report["detected"] = bool(is_detected)
        report["applied_thresholds"] = {
            "comb": th_comb,
            "peakiness": th_peak,
            "phase_contrast": th_contrast,
        }

    return report


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        vpath = sys.argv[1]
        rep = cadence_report(vpath)
        print(json.dumps(rep, indent=2))
    else:
        print("Usage: python cadence_v2.py <video_path>")
