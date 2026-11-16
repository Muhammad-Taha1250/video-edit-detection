#!/usr/bin/env python3
"""
ai-service/pipeline/cadence.py

Periodic frame deletion and cadence artifact detector.

Detects periodic frame drops (e.g. 1 out of every k frames dropped across the video)
without relying on an edit cut boundary. Analyzes high-frequency sawtooth patterns
in the detrended log consecutive frame difference signal.

Algorithm:
1. Decode video with ffmpeg at ORIGINAL frame rate (no fps decimation filter),
   scaled to long side 160, grayscale, autorotate.
   d[t] = mean |frame[t+1] - frame[t]| in float32.
2. u[t] = log(d[t] + 0.05) - rolling_median(log(d + 0.05), window=21).
3. Autocorrelation r[k] of u (mean-removed, variance-normalized) for lags 1..16.
4. For candidate periods p in 3..12:
   - r[p], r[2p] (if 2p <= 16)
   - peakiness = r[p] - max(r[p-1], r[p+1])
   - phase_contrast = max_phi(mean(u[t | t % p == phi])) - median_phi(mean(u[t | t % p == phi]))
5. Return best period p* (highest peakiness among p with r[p] > 0), r[p*], r[2p*],
   peakiness, phase_contrast, n_pairs, and expected_drop_fraction = 1 / (p* + 1).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy.ndimage


def decode_video_original_rate_160(video_path: str | Path) -> tuple[np.ndarray, float]:
    """
    Decodes video frames using ffmpeg at original frame rate (passthrough timestamps, no fps filter),
    scaled to long side 160, grayscale, with autorotate enabled.
    Returns: (gray_frames [N, H, W] float32, orig_fps float).
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    orig_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    vf = "scale=160:160:force_original_aspect_ratio=decrease"

    # Probe dimensions
    probe_cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-vframes", "1", "-f", "image2", "-vcodec", "png", "-"
    ]
    png_bytes = subprocess.check_output(probe_cmd)
    probe_frame = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if probe_frame is None:
        raise RuntimeError(f"FFmpeg probe failed for {video_path}")
    h, w = probe_frame.shape

    # Read rawvideo grayscale frames
    read_cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"
    ]
    raw_bytes = subprocess.check_output(read_cmd)
    frame_size = h * w
    n_frames = len(raw_bytes) // frame_size
    frames = np.frombuffer(raw_bytes[:n_frames * frame_size], dtype=np.uint8).reshape((n_frames, h, w))
    return frames.astype(np.float32), orig_fps


def compute_cadence_metrics(frames: np.ndarray) -> dict[str, Any]:
    """
    Computes cadence and periodic drop metrics from decoded grayscale float32 frames.
    """
    if len(frames) < 4:
        return {
            "best_p": 4,
            "r_p": 0.0,
            "r_2p": None,
            "peakiness": 0.0,
            "phase_contrast": 0.0,
            "n_pairs": max(0, len(frames) - 1),
            "expected_drop_fraction": 0.20,
            "all_periods": {},
            "autocorr_1_16": [0.0] * 16,
        }

    # Step 1: d[t] = mean |frame[t+1] - frame[t]|
    d = np.mean(np.abs(frames[1:] - frames[:-1]), axis=(1, 2))
    n_pairs = len(d)

    # Step 2: u[t] = log(d[t] + 0.05) - rolling median (window 21 pairs)
    s = np.log(d + 0.05)
    win = 21 if n_pairs >= 21 else (n_pairs if n_pairs % 2 == 1 else max(3, n_pairs - 1))
    if win < 3:
        win = 3
    roll_med = scipy.ndimage.median_filter(s, size=win, mode="reflect")
    u = s - roll_med

    # Step 3: Autocorrelation r[k] of u (mean-removed, variance-normalised) for lags 1..16
    u_mean = float(np.mean(u))
    u_var = float(np.var(u))
    r: dict[int, float] = {}

    for k in range(1, 17):
        if k < n_pairs and u_var > 1e-12:
            val = float(np.sum((u[:-k] - u_mean) * (u[k:] - u_mean)) / ((n_pairs - k) * u_var))
        else:
            val = 0.0
        r[k] = val

    # Step 4: Candidate periods p = 3..12
    p_results: dict[int, dict[str, Any]] = {}
    for p in range(3, 13):
        r_p = r.get(p, 0.0)
        r_2p = r.get(2 * p, None) if 2 * p <= 16 else None

        # Peakiness = r[p] - max(r[p-1], r[p+1])
        left = r.get(p - 1, 0.0)
        right = r.get(p + 1, 0.0)
        peakiness = float(r_p - max(left, right))

        # Phase contrast = max over phases of mean(u[t | t % p == phi]) minus median of phase means
        phase_means: list[float] = []
        for phi in range(p):
            sub = [u[t] for t in range(n_pairs) if t % p == phi]
            phase_means.append(float(np.mean(sub)) if sub else 0.0)

        phase_contrast = float(np.max(phase_means) - np.median(phase_means))

        p_results[p] = {
            "period": p,
            "r_p": round(r_p, 4),
            "r_2p": round(r_2p, 4) if r_2p is not None else None,
            "peakiness": round(peakiness, 4),
            "phase_contrast": round(phase_contrast, 4),
            "expected_drop_fraction": round(1.0 / (p + 1), 4),
        }

    # Step 5: Best period p* (highest peakiness among p with r[p] > 0)
    candidates = [p for p in range(3, 13) if p_results[p]["r_p"] > 0]
    if candidates:
        best_p = max(candidates, key=lambda p: p_results[p]["peakiness"])
    else:
        best_p = max(range(3, 13), key=lambda p: p_results[p]["peakiness"])

    best_res = p_results[best_p]
    autocorr_list = [round(r[k], 4) for k in range(1, 17)]

    return {
        "best_p": best_p,
        "r_p": best_res["r_p"],
        "r_2p": best_res["r_2p"],
        "peakiness": best_res["peakiness"],
        "phase_contrast": best_res["phase_contrast"],
        "n_pairs": n_pairs,
        "expected_drop_fraction": best_res["expected_drop_fraction"],
        "all_periods": p_results,
        "autocorr_1_16": autocorr_list,
    }


def cadence_report(
    video_path: str | Path,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Main entry point: cadence_report(video_path) -> dict.
    Returns cadence analysis report and classification if thresholds are supplied
    or found in ai-service/models/cadence_thresholds.json.
    """
    video_path = Path(video_path)
    frames, fps = decode_video_original_rate_160(video_path)
    report = compute_cadence_metrics(frames)
    report["filename"] = video_path.name
    report["fps"] = fps

    # Optional detection decision
    if thresholds is None:
        default_th_path = Path(__file__).resolve().parent.parent / "models" / "cadence_thresholds.json"
        if default_th_path.exists():
            try:
                with open(default_th_path, "r") as f:
                    thresholds = json.load(f)
            except Exception:
                thresholds = None

    if thresholds is not None:
        th_r = float(thresholds.get("r_p", 0.35))
        th_peak = float(thresholds.get("peakiness", 0.25))
        th_contrast = float(thresholds.get("phase_contrast", 0.25))
        is_detected = (
            report["r_p"] >= th_r
            and report["peakiness"] >= th_peak
            and report["phase_contrast"] >= th_contrast
        )
        report["detected"] = bool(is_detected)
        report["applied_thresholds"] = {
            "r_p": th_r,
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
        print("Usage: python cadence.py <video_path>")
