#!/usr/bin/env python3
"""
candidate_features.py – Comparative evaluation of motion and appearance features for deletion cut detection.

Features evaluated per consecutive frame pair at ORIGINAL frame rate (160 long-side, autorotate):
1. pixel_mad (baseline): Mean absolute difference of consecutive grayscale frames.
2. mc_residual: Farneback optical flow (pyr_scale=0.5, levels=2, winsize=15, iterations=2),
   warping frame t+1 back to frame t, mean absolute residual excluding 5% border.
3. cam_jerk: Magnitude of the 2nd difference of global camera translation trajectory:
   - cam_jerk_pc: translation via cv2.phaseCorrelate.
   - cam_jerk_flow: translation via median optical flow vector.
4. flow_disc: Mean |flow_t - flow_(t-1)| over the spatial field.
5. bright_jump:
   - bright_change: |mean brightness change| between frames.
   - hsv_hist_dist: Bhattacharyya distance between 3D HSV histograms.

Evaluation metrics:
- Robust z-scores (median & MAD with 1e-4 floor).
- Best rank of ground-truth cut pair within +/-0.1 s.
- Top-1 and Top-3 counts across 10 real human deletion cuts.
- Median z at cut.
- Computation time (ms / pair).
- Threshold search locating >= 7/10 deletions (+/-0.2 s, peak picking 0.2 s min separation).
- False alarm rates (events/vid) on 10 dimmed, 10 reversed, 10 clean videos.
- Combined detector: z_combined = max over the best 3 features.
- Saves z-profile PNGs for 3 videos with ground truth cut marked.

Usage:
    python ai-service/benchmarks/candidate_features.py \\
        --edited ~/fyp_data/real_edits_test \\
        --clean ~/fyp_data/test_source_material \\
        --labels ~/fyp_data/labels/real_edits_ground_truth.csv \\
        --out ~/fyp_data/diag
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Path setup
_HERE = Path(__file__).resolve().parent
AI_SERVICE_DIR = _HERE.parent
REPO_ROOT = AI_SERVICE_DIR.parent
if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate candidate features for real-world video edit detection."
    )
    parser.add_argument(
        "--edited",
        type=Path,
        default=Path("~/fyp_data/real_edits_test").expanduser(),
        help="Folder containing real edited test videos",
    )
    parser.add_argument(
        "--clean",
        type=Path,
        default=Path("~/fyp_data/test_source_material").expanduser(),
        help="Folder containing clean source material",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("~/fyp_data/labels/real_edits_ground_truth.csv").expanduser(),
        help="CSV file containing ground truth annotations",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("~/fyp_data/diag").expanduser(),
        help="Output directory for saved figures and diagnostics",
    )
    return parser.parse_args()


# =============================================================================
# A. Sanity Checks
# =============================================================================

def run_sanity_check_img0754(repo_root: Path) -> dict[str, Any]:
    """
    Sanity Check A.2:
    Validate on server/uploads/IMG_0754.MOV (known cuts at original-rate frames 209, 304, 571, 731, 874).
    Each known cut must have robust z >= 15 and rank within the top 6 pairs.
    Stops with ValueError if any check fails.
    """
    candidate_paths = [
        repo_root / "server/uploads/IMG_0754.MOV",
        Path("server/uploads/IMG_0754.MOV"),
        repo_root / "server/uploads/1794364968050-g1zdr7f.mov",
    ]
    img_path = None
    for p in candidate_paths:
        if p.exists():
            img_path = p
            break

    if img_path is None:
        raise FileNotFoundError(
            f"[SANITY CHECK A.2 FAILED] Could not locate server/uploads/IMG_0754.MOV in {repo_root}"
        )

    print("=" * 115)
    print("SANITY CHECK A.2: VALIDATION ON server/uploads/IMG_0754.MOV (PRINTED FIRST)")
    print("=" * 115)
    frames, orig_fps = decode_video_160(img_path)
    gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    total_frames = len(gray_frames)
    print(f"Decoded {total_frames} frames @ {orig_fps:.2f} fps (160 long-side, autorotate).")

    # Sanity Check A.1: Cast to float32 BEFORE subtracting
    gray_f32 = np.array(gray_frames, dtype=np.float32)
    d = np.mean(np.abs(gray_f32[1:] - gray_f32[:-1]), axis=(1, 2))
    med_d = float(np.median(d))
    mad_d = float(np.median(np.abs(d - med_d)))
    if mad_d < 1e-6:
        mad_d = float(np.mean(np.abs(d - med_d))) or 1.0
    z = (d - med_d) / mad_d

    print(f"Median per-pair difference: {med_d:.2f} (<= 20.0: PASS, MAD = {mad_d:.2f})")
    if med_d > 20.0:
        raise ValueError(
            f"[SANITY CHECK A.1 FAILED] IMG_0754.MOV median difference {med_d:.2f} exceeds threshold 20.0!"
        )

    known_cuts = [209, 304, 571, 731, 874]
    cut_results = []
    print("\nVerifying known cuts on IMG_0754.MOV:")
    for c in known_cuts:
        cand_pairs = [c - 1, c] if c < len(z) else [c - 1]
        best_p = max(cand_pairs, key=lambda p: z[p])
        z_val = float(z[best_p])
        rank = int(np.sum(z > z_val) + 1)
        cut_results.append({
            "cut_frame": c,
            "pair": best_p,
            "z": z_val,
            "rank": rank,
        })
        print(
            f"  • Cut frame {c:3d}: Pair {best_p:3d} (f{best_p}->f{best_p+1}) | "
            f"z = {z_val:5.2f} (>= 15.0: PASS) | Rank = {rank:2d} (<= 6: PASS)"
        )
        if z_val < 15.0:
            raise ValueError(
                f"[SANITY CHECK A.2 FAILED] IMG_0754.MOV cut frame {c} has z = {z_val:.2f} < 15.0!"
            )
        if rank > 6:
            raise ValueError(
                f"[SANITY CHECK A.2 FAILED] IMG_0754.MOV cut frame {c} has rank {rank} > 6!"
            )

    print("\n>>> ALL IMG_0754.MOV SANITY CHECKS PASSED (z >= 15.0 and Rank <= 6 for all 5 cuts) <<<\n")
    print("=" * 115 + "\n")
    return {"median_d": med_d, "cuts": cut_results}


# =============================================================================
# B. Feature Extraction & Decoding
# =============================================================================

def decode_video_160(video_path: Path) -> tuple[np.ndarray, float]:
    """
    Decodes video frames using ffmpeg at ORIGINAL frame rate,
    scaled to long side 160, bgr24, with autorotate enabled.
    Returns: (bgr_frames [N, H, W, 3], orig_fps).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video via OpenCV: {video_path}")
    orig_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    vf = "scale=160:160:force_original_aspect_ratio=decrease"

    probe_cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-vframes", "1", "-f", "image2", "-vcodec", "png", "-"
    ]
    png_bytes = subprocess.check_output(probe_cmd)
    probe_frame = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    if probe_frame is None:
        raise RuntimeError(f"FFmpeg probe failed for {video_path}")
    h, w = probe_frame.shape[:2]

    read_cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"
    ]
    raw_bytes = subprocess.check_output(read_cmd)
    frame_size = h * w * 3
    n_frames = len(raw_bytes) // frame_size
    frames = np.frombuffer(raw_bytes[:n_frames * frame_size], dtype=np.uint8).reshape((n_frames, h, w, 3))
    return frames, orig_fps


def compute_candidate_features(bgr_frames: np.ndarray, video_name: str = "") -> dict[str, tuple[np.ndarray, float]]:
    """
    Computes candidate features across consecutive frame pairs:
    1. pixel_mad (baseline)
    2. mc_residual: Farneback flow (pyr_scale 0.5, levels 2, winsize 15, iterations 2), remap, 5% border exclusion
    3. cam_jerk: magnitude of second difference of translation trajectory (phaseCorrelate & median flow vector)
    4. flow_disc: mean |flow_t - flow_(t-1)| over the field
    5. bright_jump: |mean brightness change| and HSV histogram distance
    Returns dict mapping feature_name -> (feature_array [n_pairs], ms_per_pair).
    """
    n_frames, h, w, _ = bgr_frames.shape
    n_pairs = n_frames - 1
    if n_pairs < 1:
        empty = np.zeros(0, dtype=np.float32)
        return {
            "pixel_mad": (empty, 0.0),
            "mc_residual": (empty, 0.0),
            "cam_jerk_pc": (empty, 0.0),
            "cam_jerk_flow": (empty, 0.0),
            "flow_disc": (empty, 0.0),
            "bright_change": (empty, 0.0),
            "hsv_hist_dist": (empty, 0.0),
        }

    gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in bgr_frames]

    # Sanity Check A.1: Cast frames to float32 BEFORE subtracting
    gray_f32 = np.array(gray_frames, dtype=np.float32)
    d_pairs = np.mean(np.abs(gray_f32[1:] - gray_f32[:-1]), axis=(1, 2))
    med_d = float(np.median(d_pairs))
    if med_d > 20.0:
        raise ValueError(
            f"[SANITY CHECK A.1 FAILED] {video_name} median per-pair difference {med_d:.2f} > 20.0 (0-255 scale)!"
        )

    # 1. pixel_mad (baseline)
    t0 = time.perf_counter()
    pixel_mad = d_pairs.astype(np.float32)
    t_pixel_mad = (time.perf_counter() - t0) / n_pairs * 1000.0

    # 2. mc_residual: Farneback flow (pyr_scale 0.5, levels 2, winsize 15, iterations 2)
    t0 = time.perf_counter()
    flows = []
    mc_residuals = np.zeros(n_pairs, dtype=np.float32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    by = max(1, int(round(h * 0.05)))
    bx = max(1, int(round(w * 0.05)))

    for t in range(n_pairs):
        f1, f2 = gray_frames[t], gray_frames[t + 1]
        flow = cv2.calcOpticalFlowFarneback(f1, f2, None, 0.5, 2, 15, 2, 5, 1.1, 0)
        flows.append(flow)
        map_x = x + flow[..., 0]
        map_y = y + flow[..., 1]
        warped = cv2.remap(f2, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        diff = np.abs(f1.astype(np.float32) - warped.astype(np.float32))
        mc_residuals[t] = np.mean(diff[by : h - by, bx : w - bx])
    t_mc_res = (time.perf_counter() - t0) / n_pairs * 1000.0

    # 3. cam_jerk: global translation per pair (phaseCorrelate & median flow vector)
    # 3a. Phase correlate
    t0 = time.perf_counter()
    trans_pc = np.zeros((n_pairs, 2), dtype=np.float32)
    for t in range(n_pairs):
        (dx, dy), _ = cv2.phaseCorrelate(gray_f32[t], gray_f32[t + 1])
        trans_pc[t] = [dx, dy]
    d1_pc = np.diff(trans_pc, axis=0)
    d2_pc = np.diff(d1_pc, axis=0)
    jerk_pc = np.pad(np.linalg.norm(d2_pc, axis=-1), (1, 1), mode="edge").astype(np.float32)
    t_cam_jerk_pc = (time.perf_counter() - t0) / n_pairs * 1000.0

    # 3b. Median flow vector
    t0 = time.perf_counter()
    trans_fl = np.zeros((n_pairs, 2), dtype=np.float32)
    for t in range(n_pairs):
        trans_fl[t] = [np.median(flows[t][..., 0]), np.median(flows[t][..., 1])]
    d1_fl = np.diff(trans_fl, axis=0)
    d2_fl = np.diff(d1_fl, axis=0)
    jerk_fl = np.pad(np.linalg.norm(d2_fl, axis=-1), (1, 1), mode="edge").astype(np.float32)
    t_cam_jerk_fl = (time.perf_counter() - t0) / n_pairs * 1000.0

    # 4. flow_disc: mean |flow_t - flow_(t-1)| over the field
    t0 = time.perf_counter()
    flow_disc = np.zeros(n_pairs, dtype=np.float32)
    for t in range(1, n_pairs):
        flow_disc[t] = np.mean(np.abs(flows[t] - flows[t - 1]))
    if n_pairs > 1:
        flow_disc[0] = flow_disc[1]
    t_flow_disc = (time.perf_counter() - t0) / n_pairs * 1000.0

    # 5. bright_jump: |mean brightness change| and HSV histogram distance
    t0 = time.perf_counter()
    bright_change = np.zeros(n_pairs, dtype=np.float32)
    means = [float(np.mean(f)) for f in gray_frames]
    for t in range(n_pairs):
        bright_change[t] = abs(means[t + 1] - means[t])
    t_bright_change = (time.perf_counter() - t0) / n_pairs * 1000.0

    t0 = time.perf_counter()
    def calc_hsv_hist(img: np.ndarray) -> np.ndarray:
        c_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([c_img], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256]).astype(np.float32)
        cv2.normalize(h, h, 1.0, 0.0, cv2.NORM_L1)
        return h

    hists = [calc_hsv_hist(f) for f in bgr_frames]
    hsv_dists = np.zeros(n_pairs, dtype=np.float32)
    for t in range(n_pairs):
        hsv_dists[t] = cv2.compareHist(hists[t], hists[t + 1], cv2.HISTCMP_BHATTACHARYYA)
    t_hsv_dist = (time.perf_counter() - t0) / n_pairs * 1000.0

    return {
        "pixel_mad": (pixel_mad, t_pixel_mad),
        "mc_residual": (mc_residuals, t_mc_res),
        "cam_jerk_pc": (jerk_pc, t_cam_jerk_pc),
        "cam_jerk_flow": (jerk_fl, t_cam_jerk_fl),
        "flow_disc": (flow_disc, t_flow_disc),
        "bright_change": (bright_change, t_bright_change),
        "hsv_hist_dist": (hsv_dists, t_hsv_dist),
    }


def compute_robust_z(arr: np.ndarray, floor: float = 1e-4) -> tuple[np.ndarray, float, float]:
    """
    Computes robust z-score: (arr - median) / MAD with small floor.
    Returns: (z, median, mad).
    """
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float32), 0.0, 1.0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad < floor:
        mad = float(np.mean(np.abs(arr - med))) or floor
    z = ((arr - med) / mad).astype(np.float32)
    return z, med, mad


def pick_peaks_z(
    z_scores: np.ndarray, fps: float, threshold: float, min_distance_s: float = 0.2
) -> tuple[list[int], np.ndarray]:
    """
    Detects local peaks strictly >= threshold separated by at least min_distance_s.
    Returns (peak_indices, peak_timestamps_s).
    """
    min_dist = max(1, int(round(min_distance_s * fps)))
    peaks: list[int] = []
    n = len(z_scores)
    for i in range(n):
        if z_scores[i] >= threshold:
            left = z_scores[i - 1] if i > 0 else -1.0
            right = z_scores[i + 1] if i < n - 1 else -1.0
            if z_scores[i] >= left and z_scores[i] >= right:
                if not peaks or (i - peaks[-1]) >= min_dist:
                    peaks.append(i)
                elif z_scores[i] > z_scores[peaks[-1]]:
                    peaks[-1] = i
    return peaks, np.array([(p + 1) / fps for p in peaks])


# =============================================================================
# Main Evaluation Harness
# =============================================================================

def main() -> None:
    args = parse_args()

    print("=" * 115)
    print("CANDIDATE FEATURES BENCHMARK FOR REAL DELETION CUT DETECTION")
    print("=" * 115)
    print(f"Edited Videos:  {args.edited}")
    print(f"Clean Videos:   {args.clean}")
    print(f"Labels CSV:     {args.labels}")
    print(f"Output Dir:     {args.out}")
    print("=" * 115 + "\n")

    # Sanity Check A.2: Validate on server/uploads/IMG_0754.MOV FIRST
    run_sanity_check_img0754(REPO_ROOT)

    if not args.labels.exists():
        raise FileNotFoundError(f"Labels CSV does not exist: {args.labels}")
    if not args.edited.exists():
        raise FileNotFoundError(f"Edited folder does not exist: {args.edited}")

    df_labels = pd.read_csv(args.labels)

    # Filter high-confidence deletions
    mask_del = (df_labels["edit_type"].astype(str).str.lower() == "deletion") & (
        df_labels["confidence"].astype(str).str.lower() == "high"
    )
    df_deletions = df_labels[mask_del].copy().reset_index(drop=True)
    print(f"Found {len(df_deletions)} high-confidence deletion rows.")

    mask_dim = (df_labels["edit_type"].astype(str).str.lower() == "dimmed") & (
        df_labels["confidence"].astype(str).str.lower() == "high"
    )
    df_dimmed = df_labels[mask_dim].copy().reset_index(drop=True)

    mask_rev = (df_labels["edit_type"].astype(str).str.lower() == "reversed") & (
        df_labels["confidence"].astype(str).str.lower() == "high"
    )
    df_reversed = df_labels[mask_rev].copy().reset_index(drop=True)

    clean_video_paths = sorted(
        [p for p in args.clean.glob("*.MP4") if p.is_file() and not p.name.startswith(".")]
        + [p for p in args.clean.glob("*.mp4") if p.is_file() and not p.name.startswith(".")]
    )

    print(
        f"Queue: {len(df_deletions)} deletions, {len(df_dimmed)} dimmed, "
        f"{len(df_reversed)} reversed, {len(clean_video_paths)} clean source videos.\n"
    )

    # Storage for precomputed features & z-scores across all categories
    all_categories: dict[str, list[dict[str, Any]]] = {
        "deletion": [],
        "dimmed": [],
        "reversed": [],
        "clean": [],
    }

    print("Extracting features across all videos (Sanity Check A.1 verification)...")
    # Deletions
    for _, row in df_deletions.iterrows():
        vpath = args.edited / str(row["filename"])
        bgr, fps = decode_video_160(vpath)
        feats = compute_candidate_features(bgr, video_name=vpath.name)
        z_dict = {k: compute_robust_z(arr)[0] for k, (arr, _) in feats.items()}
        t_ms_dict = {k: t_ms for k, (_, t_ms) in feats.items()}
        all_categories["deletion"].append({
            "name": vpath.name,
            "path": vpath,
            "fps": fps,
            "gt_s": float(row["edit_start_s"]),
            "n_pairs": len(bgr) - 1,
            "z": z_dict,
            "t_ms": t_ms_dict,
        })

    # Dimmed
    for _, row in df_dimmed.iterrows():
        vpath = args.edited / str(row["filename"])
        if not vpath.exists():
            continue
        bgr, fps = decode_video_160(vpath)
        feats = compute_candidate_features(bgr, video_name=vpath.name)
        z_dict = {k: compute_robust_z(arr)[0] for k, (arr, _) in feats.items()}
        t_ms_dict = {k: t_ms for k, (_, t_ms) in feats.items()}
        all_categories["dimmed"].append({
            "name": vpath.name,
            "path": vpath,
            "fps": fps,
            "gt_s": None,
            "n_pairs": len(bgr) - 1,
            "z": z_dict,
            "t_ms": t_ms_dict,
        })

    # Reversed
    for _, row in df_reversed.iterrows():
        vpath = args.edited / str(row["filename"])
        if not vpath.exists():
            continue
        bgr, fps = decode_video_160(vpath)
        feats = compute_candidate_features(bgr, video_name=vpath.name)
        z_dict = {k: compute_robust_z(arr)[0] for k, (arr, _) in feats.items()}
        t_ms_dict = {k: t_ms for k, (_, t_ms) in feats.items()}
        all_categories["reversed"].append({
            "name": vpath.name,
            "path": vpath,
            "fps": fps,
            "gt_s": None,
            "n_pairs": len(bgr) - 1,
            "z": z_dict,
            "t_ms": t_ms_dict,
        })

    # Clean
    for vpath in clean_video_paths:
        bgr, fps = decode_video_160(vpath)
        feats = compute_candidate_features(bgr, video_name=vpath.name)
        z_dict = {k: compute_robust_z(arr)[0] for k, (arr, _) in feats.items()}
        t_ms_dict = {k: t_ms for k, (_, t_ms) in feats.items()}
        all_categories["clean"].append({
            "name": vpath.name,
            "path": vpath,
            "fps": fps,
            "gt_s": None,
            "n_pairs": len(bgr) - 1,
            "z": z_dict,
            "t_ms": t_ms_dict,
        })

    print(
        f"\nSuccessfully extracted all features for {len(all_categories['deletion'])} deletions, "
        f"{len(all_categories['dimmed'])} dimmed, {len(all_categories['reversed'])} reversed, "
        f"{len(all_categories['clean'])} clean.\n"
    )

    feature_keys = [
        "pixel_mad",
        "mc_residual",
        "cam_jerk_pc",
        "cam_jerk_flow",
        "flow_disc",
        "bright_change",
        "hsv_hist_dist",
    ]

    # Evaluate individual candidate features
    results_list: list[dict[str, Any]] = []

    for f_key in feature_keys:
        top1 = 0
        top3 = 0
        z_cuts = []
        times_ms = []

        for it in all_categories["deletion"]:
            z = it["z"][f_key]
            times_ms.append(it["t_ms"][f_key])
            pair_times = np.array([(i + 1) / it["fps"] for i in range(len(z))])
            mask_gt = np.abs(pair_times - it["gt_s"]) <= 0.1
            cands = np.where(mask_gt)[0]
            if len(cands) == 0:
                cands = [int(np.argmin(np.abs(pair_times - it["gt_s"])))]
            best_p = cands[int(np.argmax(z[cands]))]
            z_cut = float(z[best_p])
            rank = int(np.sum(z > z_cut) + 1)
            if rank == 1:
                top1 += 1
            if rank <= 3:
                top3 += 1
            z_cuts.append(z_cut)

        # Threshold search: find z threshold that locates at least 7/10 deletions (+/-0.2 s, peak picking 0.2s min_dist)
        target_th = None
        target_located = 0
        for th in np.arange(15.0, 1.0, -0.1):
            loc = 0
            for it in all_categories["deletion"]:
                _, p_times = pick_peaks_z(it["z"][f_key], it["fps"], float(th), min_distance_s=0.2)
                if np.any(np.abs(p_times - it["gt_s"]) <= 0.2):
                    loc += 1
            if loc >= 7:
                target_th = round(float(th), 2)
                target_located = loc
                break

        if target_th is None:
            target_th = 1.0
            target_located = sum(
                1 for it in all_categories["deletion"]
                if np.any(np.abs(pick_peaks_z(it["z"][f_key], it["fps"], 1.0, 0.2)[1] - it["gt_s"]) <= 0.2)
            )

        # False alarms on dimmed, reversed, clean at target_th
        dim_ev = sum(len(pick_peaks_z(it["z"][f_key], it["fps"], target_th, 0.2)[0]) for it in all_categories["dimmed"])
        rev_ev = sum(len(pick_peaks_z(it["z"][f_key], it["fps"], target_th, 0.2)[0]) for it in all_categories["reversed"])
        cln_ev = sum(len(pick_peaks_z(it["z"][f_key], it["fps"], target_th, 0.2)[0]) for it in all_categories["clean"])

        dim_rate = dim_ev / len(all_categories["dimmed"]) if all_categories["dimmed"] else 0.0
        rev_rate = rev_ev / len(all_categories["reversed"]) if all_categories["reversed"] else 0.0
        cln_rate = cln_ev / len(all_categories["clean"]) if all_categories["clean"] else 0.0
        tot_false_rate = (dim_ev + rev_ev + cln_ev) / 30.0

        results_list.append({
            "feature": f_key,
            "top1": top1,
            "top3": top3,
            "med_z": float(np.median(z_cuts)),
            "ms_pair": float(np.mean(times_ms)),
            "th": target_th,
            "located": target_located,
            "dim_ev_rate": dim_rate,
            "rev_ev_rate": rev_rate,
            "cln_ev_rate": cln_rate,
            "tot_false_rate": tot_false_rate,
        })

    # Rank features by (top-3 count desc, total false events per video asc)
    results_list.sort(key=lambda r: (-r["top3"], r["tot_false_rate"]))

    # Best 3 features for combined detector
    best_3_keys = [r["feature"] for r in results_list[:3]]

    # Combined detector: z_combined = max over best 3 features
    for cat in all_categories:
        for it in all_categories[cat]:
            stacked = np.array([it["z"][k] for k in best_3_keys])
            it["z_comb"] = np.max(stacked, axis=0)

    comb_top1 = 0
    comb_top3 = 0
    comb_z_cuts = []
    comb_times_ms = [sum(it["t_ms"][k] for k in best_3_keys) for it in all_categories["deletion"]]

    for it in all_categories["deletion"]:
        z = it["z_comb"]
        pair_times = np.array([(i + 1) / it["fps"] for i in range(len(z))])
        mask_gt = np.abs(pair_times - it["gt_s"]) <= 0.1
        cands = np.where(mask_gt)[0]
        if len(cands) == 0:
            cands = [int(np.argmin(np.abs(pair_times - it["gt_s"])))]
        best_p = cands[int(np.argmax(z[cands]))]
        z_cut = float(z[best_p])
        rank = int(np.sum(z > z_cut) + 1)
        if rank == 1:
            comb_top1 += 1
        if rank <= 3:
            comb_top3 += 1
        comb_z_cuts.append(z_cut)

    comb_th = None
    comb_loc = 0
    for th in np.arange(15.0, 1.0, -0.1):
        loc = 0
        for it in all_categories["deletion"]:
            _, p_times = pick_peaks_z(it["z_comb"], it["fps"], float(th), min_distance_s=0.2)
            if np.any(np.abs(p_times - it["gt_s"]) <= 0.2):
                loc += 1
        if loc >= 7:
            comb_th = round(float(th), 2)
            comb_loc = loc
            break

    if comb_th is None:
        comb_th = 1.0
        comb_loc = sum(
            1 for it in all_categories["deletion"]
            if np.any(np.abs(pick_peaks_z(it["z_comb"], it["fps"], 1.0, 0.2)[1] - it["gt_s"]) <= 0.2)
        )

    comb_dim = sum(len(pick_peaks_z(it["z_comb"], it["fps"], comb_th, 0.2)[0]) for it in all_categories["dimmed"])
    comb_rev = sum(len(pick_peaks_z(it["z_comb"], it["fps"], comb_th, 0.2)[0]) for it in all_categories["reversed"])
    comb_cln = sum(len(pick_peaks_z(it["z_comb"], it["fps"], comb_th, 0.2)[0]) for it in all_categories["clean"])

    comb_row = {
        "feature": f"COMBINED ({'+'.join(best_3_keys)})",
        "top1": comb_top1,
        "top3": comb_top3,
        "med_z": float(np.median(comb_z_cuts)),
        "ms_pair": float(np.mean(comb_times_ms)),
        "th": comb_th,
        "located": comb_loc,
        "dim_ev_rate": comb_dim / 10.0,
        "rev_ev_rate": comb_rev / 10.0,
        "cln_ev_rate": comb_cln / 10.0,
        "tot_false_rate": (comb_dim + comb_rev + comb_cln) / 30.0,
    }

    # =========================================================================
    # Print Table of Ranked Features
    # =========================================================================
    print("=" * 125)
    print("TABLE: CANDIDATE FEATURES RANKED BY (TOP-3 COUNT, FALSE EVENTS PER VIDEO)")
    print("=" * 125)
    header = (
        f"{'Feature':<30} | {'Top-1':>5} | {'Top-3':>5} | {'Median z':>8} | {'ms/pair':>7} | "
        f"{'Th (>=7/10)':>11} | {'Dimmed FA':>9} | {'Reversed FA':>11} | {'Clean FA':>8} | {'Total FA/vid':>12}"
    )
    table_lines = [header, "-" * 125]

    for r in results_list:
        line = (
            f"{r['feature']:<30} | {r['top1']:>5} | {r['top3']:>5} | {r['med_z']:>8.2f} | {r['ms_pair']:>7.2f} | "
            f"{r['th']:>5.1f} ({r['located']}/10) | {r['dim_ev_rate']:>9.2f} | {r['rev_ev_rate']:>11.2f} | "
            f"{r['cln_ev_rate']:>8.2f} | {r['tot_false_rate']:>12.2f}"
        )
        table_lines.append(line)

    table_lines.append("-" * 125)
    # Add combined detector
    line_comb = (
        f"{comb_row['feature']:<30} | {comb_row['top1']:>5} | {comb_row['top3']:>5} | {comb_row['med_z']:>8.2f} | "
        f"{comb_row['ms_pair']:>7.2f} | {comb_row['th']:>5.1f} ({comb_row['located']}/10) | {comb_row['dim_ev_rate']:>9.2f} | "
        f"{comb_row['rev_ev_rate']:>11.2f} | {comb_row['cln_ev_rate']:>8.2f} | {comb_row['tot_false_rate']:>12.2f}"
    )
    table_lines.append(line_comb)
    table_lines.append("=" * 125)

    table_text = "\n".join(table_lines)
    print(table_text)

    # Deterministic table representation for SHA-256 hash (excluding variable CPU timing)
    hashable_lines = [
        f"{r['feature']}|{r['top1']}|{r['top3']}|{r['med_z']:.2f}|{r['th']:.1f}|{r['located']}|{r['dim_ev_rate']:.2f}|{r['rev_ev_rate']:.2f}|{r['cln_ev_rate']:.2f}|{r['tot_false_rate']:.2f}"
        for r in results_list
    ]
    hashable_lines.append(
        f"{comb_row['feature']}|{comb_row['top1']}|{comb_row['top3']}|{comb_row['med_z']:.2f}|{comb_row['th']:.1f}|{comb_row['located']}|{comb_row['dim_ev_rate']:.2f}|{comb_row['rev_ev_rate']:.2f}|{comb_row['cln_ev_rate']:.2f}|{comb_row['tot_false_rate']:.2f}"
    )
    table_hash = hashlib.sha256("\n".join(hashable_lines).strip().encode("utf-8")).hexdigest()[:10]
    print(f"\nCandidate Features Table SHA-256 Hash: {table_hash}")

    # =========================================================================
    # Save z-profile figure of the best feature as PNG for 3 videos
    # =========================================================================
    args.out.mkdir(parents=True, exist_ok=True)
    best_feature = results_list[0]["feature"]
    sample_videos = ["clip1_deletion.mp4", "clip5_deletion.mp4", "clip8_deletion.mp4"]

    print(f"\nSaving z-profile figures for best feature '{best_feature}' on 3 videos to {args.out}...")
    for vname in sample_videos:
        item = next((it for it in all_categories["deletion"] if it["name"] == vname), None)
        if item is None:
            continue

        z_prof = item["z"][best_feature]
        fps = item["fps"]
        gt_cut_s = item["gt_s"]
        times = np.array([(i + 1) / fps for i in range(len(z_prof))])

        fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
        ax.plot(times, z_prof, color="#2563eb", lw=1.8, label=f"{best_feature} z-score")
        ax.axvline(gt_cut_s, color="#dc2626", linestyle="--", lw=2.0, label=f"Ground-Truth Cut ({gt_cut_s:.3f}s)")
        ax.scatter([gt_cut_s], [np.max(z_prof[np.abs(times - gt_cut_s) <= 0.1])], color="#dc2626", s=60, zorder=5)

        ax.set_title(f"Z-Score Profile: {best_feature} on {vname}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Time (seconds)", fontsize=10)
        ax.set_ylabel("Robust Z-Score (d - median) / MAD", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", frameon=True)
        fig.tight_layout()

        out_png = args.out / f"z_profile_{Path(vname).stem}.png"
        fig.savefig(out_png)
        plt.close(fig)
        print(f"  • Saved: {out_png}")

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()
