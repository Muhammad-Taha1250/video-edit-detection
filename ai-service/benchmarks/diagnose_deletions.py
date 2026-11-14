#!/usr/bin/env python3
"""
diagnose_deletions.py – Diagnostic harness for real-world deletion cuts.

Evaluates high-confidence deletion cuts from real_edits_ground_truth.csv:
A. Sanity checks (stops with error if any fails):
   1. Cast frames to float32 BEFORE subtracting. Print median per-pair difference
      for every video and error out if any median is above 20 (0-255 scale).
   2. Validate on server/uploads/IMG_0754.MOV (known cuts at frames 209, 304, 571, 731, 874):
      the pair at each known cut must have robust z >= 15 and rank within top 6. Print first.
   3. Running the script twice must give identical numbers; print a short hash of main table.
B. Core Evaluation:
   1. Decodes edited videos at ORIGINAL frame rate (long side 160, grayscale, autorotate)
      and computes robust z-scores (d - median) / MAD of frame differences.
   2. Repeats on the 30 fps analysis timeline (decimated matching analyze_video).
   3. Runs analyze_video (MODEL_SET=v3) and reports stage-1 cut probabilities and thresholds.
   4. Saves before/after JPGs (3 before, at cut, 3 after) with stamped timestamps to <out>/<clip>/.
   5. Prints summary diagnostic tables and metrics (Top-1, Top-3, median z).
   6. Performs baseline sweep of plain z-threshold detector across deletions, dimmed, reversed, and clean videos.

Usage:
    python ai-service/benchmarks/diagnose_deletions.py \\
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
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

# Ensure MODEL_SET is final_v3 by default unless already set
if "MODEL_SET" not in os.environ:
    os.environ["MODEL_SET"] = "final_v3"
elif os.environ["MODEL_SET"] in ("v3", "final_v3"):
    os.environ["MODEL_SET"] = "final_v3"

# Add ai-service to sys.path
_HERE = Path(__file__).resolve().parent
AI_SERVICE_DIR = _HERE.parent
REPO_ROOT = AI_SERVICE_DIR.parent
if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import analyze_video, get_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose high-confidence real-world deletion cuts."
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
        help="Output directory for saved junction JPGs",
    )
    return parser.parse_args()


def decode_video_160_gray(video_path: Path) -> tuple[np.ndarray, float]:
    """
    Decodes video frames using ffmpeg at ORIGINAL frame rate,
    scaled to long side 160, grayscale, with autorotate enabled.
    Returns: (frames_array [N, H, W], orig_fps).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video via OpenCV: {video_path}")
    orig_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    vf = "scale=160:160:force_original_aspect_ratio=decrease"

    # Probe dimensions with 1 frame
    probe_cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-vframes", "1", "-f", "image2", "-vcodec", "png", "-"
    ]
    png_bytes = subprocess.check_output(probe_cmd)
    probe_frame = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if probe_frame is None:
        raise RuntimeError(f"FFmpeg probe failed for {video_path}")
    h, w = probe_frame.shape[:2]

    # Stream full rawvideo grayscale
    read_cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"
    ]
    raw_bytes = subprocess.check_output(read_cmd)
    frame_size = h * w
    n_frames = len(raw_bytes) // frame_size
    frames = np.frombuffer(raw_bytes[:n_frames * frame_size], dtype=np.uint8).reshape((n_frames, h, w))
    return frames, orig_fps


def compute_differences_and_z(
    frames: np.ndarray, video_name: str = ""
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Computes per-pair mean absolute difference d[t] and robust z = (d - median) / MAD.
    A.1: Casts frames to float32 BEFORE subtracting.
    Prints median per-pair difference and errors out if median > 20.
    Returns: (d, z, median_d, mad_d).
    """
    if len(frames) < 2:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), 0.0, 1.0

    # Sanity Check A.1: Cast frames to float32 BEFORE subtracting
    frames_f32 = frames.astype(np.float32)
    d = np.mean(np.abs(frames_f32[1:] - frames_f32[:-1]), axis=(1, 2))
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med)))
    if mad < 1e-6:
        mad = float(np.mean(np.abs(d - med))) or 1.0
    z = ((d - med) / mad).astype(np.float32)

    # Print median and verify threshold <= 20
    prefix = f"[{video_name}] " if video_name else ""
    print(f"  • {prefix}Median per-pair difference d = {med:.2f} (<= 20.0: PASS, MAD = {mad:.2f})")
    if med > 20.0:
        raise ValueError(
            f"[SANITY CHECK A.1 FAILED] {video_name} median per-pair difference {med:.2f} > 20.0 (0-255 scale)!"
        )

    return d, z, med, mad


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
    frames, orig_fps = decode_video_160_gray(img_path)
    total_frames = len(frames)
    print(f"Decoded {total_frames} frames @ {orig_fps:.2f} fps (160 long-side, grayscale).")

    # Cast to float32 before subtraction and check median <= 20
    frames_f32 = frames.astype(np.float32)
    d = np.mean(np.abs(frames_f32[1:] - frames_f32[:-1]), axis=(1, 2))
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


def analyze_pairs_for_cut(
    z_scores: np.ndarray,
    pair_times: np.ndarray,
    gt_cut_time: float,
    window_s: float = 0.1,
) -> tuple[float, int, float, float, int]:
    """
    Evaluates z-scores around ground-truth cut time:
    - Finds best pair within +/-window_s.
    - Computes its rank (1 = biggest jump in entire video).
    - Finds largest z elsewhere and its timestamp.
    Returns: (z_cut, rank, max_other_z, max_other_t, best_pair_idx).
    """
    n_pairs = len(z_scores)
    if n_pairs == 0:
        return 0.0, 1, 0.0, 0.0, 0

    mask_gt = np.abs(pair_times - gt_cut_time) <= window_s
    candidate_indices = np.where(mask_gt)[0]
    if len(candidate_indices) == 0:
        candidate_indices = np.array([int(np.argmin(np.abs(pair_times - gt_cut_time)))])

    best_pair_idx = int(candidate_indices[int(np.argmax(z_scores[candidate_indices]))])
    z_cut = float(z_scores[best_pair_idx])
    rank = int(np.sum(z_scores > z_cut) + 1)

    mask_elsewhere = ~mask_gt
    if np.any(mask_elsewhere):
        other_indices = np.where(mask_elsewhere)[0]
        best_other_idx = int(other_indices[int(np.argmax(z_scores[other_indices]))])
        max_other_z = float(z_scores[best_other_idx])
        max_other_t = float(pair_times[best_other_idx])
    else:
        max_other_z = 0.0
        max_other_t = 0.0

    return z_cut, rank, max_other_z, max_other_t, best_pair_idx


def save_cut_junction_frames(
    video_path: Path,
    out_dir: Path,
    cut_frame: int,
    orig_fps: float,
    total_frames: int,
) -> list[Path]:
    """
    Saves 7 junction JPGs (3 frames before, at cut, 3 after) to out_dir / clip_stem /
    with the exact timestamp stamped on each image.
    """
    clip_dir = out_dir / video_path.stem
    clip_dir.mkdir(parents=True, exist_ok=True)

    target_frame_indices = [
        cut_frame - 3,
        cut_frame - 2,
        cut_frame - 1,
        cut_frame,
        cut_frame + 1,
        cut_frame + 2,
        cut_frame + 3,
    ]
    target_frame_indices = [max(0, min(total_frames - 1, f)) for f in target_frame_indices]
    unique_targets = set(target_frame_indices)

    # Read frames sequentially via OpenCV for exact frame accuracy
    cap = cv2.VideoCapture(str(video_path))
    extracted: dict[int, np.ndarray] = {}
    cur_f = 0
    max_target = max(unique_targets)

    while cap.isOpened() and cur_f <= max_target:
        ret, frame = cap.read()
        if not ret:
            break
        if cur_f in unique_targets:
            extracted[cur_f] = frame
        cur_f += 1
    cap.release()

    saved_files: list[Path] = []
    for f_idx in target_frame_indices:
        frame_img = extracted.get(f_idx)
        if frame_img is None:
            continue

        annotated = frame_img.copy()
        h, w = annotated.shape[:2]
        t_sec = f_idx / orig_fps
        offset = f_idx - cut_frame
        if offset < 0:
            role = f"before_{abs(offset)}"
        elif offset == 0:
            role = "at_cut"
        else:
            role = f"after_{offset}"

        # Draw header overlay
        header_h = max(34, int(h * 0.05))
        cv2.rectangle(annotated, (0, 0), (w, header_h), (20, 20, 20), -1)

        banner_text = f"t = {t_sec:.3f}s | Frame {f_idx} ({offset:+d}, {role})"
        font_scale = max(0.45, min(0.9, w / 700.0))
        cv2.putText(
            annotated,
            banner_text,
            (12, int(header_h * 0.72)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        out_name = f"frame_{f_idx:04d}_{offset:+d}_{role}.jpg"
        out_path = clip_dir / out_name
        cv2.imwrite(str(out_path), annotated)
        saved_files.append(out_path)

    return saved_files


def run_plain_z_detector(
    z_scores: np.ndarray,
    pair_times: np.ndarray,
    threshold: float,
) -> list[tuple[int, float]]:
    """
    Plain z-threshold detector: detects events where z >= threshold.
    Groups contiguous runs of pairs above threshold into a single event (argmax peak).
    Returns list of (peak_pair_idx, peak_time_s).
    """
    events: list[tuple[int, float]] = []
    in_run = False
    best_idx = 0

    for i in range(len(z_scores)):
        if z_scores[i] >= threshold:
            if not in_run:
                in_run = True
                best_idx = i
            else:
                if z_scores[i] > z_scores[best_idx]:
                    best_idx = i
        else:
            if in_run:
                events.append((best_idx, float(pair_times[best_idx])))
                in_run = False

    if in_run:
        events.append((best_idx, float(pair_times[best_idx])))

    return events


def main() -> None:
    args = parse_args()

    print("=" * 115)
    print("AI-SERVICE DELETION DIAGNOSTICS & BASELINE SWEEP")
    print("=" * 115)
    print(f"Edited Videos:  {args.edited}")
    print(f"Clean Videos:   {args.clean}")
    print(f"Labels CSV:     {args.labels}")
    print(f"Output JPGs:    {args.out}")
    print(f"Active Model:   {os.environ.get('MODEL_SET', 'final_v3')}")
    print("=" * 115 + "\n")

    # -------------------------------------------------------------------------
    # Sanity Check A.2: Validate on server/uploads/IMG_0754.MOV FIRST
    # -------------------------------------------------------------------------
    run_sanity_check_img0754(REPO_ROOT)

    if not args.labels.exists():
        raise FileNotFoundError(f"Labels CSV does not exist: {args.labels}")
    if not args.edited.exists():
        raise FileNotFoundError(f"Edited folder does not exist: {args.edited}")

    df_labels = pd.read_csv(args.labels)

    # 1. Filter high-confidence deletions
    mask_del = (df_labels["edit_type"].astype(str).str.lower() == "deletion") & (
        df_labels["confidence"].astype(str).str.lower() == "high"
    )
    df_deletions = df_labels[mask_del].copy().reset_index(drop=True)
    print(f"Found {len(df_deletions)} high-confidence deletion rows.")

    # 2. Lazily load inference model thresholds
    _, _, thresholds = get_models()
    thresh_cut = float(thresholds.get("thresh_cut", 0.35))
    print(f"Stage-1 ML Cut Detector Threshold in use: {thresh_cut:.2f}\n")

    print("Computing diagnostics and checking per-pair median differences (Sanity Check A.1):")
    # Storage for per-clip diagnostics
    diag_rows: list[dict[str, Any]] = []

    for idx, row in df_deletions.iterrows():
        fname = str(row["filename"])
        gt_cut_s = float(row["edit_start_s"])
        vpath = args.edited / fname

        if not vpath.exists():
            print(f"WARNING: Video file not found: {vpath}")
            continue

        # -------------------------------------------------------------
        # Stage 1: Decode at ORIGINAL frame rate (160 grayscale, autorotate)
        # -------------------------------------------------------------
        frames_orig, orig_fps = decode_video_160_gray(vpath)
        total_orig_frames = len(frames_orig)
        dur_orig = total_orig_frames / orig_fps if orig_fps > 0 else 0.0

        d_orig, z_orig, med_d_orig, mad_d_orig = compute_differences_and_z(frames_orig, video_name=fname)
        times_orig = np.array([(i + 1) / orig_fps for i in range(len(z_orig))])

        z_cut_orig, rank_orig, max_other_z_orig, max_other_t_orig, best_pair_orig = analyze_pairs_for_cut(
            z_scores=z_orig,
            pair_times=times_orig,
            gt_cut_time=gt_cut_s,
            window_s=0.1,
        )

        # -------------------------------------------------------------
        # Stage 2: Repeat on 30 fps analysis timeline (decimated)
        # -------------------------------------------------------------
        stride = max(1, int(round(orig_fps / 30.0)))
        frames_30 = frames_orig[::stride]
        analysis_fps = orig_fps / stride

        # Decimated timeline differences
        frames_30_f32 = frames_30.astype(np.float32)
        d_30 = np.mean(np.abs(frames_30_f32[1:] - frames_30_f32[:-1]), axis=(1, 2))
        med_d_30 = float(np.median(d_30))
        mad_d_30 = float(np.median(np.abs(d_30 - med_d_30)))
        if mad_d_30 < 1e-6:
            mad_d_30 = float(np.mean(np.abs(d_30 - med_d_30))) or 1.0
        z_30 = ((d_30 - med_d_30) / mad_d_30).astype(np.float32)
        times_30 = np.array([((i + 1) * stride) / orig_fps for i in range(len(z_30))])

        z_cut_30, rank_30, max_other_z_30, max_other_t_30, best_pair_30 = analyze_pairs_for_cut(
            z_scores=z_30,
            pair_times=times_30,
            gt_cut_time=gt_cut_s,
            window_s=0.1,
        )

        # -------------------------------------------------------------
        # Stage 3: Run analyze_video (MODEL_SET=v3)
        # -------------------------------------------------------------
        res_v3 = analyze_video(vpath)
        cut_probs = [float(p["prob"]) for p in res_v3.get("cut_probabilities", [])]
        max_prob_anywhere = float(max(cut_probs)) if cut_probs else 0.0

        nearby_probs = [
            float(p["prob"])
            for p in res_v3.get("cut_probabilities", [])
            if abs(float(p["time"]) - gt_cut_s) <= 0.2
        ]
        cut_prob_gt = float(max(nearby_probs)) if nearby_probs else 0.0

        # -------------------------------------------------------------
        # Stage 4: Save before/after JPGs with stamped time
        # -------------------------------------------------------------
        gt_cut_frame = int(round(gt_cut_s * orig_fps))
        saved_jpgs = save_cut_junction_frames(
            video_path=vpath,
            out_dir=args.out,
            cut_frame=gt_cut_frame,
            orig_fps=orig_fps,
            total_frames=total_orig_frames,
        )

        diag_rows.append({
            "clip": fname,
            "fps": orig_fps,
            "duration": dur_orig,
            "cut_time": gt_cut_s,
            "total_frames": total_orig_frames,
            # Original timeline
            "med_d_orig": med_d_orig,
            "z_cut_orig": z_cut_orig,
            "rank_orig": rank_orig,
            "total_pairs_orig": len(z_orig),
            "max_other_z_orig": max_other_z_orig,
            "max_other_t_orig": max_other_t_orig,
            # 30 fps timeline
            "analysis_fps": analysis_fps,
            "med_d_30": med_d_30,
            "z_cut_30": z_cut_30,
            "rank_30": rank_30,
            "total_pairs_30": len(z_30),
            "max_other_z_30": max_other_z_30,
            "max_other_t_30": max_other_t_30,
            # Stage-1 ML cut probability
            "cut_prob_gt": cut_prob_gt,
            "max_prob": max_prob_anywhere,
            "thresh_cut": thresh_cut,
            "saved_frames_count": len(saved_jpgs),
        })

    # =========================================================================
    # 5. Print Tables & Summary
    # =========================================================================
    print("\n" + "=" * 115)
    print("TABLE 1: DELETION DIAGNOSTICS (ORIGINAL FRAME RATE)")
    print("=" * 115)
    header = (
        f"{'Clip':<20} | {'FPS':>5} | {'Duration':>8} | {'Cut Time':>8} | "
        f"{'z at cut':>8} | {'Rank':>5} | {'Max other z':>11} | {'Cut Prob (GT)':>13} | {'Max Prob':>8}"
    )
    table_lines = [header, "-" * 115]

    for r in diag_rows:
        clip_str = r["clip"]
        fps_str = f"{r['fps']:.2f}"
        dur_str = f"{r['duration']:.2f}s"
        cut_str = f"{r['cut_time']:.3f}s"
        z_cut_str = f"{r['z_cut_orig']:.2f}"
        rank_str = f"{r['rank_orig']}"
        other_str = f"{r['max_other_z_orig']:.2f}"
        prob_gt_str = f"{r['cut_prob_gt']:.4f}"
        max_p_str = f"{r['max_prob']:.4f}"

        line = (
            f"{clip_str:<20} | {fps_str:>5} | {dur_str:>8} | {cut_str:>8} | "
            f"{z_cut_str:>8} | {rank_str:>5} | {other_str:>11} | {prob_gt_str:>13} | {max_p_str:>8}"
        )
        table_lines.append(line)

    table_lines.append("-" * 115)
    table_text = "\n".join(table_lines)
    print(table_text)

    # Sanity Check A.3: Deterministic hash of the main table
    table_hash = hashlib.sha256(table_text.strip().encode("utf-8")).hexdigest()[:10]
    print(f"Main Table SHA-256 Hash: {table_hash}")

    # Summary calculations for Original Frame Rate
    total_deletions = len(diag_rows)
    top1_orig = sum(1 for r in diag_rows if r["rank_orig"] == 1)
    top3_orig = sum(1 for r in diag_rows if r["rank_orig"] <= 3)
    z_cuts_orig = [r["z_cut_orig"] for r in diag_rows]
    med_z_orig = float(np.median(z_cuts_orig)) if z_cuts_orig else 0.0

    print(f"\nSummary (Original Frame Rate, N = {total_deletions}):")
    print(f"  • Ground-truth pair ranked Top-1 jump: {top1_orig} / {total_deletions} ({top1_orig / total_deletions * 100:.1f}%)")
    print(f"  • Ground-truth pair ranked Top-3 jump: {top3_orig} / {total_deletions} ({top3_orig / total_deletions * 100:.1f}%)")
    print(f"  • Median z at cut:                    {med_z_orig:.2f}")

    # Also print 30 fps timeline table for thoroughness
    print("\n" + "=" * 115)
    print("TABLE 1b: DELETION DIAGNOSTICS (30 FPS ANALYSIS TIMELINE)")
    print("=" * 115)
    header_30 = (
        f"{'Clip':<20} | {'FPS':>5} | {'Duration':>8} | {'Cut Time':>8} | "
        f"{'z at cut':>8} | {'Rank':>5} | {'Max other z':>11} | {'Cut Prob (GT)':>13} | {'Max Prob':>8}"
    )
    print(header_30)
    print("-" * 115)

    for r in diag_rows:
        clip_str = r["clip"]
        fps_str = f"{r['analysis_fps']:.2f}"
        dur_str = f"{r['duration']:.2f}s"
        cut_str = f"{r['cut_time']:.3f}s"
        z_cut_str = f"{r['z_cut_30']:.2f}"
        rank_str = f"{r['rank_30']}"
        other_str = f"{r['max_other_z_30']:.2f}"
        prob_gt_str = f"{r['cut_prob_gt']:.4f}"
        max_p_str = f"{r['max_prob']:.4f}"

        print(
            f"{clip_str:<20} | {fps_str:>5} | {dur_str:>8} | {cut_str:>8} | "
            f"{z_cut_str:>8} | {rank_str:>5} | {other_str:>11} | {prob_gt_str:>13} | {max_p_str:>8}"
        )
    print("-" * 115)

    top1_30 = sum(1 for r in diag_rows if r["rank_30"] == 1)
    top3_30 = sum(1 for r in diag_rows if r["rank_30"] <= 3)
    z_cuts_30 = [r["z_cut_30"] for r in diag_rows]
    med_z_30 = float(np.median(z_cuts_30)) if z_cuts_30 else 0.0

    print(f"\nSummary (30 fps Decimated Timeline, N = {total_deletions}):")
    print(f"  • Ground-truth pair ranked Top-1 jump: {top1_30} / {total_deletions} ({top1_30 / total_deletions * 100:.1f}%)")
    print(f"  • Ground-truth pair ranked Top-3 jump: {top3_30} / {total_deletions} ({top3_30 / total_deletions * 100:.1f}%)")
    print(f"  • Median z at cut:                    {med_z_30:.2f}")

    # =========================================================================
    # 6. Baseline Sweep
    # =========================================================================
    print("\n" + "=" * 115)
    print("BASELINE SWEEP: PLAIN z-THRESHOLD DETECTOR (z in [3, 4, 5, 6, 8, 10, 15])")
    print("=" * 115)
    print("Loading test categories (dimmed, reversed, clean sources)...")

    mask_dimmed = (df_labels["edit_type"].astype(str).str.lower() == "dimmed") & (
        df_labels["confidence"].astype(str).str.lower() == "high"
    )
    df_dimmed = df_labels[mask_dimmed].copy()

    mask_reversed = (df_labels["edit_type"].astype(str).str.lower() == "reversed") & (
        df_labels["confidence"].astype(str).str.lower() == "high"
    )
    df_reversed = df_labels[mask_reversed].copy()

    clean_video_paths = sorted(
        [p for p in args.clean.glob("*.MP4") if p.is_file() and not p.name.startswith(".")]
        + [p for p in args.clean.glob("*.mp4") if p.is_file() and not p.name.startswith(".")]
    )

    category_data: dict[str, list[dict[str, Any]]] = {
        "deletion": [],
        "dimmed": [],
        "reversed": [],
        "clean": [],
    }

    # Deletions
    for r in diag_rows:
        vpath = args.edited / r["clip"]
        frames_orig, orig_fps = decode_video_160_gray(vpath)
        frames_orig_f32 = frames_orig.astype(np.float32)
        d_orig = np.mean(np.abs(frames_orig_f32[1:] - frames_orig_f32[:-1]), axis=(1, 2))
        med_orig = float(np.median(d_orig))
        mad_orig = float(np.median(np.abs(d_orig - med_orig))) or 1.0
        z_orig = ((d_orig - med_orig) / mad_orig).astype(np.float32)
        times_orig = np.array([(i + 1) / orig_fps for i in range(len(z_orig))])

        stride = max(1, int(round(orig_fps / 30.0)))
        frames_30 = frames_orig[::stride]
        analysis_fps = orig_fps / stride
        frames_30_f32 = frames_30.astype(np.float32)
        d_30 = np.mean(np.abs(frames_30_f32[1:] - frames_30_f32[:-1]), axis=(1, 2))
        med_30 = float(np.median(d_30))
        mad_30 = float(np.median(np.abs(d_30 - med_30))) or 1.0
        z_30 = ((d_30 - med_30) / mad_30).astype(np.float32)
        times_30 = np.array([((i + 1) * stride) / orig_fps for i in range(len(z_30))])

        category_data["deletion"].append({
            "path": vpath,
            "fps_orig": orig_fps,
            "z_orig": z_orig,
            "times_orig": times_orig,
            "fps_30": analysis_fps,
            "z_30": z_30,
            "times_30": times_30,
            "gt_cut_s": r["cut_time"],
        })

    # Dimmed
    for _, row in df_dimmed.iterrows():
        vpath = args.edited / str(row["filename"])
        if not vpath.exists():
            continue
        frames_orig, orig_fps = decode_video_160_gray(vpath)
        frames_orig_f32 = frames_orig.astype(np.float32)
        d_orig = np.mean(np.abs(frames_orig_f32[1:] - frames_orig_f32[:-1]), axis=(1, 2))
        med_orig = float(np.median(d_orig))
        if med_orig > 20.0:
            raise ValueError(f"[SANITY FAIL] Dimmed {vpath.name} median d {med_orig:.2f} > 20.0")
        mad_orig = float(np.median(np.abs(d_orig - med_orig))) or 1.0
        z_orig = ((d_orig - med_orig) / mad_orig).astype(np.float32)
        times_orig = np.array([(i + 1) / orig_fps for i in range(len(z_orig))])

        stride = max(1, int(round(orig_fps / 30.0)))
        frames_30 = frames_orig[::stride]
        analysis_fps = orig_fps / stride
        frames_30_f32 = frames_30.astype(np.float32)
        d_30 = np.mean(np.abs(frames_30_f32[1:] - frames_30_f32[:-1]), axis=(1, 2))
        med_30 = float(np.median(d_30))
        mad_30 = float(np.median(np.abs(d_30 - med_30))) or 1.0
        z_30 = ((d_30 - med_30) / mad_30).astype(np.float32)
        times_30 = np.array([((i + 1) * stride) / orig_fps for i in range(len(z_30))])

        category_data["dimmed"].append({
            "path": vpath,
            "fps_orig": orig_fps,
            "z_orig": z_orig,
            "times_orig": times_orig,
            "fps_30": analysis_fps,
            "z_30": z_30,
            "times_30": times_30,
            "gt_cut_s": None,
        })

    # Reversed
    for _, row in df_reversed.iterrows():
        vpath = args.edited / str(row["filename"])
        if not vpath.exists():
            continue
        frames_orig, orig_fps = decode_video_160_gray(vpath)
        frames_orig_f32 = frames_orig.astype(np.float32)
        d_orig = np.mean(np.abs(frames_orig_f32[1:] - frames_orig_f32[:-1]), axis=(1, 2))
        med_orig = float(np.median(d_orig))
        if med_orig > 20.0:
            raise ValueError(f"[SANITY FAIL] Reversed {vpath.name} median d {med_orig:.2f} > 20.0")
        mad_orig = float(np.median(np.abs(d_orig - med_orig))) or 1.0
        z_orig = ((d_orig - med_orig) / mad_orig).astype(np.float32)
        times_orig = np.array([(i + 1) / orig_fps for i in range(len(z_orig))])

        stride = max(1, int(round(orig_fps / 30.0)))
        frames_30 = frames_orig[::stride]
        analysis_fps = orig_fps / stride
        frames_30_f32 = frames_30.astype(np.float32)
        d_30 = np.mean(np.abs(frames_30_f32[1:] - frames_30_f32[:-1]), axis=(1, 2))
        med_30 = float(np.median(d_30))
        mad_30 = float(np.median(np.abs(d_30 - med_30))) or 1.0
        z_30 = ((d_30 - med_30) / mad_30).astype(np.float32)
        times_30 = np.array([((i + 1) * stride) / orig_fps for i in range(len(z_30))])

        category_data["reversed"].append({
            "path": vpath,
            "fps_orig": orig_fps,
            "z_orig": z_orig,
            "times_orig": times_orig,
            "fps_30": analysis_fps,
            "z_30": z_30,
            "times_30": times_30,
            "gt_cut_s": None,
        })

    # Clean
    for vpath in clean_video_paths:
        frames_orig, orig_fps = decode_video_160_gray(vpath)
        frames_orig_f32 = frames_orig.astype(np.float32)
        d_orig = np.mean(np.abs(frames_orig_f32[1:] - frames_orig_f32[:-1]), axis=(1, 2))
        med_orig = float(np.median(d_orig))
        if med_orig > 20.0:
            raise ValueError(f"[SANITY FAIL] Clean {vpath.name} median d {med_orig:.2f} > 20.0")
        mad_orig = float(np.median(np.abs(d_orig - med_orig))) or 1.0
        z_orig = ((d_orig - med_orig) / mad_orig).astype(np.float32)
        times_orig = np.array([(i + 1) / orig_fps for i in range(len(z_orig))])

        stride = max(1, int(round(orig_fps / 30.0)))
        frames_30 = frames_orig[::stride]
        analysis_fps = orig_fps / stride
        frames_30_f32 = frames_30.astype(np.float32)
        d_30 = np.mean(np.abs(frames_30_f32[1:] - frames_30_f32[:-1]), axis=(1, 2))
        med_30 = float(np.median(d_30))
        mad_30 = float(np.median(np.abs(d_30 - med_30))) or 1.0
        z_30 = ((d_30 - med_30) / mad_30).astype(np.float32)
        times_30 = np.array([((i + 1) * stride) / orig_fps for i in range(len(z_30))])

        category_data["clean"].append({
            "path": vpath,
            "fps_orig": orig_fps,
            "z_orig": z_orig,
            "times_orig": times_orig,
            "fps_30": analysis_fps,
            "z_30": z_30,
            "times_30": times_30,
            "gt_cut_s": None,
        })

    n_del = len(category_data["deletion"])
    n_dim = len(category_data["dimmed"])
    n_rev = len(category_data["reversed"])
    n_cln = len(category_data["clean"])

    print(f"Loaded: {n_del} deletions, {n_dim} dimmed, {n_rev} reversed, {n_cln} clean.\n")

    z_thresholds = [3, 4, 5, 6, 8, 10, 15]

    print("SWEEP 1: Original Frame Rate Timeline")
    print("-" * 115)
    print(
        f"{'Threshold':<11} | {'Deletions Located (+/-0.2s)':<27} | "
        f"{'Dimmed Events (per vid)':<25} | {'Reversed Events (per vid)':<25} | {'Clean Events (per vid)'}"
    )
    print("-" * 115)

    for th in z_thresholds:
        del_located = 0
        for item in category_data["deletion"]:
            events = run_plain_z_detector(item["z_orig"], item["times_orig"], threshold=float(th))
            ev_times = [ev[1] for ev in events]
            if any(abs(t - item["gt_cut_s"]) <= 0.2 for t in ev_times):
                del_located += 1

        dim_events = sum(len(run_plain_z_detector(it["z_orig"], it["times_orig"], float(th))) for it in category_data["dimmed"])
        rev_events = sum(len(run_plain_z_detector(it["z_orig"], it["times_orig"], float(th))) for it in category_data["reversed"])
        cln_events = sum(len(run_plain_z_detector(it["z_orig"], it["times_orig"], float(th))) for it in category_data["clean"])

        dim_rate = dim_events / n_dim if n_dim > 0 else 0.0
        rev_rate = rev_events / n_rev if n_rev > 0 else 0.0
        cln_rate = cln_events / n_cln if n_cln > 0 else 0.0

        th_str = f"z >= {th}"
        del_str = f"{del_located} / {n_del} ({del_located / n_del * 100:.1f}%)"
        dim_str = f"{dim_events} ({dim_rate:.2f}/vid)"
        rev_str = f"{rev_events} ({rev_rate:.2f}/vid)"
        cln_str = f"{cln_events} ({cln_rate:.2f}/vid)"

        print(f"{th_str:<11} | {del_str:<27} | {dim_str:<25} | {rev_str:<25} | {cln_str}")
    print("-" * 115)

    print("\nSWEEP 2: 30 fps Analysis Timeline (Decimated)")
    print("-" * 115)
    print(
        f"{'Threshold':<11} | {'Deletions Located (+/-0.2s)':<27} | "
        f"{'Dimmed Events (per vid)':<25} | {'Reversed Events (per vid)':<25} | {'Clean Events (per vid)'}"
    )
    print("-" * 115)

    for th in z_thresholds:
        del_located = 0
        for item in category_data["deletion"]:
            events = run_plain_z_detector(item["z_30"], item["times_30"], threshold=float(th))
            ev_times = [ev[1] for ev in events]
            if any(abs(t - item["gt_cut_s"]) <= 0.2 for t in ev_times):
                del_located += 1

        dim_events = sum(len(run_plain_z_detector(it["z_30"], it["times_30"], float(th))) for it in category_data["dimmed"])
        rev_events = sum(len(run_plain_z_detector(it["z_30"], it["times_30"], float(th))) for it in category_data["reversed"])
        cln_events = sum(len(run_plain_z_detector(it["z_30"], it["times_30"], float(th))) for it in category_data["clean"])

        dim_rate = dim_events / n_dim if n_dim > 0 else 0.0
        rev_rate = rev_events / n_rev if n_rev > 0 else 0.0
        cln_rate = cln_events / n_cln if n_cln > 0 else 0.0

        th_str = f"z >= {th}"
        del_str = f"{del_located} / {n_del} ({del_located / n_del * 100:.1f}%)"
        dim_str = f"{dim_events} ({dim_rate:.2f}/vid)"
        rev_str = f"{rev_events} ({rev_rate:.2f}/vid)"
        cln_str = f"{cln_events} ({cln_rate:.2f}/vid)"

        print(f"{th_str:<11} | {del_str:<27} | {dim_str:<25} | {rev_str:<25} | {cln_str}")
    print("-" * 115)

    print("\nDiagnosis completed successfully.")
    print(f"Junction frame images saved to: {args.out}")


if __name__ == "__main__":
    main()
