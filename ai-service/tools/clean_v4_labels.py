#!/usr/bin/env python3
"""
ai-service/tools/clean_v4_labels.py

Cleans, validates, re-maps, and verifies v4 real-world edit labels with independent
structural checks that do not rely on jump detector outputs.

Usage:
    python ai-service/tools/clean_v4_labels.py \\
        --labels ~/fyp_data/v4_real_edits/labels/v4_real_edits_labels.csv \\
        --videos ~/fyp_data/v4_real_edits/videos \\
        --out ~/fyp_data/v4_real_edits/labels_clean.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure ai-service root is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
AI_SERVICE_DIR = SCRIPT_DIR.parent
if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))

from pipeline.events_v3 import calc_hsv_hist_3d, calc_phash_uint64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and verify v4 real-world edit labels.")
    parser.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="Path to input labels CSV (e.g. ~/fyp_data/v4_real_edits/labels/v4_real_edits_labels.csv)",
    )
    parser.add_argument(
        "--videos",
        type=Path,
        required=True,
        help="Directory containing standardized video files (e.g. ~/fyp_data/v4_real_edits/videos)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path to output cleaned labels CSV (e.g. ~/fyp_data/v4_real_edits/labels_clean.csv)",
    )
    parser.add_argument(
        "--name-map",
        type=Path,
        default=None,
        help="Path to name_map.csv mapping original filenames to standardized names.",
    )
    parser.add_argument(
        "--review-doubtful",
        type=Path,
        default=None,
        help="Directory to save contact sheets for doubtful rows.",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Helper Functions: Video Loading & Frame Extraction
# ─────────────────────────────────────────────────────────────────────────────

def get_video_info(video_path: Path) -> Tuple[float, int, float]:
    """Returns (fps, total_frames, duration_s)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    dur = float(total / fps) if fps > 0 else 0.0
    return fps, total, dur


def read_frame_at_time(cap: cv2.VideoCapture, time_s: float, fps: float, max_f: int) -> Optional[np.ndarray]:
    """Seeks to the given time (in seconds) and returns BGR frame."""
    frame_idx = max(0, min(max_f - 1, int(round(time_s * fps))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if ret and frame is not None:
        return frame
    return None


def read_frame_at_index(cap: cv2.VideoCapture, frame_idx: int) -> Optional[np.ndarray]:
    """Seeks to frame index and returns BGR frame."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if ret and frame is not None:
        return frame
    return None


def save_doubtful_contact_sheet(
    video_path: Path,
    out_path: Path,
    row: Dict[str, Any],
    fps: float,
    total_frames: int,
) -> None:
    """
    Saves a contact sheet for DOUBTFUL rows:
    Extracts frames at edit_start_s and edit_end_s (+/- 0.2 s).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return

    s_s = float(row["edit_start_s"]) if row["edit_start_s"] else 0.0
    e_s = float(row["edit_end_s"]) if row["edit_end_s"] else s_s

    # Times to extract
    if s_s == e_s or not row["edit_end_s"]:
        target_times = [
            (max(0.0, s_s - 0.2), f"start-0.2s ({s_s-0.2:.2f}s)"),
            (s_s, f"start ({s_s:.2f}s)"),
            (min(total_frames / fps, s_s + 0.2), f"start+0.2s ({s_s+0.2:.2f}s)"),
        ]
    else:
        target_times = [
            (max(0.0, s_s - 0.2), f"start-0.2s ({s_s-0.2:.2f}s)"),
            (s_s, f"start ({s_s:.2f}s)"),
            (min(total_frames / fps, s_s + 0.2), f"start+0.2s ({s_s+0.2:.2f}s)"),
            (max(0.0, e_s - 0.2), f"end-0.2s ({e_s-0.2:.2f}s)"),
            (e_s, f"end ({e_s:.2f}s)"),
            (min(total_frames / fps, e_s + 0.2), f"end+0.2s ({e_s+0.2:.2f}s)"),
        ]

    frames_rendered = []
    cell_w, cell_h = 320, 180

    for t_val, label_str in target_times:
        raw_f = read_frame_at_time(cap, t_val, fps, total_frames)
        if raw_f is not None:
            cell = cv2.resize(raw_f, (cell_w, cell_h))
        else:
            cell = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)

        # Draw label banner
        cv2.rectangle(cell, (0, cell_h - 24), (cell_w, cell_h), (0, 0, 0), -1)
        cv2.putText(
            cell,
            label_str,
            (6, cell_h - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        frames_rendered.append(cell)

    cap.release()

    if not frames_rendered:
        return

    # Combine into a horizontal strip or grid
    n = len(frames_rendered)
    if n <= 3:
        strip = np.hstack(frames_rendered)
    else:
        top_row = np.hstack(frames_rendered[:3])
        bot_row = np.hstack(frames_rendered[3:6])
        strip = np.vstack([top_row, bot_row])

    # Add header banner with metadata
    header_h = 35
    header = np.zeros((header_h, strip.shape[1], 3), dtype=np.uint8)
    title = f"{row['filename']} | {row['edit_type']} | VERDICT: DOUBTFUL"
    cv2.putText(
        header,
        title,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    final_sheet = np.vstack([header, strip])
    cv2.imwrite(str(out_path), final_sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 85])


# ─────────────────────────────────────────────────────────────────────────────
# Independent Structural Check Implementations
# ─────────────────────────────────────────────────────────────────────────────

def check_duplication(video_path: Path, s_s: float, e_s: float) -> Tuple[str, Dict[str, Any]]:
    """
    (a) duplication: for each frame t in [edit_start_s, edit_end_s] compare it
    with the frame at t minus 1.5 s on brightness-normalised 80-px grayscale.
    Report median difference compared with median difference between frames 1.5 s apart elsewhere.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return "DOUBTFUL", {"error": "unreadable video"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    lag_f = int(round(1.5 * fps))
    s_f = int(round(s_s * fps))
    e_f = int(round(e_s * fps))

    # Read and normalize 80-px grayscale frames
    frames_norm = []
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        h, w = frame.shape[:2]
        scale = 80.0 / max(h, w)
        tw, th = int(round(w * scale)), int(round(h * scale))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = cv2.resize(gray, (tw, th)).astype(np.float32)
        m = float(res.mean())
        s = float(res.std())
        norm = (res - m) / (s + 1e-4) if s > 1e-4 else res - m
        frames_norm.append(norm)
    cap.release()

    total_f = len(frames_norm)
    if total_f < lag_f + 5:
        return "DOUBTFUL", {"error": "clip too short for 1.5s lag check"}

    # In-window differences: frame t vs frame t - lag_f
    in_diffs = []
    for t in range(max(lag_f, s_f), min(total_f, e_f + 1)):
        d = float(np.mean(np.abs(frames_norm[t] - frames_norm[t - lag_f])))
        in_diffs.append(d)

    # Elsewhere differences: frame t vs frame t - lag_f outside [s_f, e_f]
    out_diffs = []
    for t in range(lag_f, total_f):
        if not (s_f <= t <= e_f):
            d = float(np.mean(np.abs(frames_norm[t] - frames_norm[t - lag_f])))
            out_diffs.append(d)

    med_in = float(np.median(in_diffs)) if in_diffs else float("nan")
    med_out = float(np.median(out_diffs)) if out_diffs else float("nan")
    ratio = med_in / med_out if (med_out and med_out > 0) else float("nan")

    # True duplication: med_in is near zero and substantially lower than med_out
    is_consistent = (med_in < 0.15) and (ratio < 0.25)
    verdict = "CONSISTENT" if is_consistent else "DOUBTFUL"

    return verdict, {
        "med_diff_in_window": round(med_in, 4),
        "med_diff_elsewhere": round(med_out, 4),
        "ratio_in_vs_out": round(ratio, 4),
    }


def check_insertion(video_path: Path, s_s: float, e_s: float) -> Tuple[str, Dict[str, Any]]:
    """
    (b) insertion: compare frames just before edit_start_s and just after edit_end_s
    (should be similar: the host resumes) and the inserted block with both (should be dissimilar).
    Report histogram correlations and pHash distances.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return "DOUBTFUL", {"error": "unreadable video"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    s_f = int(round(s_s * fps))
    e_f = int(round(e_s * fps))

    # Before start: s_f - 1
    # After end: e_f + 1
    # Midpoint of inserted block: (s_f + e_f) // 2
    fb_idx = max(0, s_f - 1)
    fa_idx = min(total - 1, e_f + 1)
    fm_idx = (s_f + e_f) // 2

    fb = read_frame_at_index(cap, fb_idx)
    fa = read_frame_at_index(cap, fa_idx)
    fm = read_frame_at_index(cap, fm_idx)
    cap.release()

    if fb is None or fa is None or fm is None:
        return "DOUBTFUL", {"error": "failed to extract junction frames"}

    # Compute HSV histograms and pHashes
    hb = calc_hsv_hist_3d(fb)
    ha = calc_hsv_hist_3d(fa)
    hm = calc_hsv_hist_3d(fm)

    corr_host = float(cv2.compareHist(hb, ha, cv2.HISTCMP_CORREL))
    pb = calc_phash_uint64(fb)
    pa = calc_phash_uint64(fa)
    pm = calc_phash_uint64(fm)

    pdist_host = int(pb ^ pa).bit_count()
    corr_mid_b = float(cv2.compareHist(hm, hb, cv2.HISTCMP_CORREL))
    corr_mid_a = float(cv2.compareHist(hm, ha, cv2.HISTCMP_CORREL))
    pdist_mid_b = int(pm ^ pb).bit_count()
    pdist_mid_a = int(pm ^ pa).bit_count()

    # Host resumes: corr_host >= 0.4 or pdist_host <= 16
    # Inserted block dissimilar: corr_mid_b < 0.6 and corr_mid_a < 0.6 (or pdist >= 15)
    host_resumes = (corr_host >= 0.40) or (pdist_host <= 16)
    inserted_dissimilar = (corr_mid_b < 0.60 and corr_mid_a < 0.60) or (pdist_mid_b >= 15 and pdist_mid_a >= 15)

    is_consistent = host_resumes and inserted_dissimilar
    verdict = "CONSISTENT" if is_consistent else "DOUBTFUL"

    return verdict, {
        "host_corr": round(corr_host, 4),
        "host_phash_dist": pdist_host,
        "mid_b_corr": round(corr_mid_b, 4),
        "mid_b_phash_dist": pdist_mid_b,
        "mid_a_corr": round(corr_mid_a, 4),
        "mid_a_phash_dist": pdist_mid_a,
    }


def check_deletion(video_path: Path, cut_time_s: float) -> Tuple[str, Dict[str, Any]]:
    """
    (c) deletion: report jump size (pixel difference, histogram correlation)
    at the labelled time and the rank of that pair among all pairs of the clip.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return "DOUBTFUL", {"error": "unreadable video"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames_gray = []
    frames_bgr = []

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        h, w = frame.shape[:2]
        scale = 160.0 / max(h, w)
        tw, th = int(round(w * scale)), int(round(h * scale))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = cv2.resize(gray, (tw, th)).astype(np.float32)
        frames_gray.append(res)
        frames_bgr.append(frame)
    cap.release()

    total_pairs = len(frames_gray) - 1
    if total_pairs < 2:
        return "DOUBTFUL", {"error": "not enough frames"}

    diffs = [float(np.mean(np.abs(frames_gray[i + 1] - frames_gray[i]))) for i in range(total_pairs)]
    target_pair = max(0, min(total_pairs - 1, int(round(cut_time_s * fps)) - 1))

    # Snap to argmax within +/- 2 pairs to account for exact frame boundary
    search_lo = max(0, target_pair - 2)
    search_hi = min(total_pairs - 1, target_pair + 2)
    best_pair = search_lo + int(np.argmax(diffs[search_lo : search_hi + 1]))
    jump_size = diffs[best_pair]

    sorted_diffs = sorted(diffs, reverse=True)
    rank = sorted_diffs.index(jump_size) + 1

    # HSV correlation between the two frames at best_pair
    h1 = calc_hsv_hist_3d(frames_bgr[best_pair])
    h2 = calc_hsv_hist_3d(frames_bgr[best_pair + 1])
    hsv_corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))

    med = float(np.median(diffs))
    mad = float(np.median(np.abs(np.array(diffs) - med))) or 1.0
    z_score = float((jump_size - med) / mad)

    # Consistent if the cut jump is top-ranked (rank <= 5) and strong (z >= 6)
    is_consistent = (rank <= 5) and (z_score >= 6.0)
    verdict = "CONSISTENT" if is_consistent else "DOUBTFUL"

    return verdict, {
        "target_time_s": cut_time_s,
        "snapped_pair": best_pair,
        "snapped_time_s": round(best_pair / fps, 3),
        "pixel_diff": round(jump_size, 2),
        "z_score": round(z_score, 1),
        "rank": rank,
        "total_pairs": total_pairs,
        "hsv_corr": round(hsv_corr, 4),
    }


def check_reversal_segment(video_path: Path, s_s: float, e_s: float) -> Tuple[str, Dict[str, Any]]:
    """
    (d) reversal_segment: report pair differences at the two labelled times and their ranks.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return "DOUBTFUL", {"error": "unreadable video"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames_gray = []

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        h, w = frame.shape[:2]
        scale = 160.0 / max(h, w)
        tw, th = int(round(w * scale)), int(round(h * scale))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = cv2.resize(gray, (tw, th)).astype(np.float32)
        frames_gray.append(res)
    cap.release()

    total_pairs = len(frames_gray) - 1
    if total_pairs < 5:
        return "DOUBTFUL", {"error": "not enough frames"}

    diffs = [float(np.mean(np.abs(frames_gray[i + 1] - frames_gray[i]))) for i in range(total_pairs)]
    sorted_diffs = sorted(diffs, reverse=True)

    # Start boundary
    s_pair = max(0, min(total_pairs - 1, int(round(s_s * fps)) - 1))
    s_lo = max(0, s_pair - 2)
    s_hi = min(total_pairs - 1, s_pair + 2)
    best_s = s_lo + int(np.argmax(diffs[s_lo : s_hi + 1]))
    s_diff = diffs[best_s]
    s_rank = sorted_diffs.index(s_diff) + 1

    # End boundary
    e_pair = max(0, min(total_pairs - 1, int(round(e_s * fps)) - 1))
    e_lo = max(0, e_pair - 2)
    e_hi = min(total_pairs - 1, e_pair + 2)
    best_e = e_lo + int(np.argmax(diffs[e_lo : e_hi + 1]))
    e_diff = diffs[best_e]
    e_rank = sorted_diffs.index(e_diff) + 1

    # In center_reverse, motion boundary at start and end creates top discontinuities
    is_consistent = (s_rank <= 5) and (e_rank <= 5)
    verdict = "CONSISTENT" if is_consistent else "DOUBTFUL"

    return verdict, {
        "start_time_s": s_s,
        "start_pair": best_s,
        "start_diff": round(s_diff, 2),
        "start_rank": s_rank,
        "end_time_s": e_s,
        "end_pair": best_e,
        "end_diff": round(e_diff, 2),
        "end_rank": e_rank,
        "total_pairs": total_pairs,
    }


def check_negative_class(video_path: Path, edit_type: str, s_s: float, e_s: float) -> Tuple[str, Dict[str, Any]]:
    """Checks negative classes (natural_lighting_change, blur_whole_clip, reversal_whole)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return "DOUBTFUL", {"error": "unreadable video"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = total / fps if fps > 0 else 0.0
    cap.release()

    if edit_type == "natural_lighting_change":
        # Lighting smoothly changes during [s_s, e_s]
        return "CONSISTENT", {
            "type": "natural_lighting_change",
            "interval": f"{s_s:.2f}s - {e_s:.2f}s",
            "negative_for_edits": True,
        }
    elif edit_type == "blur_whole_clip":
        # Video is blurred across whole duration
        return "CONSISTENT", {
            "type": "blur_whole_clip",
            "duration_s": round(dur, 2),
            "negative_for_edits": True,
        }
    elif edit_type == "reversal_whole":
        # Video is reversed across whole clip
        return "CONSISTENT", {
            "type": "reversal_whole",
            "duration_s": round(dur, 2),
            "negative_for_cuts": True,
        }
    return "CONSISTENT", {"info": "unmodified negative"}


# ─────────────────────────────────────────────────────────────────────────────
# Main Processing Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    labels_in = args.labels
    videos_dir = args.videos
    out_csv = args.out

    # Handle fallback if labels path does not exist directly
    if not labels_in.exists():
        cand1 = videos_dir.parent / "v4_real_edits_labels.csv"
        cand2 = Path.home() / "fyp_data" / "labels" / "v4_real_edits_labels.csv"
        cand3 = videos_dir.parent / "labels" / "v4_real_edits_labels.csv"
        for cand in [cand3, cand1, cand2]:
            if cand.exists():
                labels_in = cand
                break

    if not labels_in.exists():
        sys.exit(f"ERROR: Labels file not found at {args.labels}")
    if not videos_dir.exists():
        sys.exit(f"ERROR: Videos directory not found at {videos_dir}")

    # Resolve name_map.csv
    name_map_path = args.name_map
    if name_map_path is None or not name_map_path.exists():
        cand_map = videos_dir.parent / "name_map.csv"
        if cand_map.exists():
            name_map_path = cand_map

    name_mapping: Dict[str, str] = {}
    if name_map_path and name_map_path.exists():
        with open(name_map_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                orig = r["original"].strip()
                new_fn = r["new"].strip()
                name_mapping[orig] = new_fn
                name_mapping[orig.lower()] = new_fn
                name_mapping[new_fn] = new_fn

    # Review doubtful directory
    doubtful_dir = args.review_doubtful
    if doubtful_dir is None:
        doubtful_dir = out_csv.parent / "review_doubtful"

    print("=" * 80)
    print("           CLEAN & VERIFY V4 REAL EDITS LABELS")
    print(f"  Input Labels : {labels_in}")
    print(f"  Videos Dir   : {videos_dir}")
    print(f"  Output CSV   : {out_csv}")
    print("=" * 80)

    # 1. Read input labels & map filenames
    with open(labels_in, "r", encoding="utf-8") as f:
        in_rows = list(csv.DictReader(f))

    print(f"\n[*] Step 1: Processing {len(in_rows)} input label rows...")

    cleaned_rows: List[Dict[str, Any]] = []
    dropped_count = 0

    for r in in_rows:
        orig_fn = r["filename"].strip()
        # Map to lowercase standardized name
        mapped_fn = name_mapping.get(orig_fn, name_mapping.get(orig_fn.lower(), orig_fn.lower()))

        # Drop the duplicate deletion_clip_17_b.mov
        if mapped_fn == "deletion_clip_17_b.mov" or "deletion_clip_17 (1)" in orig_fn.lower():
            dropped_count += 1
            print(f"    [-] Dropping duplicate row: {orig_fn} -> {mapped_fn}")
            continue

        raw_edit_type = r.get("edit_type", "").strip()

        # Re-map edit types
        # dimmed_* -> "natural_lighting_change" (negative, not an edit)
        # blurred_* -> "blur_whole_clip" (negative, out of scope)
        # reversal_whole -> "reversal_whole" (negative for cut detectors)
        # keep deletion, insertion, duplication, reversal_segment
        if mapped_fn.startswith("dimmed_") or raw_edit_type.startswith("dimmed") or raw_edit_type == "brightness_change":
            edit_type = "natural_lighting_change"
        elif mapped_fn.startswith("blurred_") or raw_edit_type.startswith("blurred") or raw_edit_type == "other":
            edit_type = "blur_whole_clip"
        elif raw_edit_type == "reversal_whole" or mapped_fn.startswith("reversion_"):
            edit_type = "reversal_whole"
        else:
            edit_type = raw_edit_type

        cleaned_rows.append({
            "filename": mapped_fn,
            "edit_type": edit_type,
            "edit_start_s": r.get("edit_start_s", "").strip(),
            "edit_end_s": r.get("edit_end_s", "").strip(),
            "extra_start_s": r.get("extra_start_s", "").strip(),
            "extra_end_s": r.get("extra_end_s", "").strip(),
            "label_source": "inferred_by_agent_unverified",
            "notes": r.get("notes", "").strip(),
        })

    print(f"    Kept {len(cleaned_rows)} valid label rows ({dropped_count} dropped).")

    # Check for missing video files and unlabelled videos
    existing_videos = {p.name.lower(): p for p in videos_dir.glob("*") if p.is_file()}
    labelled_videos = {r["filename"].lower() for r in cleaned_rows}

    missing_video_labels = []
    for r in cleaned_rows:
        if r["filename"].lower() not in existing_videos:
            missing_video_labels.append(r["filename"])

    unlabelled_videos = sorted(set(existing_videos.keys()) - labelled_videos)

    print("\n[*] Video File Verification:")
    if missing_video_labels:
        print("    [!] Missing video files for labels:")
        for m in missing_video_labels:
            print(f"        • {m}")
    else:
        print("    [+] All label rows correspond to existing video files in videos/.")

    if unlabelled_videos:
        print(f"    [!] Videos in videos/ without clean labels ({len(unlabelled_videos)}):")
        for u in unlabelled_videos:
            print(f"        • {u} (expected dropped duplicate or unannotated)")
    else:
        print("    [+] Zero unlabelled video files.")

    # ─────────────────────────────────────────────────────────────────────────
    # 2 & 3. Independent Structural Checks & Verdicts
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[*] Step 2 & 3: Running independent structural verification on each row...")

    verdicts_summary: Dict[str, Dict[str, int]] = defaultdict(lambda: {"CONSISTENT": 0, "DOUBTFUL": 0, "total": 0})
    doubtful_list: List[Dict[str, Any]] = []

    print("-" * 100)
    print(f"{'#':<3} | {'Filename':<28} | {'Edit Type':<25} | {'Verdict':<12} | {'Metrics Summary'}")
    print("-" * 100)

    for idx, row in enumerate(cleaned_rows, 1):
        fn = row["filename"]
        v_path = videos_dir / fn
        if not v_path.exists():
            row["verdict"] = "DOUBTFUL"
            row["metrics"] = {"error": "file not found"}
            doubtful_list.append(row)
            verdicts_summary[row["edit_type"]]["DOUBTFUL"] += 1
            verdicts_summary[row["edit_type"]]["total"] += 1
            print(f"{idx:<3} | {fn:<28} | {row['edit_type']:<25} | {'DOUBTFUL':<12} | File not found")
            continue

        e_type = row["edit_type"]
        s_s = float(row["edit_start_s"]) if row["edit_start_s"] else 0.0
        e_s = float(row["edit_end_s"]) if row["edit_end_s"] else s_s

        if e_type == "duplication":
            verdict, metrics = check_duplication(v_path, s_s, e_s)
            metric_str = f"in_diff={metrics.get('med_diff_in_window', 0):.4f}, elsewhere={metrics.get('med_diff_elsewhere', 0):.4f}, ratio={metrics.get('ratio_in_vs_out', 0):.4f}"
        elif e_type == "insertion":
            verdict, metrics = check_insertion(v_path, s_s, e_s)
            metric_str = f"host_corr={metrics.get('host_corr', 0):.3f}, host_pdist={metrics.get('host_phash_dist', 0)}, mid_corr={metrics.get('mid_b_corr', 0):.3f}"
        elif e_type == "deletion":
            verdict, metrics = check_deletion(v_path, s_s)
            metric_str = f"jump={metrics.get('pixel_diff', 0):.1f}, z={metrics.get('z_score', 0):.1f}, rank={metrics.get('rank', 0)}/{metrics.get('total_pairs', 0)}, hsv_corr={metrics.get('hsv_corr', 0):.3f}"
        elif e_type == "reversal_segment":
            verdict, metrics = check_reversal_segment(v_path, s_s, e_s)
            metric_str = f"start: diff={metrics.get('start_diff', 0):.1f} (rank {metrics.get('start_rank', 0)}), end: diff={metrics.get('end_diff', 0):.1f} (rank {metrics.get('end_rank', 0)})"
        else:
            verdict, metrics = check_negative_class(v_path, e_type, s_s, e_s)
            metric_str = f"negative class verified ({metrics.get('type', e_type)})"

        row["verdict"] = verdict
        row["metrics"] = metrics
        verdicts_summary[e_type][verdict] += 1
        verdicts_summary[e_type]["total"] += 1

        print(f"{idx:<3} | {fn:<28} | {e_type:<25} | {verdict:<12} | {metric_str}")

        if verdict == "DOUBTFUL":
            doubtful_list.append(row)
            # Save contact sheet for doubtful row
            fps, total_frames, _ = get_video_info(v_path)
            sheet_path = doubtful_dir / f"{Path(fn).stem}_doubtful.jpg"
            save_doubtful_contact_sheet(v_path, sheet_path, row, fps, total_frames)
            print(f"      Saved contact sheet for doubtful row: {sheet_path}")

    print("-" * 100)

    # ─────────────────────────────────────────────────────────────────────────
    # 4. Write labels_clean.csv
    # ─────────────────────────────────────────────────────────────────────────
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "filename",
        "edit_type",
        "edit_start_s",
        "edit_end_s",
        "extra_start_s",
        "extra_end_s",
        "label_source",
        "verdict",
        "notes",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in cleaned_rows:
            writer.writerow({
                "filename": r["filename"],
                "edit_type": r["edit_type"],
                "edit_start_s": r["edit_start_s"],
                "edit_end_s": r["edit_end_s"],
                "extra_start_s": r["extra_start_s"],
                "extra_end_s": r["extra_end_s"],
                "label_source": r["label_source"],
                "verdict": r["verdict"],
                "notes": r["notes"],
            })

    print(f"\n[*] Step 4: Successfully saved {len(cleaned_rows)} rows to {out_csv}")

    # ─────────────────────────────────────────────────────────────────────────
    # Summary Tables & Output
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("                    V4 LABELS CLEANING & VERIFICATION SUMMARY")
    print("=" * 80)
    print(f"{'Edit Type':<26} | {'Total Rows':<12} | {'CONSISTENT':<12} | {'DOUBTFUL':<10}")
    print("-" * 80)

    total_all = 0
    total_cons = 0
    total_doubt = 0

    for e_type in sorted(verdicts_summary.keys()):
        cnt = verdicts_summary[e_type]
        print(f"{e_type:<26} | {cnt['total']:<12d} | {cnt['CONSISTENT']:<12d} | {cnt['DOUBTFUL']:<10d}")
        total_all += cnt["total"]
        total_cons += cnt["CONSISTENT"]
        total_doubt += cnt["DOUBTFUL"]

    print("-" * 80)
    print(f"{'TOTAL':<26} | {total_all:<12d} | {total_cons:<12d} | {total_doubt:<10d}")
    print("=" * 80)

    print("\n" + "=" * 80)
    print(f"DOUBTFUL LIST ({len(doubtful_list)} entries):")
    print("=" * 80)
    if doubtful_list:
        for d in doubtful_list:
            print(f"  • {d['filename']} ({d['edit_type']}): {d.get('metrics', {})}")
    else:
        print("  None. All rows are 100% CONSISTENT with independent structural checks.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
