#!/usr/bin/env python3
"""
ai-service/tools/derive_ground_truth.py

Derives frame-accurate ground truth edit boundaries and labels for real edited test clips
against source material.

Usage:
    python ai-service/tools/derive_ground_truth.py \\
        --edited ~/fyp_data/real_edits_test \\
        --sources ~/fyp_data/test_source_material \\
        --out ~/fyp_data/labels/real_edits_ground_truth.csv
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
FPS_SAMPLE = 15  # 15 fps sampling as specified
MATCH_THRESHOLD = 0.80  # Minimum similarity threshold for source matching


def natural_sort_key(filename: str):
    """Sorts clip filenames numerically (clip1, clip2, ... clip10, clip11)."""
    match = re.search(r"clip(\d+)", filename, re.IGNORECASE)
    if match:
        clip_num = int(match.group(1))
        # Sort edit types logically: deletion, dimmed, reversed
        type_order = 0
        if "deletion" in filename.lower():
            type_order = 1
        elif "dimmed" in filename.lower():
            type_order = 2
        elif "reversed" in filename.lower():
            type_order = 3
        return (clip_num, type_order, filename)
    return (9999, 0, filename)


def get_video_duration(file_path: Path) -> float:
    """Gets video duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        val = res.stdout.strip()
        if val and val != "N/A":
            return float(val)
    except Exception:
        pass

    try:
        cap = cv2.VideoCapture(str(file_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        if frames > 0 and fps > 0:
            return frames / fps
    except Exception:
        pass
    return 2.0


def extract_8_hashes(file_path: Path) -> List[np.ndarray]:
    """
    Samples 8 evenly spaced frames from video, applies rotation,
    resizes to 64x64 gray, standardizes brightness, and computes 64-bit DCT pHash.
    Used for initial coarse source matching (identical to leakage_check.py).
    """
    duration = get_video_duration(file_path)
    timestamps = [
        round((i / 7.0) * max(0.01, duration - 0.05), 3)
        for i in range(8)
    ]

    def get_hash_at(t: float) -> np.ndarray:
        cmd = [
            "ffmpeg", "-v", "error",
            "-ss", f"{t:.3f}",
            "-i", str(file_path),
            "-frames:v", "1",
            "-vf", "scale=64:64",
            "-f", "rawvideo",
            "-pix_fmt", "gray",
            "-",
        ]
        try:
            raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
            if len(raw) >= 64 * 64:
                arr = np.frombuffer(raw[:64 * 64], dtype=np.uint8).reshape((64, 64)).astype(np.float32)
                norm = (arr - np.mean(arr)) / (np.std(arr) + 1e-6)
                dct = cv2.dct(norm)[:8, :8]
                med = float(np.median(dct))
                return (dct > med).flatten()
        except Exception:
            pass
        return np.zeros(64, dtype=bool)

    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(get_hash_at, timestamps))


def extract_15fps_data(file_path: Path) -> Tuple[List[np.ndarray], List[float], int]:
    """
    Decodes the video at 15 fps directly via ffmpeg, resized to 64x64 gray.
    Returns:
        hashes: list of 64-bit boolean DCT pHashes for each frame.
        means: list of mean pixel brightness for each frame (0-255).
        frame_count: total number of 15fps frames decoded.
    """
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", str(file_path),
        "-vf", f"fps={FPS_SAMPLE},scale=64:64",
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "-",
    ]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        n = len(raw) // (64 * 64)
        if n == 0:
            return [], [], 0
        arr = np.frombuffer(raw[:n * 64 * 64], dtype=np.uint8).reshape((n, 64, 64))
        hashes = []
        means = []
        for g in arr:
            gf = g.astype(np.float32)
            m = float(np.mean(gf))
            means.append(m)
            s = float(np.std(gf))
            norm = (gf - m) / (s if s > 1e-6 else 1.0)
            dct = cv2.dct(norm)[:8, :8]
            med = float(np.median(dct))
            hashes.append((dct > med).flatten())
        return hashes, means, n
    except Exception as e:
        print(f"[ERROR] Failed to decode 15fps data for {file_path}: {e}", file=sys.stderr)
        return [], [], 0


def compare_8_hash_sequences(h1: List[np.ndarray], h2: List[np.ndarray]) -> float:
    """Returns max of forward and time-reversed 8-frame similarity."""
    n = min(len(h1), len(h2))
    if n == 0:
        return 0.0
    fwd = np.mean([1.0 - (float(np.count_nonzero(h1[i] != h2[i])) / 64.0) for i in range(n)])
    rev = np.mean([1.0 - (float(np.count_nonzero(h1[i] != h2[n - 1 - i])) / 64.0) for i in range(n)])
    return float(max(fwd, rev))


def analyze_deletion(
    ed_path: Path,
    src_path: Path,
    ed_hashes: List[np.ndarray],
    src_hashes: List[np.ndarray],
    dur_ed: float,
    dur_src: float,
) -> Dict[str, Any]:
    """
    Analyzes deletion cuts:
    - Finds the divergence point (longest matching prefix)
    - Finds removed frames and suffix match
    - Compares removed duration to duration difference
    """
    N_ed = len(ed_hashes)
    N_src = len(src_hashes)
    dur_diff = max(0.0, dur_src - dur_ed)
    delta_frames = max(0, N_src - N_ed)

    if N_ed == 0 or N_src == 0:
        return {
            "edit_start_s": 0.0,
            "edit_end_s": 0.0,
            "removed_s": round(dur_diff, 3),
            "whole_clip": "no",
            "match_score": 0.0,
            "confidence": "low",
            "notes": "empty frames",
        }

    # Similarity matrix: sim[i, j] = similarity between ed[i] and src[j]
    matrix = np.zeros((N_ed, N_src))
    for i in range(N_ed):
        for j in range(N_src):
            matrix[i, j] = 1.0 - (float(np.count_nonzero(ed_hashes[i] != src_hashes[j])) / 64.0)

    # Search for cut point k in [1, N_ed - 1] that maximizes prefix + suffix joint match
    best_k = 1
    best_score = -1.0
    for k in range(1, N_ed):
        prefix_sims = [matrix[i, i] for i in range(k)]
        suffix_sims = [matrix[i, i + delta_frames] for i in range(k, N_ed) if (i + delta_frames) < N_src]
        total_sims = prefix_sims + suffix_sims
        score = float(np.mean(total_sims)) if total_sims else 0.0
        if score > best_score:
            best_score = score
            best_k = k

    cut_s = round(best_k / float(FPS_SAMPLE), 3)
    removed_s = round(delta_frames / float(FPS_SAMPLE), 3)

    # Validate removed duration vs duration difference
    # Tolerance: within 0.15s (approx ~2 frames at 15fps)
    diff_discrepancy = abs(removed_s - dur_diff)
    is_high_conf = (best_score >= MATCH_THRESHOLD) and (diff_discrepancy <= 0.15)
    confidence = "high" if is_high_conf else "low"

    notes = f"cut at {cut_s:.2f}s, removed {removed_s:.2f}s (dur diff: {dur_diff:.2f}s)"
    if not is_high_conf and diff_discrepancy > 0.15:
        notes += f" [discrepancy {diff_discrepancy:.2f}s]"

    return {
        "edit_start_s": cut_s,
        "edit_end_s": cut_s,  # In edited-video time, the cut is at cut_s
        "removed_s": removed_s,
        "whole_clip": "no",
        "match_score": round(best_score, 4),
        "confidence": confidence,
        "notes": notes,
    }


def analyze_reversed(
    ed_path: Path,
    src_path: Path,
    ed_hashes: List[np.ndarray],
    src_hashes: List[np.ndarray],
    dur_ed: float,
) -> Dict[str, Any]:
    """
    Analyzes reversed playback:
    Matches time-reversed source against edited video to determine whether
    the whole clip or an interval plays in reverse.
    """
    N_ed = len(ed_hashes)
    N_src = len(src_hashes)
    if N_ed == 0 or N_src == 0:
        return {
            "edit_start_s": 0.0,
            "edit_end_s": round(dur_ed, 3),
            "removed_s": 0.0,
            "whole_clip": "no",
            "match_score": 0.0,
            "confidence": "low",
            "notes": "empty frames",
        }

    src_rev_hashes = list(reversed(src_hashes))
    M = min(N_ed, N_src)

    rev_sims = [
        1.0 - (float(np.count_nonzero(ed_hashes[i] != src_rev_hashes[i])) / 64.0)
        for i in range(M)
    ]
    fwd_sims = [
        1.0 - (float(np.count_nonzero(ed_hashes[i] != src_hashes[i])) / 64.0)
        for i in range(M)
    ]

    avg_rev = float(np.mean(rev_sims))
    avg_fwd = float(np.mean(fwd_sims))

    # Test if whole clip plays backwards
    high_rev_frames = sum(1 for s in rev_sims if s >= MATCH_THRESHOLD)
    is_whole_clip = (avg_rev >= MATCH_THRESHOLD) and (avg_rev > avg_fwd) and (high_rev_frames / M >= 0.85)

    if is_whole_clip:
        return {
            "edit_start_s": 0.0,
            "edit_end_s": round(dur_ed, 3),
            "removed_s": 0.0,
            "whole_clip": "yes",
            "match_score": round(avg_rev, 4),
            "confidence": "high",
            "notes": "whole clip reversed",
        }
    else:
        # Segment search: find longest contiguous window where rev_sims >= 0.80
        best_start = 0
        best_end = M
        max_len = 0
        curr_start = None
        for i, s in enumerate(rev_sims):
            if s >= MATCH_THRESHOLD:
                if curr_start is None:
                    curr_start = i
            else:
                if curr_start is not None:
                    curr_len = i - curr_start
                    if curr_len > max_len:
                        max_len = curr_len
                        best_start = curr_start
                        best_end = i
                    curr_start = None
        if curr_start is not None and (M - curr_start) > max_len:
            best_start = curr_start
            best_end = M

        seg_start_s = round(best_start / float(FPS_SAMPLE), 3)
        seg_end_s = round(best_end / float(FPS_SAMPLE), 3)
        seg_score = float(np.mean(rev_sims[best_start:best_end])) if best_end > best_start else avg_rev
        confidence = "high" if seg_score >= MATCH_THRESHOLD else "low"

        return {
            "edit_start_s": seg_start_s,
            "edit_end_s": seg_end_s,
            "removed_s": 0.0,
            "whole_clip": "no",
            "match_score": round(seg_score, 4),
            "confidence": confidence,
            "notes": f"segment reversed ({seg_start_s:.2f}s - {seg_end_s:.2f}s)",
        }


def analyze_dimmed(
    ed_path: Path,
    src_path: Path,
    ed_hashes: List[np.ndarray],
    src_hashes: List[np.ndarray],
    ed_means: List[float],
    src_means: List[float],
    dur_ed: float,
) -> Dict[str, Any]:
    """
    Analyzes brightness dimming:
    Measures brightness ratio over time versus source (frame-by-frame)
    and reports average ratio and whether the whole clip or an interval is dimmed.
    """
    N_ed = len(ed_hashes)
    N_src = len(src_hashes)
    M = min(N_ed, N_src)

    if M == 0:
        return {
            "edit_start_s": 0.0,
            "edit_end_s": round(dur_ed, 3),
            "removed_s": 0.0,
            "whole_clip": "no",
            "match_score": 0.0,
            "confidence": "low",
            "notes": "empty frames",
        }

    # Per-frame hash similarity (brightness-normalized)
    sims = [
        1.0 - (float(np.count_nonzero(ed_hashes[i] != src_hashes[i])) / 64.0)
        for i in range(M)
    ]
    avg_sim = float(np.mean(sims))

    # Brightness ratio frame-by-frame
    ratios = []
    dimmed_indices = []
    for i in range(M):
        m_ed = ed_means[i]
        m_src = max(src_means[i], 1.0)
        r = m_ed / m_src
        ratios.append(r)
        if r <= 0.85:
            dimmed_indices.append(i)

    avg_ratio = float(np.mean(ratios)) if ratios else 1.0

    # Test if whole clip is dimmed
    is_whole_clip = len(dimmed_indices) / float(M) >= 0.85

    if is_whole_clip:
        confidence = "high" if avg_sim >= MATCH_THRESHOLD else "low"
        return {
            "edit_start_s": 0.0,
            "edit_end_s": round(dur_ed, 3),
            "removed_s": 0.0,
            "whole_clip": "yes",
            "match_score": round(avg_sim, 4),
            "confidence": confidence,
            "notes": f"whole clip dimmed (avg ratio: {avg_ratio:.2f})",
        }
    else:
        # Interval dimmed
        if dimmed_indices:
            start_idx = dimmed_indices[0]
            end_idx = dimmed_indices[-1] + 1
            start_s = round(start_idx / float(FPS_SAMPLE), 3)
            end_s = round(end_idx / float(FPS_SAMPLE), 3)
            notes = f"interval dimmed ({start_s:.2f}s - {end_s:.2f}s, avg ratio: {avg_ratio:.2f})"
        else:
            start_s = 0.0
            end_s = round(dur_ed, 3)
            notes = f"no dimming detected (avg ratio: {avg_ratio:.2f})"

        confidence = "high" if avg_sim >= MATCH_THRESHOLD else "low"
        return {
            "edit_start_s": start_s,
            "edit_end_s": end_s,
            "removed_s": 0.0,
            "whole_clip": "no",
            "match_score": round(avg_sim, 4),
            "confidence": confidence,
            "notes": notes,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Derive ground truth edit boundaries for real edited videos against sources."
    )
    parser.add_argument("--edited", type=str, required=True, help="Folder containing edited test videos")
    parser.add_argument("--sources", type=str, required=True, help="Folder containing source material")
    parser.add_argument("--out", type=str, default="real_edits_ground_truth.csv", help="Output ground truth CSV")
    args = parser.parse_args()

    edited_dir = Path(os.path.expanduser(args.edited)).resolve()
    sources_dir = Path(os.path.expanduser(args.sources)).resolve()
    out_path = Path(os.path.expanduser(args.out)).resolve()

    if not edited_dir.exists():
        print(f"Error: Edited directory does not exist: {edited_dir}", file=sys.stderr)
        sys.exit(1)
    if not sources_dir.exists():
        print(f"Error: Sources directory does not exist: {sources_dir}", file=sys.stderr)
        sys.exit(1)

    # Create destination directory if needed
    os.makedirs(out_path.parent, exist_ok=True)

    print("\n========================================================")
    print("  DERIVE REAL EDITS GROUND TRUTH")
    print(f"  Edited Clips Folder : {edited_dir}")
    print(f"  Source Material     : {sources_dir}")
    print(f"  Output CSV          : {out_path}")
    print("========================================================\n")

    # 1. Discover videos
    source_files = sorted([f for f in sources_dir.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS])
    edited_files = sorted(
        [f for f in edited_dir.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS and not f.name.startswith(".")],
        key=lambda x: natural_sort_key(x.name),
    )

    print(f"[*] Found {len(source_files)} source video(s) and {len(edited_files)} edited clip(s).")

    # 2. Extract coarse 8-frame hashes for source matching
    print("[*] Precomputing coarse 8-frame pHashes for source identification...")
    source_8_hashes: Dict[Path, List[np.ndarray]] = {}
    for sf in source_files:
        source_8_hashes[sf] = extract_8_hashes(sf)

    # 3. Cache for 15fps decoded data: {path: (hashes, means, num_frames, duration)}
    sources_15fps_cache: Dict[Path, Tuple[List[np.ndarray], List[float], int, float]] = {}

    rows: List[Dict[str, Any]] = []
    low_confidence_rows: List[Dict[str, Any]] = []

    for ef in edited_files:
        filename = ef.name
        dur_ed = get_video_duration(ef)

        # Detect edit_type from filename
        fn_lower = filename.lower()
        if "deletion" in fn_lower:
            edit_type = "deletion"
        elif "dimmed" in fn_lower:
            edit_type = "dimmed"
        elif "reversed" in fn_lower:
            edit_type = "reversed"
        else:
            edit_type = "unknown"

        # Explicit requirement: For clip2_* write confidence low with note "source not found"
        if filename.startswith("clip2_"):
            # Compute best match score against sources for reference
            ed_8_h = extract_8_hashes(ef)
            best_sc = max((compare_8_hash_sequences(ed_8_h, sh) for sh in source_8_hashes.values()), default=0.0)
            row = {
                "filename": filename,
                "source_file": "none",
                "edit_type": edit_type,
                "edit_start_s": f"0.000",
                "edit_end_s": f"0.000",
                "removed_s": f"0.000",
                "whole_clip": "no",
                "match_score": f"{best_sc:.4f}",
                "confidence": "low",
                "notes": "source not found",
            }
            rows.append(row)
            low_confidence_rows.append(row)
            continue

        # Step 1: Find matching source via 8-frame perceptual hash comparison
        ed_8_h = extract_8_hashes(ef)
        best_src_path = None
        best_coarse_score = -1.0
        for sf, sh in source_8_hashes.items():
            sc = compare_8_hash_sequences(ed_8_h, sh)
            if sc > best_coarse_score:
                best_coarse_score = sc
                best_src_path = sf

        if best_src_path is None or best_coarse_score < MATCH_THRESHOLD:
            row = {
                "filename": filename,
                "source_file": "none",
                "edit_type": edit_type,
                "edit_start_s": f"0.000",
                "edit_end_s": f"0.000",
                "removed_s": f"0.000",
                "whole_clip": "no",
                "match_score": f"{max(0.0, best_coarse_score):.4f}",
                "confidence": "low",
                "notes": "source not found",
            }
            rows.append(row)
            low_confidence_rows.append(row)
            continue

        # Step 2: Decode 15fps frames for edited video and source
        ed_15_h, ed_means, _ = extract_15fps_data(ef)

        if best_src_path not in sources_15fps_cache:
            src_15_h, src_means, src_n = extract_15fps_data(best_src_path)
            src_dur = get_video_duration(best_src_path)
            sources_15fps_cache[best_src_path] = (src_15_h, src_means, src_n, src_dur)
        else:
            src_15_h, src_means, src_n, src_dur = sources_15fps_cache[best_src_path]

        # Step 3: Run edit-specific alignment
        if edit_type == "deletion":
            res = analyze_deletion(ef, best_src_path, ed_15_h, src_15_h, dur_ed, src_dur)
        elif edit_type == "reversed":
            res = analyze_reversed(ef, best_src_path, ed_15_h, src_15_h, dur_ed)
        elif edit_type == "dimmed":
            res = analyze_dimmed(ef, best_src_path, ed_15_h, src_15_h, ed_means, src_means, dur_dur:=dur_ed)
        else:
            res = {
                "edit_start_s": 0.0,
                "edit_end_s": round(dur_ed, 3),
                "removed_s": 0.0,
                "whole_clip": "no",
                "match_score": round(best_coarse_score, 4),
                "confidence": "low",
                "notes": f"unknown edit type: {edit_type}",
            }

        row = {
            "filename": filename,
            "source_file": best_src_path.name,
            "edit_type": edit_type,
            "edit_start_s": f"{res['edit_start_s']:.3f}",
            "edit_end_s": f"{res['edit_end_s']:.3f}",
            "removed_s": f"{res['removed_s']:.3f}",
            "whole_clip": res["whole_clip"],
            "match_score": f"{res['match_score']:.4f}",
            "confidence": res["confidence"],
            "notes": res["notes"],
        }
        rows.append(row)

        if res["confidence"] == "low":
            low_confidence_rows.append(row)

    # 4. Write CSV
    fieldnames = [
        "filename",
        "source_file",
        "edit_type",
        "edit_start_s",
        "edit_end_s",
        "removed_s",
        "whole_clip",
        "match_score",
        "confidence",
        "notes",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # 5. Print Low-Confidence Rows
    print(f"\n========================================================")
    print(f"  LOW-CONFIDENCE ROWS ({len(low_confidence_rows)} found)")
    print(f"========================================================")
    if low_confidence_rows:
        for r in low_confidence_rows:
            print(f"  ⚠️  {r['filename']:<24} source={r['source_file']:<12} conf={r['confidence']} | {r['notes']}")
    else:
        print("  ✅ None. All rows achieved high confidence.")
    print()

    # 6. Print Full Ground Truth Table
    print(f"========================================================================================================================================")
    print(f"{'Filename':<24} {'Source File':<13} {'Type':<10} {'Start':<8} {'End':<8} {'Removed':<9} {'Whole':<6} {'Score':<8} {'Conf':<6} {'Notes'}")
    print(f"========================================================================================================================================")
    for r in rows:
        conf_marker = "⚠️ " if r["confidence"] == "low" else "  "
        print(
            f"{r['filename']:<24} {r['source_file']:<13} {r['edit_type']:<10} "
            f"{r['edit_start_s']:<8} {r['edit_end_s']:<8} {r['removed_s']:<9} "
            f"{r['whole_clip']:<6} {r['match_score']:<8} {conf_marker}{r['confidence']:<4} {r['notes']}"
        )
    print(f"========================================================================================================================================")
    print(f"✅ Ground truth CSV saved to: {out_path}\n")


if __name__ == "__main__":
    main()

