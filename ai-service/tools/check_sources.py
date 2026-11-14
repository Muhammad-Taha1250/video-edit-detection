#!/usr/bin/env python3
"""
Source Material Quality Control Tool (check_sources.py)

Usage:
    python ai-service/tools/check_sources.py <folder>

Description:
    Analyzes raw video footage to verify quality, consistency, and clean continuity
    before dataset generation and model training.

Pipeline:
    1. Extracts metadata via ffprobe (duration, fps, storage & display resolution, rotation).
    2. Decodes video through ffmpeg at 30 fps, long side 160, grayscale, autorotate.
    3. Computes float32 per-pair mean absolute difference:
           d[t] = mean(|frame[t+1] - frame[t]|)
    4. Computes robust z-score:
           z[t] = (d[t] - median(d)) / MAD
       where MAD = max(0.05, median(|d - median(d)|)).
    5. Flags anomalies:
       - contains_cut     : any pair with z >= 15.0 and d >= 4.0 * median.
       - fade_or_black    : mean brightness < 15 or > 240 for 5+ frames.
       - frozen_or_slowmo : 5+ consecutive pairs with d < 0.05.
       - near_static      : median d < 0.3.
       - loop             : first and last frame DCT pHash Hamming distance < 6.
       - too_short        : real duration < 10.0 s.
       - too_long         : real duration > 45.0 s.
    6. For each contains_cut file, saves the before and after cut frames to:
           ai-service/tools/_review/<file>/
    7. Prints a structured table and summary report.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Perceptual Hash (32x32 DCT uint64)
# ─────────────────────────────────────────────────────────────────────────────

def calc_phash_uint64(gray: np.ndarray, size: int = 32) -> int:
    """
    Computes a 64-bit DCT perceptual hash from a grayscale frame.
    Matches pipeline.features_v2 / events_v3 specification.
    """
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    top = dct[:8, :8].flatten()
    mean = (top.sum() - top[0]) / 63.0
    bits = top[1:] > mean
    val = 0
    for bit in bits:
        val = (val << 1) | int(bit)
    return val


def hamming_distance(h1: int, h2: int) -> int:
    """Calculates XOR Hamming distance between two 64-bit integer hashes."""
    return int(h1 ^ h2).bit_count()


# ─────────────────────────────────────────────────────────────────────────────
# Metadata Extraction via FFprobe
# ─────────────────────────────────────────────────────────────────────────────

def probe_video_metadata(video_path: Path) -> Dict[str, Any]:
    """
    Runs ffprobe on video_path and extracts duration, fps, dimensions, and rotation.
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,duration:stream_tags=rotate,rotation:stream_side_data=rotation:format=duration",
        "-of", "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {res.stderr.strip()}")

    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video streams found in {video_path}")

    st = streams[0]
    fmt = data.get("format", {})

    # Real duration in seconds
    dur_str = fmt.get("duration") or st.get("duration")
    duration = float(dur_str) if dur_str and dur_str != "N/A" else 0.0

    # Source FPS
    fps = 0.0
    for key in ("avg_frame_rate", "r_frame_rate"):
        val = st.get(key, "")
        if val and val != "0/0" and val != "N/A":
            if "/" in val:
                num, den = val.split("/")
                fps = float(num) / float(den) if float(den) > 0 else 0.0
            else:
                fps = float(val)
            if fps > 0:
                break
    if fps <= 0:
        fps = 30.0

    # Dimensions
    raw_w = int(st.get("width") or 0)
    raw_h = int(st.get("height") or 0)

    # Rotation
    rotation = 0
    for sd in st.get("side_data_list", []):
        if "rotation" in sd:
            try:
                rotation = int(float(sd["rotation"]))
                break
            except (ValueError, TypeError):
                pass
    if rotation == 0 and "tags" in st:
        tags = st["tags"]
        for rot_key in ("rotate", "rotation"):
            if rot_key in tags:
                try:
                    rotation = int(float(tags[rot_key]))
                    break
                except (ValueError, TypeError):
                    pass
    rotation = (rotation % 360 + 360) % 360

    # Display dimensions (after autorotation)
    if rotation in (90, 270):
        disp_w, disp_h = raw_h, raw_w
    else:
        disp_w, disp_h = raw_w, raw_h

    return {
        "duration": duration,
        "fps": fps,
        "raw_w": raw_w,
        "raw_h": raw_h,
        "rotation": rotation,
        "disp_w": disp_w,
        "disp_h": disp_h,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Video Decoding via FFmpeg
# ─────────────────────────────────────────────────────────────────────────────

def decode_video_30fps_160_gray(video_path: Path) -> np.ndarray:
    """
    Decodes video through ffmpeg at 30 fps, long side 160, grayscale, with autorotate enabled.
    Returns:
        np.ndarray of shape (N, H, W) with dtype uint8.
    """
    vf = "fps=30,scale=160:160:force_original_aspect_ratio=decrease"

    # 1. Probe 1 frame to determine exact decoded H, W
    probe_cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-vframes", "1", "-f", "image2", "-vcodec", "png", "-"
    ]
    probe_bytes = subprocess.check_output(probe_cmd)
    probe_img = cv2.imdecode(np.frombuffer(probe_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if probe_img is None:
        raise RuntimeError(f"FFmpeg probe failed to decode single frame from {video_path}")
    h, w = probe_img.shape[:2]

    # 2. Stream full video rawvideo gray
    read_cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"
    ]
    raw_bytes = subprocess.check_output(read_cmd)
    frame_size = h * w
    n_frames = len(raw_bytes) // frame_size
    if n_frames == 0:
        raise RuntimeError(f"No frames decoded from {video_path}")

    frames = np.frombuffer(raw_bytes[:n_frames * frame_size], dtype=np.uint8).reshape((n_frames, h, w))
    return frames


# ─────────────────────────────────────────────────────────────────────────────
# Analysis & Flag Checks
# ─────────────────────────────────────────────────────────────────────────────

def analyze_source_video(video_path: Path) -> Dict[str, Any]:
    """
    Runs full analysis and quality checks on a single video file.
    """
    meta = probe_video_metadata(video_path)
    frames = decode_video_30fps_160_gray(video_path)
    n_frames = len(frames)

    # 1. Per-pair float32 mean absolute difference d
    if n_frames >= 2:
        frames_f32 = frames.astype(np.float32)
        d = np.mean(np.abs(frames_f32[1:] - frames_f32[:-1]), axis=(1, 2))
        med_d = float(np.median(d))
        mad_d = max(0.05, float(np.median(np.abs(d - med_d))))
        z = (d - med_d) / mad_d
    else:
        frames_f32 = frames.astype(np.float32)
        d = np.zeros(0, dtype=np.float32)
        med_d = 0.0
        mad_d = 0.05
        z = np.zeros(0, dtype=np.float32)

    # 2. Flag checks
    flags: List[str] = []
    flag_details: Dict[str, Any] = {}

    # (a) contains_cut: any pair with z >= 15 and d at least 4x the median
    cut_indices: List[int] = []
    if len(z) > 0:
        cut_mask = (z >= 15.0) & (d >= 4.0 * med_d)
        cut_indices = list(np.where(cut_mask)[0])
    if len(cut_indices) > 0:
        max_cut_z = float(np.max(z[cut_indices]))
        flags.append(f"contains_cut (max z={max_cut_z:.2f})")
        flag_details["contains_cut"] = {
            "indices": cut_indices,
            "max_z": max_cut_z,
            "num_cuts": len(cut_indices),
        }

    # (b) fade_or_black: mean brightness under 15 or over 240 for 5+ frames
    brightness = np.mean(frames_f32, axis=(1, 2))
    bad_bright = (brightness < 15.0) | (brightness > 240.0)
    max_consec_bad_bright = 0
    cur_consec_b = 0
    for is_bad in bad_bright:
        if is_bad:
            cur_consec_b += 1
            max_consec_bad_bright = max(max_consec_bad_bright, cur_consec_b)
        else:
            cur_consec_b = 0
    if max_consec_bad_bright >= 5:
        flags.append(f"fade_or_black ({max_consec_bad_bright} frames)")
        flag_details["fade_or_black"] = max_consec_bad_bright

    # (c) frozen_or_slowmo: 5+ consecutive pairs with d under 0.05
    max_consec_frozen = 0
    cur_consec_f = 0
    for diff in d:
        if diff < 0.05:
            cur_consec_f += 1
            max_consec_frozen = max(max_consec_frozen, cur_consec_f)
        else:
            cur_consec_f = 0
    if max_consec_frozen >= 5:
        flags.append(f"frozen_or_slowmo ({max_consec_frozen} pairs)")
        flag_details["frozen_or_slowmo"] = max_consec_frozen

    # (d) near_static: median d under 0.3
    if med_d < 0.3:
        flags.append(f"near_static (med_d={med_d:.2f})")
        flag_details["near_static"] = med_d

    # (e) loop: first and last frame pHash distance under 6
    ph0 = calc_phash_uint64(frames[0])
    ph_end = calc_phash_uint64(frames[-1])
    ph_dist = hamming_distance(ph0, ph_end)
    if ph_dist < 6:
        flags.append(f"loop (phash_dist={ph_dist})")
        flag_details["loop"] = ph_dist

    # (f) too_short: real duration under 10 s
    dur = meta["duration"]
    if dur < 10.0:
        flags.append(f"too_short ({dur:.2f}s)")
        flag_details["too_short"] = dur

    # (g) too_long: over 45 s
    if dur > 45.0:
        flags.append(f"too_long ({dur:.2f}s)")
        flag_details["too_long"] = dur

    status_str = "PASS" if not flags else "REVIEW: " + ", ".join(flags)

    return {
        "file": video_path.name,
        "path": video_path,
        "duration": dur,
        "fps": meta["fps"],
        "raw_w": meta["raw_w"],
        "raw_h": meta["raw_h"],
        "rotation": meta["rotation"],
        "disp_w": meta["disp_w"],
        "disp_h": meta["disp_h"],
        "n_frames": n_frames,
        "median_d": med_d,
        "mad_d": mad_d,
        "d": d,
        "z": z,
        "flags": flags,
        "flag_details": flag_details,
        "status": status_str,
        "frames": frames,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Frame Extraction for Cut Review
# ─────────────────────────────────────────────────────────────────────────────

def save_cut_review_frames(
    record: Dict[str, Any],
    review_base_dir: Path,
) -> Path:
    """
    Saves before and after frames for every cut index to:
        <review_base_dir>/<file>/
    Also handles symlinking for convenience.
    """
    video_name = record["file"]
    video_stem = record["path"].stem
    frames = record["frames"]
    d = record["d"]
    z = record["z"]
    cut_info = record["flag_details"].get("contains_cut", {})
    cut_indices = cut_info.get("indices", [])

    # Main review dir: named after the exact video file name
    target_dir = review_base_dir / video_name
    target_dir.mkdir(parents=True, exist_ok=True)

    # Symlink stem -> name if different, so both paths work
    if video_name != video_stem:
        stem_dir = review_base_dir / video_stem
        try:
            if not stem_dir.exists():
                os.symlink(video_name, stem_dir)
        except Exception:
            pass

    # Save frames for each cut pair
    details: List[Dict[str, Any]] = []
    for c in cut_indices:
        # Frame before cut: index c
        # Frame after cut: index c + 1
        f_before = frames[c]
        f_after = frames[c + 1]

        # Standard naming variants
        cv2.imwrite(str(target_dir / f"cut_{c:04d}_before.jpg"), f_before)
        cv2.imwrite(str(target_dir / f"cut_{c:04d}_after.jpg"), f_after)
        cv2.imwrite(str(target_dir / f"frame_{c:04d}_before.jpg"), f_before)
        cv2.imwrite(str(target_dir / f"frame_{c+1:04d}_after.jpg"), f_after)

        details.append({
            "cut_pair_idx": int(c),
            "cut_time_s": round(c / 30.0, 3),
            "d": round(float(d[c]), 4),
            "z": round(float(z[c]), 2),
            "frame_before": f"frame_{c:04d}_before.jpg",
            "frame_after": f"frame_{c+1:04d}_after.jpg",
        })

    # Write metadata summary inside the folder
    meta_path = target_dir / "cuts_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "video": video_name,
            "total_cuts": len(cut_indices),
            "median_d": record["median_d"],
            "mad_d": record["mad_d"],
            "cuts": details,
        }, f, indent=2)

    return target_dir


# ─────────────────────────────────────────────────────────────────────────────
# Main Routine & Reporting
# ─────────────────────────────────────────────────────────────────────────────

VALID_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Source Material Quality Control Tool: Checks video footage against 7 quality criteria."
    )
    parser.add_argument(
        "folder",
        type=str,
        help="Path to the directory containing video source material.",
    )
    parser.add_argument(
        "--review-dir",
        type=str,
        default=None,
        help="Directory to save cut review frames (defaults to ai-service/tools/_review).",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional path to export tabular results as CSV.",
    )
    args = parser.parse_args()

    input_dir = Path(args.folder).expanduser().resolve()
    if not input_dir.is_dir():
        print(f"Error: Target directory does not exist or is not a folder: {input_dir}", file=sys.stderr)
        return 1

    # Default review directory relative to this script: ai-service/tools/_review
    if args.review_dir:
        review_base_dir = Path(args.review_dir).expanduser().resolve()
    else:
        review_base_dir = Path(__file__).resolve().parent / "_review"
    review_base_dir.mkdir(parents=True, exist_ok=True)

    # Collect video files
    video_files = sorted(
        [p for p in input_dir.iterdir() if not p.name.startswith(".") and p.suffix.lower() in VALID_EXTENSIONS],
        key=lambda p: p.name.lower(),
    )

    if not video_files:
        print(f"No video files found in {input_dir}")
        return 0

    records: List[Dict[str, Any]] = []
    saved_review_dirs: List[Path] = []

    for idx, vpath in enumerate(video_files, start=1):
        try:
            rec = analyze_source_video(vpath)
            records.append(rec)

            # If contains_cut is flagged, save review frames
            if "contains_cut" in rec["flag_details"]:
                saved_dir = save_cut_review_frames(rec, review_base_dir)
                saved_review_dirs.append(saved_dir)

        except Exception as e:
            print(f"Error processing {vpath.name}: {e}", file=sys.stderr)
            # Create dummy record with error status
            records.append({
                "file": vpath.name,
                "path": vpath,
                "duration": 0.0,
                "fps": 0.0,
                "disp_w": 0,
                "disp_h": 0,
                "rotation": 0,
                "flags": [f"error ({e})"],
                "flag_details": {},
                "status": f"REVIEW: error ({e})",
                "median_d": 0.0,
                "mad_d": 0.05,
            })

    # ─────────────────────────────────────────────────────────────────────────
    # Format and Print Table
    # ─────────────────────────────────────────────────────────────────────────
    # Table columns: file, duration, fps, resolution, PASS or REVIEW with reasons
    header = f"{'File':<14} | {'Duration':>8} | {'FPS':>5} | {'Resolution':<17} | {'Status'}"
    sep = "-" * len(header)
    print(header)
    print(sep)

    for r in records:
        f_name = r["file"]
        dur_str = f"{r['duration']:6.2f}s"
        fps_str = f"{r['fps']:5.2f}"
        rot = r.get("rotation", 0)
        disp_w = r.get("disp_w", 0)
        disp_h = r.get("disp_h", 0)
        if rot != 0:
            res_str = f"{disp_w}x{disp_h} ({rot}°)"
        else:
            res_str = f"{disp_w}x{disp_h}"

        status_str = r["status"]
        print(f"{f_name:<14} | {dur_str:>8} | {fps_str:>5} | {res_str:<17} | {status_str}")

    print(sep)

    # ─────────────────────────────────────────────────────────────────────────
    # Summary Report
    # ─────────────────────────────────────────────────────────────────────────
    total_videos = len(records)
    pass_count = sum(1 for r in records if r["status"] == "PASS")
    review_count = total_videos - pass_count

    flag_counts: Dict[str, List[str]] = defaultdict(list)
    for r in records:
        for k in r.get("flag_details", {}).keys():
            flag_counts[k].append(r["file"])

    print("\n" + "=" * 80)
    print("SOURCE MATERIAL QUALITY CONTROL SUMMARY")
    print("=" * 80)
    print(f"Total Videos Analyzed : {total_videos}")
    print(f"PASS (Clean Source)   : {pass_count:2d} ({pass_count / total_videos * 100:.1f}%)")
    print(f"REVIEW (Flagged)      : {review_count:2d} ({review_count / total_videos * 100:.1f}%)")
    print("\nFlag Breakdown:")
    for flag_name in ["contains_cut", "loop", "fade_or_black", "too_short", "too_long", "near_static", "frozen_or_slowmo"]:
        matching_files = flag_counts.get(flag_name, [])
        file_list_str = f" [{', '.join(matching_files)}]" if matching_files else ""
        print(f"  • {flag_name:<16} : {len(matching_files):2d} video(s){file_list_str}")

    if saved_review_dirs:
        print("\nSaved Cut Review Frames:")
        for sdir in saved_review_dirs:
            print(f"  • {sdir.name}: {sdir}")
    print("=" * 80)

    # ─────────────────────────────────────────────────────────────────────────
    # Optional CSV Export
    # ─────────────────────────────────────────────────────────────────────────
    if args.csv:
        import csv
        csv_path = Path(args.csv).expanduser().resolve()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["file", "duration", "fps", "resolution", "rotation", "status", "reasons"])
            for r in records:
                rot = r.get("rotation", 0)
                disp_w = r.get("disp_w", 0)
                disp_h = r.get("disp_h", 0)
                res_str = f"{disp_w}x{disp_h}"
                writer.writerow([
                    r["file"],
                    f"{r['duration']:.2f}",
                    f"{r['fps']:.2f}",
                    res_str,
                    rot,
                    "PASS" if r["status"] == "PASS" else "REVIEW",
                    "; ".join(r["flags"]),
                ])
        print(f"\nExported CSV report to: {csv_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
