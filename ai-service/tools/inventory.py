#!/usr/bin/env python3
"""
ai-service/tools/inventory.py

Collects video metadata across a directory using ffprobe, flags anomalies,
summarizes statistics, and outputs an inventory CSV.

Usage:
    python ai-service/tools/inventory.py <folder> --out inventory.csv
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def parse_fraction(val: Optional[str]) -> float:
    """Parses a fraction string like '30000/1001' or '30/1' into a float."""
    if not val or val == "0/0":
        return 0.0
    if "/" in val:
        try:
            num, den = val.split("/", 1)
            num_f, den_f = float(num), float(den)
            return num_f / den_f if den_f != 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(val)
    except ValueError:
        return 0.0


def get_video_metadata(file_path: Path) -> Dict[str, Any]:
    """Runs ffprobe on a video file and extracts technical metadata."""
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(res.stdout)
    except Exception as e:
        return {"error": str(e)}

    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video_stream:
        return {"error": "No video stream found"}

    fmt = data.get("format", {})

    # 1. Size in MB
    try:
        size_bytes = int(fmt.get("size") or os.path.getsize(file_path))
    except Exception:
        size_bytes = 0
    size_mb = round(size_bytes / (1024 * 1024), 2)

    # 2. Duration in seconds
    duration_str = video_stream.get("duration") or fmt.get("duration")
    try:
        duration_s = round(float(duration_str), 2)
    except (TypeError, ValueError):
        duration_s = 0.0

    # 3. Dimensions
    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)

    # 4. Rotation
    rotation = 0
    for side_data in video_stream.get("side_data_list", []):
        if "rotation" in side_data:
            try:
                rot_val = int(float(side_data["rotation"]))
                rotation = (rot_val % 360 + 360) % 360
                break
            except (ValueError, TypeError):
                pass

    if rotation == 0:
        tags = video_stream.get("tags", {})
        if "rotate" in tags:
            try:
                rot_val = int(float(tags["rotate"]))
                rotation = (rot_val % 360 + 360) % 360
            except (ValueError, TypeError):
                pass

    # 5. Frame rate and Variable Frame Rate (VFR)
    r_fps_str = video_stream.get("r_frame_rate", "0/0")
    avg_fps_str = video_stream.get("avg_frame_rate", "0/0")
    r_fps = parse_fraction(r_fps_str)
    avg_fps = parse_fraction(avg_fps_str)

    reported_fps = round(avg_fps if avg_fps > 0 else r_fps, 2)

    is_vfr = False
    if r_fps > 0 and avg_fps > 0:
        # If r_fps and avg_fps diverge by more than 0.005 fps and > 0.05% relative difference
        if abs(r_fps - avg_fps) > 0.005 and (abs(r_fps - avg_fps) / max(r_fps, avg_fps)) > 0.0005:
            is_vfr = True

    # 6. Number of frames
    nb_frames_str = video_stream.get("nb_frames")
    if nb_frames_str and nb_frames_str.isdigit():
        nb_frames = int(nb_frames_str)
    else:
        nb_frames = int(round(duration_s * reported_fps)) if duration_s > 0 and reported_fps > 0 else 0

    # 7. Codec
    codec = video_stream.get("codec_name", "unknown")

    return {
        "size_mb": size_mb,
        "size_bytes": size_bytes,
        "duration_s": duration_s,
        "width": width,
        "height": height,
        "rotation": rotation,
        "r_fps": r_fps,
        "avg_fps": reported_fps,
        "nb_frames": nb_frames,
        "codec": codec,
        "is_vfr": is_vfr,
    }


def evaluate_flags(filename: str, meta: Dict[str, Any]) -> List[str]:
    """Evaluates the required validation criteria and returns a list of flag reasons."""
    reasons = []

    # Duration under 8 s or over 60 s
    dur = meta.get("duration_s", 0.0)
    if dur < 8.0:
        reasons.append(f"duration under 8 s ({dur:.2f} s)")
    elif dur > 60.0:
        reasons.append(f"duration over 60 s ({dur:.2f} s)")

    # 4K resolution (either width or height >= 3840, or height/width >= 2160)
    w = meta.get("width", 0)
    h = meta.get("height", 0)
    if max(w, h) >= 3840 or min(w, h) >= 2160 or (w * h >= 3840 * 2160):
        reasons.append(f"4K resolution ({w}x{h})")

    # Variable frame rate
    if meta.get("is_vfr", False):
        reasons.append(f"variable frame rate")

    # Rotation not 0
    rot = meta.get("rotation", 0)
    if rot != 0:
        reasons.append(f"rotation not 0 ({rot}°)")

    # Names starting with clip_ or synthetic_ (including clip<N>_)
    name_lower = filename.lower()
    if name_lower.startswith(("clip_", "synthetic_")) or bool(re.match(r"^clip\d*_", name_lower)):
        reasons.append("name starts with clip_ or synthetic_")

    return reasons


def get_duration_bucket(duration: float) -> str:
    """Classifies duration into standard analytical buckets."""
    if duration < 8.0:
        return "< 8 s"
    elif duration <= 15.0:
        return "8 s - 15 s"
    elif duration <= 30.0:
        return "15 s - 30 s"
    elif duration <= 60.0:
        return "30 s - 60 s"
    else:
        return "> 60 s"


def scan_folder(folder_path: Path) -> List[Path]:
    """Recursively finds all supported video files (case-insensitive extensions)."""
    videos = []
    for root, _, files in os.walk(folder_path):
        for f in files:
            if f.startswith("."):
                continue
            ext = Path(f).suffix.lower()
            if ext in VIDEO_EXTS:
                videos.append(Path(root) / f)
    return sorted(videos)


def main():
    parser = argparse.ArgumentParser(description="Inventory videos in a directory with ffprobe metadata.")
    parser.add_argument("folder", type=str, help="Folder containing videos (scanned recursively)")
    parser.add_argument("--out", type=str, default="inventory.csv", help="Output CSV path (default: inventory.csv)")
    args = parser.parse_args()

    root_dir = Path(os.path.expanduser(args.folder)).resolve()
    if not root_dir.exists():
        print(f"Error: Folder does not exist: {root_dir}", file=sys.stderr)
        sys.exit(1)

    video_files = scan_folder(root_dir)
    print(f"\n========================================================")
    print(f"  VIDEO INVENTORY SCAN: {root_dir}")
    print(f"  Found {len(video_files)} video file(s)")
    print(f"========================================================\n")

    records = []
    res_counts = Counter()
    fps_counts = Counter()
    dur_counts = Counter()
    total_bytes = 0
    flagged_records = []

    for vf in video_files:
        try:
            rel_path = str(vf.relative_to(root_dir))
        except ValueError:
            rel_path = str(vf.name)

        meta = get_video_metadata(vf)
        if "error" in meta:
            print(f"[ERROR] Could not probe {rel_path}: {meta['error']}", file=sys.stderr)
            continue

        flags = evaluate_flags(vf.name, meta)
        is_flagged = len(flags) > 0

        total_bytes += meta.get("size_bytes", 0)

        # Buckets
        res_key = f"{meta['width']}x{meta['height']}"
        res_counts[res_key] += 1

        fps_val = meta["avg_fps"]
        fps_key = f"{fps_val:.1f} fps" if fps_val > 0 else "unknown fps"
        fps_counts[fps_key] += 1

        dur_bucket = get_duration_bucket(meta["duration_s"])
        dur_counts[dur_bucket] += 1

        rec = {
            "relative_path": rel_path,
            "size_mb": meta["size_mb"],
            "duration_s": meta["duration_s"],
            "width": meta["width"],
            "height": meta["height"],
            "rotation": meta["rotation"],
            "avg_fps": meta["avg_fps"],
            "nb_frames": meta["nb_frames"],
            "codec": meta["codec"],
            "is_vfr": meta["is_vfr"],
            "flagged": is_flagged,
            "flag_reasons": "; ".join(flags),
        }
        records.append(rec)

        if is_flagged:
            flagged_records.append((rel_path, flags))

    total_gb = round(total_bytes / (1024 ** 3), 3)

    # Output Summary Table to stdout
    print(f"--- SUMMARY STATISTICS ---")
    print(f"Total Videos Analyzed : {len(records)}")
    print(f"Total Size            : {total_gb} GB ({total_bytes:,} bytes)")
    print(f"Total Flagged Videos  : {len(flagged_records)} / {len(records)}\n")

    print("Counts by Resolution:")
    for res, count in sorted(res_counts.items(), key=lambda x: -x[1]):
        print(f"  {res:16} : {count:3d} video(s)")
    print()

    print("Counts by Frame Rate (FPS):")
    for fps_str, count in sorted(fps_counts.items(), key=lambda x: -x[1]):
        print(f"  {fps_str:16} : {count:3d} video(s)")
    print()

    print("Counts by Duration Bucket:")
    duration_order = ["< 8 s", "8 s - 15 s", "15 s - 30 s", "30 s - 60 s", "> 60 s"]
    for bucket in duration_order:
        print(f"  {bucket:16} : {dur_counts.get(bucket, 0):3d} video(s)")
    print()

    print(f"--- FLAGGED VIDEOS ({len(flagged_records)}) ---")
    if flagged_records:
        for path_str, reasons in flagged_records:
            print(f"  ⚠️  {path_str}")
            for r in reasons:
                print(f"       • {r}")
    else:
        print("  ✅ No videos triggered any warning flags.")
    print()

    # Write CSV
    out_csv = Path(args.out).resolve()
    fieldnames = [
        "relative_path",
        "size_mb",
        "duration_s",
        "width",
        "height",
        "rotation",
        "avg_fps",
        "nb_frames",
        "codec",
        "is_vfr",
        "flagged",
        "flag_reasons",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r)

    print(f"✅ Inventory CSV saved to: {out_csv}\n")


if __name__ == "__main__":
    main()

