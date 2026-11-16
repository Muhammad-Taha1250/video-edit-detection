#!/usr/bin/env python3
"""
Dataset Generator for Video Edit Detection & Frame Extraction System
=====================================================================

Creates a labelled dataset of edited and unedited videos from source clips.

Place ≥ 2 short (10–60 s) videos in  sources/  then run:
    python generate_dataset.py

For each source video it creates 5 variants:
  1. unedited copy          (label: none)
  2. segment deletion       (label: deletion)
  3. segment insertion      (label: insertion)
  4. frame duplication      (label: duplication)
  5. frame dropping         (label: frame_drop)

Ground truth is written to  labels.csv.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kw):  # type: ignore[misc]
        return iterable


# ─────────────────────────── Paths & Constants ───────────────────────
ROOT        = Path(__file__).resolve().parent
SOURCES_DIR = ROOT / "sources"
OUTPUT_DIR  = ROOT / "generated"
LABELS_CSV  = ROOT / "labels.csv"

VIDEO_EXTS      = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
EDIT_MARGIN_SEC = 0.5         # keep 0.5 s buffer at head / tail so edits don't
                              # land earlier than 0.5 s or end later than dur - 0.5 s

# Memory optimization: cap long side at 640, preserve aspect ratio with even dimensions
MAX_LONG_SIDE        = 640
MAX_FPS              = 30.0
MAX_DURATION         = 30.0  # seconds
DEFAULT_MIN_DURATION = 8.0   # seconds


class DatasetResult(list):
    """List of generated label records with source metadata."""

    def __init__(
        self,
        labels: list[dict],
        used_sources: list[dict] | None = None,
        skipped_sources: list[dict] | None = None,
    ):
        super().__init__(labels)
        self.used_sources: list[dict] = used_sources if used_sources is not None else []
        self.skipped_sources: list[dict] = skipped_sources if skipped_sources is not None else []


# ─────────────────────────── Utility Helpers ─────────────────────────

def check_ffmpeg() -> None:
    """Exit immediately with a clear error if ffmpeg is not on PATH."""
    try:
        res = subprocess.run(["ffmpeg", "-version"], capture_output=True)
        if res.returncode != 0:
            raise FileNotFoundError
    except (FileNotFoundError, subprocess.SubprocessError):
        sys.exit(
            "\n❌ ERROR: 'ffmpeg' not found on PATH.\n"
            "This pipeline requires FFmpeg with libx264 for identical encode/decode parity.\n"
            "Install it via Homebrew:\n\n"
            "    brew install ffmpeg\n"
        )


def probe_video(path: Path | str) -> dict[str, Any]:
    """
    Extracts real duration, nominal fps, rotation, storage dimensions,
    display dimensions (after autorotation), and target dimensions (long side 640).
    """
    path_str = str(path)
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,duration,nb_frames:stream_tags=rotate:stream_side_data=rotation:format=duration",
        "-of", "json",
        path_str,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path_str}: {res.stderr.strip()}")

    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video streams found in {path_str}")

    st = streams[0]
    fmt = data.get("format", {})

    # 1. Real duration from format or stream
    dur_str = fmt.get("duration") or st.get("duration")
    if not dur_str or dur_str == "N/A":
        raise RuntimeError(f"Could not determine duration for {path_str}")
    duration = float(dur_str)

    # 2. Source FPS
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

    # 3. Storage dimensions
    raw_w = int(st.get("width", 0))
    raw_h = int(st.get("height", 0))
    if raw_w <= 0 or raw_h <= 0:
        raise RuntimeError(f"Invalid dimensions {raw_w}x{raw_h} in {path_str}")

    # 4. Rotation metadata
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

    # 5. Display dimensions (accounting for autorotate)
    if rotation in (90, 270):
        disp_w, disp_h = raw_h, raw_w
    else:
        disp_w, disp_h = raw_w, raw_h

    # 6. Target output dimensions (aspect-preserved, max long side = 640, even)
    if disp_w >= disp_h:
        target_w = MAX_LONG_SIDE
        target_h = max(2, (int(round(MAX_LONG_SIDE * disp_h / disp_w)) // 2) * 2)
    else:
        target_h = MAX_LONG_SIDE
        target_w = max(2, (int(round(MAX_LONG_SIDE * disp_w / disp_h)) // 2) * 2)

    return {
        "path": Path(path),
        "name": Path(path).name,
        "duration": duration,
        "fps": fps,
        "rotation": rotation,
        "raw_w": raw_w,
        "raw_h": raw_h,
        "disp_w": disp_w,
        "disp_h": disp_h,
        "target_w": target_w,
        "target_h": target_h,
    }


def scan_sources(
    src_dir: Path | str,
    min_duration: float = DEFAULT_MIN_DURATION,
) -> tuple[dict[Path, dict], list[dict], list[dict]]:
    """
    Scans every source video in src_dir using ffprobe.
    Prints a table with:
      name, real duration (ffprobe), source fps, rotation, output size, status (used or SKIPPED: <reason>)
    Returns:
      (source_props, used_sources, skipped_sources)
    """
    src_dir = Path(src_dir)
    if not src_dir.exists() or not src_dir.is_dir():
        sys.exit(f"\n❌ ERROR: Sources folder does not exist or is not a directory: '{src_dir}'")

    vids = sorted(
        f for f in src_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VIDEO_EXTS and not f.name.startswith(".")
    )
    if not vids:
        sys.exit(f"\n❌ ERROR: No recognized video files found in {src_dir}/")

    print("\n" + "=" * 100)
    print(f"  SOURCE VIDEO SCAN TABLE (min_duration: {min_duration:.1f} s)")
    print("=" * 100)
    header = f"{'Source File':<20} | {'Real Dur':<10} | {'Source FPS':<12} | {'Rotation':<10} | {'Output Size':<12} | {'Status'}"
    print(header)
    print("-" * 100)

    source_props: dict[Path, dict] = {}
    used_sources: list[dict] = []
    skipped_sources: list[dict] = []

    for v in vids:
        try:
            p = probe_video(v)
            dur_str = f"{p['duration']:.1f} s"
            fps_str = f"{p['fps']:.2f} fps"
            rot_str = f"{p['rotation']}°"
            out_sz_str = f"{p['target_w']}x{p['target_h']}"

            if p["duration"] < min_duration:
                reason = f"duration {p['duration']:.1f} s < min {min_duration:.1f} s"
                status_str = f"SKIPPED: {reason}"
                skipped_sources.append({"name": v.name, "path": v, "reason": reason})
            else:
                status_str = "used"
                source_props[v] = p
                used_sources.append(p)

            print(f"{v.name:<20} | {dur_str:>10} | {fps_str:>12} | {rot_str:>10} | {out_sz_str:>12} | {status_str}")

        except Exception as e:
            reason = f"unreadable ({e})"
            skipped_sources.append({"name": v.name, "path": v, "reason": reason})
            print(f"{v.name:<20} | {'-':>10} | {'-':>12} | {'-':>10} | {'-':>12} | SKIPPED: {reason}")

    print("=" * 100)
    print("Scan Summary:")
    print(f"  Total source files found : {len(vids)}")
    print(f"  Source videos usable     : {len(used_sources)}")
    print(f"  Source videos skipped    : {len(skipped_sources)}")
    print("=" * 100 + "\n")

    return source_props, used_sources, skipped_sources


def read_frames(
    path: str | Path,
    target_w: int,
    target_h: int,
    max_duration_sec: float = MAX_DURATION,
    target_fps: float = MAX_FPS,
) -> list[np.ndarray]:
    """
    Reads frames from video using FFmpeg piped rawvideo:
      - Automatically applies rotation metadata via FFmpeg autorotate (portrait stays portrait)
      - Normalizes frame rate to target_fps (30.0 fps) in real time via fps=30 filter (decimates 60fps, fixes VFR)
      - Scales to (target_w, target_h)
      - Caps duration at max_duration_sec (30.0 s)
    """
    path_str = str(path)
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", path_str,
        "-vf", f"fps={target_fps},scale={target_w}:{target_h}",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-",
    ]
    frame_bytes = target_w * target_h * 3
    max_frames = int(round(max_duration_sec * target_fps))
    frames: list[np.ndarray] = []

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while len(frames) < max_frames:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((target_h, target_w, 3))
            frames.append(frame)
    finally:
        proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    if not frames:
        raise RuntimeError(f"FFmpeg failed to decode any frames from {path_str}")

    return frames


def encode_video(
    frames: list[np.ndarray],
    dst: Path,
    fps: float = MAX_FPS,
    w: int = 640,
    h: int = 360,
    crf: int = 23,
) -> None:
    """Encode frames via FFmpeg libx264 with identical settings across all classes."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{w}x{h}",
        "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-loglevel", "error",
        str(dst),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for f in frames:
            if f.shape[1] != w or f.shape[0] != h:
                f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        proc.wait()
    except Exception:
        proc.kill()
        raise
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg encoding failed with exit code {proc.returncode}")


def check_output_durations(
    labels: list[dict],
    out_dir: Path,
    threshold_s: float = 0.2,
) -> list[dict]:
    """
    Checks each output video's duration with ffprobe against expected duration (total_frames / fps).
    Prints a table of mismatches. Returns list of mismatch records.
    """
    mismatches = []
    print("\n" + "=" * 95)
    print(f"  OUTPUT DURATION VERIFICATION (Threshold: ±{threshold_s:.2f} s)")
    print("=" * 95)
    for row in labels:
        out_name = row["output_file"]
        out_path = out_dir / out_name
        if not out_path.exists():
            continue
        fps = float(row.get("fps", MAX_FPS))
        total_frames = int(row["total_frames"])
        expected_s = total_frames / fps if fps > 0 else 0.0
        if int(row.get("extra_generations", 0)) == 1 and expected_s > MAX_DURATION:
            expected_s = float(MAX_DURATION)

        try:
            cmd = [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(out_path),
            ]
            actual_s = float(subprocess.check_output(cmd, text=True).strip())
            diff_s = abs(actual_s - expected_s)
            if diff_s > threshold_s:
                mismatches.append({
                    "file": out_name,
                    "expected_s": expected_s,
                    "actual_s": actual_s,
                    "diff_s": diff_s,
                })
        except Exception as e:
            mismatches.append({
                "file": out_name,
                "expected_s": expected_s,
                "actual_s": -1.0,
                "diff_s": 999.0,
                "error": str(e),
            })

    if mismatches:
        print(f"  ⚠ Found {len(mismatches)} duration mismatch(es) exceeding ±{threshold_s:.2f} s:")
        print(f"  {'Output Video':<38} | {'Expected':<12} | {'Actual':<12} | {'Diff':<12}")
        print("  " + "-" * 80)
        for m in mismatches:
            act_str = f"{m['actual_s']:.2f} s" if m['actual_s'] >= 0 else "ERROR"
            print(f"  {m['file']:<38} | {m['expected_s']:>10.2f} s | {act_str:>10} | {m['diff_s']:>10.2f} s")
    else:
        print(f"  ✓ All {len(labels)} output video durations match expected durations within ±{threshold_s:.2f} s (0 mismatches).")
    print("=" * 95 + "\n")
    return mismatches


def safe_randint(lo: int, hi: int) -> int:
    """random.randint that silently clamps when hi < lo."""
    if hi < lo:
        hi = lo
    return random.randint(lo, hi)


def margin(fps: float = MAX_FPS, n: int | None = None) -> int:
    """How many frames to keep untouched at the head / tail (0.5 s)."""
    m = max(1, int(round(EDIT_MARGIN_SEC * fps)))
    if n is not None:
        m = min(m, max(1, n // 4))
    return m


def crop_and_resize(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Center-crop frame to target aspect ratio, then resize to exact (target_w, target_h). No letterboxing."""
    fh, fw = frame.shape[:2]
    target_aspect = target_w / target_h
    current_aspect = fw / fh

    if current_aspect > target_aspect + 1e-4:
        # Frame is wider than target -> crop left & right
        crop_w = int(round(fh * target_aspect))
        x1 = max(0, (fw - crop_w) // 2)
        x2 = min(fw, x1 + crop_w)
        cropped = frame[:, x1:x2]
    elif current_aspect < target_aspect - 1e-4:
        # Frame is taller than target -> crop top & bottom
        crop_h = int(round(fw / target_aspect))
        y1 = max(0, (fh - crop_h) // 2)
        y2 = min(fh, y1 + crop_h)
        cropped = frame[y1:y2, :]
    else:
        cropped = frame

    if cropped.shape[1] != target_w or cropped.shape[0] != target_h:
        cropped = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return cropped


# ─────────────────────────── Edit Operations ─────────────────────────

def op_unedited(
    frames: list[np.ndarray],
    **_kw: object,
) -> tuple[str, list[np.ndarray], int, int]:
    """Unedited copy passed through identical decode->encode pipeline (positive control)."""
    return ("none", list(frames), -1, -1)


def op_deletion(
    frames: list[np.ndarray],
    fps: float,
    max_len_pct: float = 0.40,
    **_kw: object,
) -> tuple[str, list[np.ndarray], int, int]:
    """Remove a random contiguous segment (log-uniformly sampled 0.25 – 2.5 s, max 40% of clip)."""
    n = len(frames)
    m = margin(fps, n)
    min_s = 0.25
    max_s = min(2.5, (n * max_len_pct) / fps)
    if max_s < min_s:
        max_s = min_s
    dur_sec = math.exp(random.uniform(math.log(min_s), math.log(max_s)))
    del_len = int(round(dur_sec * fps))
    del_len = max(1, min(del_len, max(1, int(n * max_len_pct))))
    start   = safe_randint(m, n - del_len - m)

    out_frames = frames[:start] + frames[start + del_len:]
    return ("deletion", out_frames, start, start)


def op_insertion(
    frames: list[np.ndarray],
    donor_frames: list[np.ndarray],
    fps: float,
    w: int,
    h: int,
    donor_fps: float = MAX_FPS,
    max_len_pct: float = 0.40,
    **_kw: object,
) -> tuple[str, list[np.ndarray], int, int]:
    """Splice in a segment from a donor video (0.5 – 2 s, max 40% of clip)."""
    n  = len(frames)
    dn = len(donor_frames)
    m  = margin(fps, n)

    dur_sec = random.uniform(0.5, 2.0)
    max_insert = max(1, int(n * max_len_pct))
    target_len = max(1, min(int(round(dur_sec * fps)), max_insert))
    donor_len  = max(1, min(int(round(dur_sec * donor_fps)), max(1, dn // 2)))

    donor_start = safe_randint(0, dn - donor_len)
    raw_donor   = donor_frames[donor_start : donor_start + donor_len]

    sample_indices = np.linspace(0, len(raw_donor) - 1, target_len).astype(int)
    resampled_donor = [raw_donor[i] for i in sample_indices]
    segment = [crop_and_resize(f, w, h) for f in resampled_donor]

    point = safe_randint(m, n - m)
    out_frames = frames[:point] + segment + frames[point:]
    return ("insertion", out_frames, point, point + len(segment) - 1)


def op_duplication(
    frames: list[np.ndarray],
    fps: float,
    max_len_pct: float = 0.40,
    **_kw: object,
) -> tuple[str, list[np.ndarray], int, int]:
    """Duplicate a contiguous segment immediately after its original (0.3 – 2 s, max 40% of clip)."""
    n = len(frames)
    m = margin(fps, n)
    min_dup = max(1, int(round(fps * 0.3)))
    max_dup = min(int(round(fps * 2.0)), max(1, int(n * max_len_pct)))
    if max_dup < min_dup:
        min_dup = max(1, max_dup)
    dup_len = safe_randint(min_dup, max_dup)
    start   = safe_randint(m, n - dup_len - m)
    end     = start + dup_len

    segment    = frames[start:end]
    out_frames = frames[:end] + segment + frames[end:]
    return ("duplication", out_frames, end, end + dup_len - 1)


def op_frame_drop(
    frames: list[np.ndarray],
    fps: float,
    max_len_pct: float = 0.40,
    **_kw: object,
) -> tuple[str, list[np.ndarray], int, int]:
    """Drop every other frame in a segment (0.5 – 3 s, max 40% of clip)."""
    n = len(frames)
    m = margin(fps, n)
    min_seg = max(4, int(round(fps * 0.5)))
    max_seg = min(int(round(fps * 3.0)), max(4, int(n * max_len_pct)))
    if max_seg < min_seg:
        min_seg = max(4, max_seg)
    seg_len = safe_randint(min_seg, max_seg)
    start   = safe_randint(m, n - seg_len - m)
    end     = start + seg_len

    kept = [frames[i] for i in range(start, end) if (i - start) % 2 == 0]
    out_frames = frames[:start] + kept + frames[end:]
    return ("frame_drop", out_frames, start, start + len(kept) - 1)


# ─────────────────────────── Main Entry Point ────────────────────────

def generate_dataset(
    src_dir: Path | str = SOURCES_DIR,
    out_dir: Path | str = OUTPUT_DIR,
    labels_csv: Path | str = LABELS_CSV,
    rounds: int = 1,
    seed: int = 42,
    min_duration: float = DEFAULT_MIN_DURATION,
    scan_only: bool = False,
    short_clips: int = 1,
) -> DatasetResult:
    check_ffmpeg()

    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    labels_csv = Path(labels_csv)
    rounds  = max(1, rounds)

    source_props, used_sources, skipped_sources = scan_sources(src_dir, min_duration=min_duration)

    if scan_only:
        return DatasetResult([], used_sources=used_sources, skipped_sources=skipped_sources)

    if not used_sources:
        sys.exit(f"\n❌ ERROR: No usable source videos in {src_dir}/ (all were skipped).")

    all_sources = [s["path"] for s in used_sources]
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_csv.parent.mkdir(parents=True, exist_ok=True)

    qualifying_sources = sum(
        1 for s in all_sources if source_props[s].get("duration", 0.0) >= 8.0
    )
    clips_per_round = len(all_sources) + (qualifying_sources * short_clips if short_clips > 0 else 0)
    total_expected = clips_per_round * 5 * rounds
    print(
        f"\nGenerating 5 variants per clip ({clips_per_round} clips/round, "
        f"{qualifying_sources} sources ≥ 8 s with {short_clips} sub-clip(s)) "
        f"× {rounds} round(s) ({total_expected} total videos) …\n"
    )
    labels: list[dict] = []
    extra_gen_count = 0

    for round_idx in range(1, rounds + 1):
        round_seed = seed + round_idx
        random.seed(round_seed)
        np.random.seed(round_seed)

        if rounds > 1:
            print(f"\n--- Round {round_idx}/{rounds} (seed: {round_seed}) ---")

        for src_path in tqdm(all_sources, desc=f"Generating R{round_idx}"):
            p = source_props[src_path]
            stem = src_path.stem

            try:
                fr = read_frames(
                    path=src_path,
                    target_w=p["target_w"],
                    target_h=p["target_h"],
                    max_duration_sec=MAX_DURATION,
                    target_fps=MAX_FPS,
                )
            except Exception as e:
                print(f"  ✗ Error decoding {src_path.name}: {e}")
                continue

            round_suffix = f"_r{round_idx}" if rounds > 1 else ""

            # Prepare list of clip instances: (clip_tag, frames)
            # 1. Full parent clip
            clips_to_process: list[tuple[str, list[np.ndarray]]] = [("", fr)]

            # 2. Extra short sub-clips (2-5 s) for each source of 8 s or more
            src_dur = p.get("duration", 0.0)
            if src_dur >= 8.0 and short_clips > 0:
                for sc_idx in range(1, short_clips + 1):
                    sub_dur = random.uniform(2.0, 5.0)
                    sub_len = max(int(round(2.0 * MAX_FPS)), min(len(fr), int(round(sub_dur * MAX_FPS))))
                    max_start = max(0, len(fr) - sub_len)
                    sub_start = safe_randint(0, max_start)
                    sub_fr = fr[sub_start : sub_start + sub_len]
                    clips_to_process.append((f"_sub{sc_idx}", sub_fr))

            for clip_tag, cur_frames in clips_to_process:
                operations: list[tuple[str, str, object]] = [
                    ("unedited",    f"unedited_{stem}{clip_tag}{round_suffix}.mp4",     op_unedited),
                    ("deletion",    f"deletion_{stem}{clip_tag}{round_suffix}.mp4",     op_deletion),
                    ("insertion",   f"insertion_{stem}{clip_tag}{round_suffix}.mp4",    op_insertion),
                    ("duplication", f"duplication_{stem}{clip_tag}{round_suffix}.mp4",  op_duplication),
                    ("frame_drop",  f"framedrop_{stem}{clip_tag}{round_suffix}.mp4",    op_frame_drop),
                ]

                for op_tag, out_name, fn in operations:
                    donor_fr: list[np.ndarray] | None = None
                    out_path = out_dir / out_name

                    try:
                        if op_tag == "insertion":
                            donors = [s for s in all_sources if s != src_path]
                            donor_path = random.choice(donors) if donors else src_path
                            donor_sd = source_props[donor_path]
                            donor_fr = read_frames(
                                path=donor_path,
                                target_w=donor_sd["target_w"],
                                target_h=donor_sd["target_h"],
                                max_duration_sec=MAX_DURATION,
                                target_fps=MAX_FPS,
                            )
                        edit_type, out_frames, sf, ef = fn(
                            frames=cur_frames,
                            donor_frames=donor_fr if donor_fr is not None else [],
                            fps=MAX_FPS,
                            w=p["target_w"],
                            h=p["target_h"],
                            donor_fps=MAX_FPS,
                        )

                        if donor_fr is not None:
                            del donor_fr
                            donor_fr = None
                            gc.collect()

                        crf1 = random.randint(18, 32)
                        extra_gen = 1 if random.random() < 0.5 else 0

                        if extra_gen == 1:
                            temp_path = out_dir / f"__temp_{out_name}"
                            encode_video(out_frames, temp_path, MAX_FPS, p["target_w"], p["target_h"], crf=crf1)
                            re_frames = read_frames(
                                path=temp_path,
                                target_w=p["target_w"],
                                target_h=p["target_h"],
                                max_duration_sec=MAX_DURATION,
                                target_fps=MAX_FPS,
                            )
                            temp_path.unlink(missing_ok=True)
                            crf2 = random.randint(18, 32)
                            encode_video(re_frames, out_path, MAX_FPS, p["target_w"], p["target_h"], crf=crf2)
                            del re_frames
                            final_crf = crf2
                            extra_gen_count += 1
                        else:
                            encode_video(out_frames, out_path, MAX_FPS, p["target_w"], p["target_h"], crf=crf1)
                            final_crf = crf1

                        labels.append({
                            "output_file":       out_name,
                            "source_file":       src_path.name,
                            "edit_type":         edit_type,
                            "start_frame":       sf,
                            "end_frame":         ef,
                            "total_frames":      len(out_frames),
                            "fps":               MAX_FPS,
                            "quality_crf":       final_crf,
                            "extra_generations": extra_gen,
                        })

                        del out_frames
                        gc.collect()
                        gen_tag = " [2-gen]" if extra_gen else ""
                        print(f"    ✓ {out_name} (CRF {final_crf}, {p['target_w']}x{p['target_h']}){gen_tag}")

                    except Exception as exc:
                        print(f"    ✗ {out_name}: {exc}")
                    finally:
                        if donor_fr is not None:
                            del donor_fr
                            donor_fr = None
                            gc.collect()

            del fr
            gc.collect()

    fieldnames = [
        "output_file",
        "source_file",
        "edit_type",
        "start_frame",
        "end_frame",
        "total_frames",
        "fps",
        "quality_crf",
        "extra_generations",
    ]
    with open(labels_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(labels)

    # Verify output video durations
    check_output_durations(labels, out_dir, threshold_s=0.2)

    # Summary
    op_counts: Counter = Counter()
    buckets = ["under 5 s", "5-10 s", "over 10 s"]
    type_bucket_counts: dict[str, dict[str, int]] = {}
    bucket_totals: dict[str, int] = {b: 0 for b in buckets}

    for row in labels:
        et = row["edit_type"]
        op_counts[et] += 1
        if et not in type_bucket_counts:
            type_bucket_counts[et] = {b: 0 for b in buckets}

        fps = float(row.get("fps", MAX_FPS))
        dur_s = float(row["total_frames"]) / fps if fps > 0 else 0.0

        if dur_s < 5.0:
            b = "under 5 s"
        elif dur_s <= 10.0:
            b = "5-10 s"
        else:
            b = "over 10 s"

        type_bucket_counts[et][b] += 1
        bucket_totals[b] += 1

    total_edited   = sum(c for k, c in op_counts.items() if k != "none")
    total_unedited = op_counts.get("none", 0)

    print(f"\n{'=' * 75}")
    print(f"  ✅  Dataset generation complete!")
    print(f"{'=' * 75}")
    print(f"  Source files scanned     : {len(source_props) + len(skipped_sources)}")
    print(f"  Source videos used       : {len(used_sources)}")
    print(f"  Source videos skipped    : {len(skipped_sources)}")
    if skipped_sources:
        print(f"  Skipped sources detail   :")
        for s in skipped_sources:
            print(f"    - {s['name']}: {s['reason']}")
    print(f"  Videos generated         : {len(labels)}")
    print(f"  2-generation re-encoded  : {extra_gen_count} ({extra_gen_count/max(1, len(labels))*100:.1f}%)")
    print(f"  Labels written to        : {labels_csv}")
    print(f"\n  Summary by Edit Type and Length Bucket:")
    print(f"  {'─' * 65}")
    header = f"  {'Edit Type':<16} | {'< 5 s':>10} | {'5-10 s':>10} | {'> 10 s':>10} | {'Total':>10}"
    print(header)
    print(f"  {'─' * 65}")
    for et in sorted(type_bucket_counts):
        b_counts = type_bucket_counts[et]
        tot = sum(b_counts.values())
        print(
            f"  {et:<16} | "
            f"{b_counts['under 5 s']:>10} | "
            f"{b_counts['5-10 s']:>10} | "
            f"{b_counts['over 10 s']:>10} | "
            f"{tot:>10}"
        )
    print(f"  {'─' * 65}")
    print(
        f"  {'TOTAL':<16} | "
        f"{bucket_totals['under 5 s']:>10} | "
        f"{bucket_totals['5-10 s']:>10} | "
        f"{bucket_totals['over 10 s']:>10} | "
        f"{len(labels):>10}"
    )
    print(f"  {'─' * 65}")
    print(f"\n  Length Bucket Breakdown:")
    print(f"    Under 5 s (< 5.0 s)   : {bucket_totals['under 5 s']}")
    print(f"    5-10 s (5.0 - 10.0 s) : {bucket_totals['5-10 s']}")
    print(f"    Over 10 s (> 10.0 s)  : {bucket_totals['over 10 s']}")
    print(f"    Total videos          : {len(labels)}")
    print(f"\n  Class breakdown:")
    print(f"  {'─' * 50}")
    for cls in sorted(op_counts):
        print(f"    {cls:40s}  {op_counts[cls]}")
    print(f"  {'─' * 50}")
    print(f"    {'TOTAL unedited (clean)':40s}  {total_unedited}")
    print(f"    {'TOTAL edited':40s}  {total_edited}")
    print(f"    {'TOTAL':40s}  {len(labels)}")
    print(f"{'=' * 75}\n")

    return DatasetResult(labels, used_sources=used_sources, skipped_sources=skipped_sources)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a labelled dataset for video-edit detection.",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=SOURCES_DIR,
        help="Folder containing source videos (default: sources/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help="Where to write generated videos (default: generated/)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=LABELS_CSV,
        help="Where to write labels CSV (default: labels.csv)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Number of randomized passes over each source video (default: 1)",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=DEFAULT_MIN_DURATION,
        help=f"Minimum source duration in seconds (default: {DEFAULT_MIN_DURATION})",
    )
    parser.add_argument(
        "--short-clips",
        type=int,
        default=1,
        help="Number of extra short sub-clips (2-5 s) to generate per source of 8 s or more (default: 1)",
    )
    parser.add_argument(
        "--dry-run", "--scan-only",
        dest="scan_only",
        action="store_true",
        help="Dry run: scan sources and display metadata table without generating videos",
    )
    args = parser.parse_args()

    generate_dataset(
        src_dir=args.sources,
        out_dir=args.output,
        labels_csv=args.labels,
        rounds=args.rounds,
        seed=args.seed,
        min_duration=args.min_duration,
        scan_only=args.scan_only,
        short_clips=args.short_clips,
    )


if __name__ == "__main__":
    main()
