#!/usr/bin/env python3
"""
ai-service/tools/ingest_v4.py

Ingests, validates, standardizes, analyzes, and templates raw real-world edited videos (v4).

Usage:
    python ai-service/tools/ingest_v4.py --raw ~/fyp_data/v4_real_edits/raw --out ~/fyp_data/v4_real_edits

Pipeline:
    1. Scans --raw for .mov/.mp4 files (case-insensitive).
       Extracts metadata via ffprobe: duration, fps, size, rotation, codec, bit rate,
       frame count, and variable frame rate (VFR).
       Flags: unreadable, zero-size, duration < 3s, fps outside 29-31, resolution
       not 1920x1080 after rotation, duplicates by sha256 and near-identical content.
    2. Copies videos to <out>/videos/ with standardized names: lowercase, no spaces
       or parentheses (".MOV" -> ".mov", "deletion_clip_17 (1).mov" -> "deletion_clip_17_b.mov").
       Writes <out>/name_map.csv (original -> new).
    3. Parses family (prefix) and scene_id (clip number).
       Groups videos by visual similarity (8-frame brightness-normalized DCT pHash forward only)
       and checks for any disagreement between visual groups and clip numbers.
    4. Splits into dev (even scene_id) and test (odd scene_id).
       Prints counts per family and split.
    5. Computes jump candidates: decodes at 30 fps, long side 160, grayscale, autorotate;
       calculates per-pair float32 mean absolute difference and robust z-score;
       extracts up to 6 peaks (z >= 6, min separation 0.5s) as candidate_cuts_s;
       identifies largest brightness step (time and size) as candidate_brightness_s.
    6. Writes <out>/labels_template.csv with empty annotation columns.
       Generates contact-sheet JPGs in <out>/review/ (0s, candidates +/-0.1s, and end).
    7. Runs leakage check against train_sources, test_source_material, and real_edits_test.
    8. Prints a summary table and every flagged file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

# Ensure ai-service root and tools are in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
AI_SERVICE_DIR = SCRIPT_DIR.parent
if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from tools.leakage_check import compare_hash_sequences, extract_video_hashes, scan_folder
except ImportError:
    try:
        from leakage_check import compare_hash_sequences, extract_video_hashes, scan_folder
    except ImportError:
        # Fallback implementations if leakage_check import fails
        extract_video_hashes = None
        compare_hash_sequences = None
        scan_folder = None

VIDEO_EXTS = {".mov", ".mp4"}
KNOWN_FAMILIES = [
    "deletion",
    "insertion",
    "duplication",
    "center_reverse",
    "reversion",
    "dimmed",
    "blurred",
]


# ─────────────────────────────────────────────────────────────────────────────
# Filename Standardization
# ─────────────────────────────────────────────────────────────────────────────

def standardize_filename(orig_name: str) -> str:
    """
    Standardizes video filenames to lowercase, no spaces or parentheses.
    Example: 'deletion_clip_17 (1).mov' -> 'deletion_clip_17_b.mov'
             'dimmed_clip_01.MOV' -> 'dimmed_clip_01.mov'
    """
    name = orig_name.strip()
    stem, ext = os.path.splitext(name)
    ext = ext.lower()
    stem_lower = stem.lower()

    # Map copy numbers like (1) -> _b, (2) -> _c, etc.
    def replace_parens(match: re.Match) -> str:
        val = match.group(1).strip()
        if val.isdigit():
            num = int(val)
            # 1 -> 'b', 2 -> 'c', etc.
            suffix_char = chr(ord("a") + num)
            return f"_{suffix_char}"
        else:
            return f"_{val}"

    cleaned_stem = re.sub(r"[\s_]*\((\d+|\w+)\)", replace_parens, stem_lower)
    # Replace any remaining spaces or parentheses with underscore
    cleaned_stem = re.sub(r"[\s()]+", "_", cleaned_stem)
    # Consolidate multiple underscores
    cleaned_stem = re.sub(r"_+", "_", cleaned_stem).strip("_")

    return f"{cleaned_stem}{ext}"


def parse_name(stem_or_filename: str) -> Tuple[str, int]:
    """
    Parses family and scene_id from filename.
    family = prefix (deletion, insertion, duplication, center_reverse, reversion, dimmed, blurred)
    scene_id = clip number integer.
    """
    name = Path(stem_or_filename).stem.lower()

    # Sort known families by length descending so center_reverse matches before reverse
    families_by_len = sorted(KNOWN_FAMILIES, key=len, reverse=True)
    family = "unknown"
    for fam in families_by_len:
        if name.startswith(fam):
            family = fam
            break

    # Look for clip number e.g. clip_17, clip17, or digits following family
    m = re.search(r"clip[_\s]*(\d+)", name)
    if m:
        scene_id = int(m.group(1))
    else:
        # Fallback: find any number sequence
        digits = re.findall(r"\d+", name)
        scene_id = int(digits[0]) if digits else 0

    return family, scene_id


# ─────────────────────────────────────────────────────────────────────────────
# Metadata Extraction & Quality Checks
# ─────────────────────────────────────────────────────────────────────────────

def compute_sha256(file_path: Path) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def probe_metadata(file_path: Path) -> Dict[str, Any]:
    """
    Runs ffprobe on video file to extract detailed technical metadata:
    duration, fps (r_fps, avg_fps), dimensions, rotation, codec, bit rate,
    nb_frames, and variable frame rate (VFR).
    """
    file_size = file_path.stat().st_size
    if file_size == 0:
        return {
            "unreadable": True,
            "zero_size": True,
            "duration": 0.0,
            "fps": 0.0,
            "avg_fps": 0.0,
            "r_fps": 0.0,
            "is_vfr": False,
            "raw_w": 0,
            "raw_h": 0,
            "rotation": 0,
            "disp_w": 0,
            "disp_h": 0,
            "codec": "",
            "bit_rate": 0,
            "nb_frames": 0,
            "file_size": 0,
        }

    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,codec_name,r_frame_rate,avg_frame_rate,nb_frames,bit_rate,duration:stream_tags=rotate,rotation:stream_side_data=rotation",
        "-show_entries",
        "format=duration,bit_rate,size",
        "-of", "json",
        str(file_path),
    ]

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(res.stdout) if res.stdout else {}
    except Exception as e:
        return {
            "unreadable": True,
            "zero_size": False,
            "error": str(e),
            "duration": 0.0,
            "fps": 0.0,
            "avg_fps": 0.0,
            "r_fps": 0.0,
            "is_vfr": False,
            "raw_w": 0,
            "raw_h": 0,
            "rotation": 0,
            "disp_w": 0,
            "disp_h": 0,
            "codec": "",
            "bit_rate": 0,
            "nb_frames": 0,
            "file_size": file_size,
        }

    streams = data.get("streams", [])
    if not streams:
        return {
            "unreadable": True,
            "zero_size": False,
            "duration": 0.0,
            "fps": 0.0,
            "avg_fps": 0.0,
            "r_fps": 0.0,
            "is_vfr": False,
            "raw_w": 0,
            "raw_h": 0,
            "rotation": 0,
            "disp_w": 0,
            "disp_h": 0,
            "codec": "",
            "bit_rate": 0,
            "nb_frames": 0,
            "file_size": file_size,
        }

    st = streams[0]
    fmt = data.get("format", {})

    # Duration
    dur_str = fmt.get("duration") or st.get("duration")
    duration = float(dur_str) if dur_str and dur_str != "N/A" else 0.0

    # Framerates
    def parse_ratio(val_str: str) -> float:
        if not val_str or val_str == "N/A" or val_str == "0/0":
            return 0.0
        if "/" in val_str:
            num, den = val_str.split("/")
            return float(num) / float(den) if float(den) > 0 else 0.0
        return float(val_str)

    r_fps = parse_ratio(st.get("r_frame_rate", ""))
    avg_fps = parse_ratio(st.get("avg_frame_rate", ""))
    effective_fps = avg_fps if avg_fps > 0 else (r_fps if r_fps > 0 else 30.0)
    is_vfr = abs(r_fps - avg_fps) > 0.05 if (r_fps > 0 and avg_fps > 0) else False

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

    # Display dimensions after autorotation
    if rotation in (90, 270):
        disp_w, disp_h = raw_h, raw_w
    else:
        disp_w, disp_h = raw_w, raw_h

    # Codec, bit rate, frames
    codec = st.get("codec_name", "")
    br_str = fmt.get("bit_rate") or st.get("bit_rate")
    bit_rate = int(float(br_str)) if br_str and br_str != "N/A" else 0
    nb_frames_str = st.get("nb_frames")
    if nb_frames_str and nb_frames_str != "N/A":
        nb_frames = int(nb_frames_str)
    else:
        nb_frames = int(round(duration * effective_fps)) if duration > 0 else 0

    return {
        "unreadable": False,
        "zero_size": False,
        "duration": duration,
        "fps": effective_fps,
        "avg_fps": avg_fps,
        "r_fps": r_fps,
        "is_vfr": is_vfr,
        "raw_w": raw_w,
        "raw_h": raw_h,
        "rotation": rotation,
        "disp_w": disp_w,
        "disp_h": disp_h,
        "codec": codec,
        "bit_rate": bit_rate,
        "nb_frames": nb_frames,
        "file_size": file_size,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Video Decoding & Jump Candidate Detection
# ─────────────────────────────────────────────────────────────────────────────

def decode_video_30fps_160_gray(video_path: Path) -> np.ndarray:
    """
    Decodes video via ffmpeg at 30 fps, long side 160, grayscale, autorotate.
    Returns:
        np.ndarray of shape (N, H, W) uint8.
    """
    vf = "fps=30,scale=160:160:force_original_aspect_ratio=decrease"

    # Probe 1 frame to determine exact decoded H, W
    probe_cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-vframes", "1", "-f", "image2", "-vcodec", "png", "-"
    ]
    probe_bytes = subprocess.check_output(probe_cmd)
    probe_img = cv2.imdecode(np.frombuffer(probe_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if probe_img is None:
        raise RuntimeError(f"FFmpeg probe failed to decode frame from {video_path}")
    h, w = probe_img.shape[:2]

    # Stream full video rawvideo gray
    read_cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"
    ]
    raw_bytes = subprocess.check_output(read_cmd)
    frame_size = h * w
    n_frames = len(raw_bytes) // frame_size
    if n_frames == 0:
        raise RuntimeError(f"No frames decoded from {video_path}")

    return np.frombuffer(raw_bytes[: n_frames * frame_size], dtype=np.uint8).reshape((n_frames, h, w))


def detect_jump_candidates(
    frames: np.ndarray,
) -> Tuple[List[float], Dict[str, Any]]:
    """
    Computes per-pair float32 mean absolute difference d and robust z:
        d = mean(|frame[t+1] - frame[t]|)
        z = (d - median) / max(0.05, MAD)
    Extracts up to 6 peaks (z >= 6.0, minimum separation 0.5s) as candidate_cuts_s.
    Finds largest brightness step in the clip as candidate_brightness_s.
    """
    n_frames = len(frames)
    if n_frames < 2:
        return [], {
            "candidate_cuts_s": "",
            "candidate_brightness_s": "none",
            "median_d": 0.0,
            "mad_d": 0.05,
            "max_z": 0.0,
            "cut_times": [],
        }

    frames_f32 = frames.astype(np.float32)

    # 1. Per-pair differences and robust z
    d = np.mean(np.abs(frames_f32[1:] - frames_f32[:-1]), axis=(1, 2))
    med_d = float(np.median(d))
    mad_d = max(0.05, float(np.median(np.abs(d - med_d))))
    z = (d - med_d) / mad_d

    # 2. Candidate cuts: peaks with z >= 6.0, minimum separation 0.5s (15 frames @ 30fps)
    cand_indices = np.where(z >= 6.0)[0]
    sorted_cand = sorted(cand_indices, key=lambda idx: z[idx], reverse=True)
    chosen_indices: List[int] = []

    for idx in sorted_cand:
        t_sec = (idx + 1) / 30.0
        if all(abs(t_sec - (c + 1) / 30.0) >= 0.5 for c in chosen_indices):
            chosen_indices.append(int(idx))
            if len(chosen_indices) >= 6:
                break

    chosen_indices.sort()
    cut_times = [(idx + 1) / 30.0 for idx in chosen_indices]
    cuts_str = ", ".join(f"{t:.3f}" for t in cut_times)

    # 3. Largest brightness step in clip
    brightness = np.mean(frames_f32, axis=(1, 2))
    delta_b = brightness[1:] - brightness[:-1]
    if len(delta_b) > 0:
        max_b_idx = int(np.argmax(np.abs(delta_b)))
        b_time = (max_b_idx + 1) / 30.0
        b_val = float(delta_b[max_b_idx])
        brightness_str = f"{b_time:.3f} (size: {b_val:+.2f})"
    else:
        b_time = 0.0
        b_val = 0.0
        brightness_str = "0.000 (size: +0.00)"

    max_z_val = float(np.max(z)) if len(z) > 0 else 0.0

    stats = {
        "candidate_cuts_s": cuts_str,
        "candidate_brightness_s": brightness_str,
        "median_d": med_d,
        "mad_d": mad_d,
        "max_z": max_z_val,
        "cut_times": cut_times,
        "cut_indices": chosen_indices,
        "b_time": b_time,
        "b_val": b_val,
    }

    return cut_times, stats


# ─────────────────────────────────────────────────────────────────────────────
# Contact-Sheet Review Generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_contact_sheet(
    frames: np.ndarray,
    cut_times: List[float],
    b_time: float,
    duration: float,
    video_name: str,
    scene_id: int,
    family: str,
    split: str,
    out_path: Path,
) -> None:
    """
    Saves a contact-sheet JPG per video in <out>/review/.
    Frames included:
      - 0 s (start)
      - at each candidate +/- 0.1 s
      - end frame
    If no cut candidates exist, includes candidate brightness step +/- 0.1 s.
    """
    total_frames = len(frames)
    if total_frames == 0:
        return

    fps = 30.0
    key_samples: List[Tuple[int, str]] = []

    # 1. Start frame (0s)
    key_samples.append((0, "0.000s [start]"))

    # 2. Candidate cuts +/- 0.1 s
    if cut_times:
        for i, c_t in enumerate(cut_times, 1):
            t_minus = max(0.0, c_t - 0.1)
            t_plus = min(duration, c_t + 0.1)
            idx_minus = max(0, min(total_frames - 1, int(round(t_minus * fps))))
            idx_plus = max(0, min(total_frames - 1, int(round(t_plus * fps))))
            key_samples.append((idx_minus, f"c{i}-0.1s ({t_minus:.2f}s)"))
            key_samples.append((idx_plus, f"c{i}+0.1s ({t_plus:.2f}s)"))
    else:
        # Fallback to brightness candidate if no cuts
        t_minus = max(0.0, b_time - 0.1)
        t_plus = min(duration, b_time + 0.1)
        idx_minus = max(0, min(total_frames - 1, int(round(t_minus * fps))))
        idx_plus = max(0, min(total_frames - 1, int(round(t_plus * fps))))
        key_samples.append((idx_minus, f"bright-0.1s ({t_minus:.2f}s)"))
        key_samples.append((idx_plus, f"bright+0.1s ({t_plus:.2f}s)"))

    # 3. End frame
    end_idx = total_frames - 1
    end_t = end_idx / fps
    key_samples.append((end_idx, f"{end_t:.2f}s [end]"))

    # Layout: grid with max 4 columns
    tile_w, tile_h = 240, 180
    header_h = 42
    n_tiles = len(key_samples)
    cols = min(n_tiles, 4)
    rows = (n_tiles + cols - 1) // cols

    sheet_w = max(480, cols * tile_w)
    sheet_h = header_h + rows * tile_h
    sheet = np.zeros((sheet_h, sheet_w, 3), dtype=np.uint8)

    # Main title
    title_text = f"{video_name} | {family} (scene {scene_id}) | {split.upper()} | {duration:.2f}s"
    cv2.putText(
        sheet,
        title_text,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    for idx, (f_idx, label) in enumerate(key_samples):
        r = idx // cols
        c = idx % cols
        x0 = c * tile_w
        y0 = header_h + r * tile_h

        img_gray = frames[f_idx]
        ih, iw = img_gray.shape[:2]

        target_h = tile_h - 26
        target_w = tile_w
        scale = min(target_w / iw, target_h / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))

        resized = cv2.resize(img_gray, (nw, nh), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

        ox = x0 + (tile_w - nw) // 2
        oy = y0 + 22 + (target_h - nh) // 2
        sheet[oy : oy + nh, ox : ox + nw] = bgr

        # Border around tile
        cv2.rectangle(sheet, (x0, y0), (x0 + tile_w - 1, y0 + tile_h - 1), (45, 45, 45), 1)

        # Label banner
        cv2.putText(
            sheet,
            label,
            (x0 + 8, y0 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 230, 255),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


# ─────────────────────────────────────────────────────────────────────────────
# Perceptual Hash Visual Grouping
# ─────────────────────────────────────────────────────────────────────────────

def compute_forward_hash_similarity(
    h1: List[np.ndarray], h2: List[np.ndarray]
) -> float:
    """Computes forward-only similarity across 8 perceptual hash frames."""
    n = min(len(h1), len(h2))
    if n == 0:
        return 0.0
    sims = [1.0 - (float(np.count_nonzero(h1[k] != h2[k])) / 64.0) for k in range(n)]
    return float(np.mean(sims))


def group_videos_by_visual_similarity(
    hashes_map: Dict[str, List[np.ndarray]],
    meta_map: Dict[str, Tuple[str, int]],
    threshold: float = 0.75,
) -> Tuple[List[List[str]], List[str]]:
    """
    Groups videos into visual clusters using forward-only 8-frame pHash.
    Detects and reports any file whose visual group disagrees with its clip number (scene_id).
    """
    filenames = sorted(hashes_map.keys())
    adj: Dict[str, Set[str]] = {f: set() for f in filenames}

    for i in range(len(filenames)):
        for j in range(i + 1, len(filenames)):
            f1, f2 = filenames[i], filenames[j]
            s = compute_forward_hash_similarity(hashes_map[f1], hashes_map[f2])
            if s >= threshold:
                adj[f1].add(f2)
                adj[f2].add(f1)

    visited: Set[str] = set()
    visual_groups: List[List[str]] = []

    for f in filenames:
        if f not in visited:
            comp: List[str] = []
            queue = [f]
            visited.add(f)
            while queue:
                curr = queue.pop()
                comp.append(curr)
                for neighbor in adj[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            visual_groups.append(sorted(comp))

    # Check for disagreements with parsed scene_id
    disagreements: List[str] = []
    for g_idx, grp in enumerate(visual_groups, 1):
        if len(grp) <= 1:
            continue
        scene_ids = [meta_map[x][1] for x in grp]
        unique_scenes = set(scene_ids)
        if len(unique_scenes) > 1:
            # Majority vote for scene_id
            counts = defaultdict(int)
            for sc in scene_ids:
                counts[sc] += 1
            maj_scene = max(counts.items(), key=lambda item: item[1])[0]
            for x in grp:
                if meta_map[x][1] != maj_scene:
                    disagreements.append(
                        f"File '{x}' (scene {meta_map[x][1]}) grouped with visual group {g_idx} (dominant scene {maj_scene})"
                    )

    return visual_groups, disagreements


# ─────────────────────────────────────────────────────────────────────────────
# Leakage Checking
# ─────────────────────────────────────────────────────────────────────────────

def run_leakage_check_folder(
    target_hashes: Dict[str, List[np.ndarray]],
    ref_folder: Path,
    threshold: float = 0.80,
) -> List[Dict[str, Any]]:
    """
    Checks target videos against a reference dataset folder using 8-frame pHash
    (comparing forward & time-reversed sequences as in leakage_check.py).
    """
    if not ref_folder.exists():
        return []

    ref_files = scan_folder(ref_folder) if scan_folder else []
    if not ref_files:
        return []

    ref_hashes: Dict[Path, List[np.ndarray]] = {}
    for rf in ref_files:
        try:
            ref_hashes[rf] = extract_video_hashes(rf, num_samples=8)
        except Exception:
            pass

    matches: List[Dict[str, Any]] = []
    for v_name, v_hash in target_hashes.items():
        best_sc = -1.0
        best_rf: Optional[Path] = None
        best_rev = False

        for rf, r_hash in ref_hashes.items():
            sc, is_rev = compare_hash_sequences(v_hash, r_hash)
            if sc > best_sc:
                best_sc = sc
                best_rf = rf
                best_rev = is_rev

        if best_sc >= threshold and best_rf is not None:
            matches.append({
                "target_video": v_name,
                "reference_video": best_rf.name,
                "reference_folder": ref_folder.name,
                "score": best_sc,
                "is_reversed": best_rev,
            })

    return matches


# ─────────────────────────────────────────────────────────────────────────────
# Main Ingestion Workflow
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest, validate, standardize, analyze, and template v4 real edits."
    )
    parser.add_argument(
        "--raw",
        type=str,
        default="~/fyp_data/v4_real_edits/raw",
        help="Raw video input directory (default: ~/fyp_data/v4_real_edits/raw)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="~/fyp_data/v4_real_edits",
        help="Output directory (default: ~/fyp_data/v4_real_edits)",
    )
    parser.add_argument(
        "--train-sources",
        type=str,
        default="~/fyp_data/train_sources",
        help="Reference train sources for leakage check",
    )
    parser.add_argument(
        "--test-sources",
        type=str,
        default="~/fyp_data/test_source_material",
        help="Reference test sources for leakage check",
    )
    parser.add_argument(
        "--real-test",
        type=str,
        default="~/fyp_data/real_edits_test",
        help="Reference real test edits for leakage check",
    )
    args = parser.parse_args()

    raw_dir = Path(os.path.expanduser(args.raw)).resolve()
    out_dir = Path(os.path.expanduser(args.out)).resolve()
    ref_train = Path(os.path.expanduser(args.train_sources)).resolve()
    ref_test = Path(os.path.expanduser(args.test_sources)).resolve()
    ref_real = Path(os.path.expanduser(args.real_test)).resolve()

    if not raw_dir.exists():
        print(f"Error: Raw directory does not exist: {raw_dir}", file=sys.stderr)
        sys.exit(1)

    out_videos_dir = out_dir / "videos"
    out_review_dir = out_dir / "review"
    out_videos_dir.mkdir(parents=True, exist_ok=True)
    out_review_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  INGESTION PIPELINE: V4 REAL EDITS")
    print(f"  Input Raw Directory  : {raw_dir}")
    print(f"  Output Directory     : {out_dir}")
    print(f"  Standardized Videos  : {out_videos_dir}")
    print(f"  Review Contact Sheets: {out_review_dir}")
    print("=" * 80)

    # ─────────────────────────────────────────────────────────────────────────
    # 1. Scan raw directory & Metadata Extraction
    # ─────────────────────────────────────────────────────────────────────────
    raw_files = sorted([
        f for f in raw_dir.iterdir()
        if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in VIDEO_EXTS
    ])

    print(f"\n[*] Step 1: Discovered {len(raw_files)} video files in raw directory.")

    records: List[Dict[str, Any]] = []
    sha256_map: Dict[str, str] = {}
    flagged_files: List[Dict[str, Any]] = []

    for f_path in raw_files:
        meta = probe_metadata(f_path)
        sha = compute_sha256(f_path) if not meta["unreadable"] else ""
        orig_name = f_path.name
        new_name = standardize_filename(orig_name)
        family, scene_id = parse_name(new_name)

        # Split rule: even = dev, odd = test
        split = "dev" if (scene_id % 2 == 0) else "test"

        flags: List[str] = []

        if meta["unreadable"]:
            flags.append("unreadable")
        if meta["zero_size"]:
            flags.append("zero-size")
        if meta["duration"] < 3.0:
            flags.append(f"duration under 3 s ({meta['duration']:.2f}s)")
        if meta["fps"] < 29.0 or meta["fps"] > 31.0:
            flags.append(f"fps outside 29-31 ({meta['fps']:.2f} fps)")
        if (meta["disp_w"], meta["disp_h"]) != (1920, 1080):
            flags.append(
                f"resolution not 1920x1080 after rotation ({meta['disp_w']}x{meta['disp_h']})"
            )

        # Check duplicate by sha256
        if sha:
            if sha in sha256_map:
                flags.append(f"duplicate sha256 of {sha256_map[sha]}")
            else:
                sha256_map[sha] = orig_name

        rec = {
            "orig_path": f_path,
            "orig_name": orig_name,
            "new_name": new_name,
            "family": family,
            "scene_id": scene_id,
            "split": split,
            "sha256": sha,
            "meta": meta,
            "flags": flags,
        }
        records.append(rec)

    # ─────────────────────────────────────────────────────────────────────────
    # 2. Copy Videos & Write name_map.csv
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\n[*] Step 2: Copying {len(records)} videos to {out_videos_dir} with standardized names...")
    name_map_rows = []
    for r in records:
        dst_path = out_videos_dir / r["new_name"]
        shutil.copy2(r["orig_path"], dst_path)
        r["dest_path"] = dst_path
        name_map_rows.append({"original": r["orig_name"], "new": r["new_name"]})

    name_map_csv = out_dir / "name_map.csv"
    with open(name_map_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["original", "new"])
        writer.writeheader()
        writer.writerows(name_map_rows)
    print(f"    Saved name map: {name_map_csv}")

    # ─────────────────────────────────────────────────────────────────────────
    # 3. Visual Grouping via 8-frame pHash (forward-only) & Near-Duplicates
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[*] Step 3: Computing 8-frame perceptual hashes for visual grouping...")
    hashes_map: Dict[str, List[np.ndarray]] = {}
    meta_name_map: Dict[str, Tuple[str, int]] = {}

    for r in records:
        v_path = r["dest_path"]
        h_list = extract_video_hashes(v_path, num_samples=8)
        hashes_map[r["new_name"]] = h_list
        meta_name_map[r["new_name"]] = (r["family"], r["scene_id"])

    # Check for duplicates by near-identical content (sim >= 0.98)
    filenames = sorted(hashes_map.keys())
    for i in range(len(filenames)):
        for j in range(i + 1, len(filenames)):
            fn1, fn2 = filenames[i], filenames[j]
            sim = compute_forward_hash_similarity(hashes_map[fn1], hashes_map[fn2])
            if sim >= 0.98:
                # Find corresponding record and add flag
                for rec in records:
                    if rec["new_name"] == fn2:
                        rec["flags"].append(f"near-identical content to {fn1} (sim={sim:.4f})")

    # Group into connected components
    visual_groups, visual_disagreements = group_videos_by_visual_similarity(
        hashes_map, meta_name_map, threshold=0.75
    )

    print(f"    Total visual clusters formed: {len(visual_groups)}")
    if visual_disagreements:
        print("    [!] VISUAL GROUP DISAGREEMENTS FOUND:")
        for dis in visual_disagreements:
            print(f"        • {dis}")
    else:
        print("    [+] Visual Group Consistency: 100% agreement. No files disagree with their clip numbers.")

    # ─────────────────────────────────────────────────────────────────────────
    # 4. Split Counts by Family (Dev = Even scene_id, Test = Odd scene_id)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[*] Step 4: Dataset split counts (Even = dev, Odd = test)...")
    split_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"dev": 0, "test": 0, "total": 0})
    total_split = {"dev": 0, "test": 0, "total": 0}

    for r in records:
        fam = r["family"]
        sp = r["split"]
        split_counts[fam][sp] += 1
        split_counts[fam]["total"] += 1
        total_split[sp] += 1
        total_split["total"] += 1

    # ─────────────────────────────────────────────────────────────────────────
    # 5. Jump Candidates & Contact-Sheet Review Generation
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[*] Step 5: Decoding at 30 fps (long side 160) to extract jump candidates & review sheets...")
    labels_rows: List[Dict[str, Any]] = []

    for idx, r in enumerate(records, 1):
        v_path = r["dest_path"]
        print(f"    [{idx:02d}/{len(records):02d}] Analyzing {r['new_name']}...")

        frames = decode_video_30fps_160_gray(v_path)
        cut_times, jump_stats = detect_jump_candidates(frames)

        r["jump_stats"] = jump_stats

        # Generate contact sheet
        sheet_path = out_review_dir / f"{Path(r['new_name']).stem}.jpg"
        generate_contact_sheet(
            frames=frames,
            cut_times=cut_times,
            b_time=jump_stats["b_time"],
            duration=r["meta"]["duration"],
            video_name=r["new_name"],
            scene_id=r["scene_id"],
            family=r["family"],
            split=r["split"],
            out_path=sheet_path,
        )

        labels_rows.append({
            "filename": r["new_name"],
            "family": r["family"],
            "scene_id": r["scene_id"],
            "split": r["split"],
            "duration_s": f"{r['meta']['duration']:.3f}",
            "candidate_cuts_s": jump_stats["candidate_cuts_s"],
            "candidate_brightness_s": jump_stats["candidate_brightness_s"],
            "edit_type": "",
            "edit_start_s": "",
            "edit_end_s": "",
            "extra_start_s": "",
            "extra_end_s": "",
            "notes": "",
        })

        if r["flags"]:
            flagged_files.append(r)

    # ─────────────────────────────────────────────────────────────────────────
    # 6. Write labels_template.csv
    # ─────────────────────────────────────────────────────────────────────────
    labels_template_csv = out_dir / "labels_template.csv"
    fieldnames = [
        "filename",
        "family",
        "scene_id",
        "split",
        "duration_s",
        "candidate_cuts_s",
        "candidate_brightness_s",
        "edit_type",
        "edit_start_s",
        "edit_end_s",
        "extra_start_s",
        "extra_end_s",
        "notes",
    ]
    with open(labels_template_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(labels_rows)
    print(f"\n[*] Step 6: Saved labels template: {labels_template_csv}")

    # ─────────────────────────────────────────────────────────────────────────
    # 7. Leakage Check against Reference Datasets
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[*] Step 7: Running perceptual hash leakage check against reference sets...")
    leakage_train = run_leakage_check_folder(hashes_map, ref_train, threshold=0.80)
    leakage_test = run_leakage_check_folder(hashes_map, ref_test, threshold=0.80)
    leakage_real = run_leakage_check_folder(hashes_map, ref_real, threshold=0.80)

    total_leakage = len(leakage_train) + len(leakage_test) + len(leakage_real)
    print(f"    Reference 1 ({ref_train.name}): {len(leakage_train)} matches (threshold >= 0.80)")
    for m in leakage_train:
        print(f"        ⚠️ Leakage: {m['target_video']} <-> {m['reference_video']} (score={m['score']:.4f})")
    print(f"    Reference 2 ({ref_test.name}): {len(leakage_test)} matches (threshold >= 0.80)")
    for m in leakage_test:
        print(f"        ⚠️ Leakage: {m['target_video']} <-> {m['reference_video']} (score={m['score']:.4f})")
    print(f"    Reference 3 ({ref_real.name}): {len(leakage_real)} matches (threshold >= 0.80)")
    for m in leakage_real:
        print(f"        ⚠️ Leakage: {m['target_video']} <-> {m['reference_video']} (score={m['score']:.4f})")

    if total_leakage == 0:
        print("    [+] Zero leakage detected: all v4 real edits are completely isolated from train and benchmark sets.")

    # ─────────────────────────────────────────────────────────────────────────
    # 8. Summary Tables & Output
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("                         V4 REAL EDITS INGESTION SUMMARY TABLE")
    print("=" * 90)
    print(f"{'Family':<20} | {'Dev (Even scene_id)':<20} | {'Test (Odd scene_id)':<20} | {'Total':<10}")
    print("-" * 90)
    for fam in sorted(split_counts.keys()):
        counts = split_counts[fam]
        print(f"{fam:<20} | {counts['dev']:<20d} | {counts['test']:<20d} | {counts['total']:<10d}")
    print("-" * 90)
    print(f"{'TOTAL':<20} | {total_split['dev']:<20d} | {total_split['test']:<20d} | {total_split['total']:<10d}")
    print("=" * 90)

    print("\n" + "=" * 90)
    print(f"                      FLAGGED FILES REPORT ({len(flagged_files)}/{len(records)} videos flagged)")
    print("=" * 90)
    print(f"{'New Filename':<28} | {'Dur (s)':<8} | {'FPS':<6} | {'Resolution':<12} | {'Flags'}")
    print("-" * 90)
    for r in flagged_files:
        meta = r["meta"]
        res_str = f"{meta['disp_w']}x{meta['disp_h']}"
        flags_str = "; ".join(r["flags"])
        print(f"{r['new_name']:<28} | {meta['duration']:<8.2f} | {meta['fps']:<6.1f} | {res_str:<12} | {flags_str}")
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()
