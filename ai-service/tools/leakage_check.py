#!/usr/bin/env python3
"""
ai-service/tools/leakage_check.py

Perceptual hash leakage detection between two video folders (A and B).
For every video in B, finds the most similar video in A using 8 normalized
evenly spaced frames (64x64 gray, standardized brightness, DCT pHash),
comparing both forward and time-reversed sequences.
Also checks each folder against itself for near-duplicates.

Usage:
    python ai-service/tools/leakage_check.py <folderA> <folderB> [--out leakage.csv]
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
DERIVED_THRESHOLD = 0.80  # Similarity threshold for LIKELY DERIVED vs UNRELATED


def scan_folder(folder_path: Path) -> List[Path]:
    """Recursively finds all supported video files."""
    videos = []
    for root, _, files in os.walk(folder_path):
        for f in files:
            if f.startswith("."):
                continue
            ext = Path(f).suffix.lower()
            if ext in VIDEO_EXTS:
                videos.append(Path(root) / f)
    return sorted(videos)


def get_video_duration(file_path: Path) -> float:
    """Gets video duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-show_entries", "format=duration:stream=duration",
        "-select_streams", "v:0",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines():
            val = line.strip()
            if val and val != "N/A":
                return float(val)
    except Exception:
        pass

    # Fallback to OpenCV
    try:
        cap = cv2.VideoCapture(str(file_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        if frames > 0 and fps > 0:
            return frames / fps
    except Exception:
        pass
    return 10.0


def get_video_rotation(file_path: Path) -> int:
    """Extracts display rotation degree (0, 90, 180, 270) from video metadata."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream_tags=rotate:stream_side_data=rotation",
        "-of", "default=noprint_wrappers=1",
        str(file_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines():
            if "rotate=" in line:
                val = int(float(line.split("rotate=")[1].strip()))
                return (val % 360 + 360) % 360
            if "rotation=" in line:
                val = int(float(line.split("rotation=")[1].strip()))
                return (val % 360 + 360) % 360
    except Exception:
        pass
    return 0


def fetch_single_frame_ffmpeg(file_path: Path, timestamp: float) -> Optional[np.ndarray]:
    """
    Seeks to timestamp using ffmpeg, autorotates, resizes to 64x64 gray.
    Returns 64x64 uint8 numpy array, or None on failure.
    """
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-ss", f"{timestamp:.3f}",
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
            return np.frombuffer(raw[:64 * 64], dtype=np.uint8).reshape((64, 64))
    except Exception:
        pass
    return None


def fetch_single_frame_cv2(cap: cv2.VideoCapture, frame_idx: int, rot: int) -> Optional[np.ndarray]:
    """Fallback frame reader using cv2.VideoCapture with manual rotation."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret or frame is None:
        return None

    # Apply rotation if needed
    if rot == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rot == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    return cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)


def compute_frame_phash(gray_64x64: np.ndarray) -> np.ndarray:
    """
    Standardizes brightness (subtracts mean, divides by std) and computes
    a 64-bit DCT perceptual hash.
    Returns a 64-element boolean array.
    """
    img = gray_64x64.astype(np.float32)
    m = float(np.mean(img))
    s = float(np.std(img))
    norm = (img - m) / (s if s > 1e-6 else 1.0)

    # 2D Discrete Cosine Transform
    dct = cv2.dct(norm)
    low_freq = dct[:8, :8]

    # Threshold against median to form 64-bit boolean hash
    med = float(np.median(low_freq))
    return (low_freq > med).flatten()


def extract_video_hashes(file_path: Path, num_samples: int = 8) -> List[np.ndarray]:
    """
    Samples num_samples (8) evenly spaced frames from video, applies rotation,
    resizes to 64x64 gray, normalizes brightness, and computes DCT pHash.
    Returns list of 8 boolean hash arrays of length 64.
    """
    duration = get_video_duration(file_path)
    timestamps = [
        round((i / float(num_samples - 1)) * max(0.01, duration - 0.05), 3)
        for i in range(num_samples)
    ]

    def get_hash_at(t: float) -> np.ndarray:
        frame = fetch_single_frame_ffmpeg(file_path, t)
        if frame is not None:
            return compute_frame_phash(frame)
        return np.zeros(64, dtype=bool)

    # Attempt parallel ffmpeg seeks
    with ThreadPoolExecutor(max_workers=min(num_samples, 8)) as ex:
        hashes = list(ex.map(get_hash_at, timestamps))

    # If any frame failed, fallback to sequential cv2 read
    if any(h is None or not np.any(h) for h in hashes):
        rot = get_video_rotation(file_path)
        try:
            cap = cv2.VideoCapture(str(file_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 300
            frame_indices = np.linspace(0, max(0, total_frames - 1), num_samples, dtype=int)
            for i, f_idx in enumerate(frame_indices):
                if hashes[i] is None or not np.any(hashes[i]):
                    f = fetch_single_frame_cv2(cap, f_idx, rot)
                    if f is not None:
                        hashes[i] = compute_frame_phash(f)
                    else:
                        hashes[i] = np.zeros(64, dtype=bool)
            cap.release()
        except Exception:
            pass

    return hashes


def compare_hash_sequences(
    hashes1: List[np.ndarray], hashes2: List[np.ndarray]
) -> Tuple[float, bool]:
    """
    Compares two 8-frame hash sequences forward and time-reversed.
    Returns (similarity_score, is_reversed).
    """
    n = min(len(hashes1), len(hashes2))
    if n == 0:
        return 0.0, False

    # Forward alignment: hashes1[i] vs hashes2[i]
    fwd_sims = [
        1.0 - (float(np.count_nonzero(hashes1[i] != hashes2[i])) / 64.0)
        for i in range(n)
    ]
    sim_fwd = float(np.mean(fwd_sims))

    # Time-reversed alignment: hashes1[i] vs hashes2[n - 1 - i]
    rev_sims = [
        1.0 - (float(np.count_nonzero(hashes1[i] != hashes2[n - 1 - i])) / 64.0)
        for i in range(n)
    ]
    sim_rev = float(np.mean(rev_sims))

    if sim_rev > sim_fwd:
        return round(sim_rev, 4), True
    else:
        return round(sim_fwd, 4), False


def find_near_duplicates_in_folder(
    folder_name: str,
    files: List[Path],
    hashes_map: Dict[Path, List[np.ndarray]],
    root_dir: Path,
    threshold: float = DERIVED_THRESHOLD,
) -> List[Tuple[str, str, float, bool]]:
    """Checks all distinct pairs within a folder for near-duplicates."""
    duplicates = []
    num_files = len(files)
    for i in range(num_files):
        for j in range(i + 1, num_files):
            f1 = files[i]
            f2 = files[j]
            h1 = hashes_map[f1]
            h2 = hashes_map[f2]
            score, is_rev = compare_hash_sequences(h1, h2)
            if score >= threshold:
                rel1 = str(f1.relative_to(root_dir))
                rel2 = str(f2.relative_to(root_dir))
                duplicates.append((rel1, rel2, score, is_rev))
    return sorted(duplicates, key=lambda x: -x[2])


def main():
    parser = argparse.ArgumentParser(
        description="Check for video leakage and near-duplicates between folder A and folder B."
    )
    parser.add_argument("folderA", type=str, help="Reference folder A (e.g. clean_sources)")
    parser.add_argument("folderB", type=str, help="Target folder B (e.g. real_edits_test)")
    parser.add_argument("--out", type=str, default="leakage.csv", help="Output CSV path (default: leakage.csv)")
    args = parser.parse_args()

    dir_a = Path(os.path.expanduser(args.folderA)).resolve()
    dir_b = Path(os.path.expanduser(args.folderB)).resolve()

    if not dir_a.exists():
        print(f"Error: Folder A does not exist: {dir_a}", file=sys.stderr)
        sys.exit(1)
    if not dir_b.exists():
        print(f"Error: Folder B does not exist: {dir_b}", file=sys.stderr)
        sys.exit(1)

    files_a = scan_folder(dir_a)
    files_b = scan_folder(dir_b)

    print("\n========================================================")
    print(f"  PERCEPTUAL HASH LEAKAGE CHECK")
    print(f"  Folder A (Reference) : {dir_a} ({len(files_a)} videos)")
    print(f"  Folder B (Target)    : {dir_b} ({len(files_b)} videos)")
    print(f"  Derived Threshold   : >= {DERIVED_THRESHOLD:.2f}")
    print("========================================================\n")

    if not files_a:
        print("Warning: No videos found in Folder A.", file=sys.stderr)
        sys.exit(0)
    if not files_b:
        print("Warning: No videos found in Folder B.", file=sys.stderr)
        sys.exit(0)

    # 1. Extract hashes for all videos in Folder A
    print(f"[*] Extracting 8-frame perceptual hashes for Folder A ({len(files_a)} videos)...")
    hashes_a: Dict[Path, List[np.ndarray]] = {}
    for i, fa in enumerate(files_a, 1):
        hashes_a[fa] = extract_video_hashes(fa, num_samples=8)
        print(f"    [{i:2d}/{len(files_a):2d}] {fa.name}")

    # 2. Extract hashes for all videos in Folder B
    print(f"\n[*] Extracting 8-frame perceptual hashes for Folder B ({len(files_b)} videos)...")
    hashes_b: Dict[Path, List[np.ndarray]] = {}
    for i, fb in enumerate(files_b, 1):
        hashes_b[fb] = extract_video_hashes(fb, num_samples=8)
        print(f"    [{i:2d}/{len(files_b):2d}] {fb.name}")

    # 3. For every video in B, find best match in A
    print("\n[*] Comparing B against A (forward & time-reversed sequences)...")
    results = []
    likely_derived_count = 0

    for fb in files_b:
        try:
            rel_b = str(fb.relative_to(dir_b))
        except ValueError:
            rel_b = fb.name

        hb = hashes_b[fb]
        best_match_fa = None
        best_score = -1.0
        best_is_rev = False

        for fa in files_a:
            ha = hashes_a[fa]
            score, is_rev = compare_hash_sequences(hb, ha)
            if score > best_score:
                best_score = score
                best_match_fa = fa
                best_is_rev = is_rev

        try:
            best_match_rel_a = str(best_match_fa.relative_to(dir_a)) if best_match_fa else "None"
        except ValueError:
            best_match_rel_a = best_match_fa.name if best_match_fa else "None"

        verdict = "LIKELY DERIVED" if best_score >= DERIVED_THRESHOLD else "UNRELATED"
        if verdict == "LIKELY DERIVED":
            likely_derived_count += 1

        results.append({
            "file_b": rel_b,
            "best_match_a": best_match_rel_a,
            "similarity_score": best_score,
            "is_reversed": best_is_rev,
            "verdict": verdict,
        })

    # 4. Check Folder A against itself for near-duplicates
    print("\n[*] Checking Folder A against itself for near-duplicates...")
    dups_a = find_near_duplicates_in_folder("Folder A", files_a, hashes_a, dir_a, threshold=DERIVED_THRESHOLD)

    # 5. Check Folder B against itself for near-duplicates
    print("[*] Checking Folder B against itself for near-duplicates...")
    dups_b = find_near_duplicates_in_folder("Folder B", files_b, hashes_b, dir_b, threshold=DERIVED_THRESHOLD)

    # Print B vs A Results Table
    print("\n" + "=" * 90)
    print(f"{'Folder B Video':<28} {'Best Match in A':<18} {'Score':<8} {'Reversed?':<10} {'Verdict'}")
    print("=" * 90)
    for r in results:
        rev_str = "YES" if r["is_reversed"] else "NO"
        verdict_str = f"⚠️  {r['verdict']}" if r["verdict"] == "LIKELY DERIVED" else f"✅  {r['verdict']}"
        print(f"{r['file_b']:<28} {r['best_match_a']:<18} {r['similarity_score']:<8.4f} {rev_str:<10} {verdict_str}")
    print("=" * 90)

    print(f"\nLeakage Summary: {likely_derived_count}/{len(results)} videos in B are LIKELY DERIVED from A.")

    # Print Folder A Self-Check
    print("\n--- FOLDER A SELF-CHECK (NEAR-DUPLICATES) ---")
    if dups_a:
        print(f"Found {len(dups_a)} near-duplicate pair(s) in Folder A:")
        for f1, f2, sc, rev in dups_a:
            rev_label = " [Reversed]" if rev else ""
            print(f"  • {f1} <-> {f2} (Similarity: {sc:.4f}){rev_label}")
    else:
        print("  ✅ No near-duplicates detected within Folder A (all videos distinct).")

    # Print Folder B Self-Check
    print("\n--- FOLDER B SELF-CHECK (NEAR-DUPLICATES) ---")
    if dups_b:
        print(f"Found {len(dups_b)} near-duplicate / derivative pair(s) in Folder B:")
        for f1, f2, sc, rev in dups_b:
            rev_label = " [Reversed]" if rev else ""
            print(f"  • {f1} <-> {f2} (Similarity: {sc:.4f}){rev_label}")
    else:
        print("  ✅ No near-duplicates detected within Folder B.")

    # Write leakage.csv
    out_csv = Path(args.out).resolve()
    fieldnames = ["file_b", "best_match_a", "similarity_score", "is_reversed", "verdict"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f"\n✅ Leakage report CSV saved to: {out_csv}\n")


if __name__ == "__main__":
    main()

