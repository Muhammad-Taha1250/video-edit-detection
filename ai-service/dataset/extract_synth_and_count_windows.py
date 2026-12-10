#!/usr/bin/env python3
"""
extract_synth_and_count_windows.py - Extracts features for synthetic videos
and measures the EXACT ACTUAL window counts per class and per CRF from disk.
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from pipeline.features_v2 import compute_features_from_frames

from concurrent.futures import ProcessPoolExecutor

SYNTH_LABELS = AI_SERVICE_DIR / "dataset" / "labels_htvd_synth.csv"
HTVD_SAMPLE = AI_SERVICE_DIR / "dataset" / "htvd_sample_200.csv"
CACHE_SYNTH = AI_SERVICE_DIR / "cache_htvd_synth"
CACHE_HTVD = AI_SERVICE_DIR / "cache_htvd"
MANIFEST_OUT = AI_SERVICE_DIR / "dataset" / "actual_window_manifest.csv"

def _process_single_synth(row_dict):
    p = Path(row_dict["path"])
    cache_f = CACHE_SYNTH / f"{p.stem}.npz"
    if not cache_f.exists():
        cap = cv2.VideoCapture(str(p))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret: break
            frames.append(cv2.resize(frame, (160, 90)))
        cap.release()
        if len(frames) >= 2:
            feat = compute_features_from_frames(frames)
            np.savez_compressed(cache_f, features_27=feat, fps=30.0, total_frames=len(frames))
    return p.stem

def extract_synthetic_features():
    df_synth = pd.read_csv(SYNTH_LABELS)
    rows = [r.to_dict() for _, r in df_synth.iterrows()]
    print(f"Extracting features for {len(rows)} synthetic videos with 8 workers...")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as executor:
        list(executor.map(_process_single_synth, rows))
    print(f"Extraction complete in {time.time() - t0:.1f} s")


def measure_actual_windows():
    df_synth = pd.read_csv(SYNTH_LABELS)
    df_htvd = pd.read_csv(HTVD_SAMPLE)

    window_records = []

    # 1. Process 200 HTVD videos
    for idx, row in df_htvd.iterrows():
        p = Path(row["path"])
        cache_f = CACHE_HTVD / f"{p.stem}.npz"
        if not cache_f.exists():
            continue
        data = np.load(cache_f)
        feat = data["features_27"]
        total_pairs = len(feat)
        gt_type = row["tamper_type"]
        gt_s = int(row["gt_start_frame"])
        gt_e = int(row["gt_end_frame"])
        crf = int(row["crf"])
        scene = str(row["scene_id"])

        # Sliding window T=32, S=8
        for w_start in range(0, total_pairs - 32 + 1, 8):
            w_end = w_start + 32
            # Label assignment
            is_tamper = False
            w_class = "authentic"
            if gt_type != "authentic" and gt_s >= 0:
                # Check overlap with [gt_s - 2, gt_e + 2]
                overlap_s = max(w_start, gt_s - 2)
                overlap_e = min(w_end, gt_e + 2)
                if overlap_s < overlap_e:
                    w_class = gt_type

            window_records.append({
                "source": "htvd",
                "scene_id": scene,
                "crf": crf,
                "window_class": w_class,
            })

    # 2. Process 135 Synthetic videos
    for idx, row in df_synth.iterrows():
        p = Path(row["path"])
        cache_f = CACHE_SYNTH / f"{p.stem}.npz"
        if not cache_f.exists():
            continue
        data = np.load(cache_f)
        feat = data["features_27"]
        total_pairs = len(feat)
        gt_type = row["edit_type"]
        gt_sub = row["subtype"]
        gt_s = int(row["start_frame"])
        gt_e = int(row["end_frame"])
        crf = int(row["crf"])
        scene = str(row["source_id"])

        for w_start in range(0, total_pairs - 32 + 1, 8):
            w_end = w_start + 32
            w_class = "authentic"
            if gt_type != "authentic" and gt_s >= 0:
                overlap_s = max(w_start, gt_s - 2)
                overlap_e = min(w_end, gt_e + 2)
                if overlap_s < overlap_e:
                    w_class = gt_sub

            window_records.append({
                "source": "synthetic",
                "scene_id": scene,
                "crf": crf,
                "window_class": w_class,
            })

    df_windows = pd.DataFrame(window_records)
    df_windows.to_csv(MANIFEST_OUT, index=False)
    print(f"\nTotal Actual Windows Counted: {len(df_windows)}")
    
    print("\n=== ACTUAL WINDOW COUNTS PER CLASS PER CRF (MEASURED FROM DISK) ===")
    ct = pd.crosstab(df_windows["window_class"], df_windows["crf"], margins=True)
    print(ct)

    print("\nBy Source (HTVD vs Synthetic):")
    print(pd.crosstab(df_windows["window_class"], df_windows["source"], margins=True))


if __name__ == "__main__":
    extract_synthetic_features()
    measure_actual_windows()
