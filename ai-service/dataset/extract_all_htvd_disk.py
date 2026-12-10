#!/usr/bin/env python3
"""
extract_all_htvd_disk.py - Parallel extraction of HTVD disk videos
prioritizing tampered classes (deletion, insertion, duplication) first, then authentic.
Uses compute_features_from_frames(frames, n_workers=1) across 8 worker processes.
"""

import os
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import cv2

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from pipeline.features_v2 import compute_features_from_frames

MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"
CACHE_HTVD = AI_SERVICE_DIR / "cache_htvd"
CACHE_HTVD.mkdir(parents=True, exist_ok=True)

def process_single_htvd(row_dict):
    vpath = row_dict["path"]
    vstem = Path(vpath).stem
    cache_path = CACHE_HTVD / f"{vstem}.npz"
    if cache_path.exists():
        return True, 0.0

    t0 = time.time()
    try:
        cap = cv2.VideoCapture(vpath)
        frames = []
        max_fr = int(row_dict["total_frames"]) if row_dict["total_frames"] > 0 else 200
        while len(frames) < max_fr:
            ret, frame = cap.read()
            if not ret: break
            frames.append(cv2.resize(frame, (160, 90)))
        cap.release()

        if len(frames) >= 2:
            feat = compute_features_from_frames(frames, n_workers=1)
            np.savez_compressed(
                cache_path,
                features=feat,
                edit_type=row_dict["edit_type"],
                domain=row_dict["domain"],
                fold=row_dict["fold"],
                crf=row_dict["crf"],
                source_id=row_dict["source_id"]
            )
            dt = time.time() - t0
            return True, dt
    except Exception as e:
        return False, 0.0
    return False, 0.0

def main():
    df = pd.read_csv(MANIFEST_PATH)
    htvd_disk = df[df["domain"] == "htvd_disk"].copy()
    
    # Prioritize tampered edits: deletion, insertion, duplication first, then authentic
    priority_map = {"deletion": 0, "insertion": 1, "duplication": 2, "authentic": 3}
    htvd_disk["priority"] = htvd_disk["edit_type"].map(priority_map)
    htvd_disk = htvd_disk.sort_values(by=["priority", "edit_type"]).reset_index(drop=True)

    pending = []
    for _, r in htvd_disk.iterrows():
        p = Path(r["path"])
        cf = CACHE_HTVD / f"{p.stem}.npz"
        if not cf.exists():
            pending.append(r.to_dict())

    print(f"Total HTVD disk videos: {len(htvd_disk)} | Already cached: {len(htvd_disk) - len(pending)} | Pending: {len(pending)}")
    pending_df = pd.DataFrame(pending)
    print("\nPending by edit_type:")
    print(pending_df["edit_type"].value_counts())

    if not pending:
        print("All HTVD disk videos are already extracted!")
        return

    t0 = time.time()
    completed = 0
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_single_htvd, row): row for row in pending}
        for fut in as_completed(futures):
            ok, dt = fut.result()
            if ok:
                completed += 1
                if completed % 50 == 0 or completed == len(pending):
                    elapsed = time.time() - t0
                    rate = completed / elapsed
                    remaining = (len(pending) - completed) / rate if rate > 0 else 0
                    print(f"Progress: {completed}/{len(pending)} ({completed/len(pending)*100:.1f}%) in {elapsed:.1f}s | Rate: {rate:.1f} vid/s | ETA: {remaining:.1f}s")

    total_time = time.time() - t0
    print(f"HTVD disk extraction completed in {total_time:.1f} s ({completed} videos).")

if __name__ == "__main__":
    main()
