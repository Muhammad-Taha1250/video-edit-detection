#!/usr/bin/env python3
"""
extract_partner_cache.py - Cache features for partner real edits (V4 and real_edits_test).
"""

import os
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import decode_video_ffmpeg
from pipeline.features_v2 import compute_features_from_frames

CACHE_PARTNER_DIR = AI_SERVICE_DIR / "cache_partner"
CACHE_PARTNER_DIR.mkdir(parents=True, exist_ok=True)

def process_single_video(vpath_str: str) -> str:
    vpath = Path(vpath_str)
    stem = vpath.stem
    out_file = CACHE_PARTNER_DIR / f"{stem}.npz"
    if out_file.exists():
        return f"[EXISTS] {stem}"

    t0 = time.time()
    try:
        frames, fps, total, dur, _ = decode_video_ffmpeg(vpath)
        if len(frames) < 2:
            return f"[FAILED - short] {stem}"
        feats = compute_features_from_frames(frames, n_workers=1)
        np.savez_compressed(out_file, features_27=feats, fps=fps, duration=dur, total_frames=len(frames))
        return f"[DONE] {stem} ({feats.shape}) in {time.time()-t0:.2f}s"
    except Exception as e:
        return f"[ERROR] {stem}: {e}"

def main():
    v4_dir = Path("~/fyp_data/v4_real_edits/videos").expanduser()
    test_dir = Path("~/fyp_data/real_edits_test").expanduser()

    all_vids = []
    if v4_dir.exists():
        all_vids.extend(list(v4_dir.glob("*.mp4")) + list(v4_dir.glob("*.mov")))
    if test_dir.exists():
        all_vids.extend(list(test_dir.glob("*.mp4")) + list(test_dir.glob("*.mov")))

    # Deduplicate by stem
    unique_vids = {}
    for v in all_vids:
        if v.stem not in unique_vids:
            unique_vids[v.stem] = str(v)

    print(f"Total partner real videos to extract: {len(unique_vids)}")
    t_start = time.time()
    
    with ProcessPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(process_single_video, p): p for p in unique_vids.values()}
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            print(f"[{i}/{len(unique_vids)}] {res}")

    print(f"\nAll partner videos cached in {time.time()-t_start:.2f}s to {CACHE_PARTNER_DIR}")

if __name__ == "__main__":
    main()
