import sys
import csv
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import cv2

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

from pipeline.features_v2 import compute_features_from_frames

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
OUT_DIR = AI_SERVICE / "training_csvted"

def extract_single_video_features(vinfo: dict):
    rel_path = vinfo["path"]
    full_path = DATA_ROOT / rel_path
    
    cap = cv2.VideoCapture(str(full_path))
    frames = []
    while True:
        ok, raw = cap.read()
        if not ok or raw is None:
            break
        # Standardized 320 max side scaling
        h, w = raw.shape[:2]
        scale = 320.0 / max(h, w)
        nw = int(round(w * scale / 2) * 2)
        nh = int(round(h * scale / 2) * 2)
        resized = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA)
        frames.append(resized)
    cap.release()
    
    n_frames = len(frames)
    if n_frames < 2:
        return {"path": rel_path, "frames": n_frames, "features_extracted": 0}
        
    feats_mat = compute_features_from_frames(frames, n_workers=1)
    return {
        "path": rel_path,
        "frames": n_frames,
        "features_extracted": len(feats_mat)
    }

def main():
    with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
        inventory = list(csv.DictReader(f))

    first_20_videos = inventory[:20]
    remaining_videos = inventory[20:]
    
    total_frames_first_20 = sum(int(v["frame_count"]) for v in first_20_videos)
    total_frames_remaining = sum(int(v["frame_count"]) for v in remaining_videos)
    total_frames_all = sum(int(v["frame_count"]) for v in inventory)
    
    print(f"Dataset total videos: {len(inventory)} ({total_frames_all} frames)")
    print(f"Benchmarking FIRST 20 videos ({total_frames_first_20} frames) with 5 workers...")
    
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(extract_single_video_features, v): v for v in first_20_videos}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            
    wall_time = time.time() - t0
    measured_fps = total_frames_first_20 / wall_time if wall_time > 0 else 0.0
    
    # Time estimate for the remaining 591 videos (196,449 frames)
    est_sec_remaining = total_frames_remaining / measured_fps if measured_fps > 0 else 0.0
    est_sec_all = total_frames_all / measured_fps if measured_fps > 0 else 0.0
    
    report = {
        "benchmark_videos_count": len(first_20_videos),
        "total_frames_first_20": total_frames_first_20,
        "measured_wall_time_seconds": round(wall_time, 2),
        "measured_wall_time_minutes": round(wall_time / 60.0, 2),
        "measured_throughput_fps": round(measured_fps, 2),
        "remaining_videos_count": len(remaining_videos),
        "total_frames_remaining": total_frames_remaining,
        "estimated_time_remaining_seconds": round(est_sec_remaining, 2),
        "estimated_time_remaining_minutes": round(est_sec_remaining / 60.0, 2),
        "estimated_time_all_611_videos_minutes": round(est_sec_all / 60.0, 2)
    }
    
    with open(OUT_DIR / "benchmark_first_20_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        
    print("\n==================== 5-WORKER EXTRACTION BENCHMARK RESULTS ====================")
    print(f"Evaluated Videos:           {len(first_20_videos)} videos")
    print(f"Frames Processed:           {total_frames_first_20} frames")
    print(f"Measured Wall Time:         {wall_time:.2f} seconds ({wall_time/60.0:.2f} minutes) [MEASURED]")
    print(f"Measured Throughput:        {measured_fps:.2f} FPS across 5 workers [MEASURED]")
    print(f"\nRemaining Videos:           {len(remaining_videos)} videos ({total_frames_remaining} frames)")
    print(f"Estimated Time Remaining:   {est_sec_remaining:.1f}s ({est_sec_remaining/60.0:.2f} minutes) [ESTIMATE]")
    print(f"Estimated Time for All 611: {est_sec_all:.1f}s ({est_sec_all/60.0:.2f} minutes) [ESTIMATE]")

if __name__ == "__main__":
    main()
