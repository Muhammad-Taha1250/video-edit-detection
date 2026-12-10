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

def extract_single_video_threads1(vinfo: dict):
    # Explicitly restrict OpenCV to 1 thread per process
    cv2.setNumThreads(1)
    
    rel_path = vinfo["path"]
    full_path = DATA_ROOT / rel_path
    
    cap = cv2.VideoCapture(str(full_path))
    frames = []
    while True:
        ok, raw = cap.read()
        if not ok or raw is None:
            break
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
    total_frames = sum(int(v["frame_count"]) for v in first_20_videos)
    
    print(f"Benchmarking FIRST 20 videos ({total_frames} frames) with 5 workers and cv2.setNumThreads(1)...")
    
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(extract_single_video_threads1, v): v for v in first_20_videos}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            
    wall_time = time.time() - t0
    measured_fps = total_frames / wall_time if wall_time > 0 else 0.0
    
    report = {
        "benchmark": "cv2_setNumThreads_1",
        "videos_count": len(first_20_videos),
        "total_frames": total_frames,
        "measured_wall_time_seconds": round(wall_time, 2),
        "measured_throughput_fps": round(measured_fps, 2)
    }
    
    with open(OUT_DIR / "benchmark_threads1_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        
    print("\n==================== BENCHMARK WITH cv2.setNumThreads(1) ====================")
    print(f"Evaluated Videos:           {len(first_20_videos)} videos")
    print(f"Frames Processed:           {total_frames} frames")
    print(f"Measured Wall Time:         {wall_time:.2f} seconds ({wall_time/60.0:.2f} minutes) [MEASURED]")
    print(f"Measured Throughput:        {measured_fps:.2f} FPS across 5 workers [MEASURED]")

if __name__ == "__main__":
    main()
