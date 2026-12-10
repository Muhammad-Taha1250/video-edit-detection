import sys
import os
import csv
import json
import time
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

from pipeline.features_v2 import compute_features_from_frames
import cv2

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
OUT_DIR = AI_SERVICE / "training_csvted"

def get_top_cpu_processes():
    try:
        # Run ps to get top 5 non-idle processes by CPU
        res = subprocess.run(
            ["ps", "-A", "-o", "pid,%cpu,comm", "-r"],
            capture_output=True, text=True, check=True
        )
        lines = res.stdout.strip().split("\n")
        top_procs = []
        for l in lines[1:6]:
            parts = l.split(None, 2)
            if len(parts) >= 3:
                top_procs.append({"pid": parts[0], "cpu_pct": parts[1], "comm": parts[2]})
        return top_procs
    except Exception as e:
        return []

def extract_single_video(vinfo):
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
        return n_frames, 0
    feats = compute_features_from_frames(frames, n_workers=1)
    return n_frames, len(feats)

def main():
    with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
        inventory = list(csv.DictReader(f))
    first_20 = inventory[:20]
    total_frames = sum(int(v["frame_count"]) for v in first_20)

    # 1. Capture top CPU processes before benchmark
    top_before = get_top_cpu_processes()

    # 2. Run 5 workers benchmark
    cv2.setNumThreads(1) # restrict each worker to 1 thread to minimize contention
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(extract_single_video, v) for v in first_20]
        results = [f.result() for f in as_completed(futs)]
    t5_workers = time.time() - t0
    fps_5workers = total_frames / t5_workers

    top_during = get_top_cpu_processes()

    summary = {
        "benchmark_videos": 20,
        "total_frames": total_frames,
        "wall_time_5_workers_seconds": round(t5_workers, 2),
        "throughput_5_workers_fps": round(fps_5workers, 2),
        "top_processes_before": top_before,
        "top_processes_during": top_during
    }

    with open(OUT_DIR / "speed_benchmark_5workers_analysis.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== SPEED BENCHMARK RESULTS ===")
    print(f"5 Workers Time: {t5_workers:.2f}s ({fps_5workers:.2f} FPS)")
    print("\nTop 5 processes by CPU during run:")
    for p in top_during:
        print(f"  PID {p['pid']:<6} CPU: {p['cpu_pct']:>5}% | Command: {p['comm']}")

if __name__ == "__main__":
    main()
