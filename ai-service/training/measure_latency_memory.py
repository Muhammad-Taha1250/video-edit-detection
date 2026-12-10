#!/usr/bin/env python3
"""
measure_latency_memory.py
Measures processing time and peak memory for:
1. 200-frame 640x360 video
2. 10 s 1080p (1920x1080 @ 30 fps = 300 frames) video
"""

import time, os, sys, subprocess, tracemalloc
from pathlib import Path
import numpy as np

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.standalone_predict import predict_video

def create_synthetic_test_video(path: Path, width: int, height: int, n_frames: int, fps: int = 30):
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"testsrc=size={width}x{height}:rate={fps}",
        "-vframes", str(n_frames),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-loglevel", "error",
        str(path)
    ]
    subprocess.run(cmd, check=True)

def benchmark(video_path: Path, desc: str):
    print(f"\n--- Benchmarking: {desc} ({video_path.name}) ---")
    tracemalloc.start()
    t0 = time.perf_counter()
    
    res = predict_video(video_path)
    
    t_elapsed = time.perf_counter() - t0
    cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    peak_mb = peak_mem / (1024 * 1024)
    print(f"  Result:        Verdict={res['verdict']}, Class={res['edit_type']}, Candidates={res['candidates_evaluated']}")
    print(f"  Execution Time: {t_elapsed:.3f} s ({t_elapsed*1000:.1f} ms)")
    print(f"  Peak Memory:    {peak_mb:.2f} MB")
    return t_elapsed, peak_mb

def main():
    tmp_dir = AI_SERVICE_DIR / "dataset" / "benchmark_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    
    v200 = tmp_dir / "test_200frames_360p.mp4"
    v1080p = tmp_dir / "test_10s_1080p.mp4"
    
    print("Generating benchmark test clips...")
    create_synthetic_test_video(v200, 640, 360, 200, 30)
    create_synthetic_test_video(v1080p, 1920, 1080, 300, 30)
    
    t1, m1 = benchmark(v200, "200-Frame 640x360 Video (~6.7 s)")
    t2, m2 = benchmark(v1080p, "10-Second 1080p Video (1920x1080 @ 30 fps, 300 frames)")
    
    if v200.exists(): v200.unlink()
    if v1080p.exists(): v1080p.unlink()
    
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"200-Frame 360p:  {t1:.2f} s | Peak RAM: {m1:.1f} MB")
    print(f"10 s 1080p:      {t2:.2f} s | Peak RAM: {m2:.1f} MB")

if __name__ == "__main__":
    main()
