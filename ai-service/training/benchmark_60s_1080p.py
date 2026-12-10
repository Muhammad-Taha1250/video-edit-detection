#!/usr/bin/env python3
"""
benchmark_60s_1080p.py
Item E3: Generates a 60 s 1080p (1920x1080 @ 30 fps = 1,800 frames) test video,
runs streaming analyze_video(vpath, threshold_mode='balanced') in a clean subprocess
and measures wall-clock latency + true peak RSS memory (must be < 400 MB).
Also verifies that Flask /analyze rejects a 61 s video with HTTP 400.
"""

from __future__ import annotations
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
TMP_DIR = AI_SERVICE_DIR / "dataset" / "benchmark_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = AI_SERVICE_DIR / "models" / "v5_htvd" / "report" / "benchmark_60s_1080p.json"


def make_1080p_video(path: Path, duration_sec: int, fps: int = 30):
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"testsrc2=size=1920x1080:rate={fps}:duration={duration_sec}",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
        "-pix_fmt", "yuv420p", "-loglevel", "error",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def main():
    v60 = TMP_DIR / "bench_60s_1080p.mp4"
    v61 = TMP_DIR / "bench_61s_over_cap.mp4"

    print("Generating 60 s 1080p (1920x1080 @ 30fps) benchmark video...")
    t_gen = time.time()
    make_1080p_video(v60, 60, 30)
    print(f"Generated {v60.name} ({v60.stat().st_size / (1024*1024):.2f} MB) in {time.time() - t_gen:.1f}s.")

    # Run inference in a fresh isolated Python process so ru_maxrss measures true process peak RAM
    worker_code = f"""
import json, os, resource, sys, time
os.environ['MODEL_SET'] = 'v5_twostage'
os.environ['THRESHOLD_MODE'] = 'balanced'
sys.path.insert(0, '{AI_SERVICE_DIR}')
from service.inference import analyze_video

t0 = time.perf_counter()
res = analyze_video('{v60}', threshold_mode='balanced')
dt = time.perf_counter() - t0
ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
# macOS returns bytes, Linux returns kilobytes
peak_mb = ru / (1024.0 * 1024.0) if sys.platform == 'darwin' else ru / 1024.0
out = {{
    'elapsed_sec': round(dt, 2),
    'peak_rss_mb': round(peak_mb, 2),
    'verdict': res['verdict'],
    'edit_type': res['edit_type'],
    'reliability': res.get('reliability'),
    'threshold_mode': res.get('threshold_mode'),
    'duration': res['duration'],
    'total_frames': res['total_frames'],
    'candidates_evaluated': res['candidates_evaluated'],
    'torch_loaded': ('torch' in sys.modules),
}}
print('BENCH_JSON:' + json.dumps(out))
"""
    print("Running streaming inference in isolated subprocess to measure peak RSS...")
    proc = subprocess.run(
        [str(AI_SERVICE_DIR / "venv" / "bin" / "python"), "-c", worker_code],
        capture_output=True,
        text=True,
        check=True,
    )
    bench_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("BENCH_JSON:")][-1]
    bench = json.loads(bench_line.split("BENCH_JSON:", 1)[1])
    print("60 s 1080p Benchmark Result:", json.dumps(bench, indent=2))

    # Verify 60 s cap rejection in Flask /analyze
    print("Generating 61 s video to verify 60 s upload cap rejection (HTTP 400)...")
    make_1080p_video(v61, 61, 30)
    sys.path.insert(0, str(AI_SERVICE_DIR))
    os.environ["MODEL_SET"] = "v5_twostage"
    os.environ["MAX_DURATION_SEC"] = "60"
    from service.app import app

    client = app.test_client()
    h_resp = client.get("/health")
    health_json = h_resp.get_json()
    cap_resp = client.post("/analyze", json={"video_path": str(v61)})
    cap_json = cap_resp.get_json()
    print(f"/health ({h_resp.status_code}): {health_json}")
    print(f"/analyze 61s cap check ({cap_resp.status_code}): {cap_json}")
    assert cap_resp.status_code == 400, f"Expected 400 for 61s video, got {cap_resp.status_code}"

    # Clean up temporary mp4 files
    if v60.exists():
        v60.unlink()
    if v61.exists():
        v61.unlink()

    out = {
        "benchmark_60s_1080p": bench,
        "health_endpoint": health_json,
        "cap_61s_status_code": cap_resp.status_code,
        "cap_61s_response": cap_json,
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved benchmark report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
