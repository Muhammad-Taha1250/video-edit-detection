import sys
import os
import csv
import json
import time
import subprocess
import threading
import re
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

from pipeline.features_v2 import compute_features_from_frames
import cv2

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
OUT_DIR = AI_SERVICE / "training_csvted"

def extract_single_video_features(vinfo: dict):
    rel_path = vinfo["path"]
    full_path = DATA_ROOT / rel_path
    pid = os.getpid()
    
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
        return {"path": rel_path, "frames": n_frames, "features_extracted": 0, "worker_pid": pid}
        
    feats_mat = compute_features_from_frames(frames, n_workers=1)
    return {
        "path": rel_path,
        "frames": n_frames,
        "features_extracted": len(feats_mat),
        "worker_pid": pid
    }

class SystemCPUMonitor(threading.Thread):
    def __init__(self, parent_pid, interval=1.0):
        super().__init__()
        self.parent_pid = parent_pid
        self.interval = interval
        self.stop_event = threading.Event()
        self.samples = []
        self.seen_worker_pids = set()

    def run(self):
        while not self.stop_event.is_set():
            t = time.time()
            sample = {"timestamp": t, "workers": [], "system_cpu": {}}
            try:
                # Query child processes of parent_pid using ps
                cmd = ["ps", "-A", "-o", "pid,ppid,%cpu,rss,comm"]
                p = subprocess.run(cmd, capture_output=True, text=True, check=True)
                lines = p.stdout.strip().split("\n")
                for l in lines[1:]:
                    parts = l.split(None, 4)
                    if len(parts) >= 5:
                        c_pid, c_ppid, cpu_pct, rss, comm = parts
                        if c_ppid == str(self.parent_pid):
                            pid_int = int(c_pid)
                            self.seen_worker_pids.add(pid_int)
                            sample["workers"].append({
                                "pid": pid_int,
                                "cpu_pct": float(cpu_pct),
                                "rss_kb": int(rss),
                                "comm": comm
                            })
                
                # Query overall top CPU metrics
                top_cmd = ["top", "-l", "1", "-n", "0"]
                top_p = subprocess.run(top_cmd, capture_output=True, text=True)
                m = re.search(r"CPU usage:\s+([\d\.]+)%\s+user,\s+([\d\.]+)%\s+sys,\s+([\d\.]+)%\s+idle", top_p.stdout)
                if m:
                    sample["system_cpu"] = {
                        "user_pct": float(m.group(1)),
                        "sys_pct": float(m.group(2)),
                        "idle_pct": float(m.group(3))
                    }
                load_m = re.search(r"Load Avg:\s+([\d\.]+),\s+([\d\.]+),\s+([\d\.]+)", top_p.stdout)
                if load_m:
                    sample["load_avg"] = [float(load_m.group(1)), float(load_m.group(2)), float(load_m.group(3))]

                self.samples.append(sample)
            except Exception as e:
                pass
            time.sleep(self.interval)

    def stop(self):
        self.stop_event.set()

def main():
    with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
        inventory = list(csv.DictReader(f))

    first_20_videos = inventory[:20]
    total_frames = sum(int(v["frame_count"]) for v in first_20_videos)
    parent_pid = os.getpid()

    # Query CPU hardware via sysctl
    hw_ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"]).strip())
    hw_phys = int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"]).strip())
    hw_logic = int(subprocess.check_output(["sysctl", "-n", "hw.logicalcpu"]).strip())

    print(f"Parent process PID: {parent_pid}")
    print(f"Hardware CPU: {hw_phys} physical cores, {hw_logic} logical cores ({hw_ncpu} total vCPUs)")
    print(f"Starting 5-worker ProcessPoolExecutor benchmark on 20 videos ({total_frames} frames)...")

    monitor = SystemCPUMonitor(parent_pid, interval=1.0)
    monitor.start()

    t0 = time.time()
    worker_pids_reported = set()
    results = []

    with ProcessPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(extract_single_video_features, v): v for v in first_20_videos}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            worker_pids_reported.add(res["worker_pid"])

    wall_time = time.time() - t0
    monitor.stop()
    monitor.join()

    # Aggregate worker and CPU stats
    user_cpus = [s["system_cpu"]["user_pct"] for s in monitor.samples if "user_pct" in s.get("system_cpu", {})]
    sys_cpus = [s["system_cpu"]["sys_pct"] for s in monitor.samples if "sys_pct" in s.get("system_cpu", {})]
    idle_cpus = [s["system_cpu"]["idle_pct"] for s in monitor.samples if "idle_pct" in s.get("system_cpu", {})]
    
    fps = total_frames / wall_time if wall_time > 0 else 0.0

    summary = {
        "parent_pid": parent_pid,
        "worker_pids_reported_from_tasks": sorted(list(worker_pids_reported)),
        "worker_pids_detected_by_ps": sorted(list(monitor.seen_worker_pids)),
        "is_separate_processes": len(worker_pids_reported) > 1 and parent_pid not in worker_pids_reported,
        "physical_cores": hw_phys,
        "logical_cores": hw_logic,
        "num_videos": len(first_20_videos),
        "total_frames": total_frames,
        "wall_time_seconds": round(wall_time, 2),
        "wall_time_minutes": round(wall_time / 60.0, 2),
        "throughput_fps": round(fps, 2),
        "mean_system_user_cpu_pct": round(float(np.mean(user_cpus)), 2) if user_cpus else 0.0,
        "peak_system_user_cpu_pct": round(float(np.max(user_cpus)), 2) if user_cpus else 0.0,
        "mean_system_idle_cpu_pct": round(float(np.mean(idle_cpus)), 2) if idle_cpus else 0.0,
        "samples_count": len(monitor.samples)
    }

    with open(OUT_DIR / "process_benchmark_20_videos.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ PROCESS BENCHMARK SUMMARY ================")
    print(f"Parent PID: {parent_pid}")
    print(f"Worker PIDs: {summary['worker_pids_reported_from_tasks']}")
    print(f"Separate OS Processes Confirmed: {summary['is_separate_processes']}")
    print(f"Physical Cores: {hw_phys}, Logical Cores: {hw_logic}")
    print(f"Total Wall Time: {wall_time:.2f}s ({wall_time/60.0:.2f} min)")
    print(f"Throughput: {fps:.2f} FPS")
    print(f"System CPU Usage (User): mean={summary['mean_system_user_cpu_pct']}%, peak={summary['peak_system_user_cpu_pct']}%")
    print(f"System CPU Usage (Idle): mean={summary['mean_system_idle_cpu_pct']}%")

if __name__ == "__main__":
    main()
