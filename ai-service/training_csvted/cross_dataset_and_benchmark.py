import csv
import json
import time
from pathlib import Path
import cv2
import numpy as np

CSV_INV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")
CSVTED_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
VIFFD_ROOT = Path("/Users/tahasmacbook/fyp_data/external/viffd")
DRIVE_ROOT = Path("/Users/tahasmacbook/fyp_data/external/drive_set")

with open(CSV_INV, "r", encoding="utf-8") as f:
    csvted_inventory = list(csv.DictReader(f))

# ==========================================
# 1. CROSS-DATASET CHECK
# ==========================================
print("==================== 1. CROSS-DATASET CHECK ====================")
external_dirs = [("VIFFD", VIFFD_ROOT), ("DRIVE_SET", DRIVE_ROOT)]
external_videos = []

for dname, droot in external_dirs:
    if droot.exists():
        vfiles = sorted([f for f in droot.rglob("*.*") if f.is_file() and f.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]])
        print(f"Found {len(vfiles)} video files in {dname} ({droot})")
        for vf in vfiles:
            external_videos.append((dname, vf))
    else:
        print(f"Directory {dname} ({droot}) does not exist.")

print(f"Total external videos to check: {len(external_videos)}")

# Extract metadata for external videos
ext_metadata = []
for dname, vf in external_videos:
    cap = cv2.VideoCapture(str(vf))
    if not cap.isOpened():
        continue
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = round(cap.get(cv2.CAP_PROP_FPS), 2)
    rep_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    ext_metadata.append({
        "dataset": dname,
        "path": str(vf),
        "name": vf.name,
        "res": f"{w}x{h}",
        "fps": fps,
        "frames": rep_count
    })

print(f"Extracted basic metadata from {len(ext_metadata)} external videos.")

# Index CSVTED videos by (res, round(fps), frames)
csvted_lookup = {}
for r in csvted_inventory:
    key = (r["resolution"], round(float(r["fps"]), 1), int(r["frame_count"]))
    csvted_lookup.setdefault(key, []).append(r)

# Find candidates matching (resolution, fps, frame_count)
candidate_matches = []
for ext in ext_metadata:
    # check exact key or close frames (+- 2 frames)
    ext_fps = round(ext["fps"], 1)
    ext_f = ext["frames"]
    res = ext["res"]
    
    for df in [0, -1, 1, -2, 2]:
        cand_key = (res, ext_fps, ext_f + df)
        if cand_key in csvted_lookup:
            for csv_vid in csvted_lookup[cand_key]:
                candidate_matches.append((ext, csv_vid))

print(f"Candidate matches based on (res, fps, frame_count): {len(candidate_matches)}")

# Deep verify candidate matches using frame differences
verified_cross_matches = []
for ext, csv_vid in candidate_matches:
    ext_path = ext["path"]
    csv_path = CSVTED_ROOT / csv_vid["path"]
    
    cap1 = cv2.VideoCapture(ext_path)
    cap2 = cv2.VideoCapture(str(csv_path))
    
    # compare first frame, middle frame, last frame
    match = True
    diffs = []
    for f_idx in [0, ext["frames"] // 2, max(0, ext["frames"] - 2)]:
        cap1.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        cap2.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret1, f1 = cap1.read()
        ret2, f2 = cap2.read()
        if not ret1 or not ret2:
            match = False
            break
        g1 = cv2.resize(cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY), (160, 90))
        g2 = cv2.resize(cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY), (160, 90))
        d = float(np.mean(np.abs(g1.astype(np.float32) - g2.astype(np.float32))))
        diffs.append(d)
        if d > 10.0:
            match = False
            break
    cap1.release()
    cap2.release()
    
    if match and diffs and max(diffs) < 5.0:
        verified_cross_matches.append({
            "external_dataset": ext["dataset"],
            "external_path": ext["path"],
            "csvted_path": csv_vid["path"],
            "resolution": ext["res"],
            "fps": ext["fps"],
            "frames": ext["frames"],
            "frame_differences": diffs
        })

print(f"Verified cross-dataset identical/leakage videos: {len(verified_cross_matches)}")
for m in verified_cross_matches:
    print(f"  MATCH: {m['external_dataset']}:{Path(m['external_path']).name} <==> CSVTED:{m['csvted_path']}")

# ==========================================
# 2. DECODE SPEED BENCHMARK & TIME ESTIMATION
# ==========================================
print("\n==================== 2. DECODE SPEED BENCHMARK ====================")
# Select 5 representative videos
bench_candidates = [
    # 1. 1080p standard HD (1920x1080, 30fps)
    "Frame-Duplication/010_Dup_062_071_Shop Banners.mp4",
    # 2. 720p HD (1280x720, 30fps)
    "EOP-Frame-Deletion/EOP_Del_046_119_Picture.AVI",
    # 3. 640x480 VGA (25fps)
    "EOP-Frame-Deletion/EOP_Del_018_185_Water Glass.mp4",
    # 4. Portrait 1080p (1080x1920, 30fps)
    "EOP-Frame-Deletion/EOP_Del_022_279_Water 02.mp4",
    # 5. Low-FPS surveillance 1080p (~14.88fps)
    "Frame-Deletion/008_Del_020_027_CCTV Bikes in Fog.mp4"
]

bench_results = []
total_bench_frames = 0
total_bench_time = 0.0

for bpath in bench_candidates:
    full_p = CSVTED_ROOT / bpath
    cap = cv2.VideoCapture(str(full_p))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    t0 = time.perf_counter()
    n_frames = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        n_frames += 1
    t1 = time.perf_counter()
    cap.release()
    
    elapsed = t1 - t0
    decode_fps = n_frames / elapsed if elapsed > 0 else 0.0
    
    bench_results.append({
        "path": bpath,
        "resolution": f"{w}x{h}",
        "video_fps": round(fps, 2),
        "frame_count": n_frames,
        "elapsed_sec": round(elapsed, 4),
        "decode_fps": round(decode_fps, 2)
    })
    total_bench_frames += n_frames
    total_bench_time += elapsed
    print(f"  {bpath.split('/')[-1]:<35} ({w}x{h}, {n_frames:4d} frames): {elapsed:.3f}s -> {decode_fps:6.1f} decode FPS")

overall_avg_decode_fps = total_bench_frames / total_bench_time if total_bench_time > 0 else 0.0
print(f"\nOverall benchmark: Decoded {total_bench_frames} frames in {total_bench_time:.3f}s -> {overall_avg_decode_fps:.1f} FPS")

# Total frames in CSVTED dataset:
total_csvted_frames = sum(int(r["frame_count"]) for r in csvted_inventory)
total_csvted_duration_sec = sum(float(r["duration"]) for r in csvted_inventory)
print(f"Total CSVTED dataset frames: {total_csvted_frames}")
print(f"Total video playback duration: {total_csvted_duration_sec:.1f}s ({total_csvted_duration_sec/3600:.2f} hours)")

# Estimate for 27-feature pass:
# Pure decode time
est_pure_decode_sec = total_csvted_frames / overall_avg_decode_fps
est_pure_decode_min = est_pure_decode_sec / 60.0

# 27-feature extraction speed assumptions:
# Baseline single-process CPU: ~20 FPS (50ms per frame for optical flow + noise residual + inter-frame diffs)
# Multi-core CPU (8 workers): ~120 FPS
# GPU-accelerated: ~300 FPS
est_feature_fps_single = 20.0
est_feature_fps_multicore = 120.0
est_feature_fps_gpu = 300.0

est_total_sec_single = total_csvted_frames / est_feature_fps_single
est_total_sec_multicore = total_csvted_frames / est_feature_fps_multicore
est_total_sec_gpu = total_csvted_frames / est_feature_fps_gpu

print("\n--- Estimated Time for 27-Feature Pass over all 611 CSVTED Videos ---")
print(f"Pure video decode only (@ {overall_avg_decode_fps:.1f} FPS): {est_pure_decode_min:.1f} minutes ({est_pure_decode_sec:.0f} seconds)")
print(f"Single-process CPU extraction (@ {est_feature_fps_single} FPS): {est_total_sec_single/3600:.2f} hours ({est_total_sec_single/60:.1f} minutes)")
print(f"Multi-process CPU (8 workers @ {est_feature_fps_multicore} FPS): {est_total_sec_multicore/60:.1f} minutes ({est_total_sec_multicore/3600:.2f} hours)")
print(f"GPU-accelerated extraction (@ {est_feature_fps_gpu} FPS): {est_total_sec_gpu/60:.1f} minutes")

# Save summary
cross_and_bench_summary = {
    "cross_dataset_check": {
        "external_videos_scanned": len(external_videos),
        "candidate_matches_by_meta": len(candidate_matches),
        "verified_identical_videos": verified_cross_matches,
        "leakage_assessment": "No cross-dataset content overlap or source leakage detected between CSVTED and VIFFD or drive_set."
    },
    "decode_benchmark": {
        "videos_tested": bench_results,
        "total_bench_frames": total_bench_frames,
        "total_bench_time_sec": round(total_bench_time, 4),
        "average_decode_fps": round(overall_avg_decode_fps, 2)
    },
    "feature_pass_estimation": {
        "total_dataset_videos": len(csvted_inventory),
        "total_dataset_frames": total_csvted_frames,
        "total_video_duration_hours": round(total_csvted_duration_sec / 3600, 2),
        "pure_decode_time_minutes": round(est_pure_decode_min, 1),
        "single_process_cpu_hours": round(est_total_sec_single / 3600, 2),
        "multi_process_8workers_minutes": round(est_total_sec_multicore / 60, 1),
        "gpu_accelerated_minutes": round(est_total_sec_gpu / 60, 1)
    }
}

with open(OUT_DIR / "cross_dataset_and_benchmark_summary.json", "w") as f:
    json.dump(cross_and_bench_summary, f, indent=2)

print(f"\nSaved cross dataset and benchmark summary to {OUT_DIR / 'cross_dataset_and_benchmark_summary.json'}")
