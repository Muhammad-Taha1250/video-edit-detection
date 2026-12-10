import sys
import os
import csv
import json
import time
import subprocess
import random
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import cv2

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

from pipeline.features_v2 import compute_features_from_frames

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
VIFFD_ROOT = Path("/Users/tahasmacbook/fyp_data/external/VIFFD")
OUT_DIR = AI_SERVICE / "training_csvted"
RECOMP_DIR = OUT_DIR / "recompression_cache"
RECOMP_DIR.mkdir(parents=True, exist_ok=True)

# 1. Build balanced CRF assignments for CSVTED and VIFFD clean videos
def build_crf_assignments():
    with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
        csvted_inv = list(csv.DictReader(f))
    
    with open(OUT_DIR / "scene_fold_assignments.json", "r", encoding="utf-8") as f:
        fold_data = json.load(f)
    csvted_scene_to_fold = fold_data["scene_to_fold_csvted"]
    viffd_scene_to_fold = fold_data["scene_to_fold_viffd_train"]

    # Assign CSVTED videos balanced per class per fold
    # Group by (class, fold)
    groups = defaultdict(list)
    for r in csvted_inv:
        cls = r["label"]
        import re
        norm = re.sub(r'\s+', ' ', r["scene_id"].strip())
        m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
        sc = norm[:m.start()].strip() if m else norm
        fold = csvted_scene_to_fold[sc]
        r["assigned_fold"] = fold
        r["source_type"] = "csvted"
        groups[(cls, fold)].append(r)

    rng = random.Random(42)
    crfs = [18, 23, 28]
    
    assigned_records = []
    for (cls, fold), vlist in groups.items():
        vlist.sort(key=lambda x: x["path"])
        # deterministic shuffle with fixed seed
        perm = list(range(len(vlist)))
        rng.shuffle(perm)
        for rank, idx in enumerate(perm):
            crf = crfs[rank % 3]
            vlist[idx]["assigned_crf"] = crf
            assigned_records.append(vlist[idx])

    # Add VIFFD clean training videos (55 scenes)
    train_dir = VIFFD_ROOT / "Training Data"
    viffd_files = sorted(os.listdir(train_dir)) if train_dir.exists() else []
    viffd_by_fold = defaultdict(list)
    for f in viffd_files:
        if f.startswith("."): continue
        import re
        stem = Path(f).stem.lower().strip()
        stem = re.sub(r'\s*\(\s*1\s*\)$', '', stem)
        if stem in viffd_scene_to_fold:
            fold = viffd_scene_to_fold[stem]
            viffd_by_fold[fold].append({
                "path": str(Path("VIFFD_Training") / f),
                "full_path": str(train_dir / f),
                "label": "original",
                "assigned_fold": fold,
                "source_type": "viffd",
                "scene_id": stem
            })

    for fold, vlist in viffd_by_fold.items():
        vlist.sort(key=lambda x: x["path"])
        perm = list(range(len(vlist)))
        rng.shuffle(perm)
        for rank, idx in enumerate(perm):
            crf = crfs[rank % 3]
            vlist[idx]["assigned_crf"] = crf
            assigned_records.append(vlist[idx])

    return assigned_records

def process_single_video_recomp_and_extract(item: dict):
    if item["source_type"] == "csvted":
        in_path = DATA_ROOT / item["path"]
    else:
        in_path = Path(item["full_path"])
        
    crf = item["assigned_crf"]
    stem = Path(item["path"]).stem
    out_mp4 = RECOMP_DIR / f"{stem}_crf{crf}.mp4"
    out_feat = RECOMP_DIR / f"{stem}_crf{crf}_feats.npy"

    t_start = time.time()
    
    # 1. Decode & resize to max 320
    cap = cv2.VideoCapture(str(in_path))
    raw_frames = []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        scale = 320.0 / max(h, w)
        nw = int(round(w * scale / 2) * 2)
        nh = int(round(h * scale / 2) * 2)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        raw_frames.append(resized)
    cap.release()

    n_frames = len(raw_frames)
    if n_frames < 2:
        return {"path": item["path"], "frames": n_frames, "time": time.time() - t_start, "status": "too_short"}

    # 2. Encode to H.264 CRF via ffmpeg
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{nw}x{nh}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
        str(out_mp4)
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for rf in raw_frames:
        p.stdin.write(rf.tobytes())
    p.stdin.close()
    p.wait()

    # 3. Read recompressed frames from out_mp4
    recomp_cap = cv2.VideoCapture(str(out_mp4))
    recomp_frames = []
    while True:
        ok, rf = recomp_cap.read()
        if not ok or rf is None:
            break
        recomp_frames.append(rf)
    recomp_cap.release()

    # 4. Extract 27 features from recompressed frames
    feats_mat = compute_features_from_frames(recomp_frames, n_workers=1)
    np.save(str(out_feat), feats_mat)

    t_elapsed = time.time() - t_start
    return {
        "path": item["path"],
        "frames": len(recomp_frames),
        "crf": crf,
        "features_rows": len(feats_mat),
        "time_seconds": t_elapsed
    }

def main():
    assigned = build_crf_assignments()
    print(f"Total assigned real videos: {len(assigned)} (CSVTED: {sum(1 for r in assigned if r['source_type']=='csvted')}, VIFFD: {sum(1 for r in assigned if r['source_type']=='viffd')})")
    
    # Save assignment manifest
    manifest_file = OUT_DIR / "real_videos_recompression_manifest.csv"
    keys = ["path", "source_type", "label", "assigned_fold", "assigned_crf", "scene_id"]
    with open(manifest_file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in assigned:
            w.writerow(r)

    # First 20 videos benchmark
    first_20 = assigned[:20]
    total_frames_20 = sum(int(r.get("frame_count", 300)) for r in first_20)
    print(f"\nBenchmarking FIRST 20 videos ({total_frames_20} frames) with 5 workers (decode -> resize 320 -> H.264 encode CRF -> extract 27 features)...")

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(process_single_video_recomp_and_extract, item): item for item in first_20}
        for fut in as_completed(futures):
            results.append(fut.result())

    wall_time = time.time() - t0
    measured_frames = sum(r["frames"] for r in results)
    throughput_fps = measured_frames / wall_time if wall_time > 0 else 0.0

    # Total frames in entire dataset:
    total_frames_all = sum(int(r.get("frame_count", 300)) for r in assigned)
    est_sec_all = total_frames_all / throughput_fps if throughput_fps > 0 else 0.0
    est_min_all = est_sec_all / 60.0

    summary = {
        "first_20_count": len(first_20),
        "measured_frames": measured_frames,
        "wall_time_seconds": round(wall_time, 2),
        "wall_time_minutes": round(wall_time / 60.0, 2),
        "throughput_fps": round(throughput_fps, 2),
        "total_real_videos": len(assigned),
        "total_real_frames_estimated": total_frames_all,
        "projected_time_minutes_real_videos": round(est_min_all, 2),
        "exceeds_30_minutes": est_min_all > 30.0
    }

    with open(OUT_DIR / "recompression_benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ RECOMPRESSION & EXTRACTION BENCHMARK RESULTS ================")
    print(f"20 Videos Wall Time:        {wall_time:.2f}s ({wall_time/60.0:.2f} min) [MEASURED]")
    print(f"Measured Throughput:        {throughput_fps:.2f} FPS across 5 workers [MEASURED]")
    print(f"Total Real Videos:          {len(assigned)} videos (~{total_frames_all} frames)")
    print(f"Projected Time for Real:    {est_min_all:.1f} minutes ({est_min_all/60.0:.2f} hours) [ESTIMATE]")
    if est_min_all > 30.0:
        print(f"\n[WARNING] Projected total time of {est_min_all:.1f} minutes EXCEEDS 30 MINUTES.")
        print("Per instructions: MUST WARN USER AND WAIT FOR APPROVAL BEFORE RUNNING THE FULL EXTRACTION.")

if __name__ == "__main__":
    main()
