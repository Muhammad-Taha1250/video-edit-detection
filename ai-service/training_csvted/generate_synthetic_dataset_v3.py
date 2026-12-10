import sys
import os
import csv
import json
import random
import re
import subprocess
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
VIFFD_ROOT = Path("/Users/tahasmacbook/fyp_data/external/VIFFD")
OUT_DIR = AI_SERVICE / "training_csvted"
SYNTH_DIR = OUT_DIR / "synthetic_dataset_v3"
SYNTH_DIR.mkdir(parents=True, exist_ok=True)

# Restrict OpenCV internal threadpool to avoid thrashing
cv2.setNumThreads(1)

# 1. Load scene fold assignments
with open(OUT_DIR / "scene_fold_assignments.json", "r", encoding="utf-8") as f:
    fold_data = json.load(f)
csvted_scene_to_fold = fold_data["scene_to_fold_csvted"]
viffd_scene_to_fold = fold_data["scene_to_fold_viffd_train"]
leaked_scenes = set(fold_data.get("leaked_scenes_excluded", ["baby 3", "anwar walk 2"]))

# 2. Gather candidate scenes
with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
    csvted_inv = list(csv.DictReader(f))

csvted_clean_scenes = defaultdict(lambda: defaultdict(list))
for r in csvted_inv:
    norm = re.sub(r'\s+', ' ', r["scene_id"].strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    sc = norm[:m.start()].strip() if m else norm
    fold = csvted_scene_to_fold.get(sc)
    if not fold: continue
    s, e, N = int(r["start"]), int(r["end"]), int(r["frame_count"])
    fps = float(r["fps"])
    if (s - 32) >= 140:
        csvted_clean_scenes[fold][sc].append({
            "source_type": "csvted",
            "path": str(DATA_ROOT / r["path"]),
            "scene": sc,
            "s": 0,
            "e": s - 32,
            "fps": fps,
            "len": s - 32
        })
    if (N - (e + 32)) >= 140:
        csvted_clean_scenes[fold][sc].append({
            "source_type": "csvted",
            "path": str(DATA_ROOT / r["path"]),
            "scene": sc,
            "s": e + 32,
            "e": N,
            "fps": fps,
            "len": N - (e + 32)
        })

train_dir = VIFFD_ROOT / "Training Data"
viffd_clean_scenes = defaultdict(lambda: defaultdict(list))
if train_dir.exists():
    for f in sorted(os.listdir(train_dir)):
        if f.startswith("."): continue
        stem = Path(f).stem.lower().strip()
        stem = re.sub(r'\s*\(\s*1\s*\)$', '', stem)
        if stem in leaked_scenes: continue
        if stem in viffd_scene_to_fold:
            fold = viffd_scene_to_fold[stem]
            viffd_clean_scenes[fold][stem].append(str(train_dir / f))

# Canonical deduplication for VIFFD: pick the longest/cleanest video file per scene with >= 140 frames
viffd_canonical = defaultdict(dict)
for fold in range(1, 6):
    for sc, files in viffd_clean_scenes[fold].items():
        # prefer .avi and no (1)
        files.sort(key=lambda x: (1 if "(1)" in x else 0, 0 if x.endswith(".avi") else 1, x))
        # check frame count
        cap = cv2.VideoCapture(files[0])
        cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if cnt >= 140:
            viffd_canonical[fold][sc] = {
                "source_type": "viffd",
                "path": files[0],
                "scene": f"viffd_{sc}",
                "s": 0,
                "e": -1,
                "fps": 25.0,
                "len": cnt
            }

def read_frames_exact(vpath, s_idx, e_idx, max_len=260):
    cap = cv2.VideoCapture(vpath)
    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if s_idx <= idx and (e_idx < 0 or idx < e_idx):
            h, w = frame.shape[:2]
            scale = 320.0 / max(h, w)
            nw = int(round(w * scale / 2) * 2)
            nh = int(round(h * scale / 2) * 2)
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
            frames.append(resized)
            if len(frames) >= max_len:
                break
        idx += 1
    cap.release()
    return frames

def save_h264_clip(frames, out_path, fps, crf):
    if not frames:
        return
    h, w = frames[0].shape[:2]
    # Ensure all frames are identical (h, w)
    for i in range(len(frames)):
        if frames[i].shape[:2] != (h, w):
            frames[i] = cv2.resize(frames[i], (w, h), interpolation=cv2.INTER_AREA)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
        str(out_path)
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()

def encode_worker(item):
    frames, out_path, fps, crf, meta = item
    save_h264_clip(frames, out_path, fps, crf)
    return meta

def main():
    rng = random.Random(42)
    classes = ["original", "deletion", "insertion", "scene_cut", "frame_drop"]
    crf_pattern = [18]*14 + [23]*13 + [28]*13 # 40 clips per class per fold

    all_results = []
    scene_usage_per_class = defaultdict(lambda: Counter())

    print("Generating Synthetic Dataset v3 (5 folds x 5 classes x 40 clips = 1,000 clips)...")

    for fold in range(1, 6):
        print(f"\n--- Processing Fold {fold} ---")
        
        # Pick 7 CSVTED scenes and 7 VIFFD scenes at random (fixed seed)
        avail_csvted = sorted(list(csvted_clean_scenes[fold].keys()))
        avail_viffd = sorted(list(viffd_canonical[fold].keys()))
        
        rng.shuffle(avail_csvted)
        rng.shuffle(avail_viffd)
        
        n_scenes_per_source = min(7, len(avail_csvted), len(avail_viffd))
        sel_csvted_names = avail_csvted[:n_scenes_per_source]
        sel_viffd_names = avail_viffd[:n_scenes_per_source]
        
        fold_scenes = []
        for sc in sel_csvted_names:
            cands = csvted_clean_scenes[fold][sc]
            c = cands[0]
            f_list = read_frames_exact(c["path"], c["s"], c["e"], max_len=260)
            if len(f_list) >= 140:
                fold_scenes.append({
                    "source_type": "csvted",
                    "scene": sc,
                    "fps": c["fps"],
                    "frames": f_list
                })
        for sc in sel_viffd_names:
            c = viffd_canonical[fold][sc]
            f_list = read_frames_exact(c["path"], c["s"], c["e"], max_len=260)
            if len(f_list) >= 140:
                fold_scenes.append({
                    "source_type": "viffd",
                    "scene": f"viffd_{sc}",
                    "fps": 25.0,
                    "frames": f_list
                })
                
        n_csvted = sum(1 for s in fold_scenes if s["source_type"]=="csvted")
        n_viffd = sum(1 for s in fold_scenes if s["source_type"]=="viffd")
        print(f"  Loaded {len(fold_scenes)} clean scenes (CSVTED: {n_csvted}, VIFFD: {n_viffd})")
        
        csvted_fold_scenes = [s for s in fold_scenes if s["source_type"]=="csvted"]
        viffd_fold_scenes = [s for s in fold_scenes if s["source_type"]=="viffd"]

        # Generate 40 clips per class (20 CSVTED, 20 VIFFD)
        fold_tasks = []
        for c_cls in classes:
            for c_idx in range(40):
                crf = crf_pattern[c_idx]
                
                # Exactly half CSVTED (0..19), half VIFFD (20..39)
                if c_idx < 20:
                    s_item = csvted_fold_scenes[c_idx % n_csvted]
                else:
                    s_item = viffd_fold_scenes[(c_idx - 20) % n_viffd]
                    
                scene_usage_per_class[c_cls][s_item["scene"]] += 1
                raw = list(s_item["frames"])
                fps = s_item["fps"]
                src_type = s_item["source_type"]
                
                # Clip length: 120-220 frames, never longer than source - 20 frames
                max_L = min(220, len(raw) - 20)
                min_L = min(120, max_L)
                target_N = rng.randint(min_L, max_L)
                
                meta = {
                    "clip_id": f"synth_v3_fold{fold}_{c_cls}_{c_idx:02d}_crf{crf}",
                    "fold": fold,
                    "class": c_cls,
                    "crf": crf,
                    "source_scene": s_item["scene"],
                    "source_type": src_type,
                    "fps": fps,
                    "fps_group": "25fps" if abs(fps - 25.0) < 0.1 else ("30fps" if abs(fps - 30.0) < 0.1 else "other")
                }
                
                junctions = []
                frames = []
                
                if c_cls == "original":
                    start_pos = rng.randint(0, max(0, len(raw) - target_N))
                    frames = raw[start_pos : start_pos + target_N]
                    meta["edit_type"] = "original"
                    meta["junctions"] = []
                    
                elif c_cls == "deletion":
                    # Deletion = removing 8-50 frames only (matches real CSVTED min 8)
                    del_len = rng.randint(8, min(50, len(raw) - target_N - 5))
                    needed_raw = target_N + del_len
                    start_pos = rng.randint(0, max(0, len(raw) - needed_raw))
                    sub_raw = raw[start_pos : start_pos + needed_raw]
                    
                    cut_pos = rng.randint(30, target_N - 30)
                    frames = sub_raw[:cut_pos] + sub_raw[cut_pos + del_len:]
                    meta["edit_type"] = f"deletion_{del_len}"
                    meta["junctions"] = [cut_pos]
                    
                elif c_cls == "frame_drop":
                    # 1-4 frames only: single (1), periodic (1 every 10 frames over 60 frames), burst (2-4)
                    drop_mode = "single" if c_idx % 3 == 0 else ("periodic" if c_idx % 3 == 1 else "burst")
                    meta["edit_type"] = f"frame_drop_{drop_mode}"
                    
                    if drop_mode == "single":
                        needed_raw = target_N + 1
                        start_pos = rng.randint(0, max(0, len(raw) - needed_raw))
                        sub_raw = raw[start_pos : start_pos + needed_raw]
                        drop_idx = rng.randint(30, target_N - 30)
                        frames = sub_raw[:drop_idx] + sub_raw[drop_idx + 1 :]
                        junctions = [drop_idx]
                    elif drop_mode == "burst":
                        b_len = rng.randint(2, 4)
                        needed_raw = target_N + b_len
                        start_pos = rng.randint(0, max(0, len(raw) - needed_raw))
                        sub_raw = raw[start_pos : start_pos + needed_raw]
                        drop_idx = rng.randint(30, target_N - 30)
                        frames = sub_raw[:drop_idx] + sub_raw[drop_idx + b_len :]
                        junctions = [drop_idx]
                    else: # periodic
                        needed_raw = target_N + 6
                        start_pos = rng.randint(0, max(0, len(raw) - needed_raw))
                        sub_raw = raw[start_pos : start_pos + needed_raw]
                        p_start = rng.randint(30, 45)
                        p_end = p_start + 60
                        f_acc = []
                        for i, f in enumerate(sub_raw):
                            if p_start <= i <= p_end and (i - p_start) % 10 == 0:
                                junctions.append(len(f_acc))
                                continue
                            f_acc.append(f)
                        frames = f_acc[:target_N]
                    meta["junctions"] = junctions
                    
                elif c_cls == "insertion":
                    # Donor from another scene within same fold
                    avail_donors = [s for s in fold_scenes if s["scene"] != s_item["scene"]]
                    donor_scene = rng.choice(avail_donors)
                    donor_frames = donor_scene["frames"]
                    
                    ins_len = rng.randint(8, 30)
                    d_start = rng.randint(0, max(0, len(donor_frames) - ins_len))
                    donor_block = donor_frames[d_start : d_start + ins_len]
                    
                    # Ensure donor frames match target resolution
                    th, tw = raw[0].shape[:2]
                    donor_block = [cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA) if f.shape[:2] != (th, tw) else f for f in donor_block]
                    
                    base_len = target_N - ins_len
                    start_pos = rng.randint(0, max(0, len(raw) - base_len))
                    base_raw = raw[start_pos : start_pos + base_len]
                    
                    ins_pos = rng.randint(30, len(base_raw) - 30)
                    frames = base_raw[:ins_pos] + donor_block + base_raw[ins_pos:]
                    meta["edit_type"] = f"insertion_{ins_len}"
                    meta["junctions"] = [ins_pos, ins_pos + ins_len]
                    
                elif c_cls == "scene_cut":
                    avail_donors = [s for s in fold_scenes if s["scene"] != s_item["scene"]]
                    donor_scene = rng.choice(avail_donors)
                    donor_frames = donor_scene["frames"]
                    
                    th, tw = raw[0].shape[:2]
                    donor_frames_res = [cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA) if f.shape[:2] != (th, tw) else f for f in donor_frames]
                    
                    cut_pos = rng.randint(40, target_N - 40)
                    sec_len = target_N - cut_pos
                    frames = raw[:cut_pos] + donor_frames_res[:sec_len]
                    meta["edit_type"] = "scene_cut"
                    meta["junctions"] = [cut_pos]
                    
                frames = frames[:target_N]
                meta["final_frames"] = len(frames)
                out_path = SYNTH_DIR / f"{meta['clip_id']}.mp4"
                meta["file_path"] = str(out_path)
                fold_tasks.append((frames, out_path, fps, crf, meta))
                
        print(f"  Encoding {len(fold_tasks)} clips for Fold {fold} with 5 workers...")
        with ThreadPoolExecutor(max_workers=5) as ex:
            for r_meta in ex.map(encode_worker, fold_tasks):
                all_results.append(r_meta)
        print(f"  Fold {fold} complete ({len(all_results)} total clips done so far).")

    # 3. Save manifest
    manifest_path = OUT_DIR / "synthetic_v3_manifest.csv"
    keys = ["clip_id", "fold", "class", "edit_type", "crf", "final_frames", "fps", "fps_group", "source_dataset", "source_scene", "junctions", "file_path"]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in all_results:
            r["source_dataset"] = r["source_type"].upper()
            w.writerow(r)

    # 4. Compute measured window counts under unified rule
    T = 32
    STRIDE = 8
    MARGIN = 32
    
    window_counts = defaultdict(lambda: defaultdict(Counter))
    for r in all_results:
        fold = r["fold"]
        c_cls = r["class"]
        N = r["final_frames"]
        junctions = r["junctions"]
        
        w_start = 0
        while (w_start + T) <= N:
            w_end = w_start + T - 1
            if c_cls == "original" or not junctions:
                window_counts[fold][c_cls]["clean"] += 1
            else:
                has_junction = any(w_start <= j <= w_end for j in junctions)
                if has_junction:
                    window_counts[fold][c_cls]["edit"] += 1
                else:
                    near_junction = any(abs(w_start - j) < MARGIN or abs(w_end - j) < MARGIN for j in junctions)
                    if near_junction:
                        window_counts[fold][c_cls]["buffer_ignore"] += 1
                    else:
                        window_counts[fold][c_cls]["clean"] += 1
            w_start += STRIDE

    # Compute summary stats
    print("\n================ SYNTHETIC DATASET V3 SUMMARY ================")
    print(f"Total clips generated: {len(all_results)}")
    
    by_fps = defaultdict(Counter)
    by_src = defaultdict(Counter)
    for r in all_results:
        cls = r["class"]
        by_fps[cls][r["fps_group"]] += 1
        by_src[cls][r["source_dataset"]] += 1
        
    print("\n--- FPS Mix per Class ---")
    print("Class | 25 fps | 30 fps | Other | Total")
    print("-" * 45)
    for cls in sorted(classes):
        c = by_fps[cls]
        print(f"{cls:<12} | {c['25fps']:^6} | {c['30fps']:^6} | {c['other']:^5} | {sum(c.values())}")
        
    print("\n--- Source Dataset Mix per Class ---")
    print("Class | VIFFD | CSVTED | Total")
    print("-" * 35)
    for cls in sorted(classes):
        c = by_src[cls]
        print(f"{cls:<12} | {c['VIFFD']:^5} | {c['CSVTED']:^6} | {sum(c.values())}")

    print("\n--- Clips per Scene per Class ---")
    print("Class | Min | Mean | Max")
    print("-" * 30)
    for cls in sorted(classes):
        counts = list(scene_usage_per_class[cls].values())
        print(f"{cls:<12} | {min(counts):^3} | {np.mean(counts):^4.2f} | {max(counts):^3}")

    print("\n--- Measured Window Counts per Class per Fold (Unified Rule) ---")
    totals = defaultdict(Counter)
    for fold in range(1, 6):
        print(f"\nFold {fold}:")
        for cls in sorted(classes):
            c = window_counts[fold][cls]
            for k, v in c.items(): totals[cls][k] += v
            print(f"  {cls:<12}: edit={c['edit']:<5} clean={c['clean']:<5} buffer={c['buffer_ignore']:<5} (total={sum(c.values())})")
            
    print("\n--- OVERALL TOTAL WINDOWS ACROSS ALL FOLDS ---")
    for cls in sorted(classes):
        c = totals[cls]
        print(f"  {cls:<12}: edit={c['edit']:<6} clean={c['clean']:<6} buffer={c['buffer_ignore']:<6} (total={sum(c.values())})")

    # Summary
    out_summary = {
        "total_clips": len(all_results),
        "fps_mix": {cls: dict(by_fps[cls]) for cls in classes},
        "source_mix": {cls: dict(by_src[cls]) for cls in classes},
        "scene_usage": {cls: {"mean": float(np.mean(list(scene_usage_per_class[cls].values()))), "max": int(max(scene_usage_per_class[cls].values()))} for cls in classes},
        "overall_window_counts": {cls: dict(totals[cls]) for cls in classes}
    }
    with open(OUT_DIR / "synthetic_v3_window_counts.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)

if __name__ == "__main__":
    main()
