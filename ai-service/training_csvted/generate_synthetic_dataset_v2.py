import os
import sys
import csv
import json
import re
import random
import subprocess
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
VIFFD_ROOT = Path("/Users/tahasmacbook/fyp_data/external/viffd")
OUT_DIR = AI_SERVICE / "training_csvted"
SYNTH_DIR = OUT_DIR / "synthetic_dataset_v2"
SYNTH_DIR.mkdir(parents=True, exist_ok=True)

# Clean out any old/partial clips from previous attempts
for old_f in SYNTH_DIR.glob("*.mp4"):
    try:
        old_f.unlink()
    except Exception:
        pass

# Load scene-to-fold assignments
with open(OUT_DIR / "scene_fold_assignments.json", "r", encoding="utf-8") as f:
    fold_assignments = json.load(f)

csvted_scene_to_fold = fold_assignments["scene_to_fold_csvted"]
viffd_scene_to_fold = fold_assignments["scene_to_fold_viffd_train"]

with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
    csvted_inventory = list(csv.DictReader(f))

def get_base_scene(raw):
    norm = re.sub(r'\s+', ' ', raw.strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    if m:
        return norm[:m.start()].strip()
    return norm

# Collect candidate segments per fold
fold_source_candidates = defaultdict(list)

for r in csvted_inventory:
    sc = get_base_scene(r["scene_id"])
    fold = csvted_scene_to_fold.get(sc)
    if fold is None:
        continue
    s = int(r["start"])
    e = int(r["end"])
    N = int(r["frame_count"])
    fps = float(r["fps"])
    
    if (s - 32) >= 180:
        fold_source_candidates[fold].append({
            "source_type": "csvted",
            "path": str(DATA_ROOT / r["path"]),
            "scene": sc,
            "seg_start": 0,
            "seg_end": s - 32,
            "fps": fps
        })
    if (N - (e + 32)) >= 180:
        fold_source_candidates[fold].append({
            "source_type": "csvted",
            "path": str(DATA_ROOT / r["path"]),
            "scene": sc,
            "seg_start": e + 32,
            "seg_end": N,
            "fps": fps
        })

train_dir = VIFFD_ROOT / "Training Data"
if train_dir.exists():
    for f in os.listdir(train_dir):
        if f.startswith("."):
            continue
        stem = Path(f).stem.lower().strip()
        stem = re.sub(r'\s*\(\s*1\s*\)$', '', stem)
        if stem in viffd_scene_to_fold:
            fold = viffd_scene_to_fold[stem]
            fold_source_candidates[fold].append({
                "source_type": "viffd",
                "path": str(train_dir / f),
                "scene": f"viffd_{stem}",
                "seg_start": 0,
                "seg_end": -1,
                "fps": 25.0
            })

def read_frames_exact(vpath, s_idx, e_idx, max_len=250):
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
    cmd = [
        "ffmpeg", "-y", "-v", "error",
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
    classes = ["original", "deletion", "insertion", "scene_cut", "frame_drop"]
    crf_pattern = [18]*14 + [23]*13 + [28]*13
    all_results = []

    print("Generating synthetic dataset v2 fold-by-fold (5 folds x 5 classes x 40 clips = 1,000 clips)...")

    for fold in range(1, 6):
        print(f"\n--- Loading and processing Fold {fold} ---")
        candidates = fold_source_candidates[fold]
        by_scene = defaultdict(list)
        for c in candidates:
            by_scene[c["scene"]].append(c)
            
        fold_scenes = []
        for sc, c_list in list(by_scene.items())[:10]:
            cand = c_list[0]
            frames = read_frames_exact(cand["path"], cand["seg_start"], cand["seg_end"], max_len=250)
            if len(frames) >= 180:
                fold_scenes.append({
                    "scene": sc,
                    "path": cand["path"],
                    "fps": cand["fps"],
                    "frames": frames
                })
        print(f"  Loaded {len(fold_scenes)} clean scenes for Fold {fold}.")

        if len(fold_scenes) < 2:
            print(f"ERROR: Not enough scenes for fold {fold}")
            continue

        n_scenes = len(fold_scenes)
        fold_tasks = []

        for c_cls in classes:
            for c_idx in range(40):
                crf = crf_pattern[c_idx]
                rng = random.Random(fold * 10000 + hash(c_cls) % 1000 + c_idx)
                
                s_item = fold_scenes[c_idx % n_scenes]
                raw = s_item["frames"]
                fps = s_item["fps"]
                
                target_N = rng.randint(180, 220)
                if len(raw) < target_N:
                    target_N = len(raw)
                    
                meta = {
                    "clip_id": f"synth_fold{fold}_{c_cls}_{c_idx+1:02d}_crf{crf}",
                    "fold": fold,
                    "class": c_cls,
                    "clip_idx": c_idx + 1,
                    "crf": crf,
                    "source_scene": s_item["scene"],
                    "fps": fps
                }
                
                frames = []
                if c_cls == "original":
                    frames = raw[:target_N]
                    meta["edit_type"] = "original"
                    meta["junctions"] = []
                    
                elif c_cls == "deletion":
                    del_len = rng.randint(1, 5) if (c_idx % 2 == 0) else rng.randint(5, 25)
                    del_start = rng.randint(40, min(80, len(raw) - del_len - 40))
                    frames = raw[:del_start] + raw[del_start + del_len : target_N + del_len]
                    if len(frames) > 240:
                        frames = frames[:240]
                    meta["edit_type"] = "micro_deletion" if del_len <= 5 else "macro_deletion"
                    meta["junctions"] = [del_start]
                    
                elif c_cls == "insertion":
                    donor_idx = (c_idx + 1) % n_scenes
                    donor_item = fold_scenes[donor_idx]
                    ins_len = rng.randint(5, 25)
                    donor_block = donor_item["frames"][:ins_len]
                    
                    ins_pos = rng.randint(40, min(80, target_N - ins_len - 40))
                    base_frames = raw[: target_N - ins_len]
                    frames = base_frames[:ins_pos] + donor_block + base_frames[ins_pos:]
                    if len(frames) > 240:
                        frames = frames[:240]
                    meta["edit_type"] = "insertion"
                    meta["donor_scene"] = donor_item["scene"]
                    meta["junctions"] = [ins_pos, ins_pos + len(donor_block)]
                    
                elif c_cls == "scene_cut":
                    donor_idx = (c_idx + 1) % n_scenes
                    donor_item = fold_scenes[donor_idx]
                    cut_pos = rng.randint(80, 110)
                    sec_len = target_N - cut_pos
                    frames = raw[:cut_pos] + donor_item["frames"][:sec_len]
                    if len(frames) > 240:
                        frames = frames[:240]
                    meta["edit_type"] = "scene_cut"
                    meta["scene_a"] = s_item["scene"]
                    meta["scene_b"] = donor_item["scene"]
                    meta["junctions"] = [cut_pos]
                    
                elif c_cls == "frame_drop":
                    drop_mode = "single" if c_idx % 3 == 0 else ("periodic" if c_idx % 3 == 1 else "burst")
                    meta["edit_type"] = f"frame_drop_{drop_mode}"
                    junctions = []
                    if drop_mode == "single":
                        drop_idx = rng.randint(50, len(raw) - 50)
                        frames = raw[:drop_idx] + raw[drop_idx + 1 : target_N + 1]
                        junctions.append(drop_idx)
                    elif drop_mode == "burst":
                        b_len = rng.randint(3, 8)
                        drop_idx = rng.randint(50, len(raw) - b_len - 50)
                        frames = raw[:drop_idx] + raw[drop_idx + b_len : target_N + b_len]
                        junctions.append(drop_idx)
                    else: # periodic
                        p_start = rng.randint(40, 60)
                        p_end = p_start + 60
                        f_acc = []
                        for i, f in enumerate(raw[:target_N + 10]):
                            if p_start <= i <= p_end and (i - p_start) % 10 == 0:
                                junctions.append(len(f_acc))
                                continue
                            f_acc.append(f)
                        frames = f_acc[:target_N]
                    if len(frames) > 240:
                        frames = frames[:240]
                    meta["junctions"] = junctions

                meta["final_frames"] = len(frames)
                out_path = SYNTH_DIR / f"{meta['clip_id']}.mp4"
                meta["file_path"] = str(out_path)
                fold_tasks.append((frames, out_path, fps, crf, meta))

        print(f"  Encoding {len(fold_tasks)} clips for Fold {fold} with 5 workers...")
        with ThreadPoolExecutor(max_workers=5) as executor:
            for res_meta in executor.map(encode_worker, fold_tasks):
                all_results.append(res_meta)
        print(f"  Fold {fold} complete ({len(all_results)} total clips done so far).")
        del fold_scenes

    print(f"\nAll folds complete! Generated {len(all_results)} clips.")

    # Save manifest
    manifest_path = OUT_DIR / "synthetic_v2_manifest.csv"
    keys = ["clip_id", "fold", "class", "edit_type", "crf", "final_frames", "fps", "source_scene", "junctions", "file_path"]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in all_results:
            w.writerow(r)

    # Compute actual synthetic window counts per class per fold
    T = 32
    STRIDE = 8
    MARGIN = 32
    
    window_counts = defaultdict(lambda: defaultdict(lambda: Counter()))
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

    final_summary = {}
    print("\n================ ACTUAL SYNTHETIC WINDOW COUNTS PER CLASS PER FOLD ================")
    for fold in range(1, 6):
        final_summary[f"fold_{fold}"] = {}
        print(f"\n--- FOLD {fold} ---")
        for c in classes:
            counts = dict(window_counts[fold][c])
            final_summary[f"fold_{fold}"][c] = counts
            print(f"  {c:<12}: edit={counts.get('edit', 0):<5} clean={counts.get('clean', 0):<5} buffer={counts.get('buffer_ignore', 0):<5} (total={sum(counts.values())})")

    totals = defaultdict(Counter)
    for fold in range(1, 6):
        for c in classes:
            for k, v in final_summary[f"fold_{fold}"][c].items():
                totals[c][k] += v
                
    print("\n--- OVERALL TOTALS ACROSS ALL 5 FOLDS ---")
    for c in classes:
        counts = dict(totals[c])
        print(f"  {c:<12}: edit={counts.get('edit', 0):<6} clean={counts.get('clean', 0):<6} buffer={counts.get('buffer_ignore', 0):<6} (total={sum(counts.values())})")
        
    summary_out = {
        "per_fold": final_summary,
        "overall_totals": {c: dict(totals[c]) for c in classes},
        "total_clips": len(all_results),
        "clips_per_class_per_fold": 40
    }
    with open(OUT_DIR / "synthetic_v2_window_counts.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)

if __name__ == "__main__":
    main()
