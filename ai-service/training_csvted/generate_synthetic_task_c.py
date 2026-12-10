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

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
VIFFD_ROOT = Path("/Users/tahasmacbook/fyp_data/external/viffd")
OUT_DIR = AI_SERVICE / "training_csvted"
SYNTH_DIR = OUT_DIR / "synthetic_dataset"
SYNTH_DIR.mkdir(parents=True, exist_ok=True)

# Load scene-to-fold assignments
with open(OUT_DIR / "scene_fold_assignments.json", "r", encoding="utf-8") as f:
    fold_assignments = json.load(f)

csvted_scene_to_fold = fold_assignments["scene_to_fold_csvted"]
viffd_scene_to_fold = fold_assignments["scene_to_fold_viffd_train"]

with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
    csvted_inventory = list(csv.DictReader(f))

# Group clean videos by fold
# We can use clean segments from CSVTED videos and clean VIFFD training videos
fold_source_videos = defaultdict(list)

def get_base_scene(raw):
    norm = re.sub(r'\s+', ' ', raw.strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    if m:
        return norm[:m.start()].strip()
    return norm

# 1. Clean segments from CSVTED
for r in csvted_inventory:
    sc = get_base_scene(r["scene_id"])
    fold = csvted_scene_to_fold.get(sc)
    if fold is not None:
        fold_source_videos[fold].append({
            "source_type": "csvted",
            "path": DATA_ROOT / r["path"],
            "scene": sc,
            "label": r["label"],
            "start": int(r["start"]),
            "end": int(r["end"]),
            "frame_count": int(r["frame_count"]),
            "fps": float(r["fps"])
        })

# 2. Clean videos from VIFFD Training Data
train_dir = VIFFD_ROOT / "Training Data"
if train_dir.exists():
    for f in os.listdir(train_dir):
        if f.startswith("."):
            continue
        stem = Path(f).stem.lower().strip()
        stem = re.sub(r'\s*\(\s*1\s*\)$', '', stem)
        if stem in viffd_scene_to_fold:
            fold = viffd_scene_to_fold[stem]
            fold_source_videos[fold].append({
                "source_type": "viffd",
                "path": train_dir / f,
                "scene": f"viffd_{stem}",
                "label": "clean",
                "start": 0,
                "end": 0,
                "frame_count": 0, # probe on load
                "fps": 25.0
            })

print("Source videos available per fold:")
for k in range(1, 6):
    print(f"  Fold {k}: {len(fold_source_videos[k])} source clips")

def decode_clean_frames(vinfo, max_frames=120):
    cap = cv2.VideoCapture(str(vinfo["path"]))
    raw_frames = []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        # Standardize resize: max dimension 320
        h, w = frame.shape[:2]
        scale = 320.0 / max(h, w)
        nw = int(round(w * scale / 2) * 2)
        nh = int(round(h * scale / 2) * 2)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        raw_frames.append(resized)
    cap.release()
    
    if len(raw_frames) < 40:
        return None, fps
        
    # If CSVTED edited video, take clean section with margin 32
    if vinfo["source_type"] == "csvted":
        s = vinfo["start"]
        e = vinfo["end"]
        cls = vinfo["label"]
        N = len(raw_frames)
        # pick safe clean segment
        if (s - 33) >= 40:
            clean = raw_frames[:s - 33]
        elif (N - (e + 33)) >= 40:
            clean = raw_frames[e + 33:]
        else:
            return None, fps
    else:
        clean = raw_frames
        
    if len(clean) > max_frames:
        clean = clean[:max_frames]
    return clean, fps

# Compression levels (CRF levels for H.264)
# 0: CRF 18 (high quality), 1: CRF 23 (medium), 2: CRF 28 (low quality)
COMPRESSION_CRFS = [18, 23, 28]

def save_standardized_video(frames, out_path, fps, crf):
    if len(frames) == 0:
        return
    h, w = frames[0].shape[:2]
    # Write using ffmpeg with exact CRF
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

synthetic_records = []
random.seed(42)
np.random.seed(42)

# Classes to generate per fold:
# 1. frame_drop (single, periodic, burst)
# 2. scene_cut
# 3. short_insertion (5-25 frames from SAME fold)
# 4. short_deletion (1-5 micro, 5-25 macro)
# 5. clean_standardized (original)

crf_counter = 0

for fold_num in range(1, 6):
    sources = fold_source_videos[fold_num]
    # Filter valid decodable sources
    valid_sources = []
    for s in sources:
        clean_f, f_fps = decode_clean_frames(s)
        if clean_f is not None and len(clean_f) >= 60:
            valid_sources.append((s, clean_f, f_fps))
            if len(valid_sources) >= 10:
                break
                
    if len(valid_sources) < 2:
        print(f"Warning: Fold {fold_num} has only {len(valid_sources)} valid sources.")
        continue

    # Generate 3 videos per edit type per fold (15 videos per fold = 75 total)
    # A. Clean Standardized (3 videos)
    for i in range(3):
        src, frames, fps = valid_sources[i % len(valid_sources)]
        crf = COMPRESSION_CRFS[crf_counter % len(COMPRESSION_CRFS)]
        crf_counter += 1
        out_name = f"synth_fold{fold_num}_clean_{i+1}_crf{crf}.mp4"
        out_path = SYNTH_DIR / out_name
        save_standardized_video(frames[:80], out_path, fps, crf)
        synthetic_records.append({
            "path": f"synthetic_dataset/{out_name}",
            "fold": fold_num,
            "scene": src["scene"],
            "class": "original",
            "sub_type": "clean_standardized",
            "frame_count": len(frames[:80]),
            "fps": fps,
            "crf": crf,
            "start": 0,
            "end": 0
        })

    # B. Frame Drops (3 videos: 1 single, 1 periodic, 1 burst)
    drop_types = ["single", "periodic", "burst"]
    for i, dtype in enumerate(drop_types):
        src, frames, fps = valid_sources[(i+1) % len(valid_sources)]
        crf = COMPRESSION_CRFS[crf_counter % len(COMPRESSION_CRFS)]
        crf_counter += 1
        f_copy = list(frames[:90])
        drop_pos = 40
        if dtype == "single":
            # drop frame at index 40
            edited = f_copy[:40] + f_copy[41:]
            s_f, e_f = 40, 40
        elif dtype == "periodic":
            # drop 1 every 4 frames between 30 and 50
            edited = [f for idx, f in enumerate(f_copy) if not (30 <= idx < 50 and idx % 4 == 0)]
            s_f, e_f = 30, 50
        elif dtype == "burst":
            # drop 4 consecutive frames (40..43)
            edited = f_copy[:40] + f_copy[44:]
            s_f, e_f = 40, 43
            
        out_name = f"synth_fold{fold_num}_framedrop_{dtype}_crf{crf}.mp4"
        out_path = SYNTH_DIR / out_name
        save_standardized_video(edited, out_path, fps, crf)
        synthetic_records.append({
            "path": f"synthetic_dataset/{out_name}",
            "fold": fold_num,
            "scene": src["scene"],
            "class": "frame_drop",
            "sub_type": f"drop_{dtype}",
            "frame_count": len(edited),
            "fps": fps,
            "crf": crf,
            "start": s_f,
            "end": e_f
        })

    # C. Scene Cuts (3 videos: cut to another scene of SAME fold)
    for i in range(3):
        src1, frames1, fps1 = valid_sources[i % len(valid_sources)]
        src2, frames2, fps2 = valid_sources[(i + 1) % len(valid_sources)]
        crf = COMPRESSION_CRFS[crf_counter % len(COMPRESSION_CRFS)]
        crf_counter += 1
        
        # 40 frames from scene 1 + 40 frames from scene 2
        edited = frames1[:40] + frames2[:40]
        out_name = f"synth_fold{fold_num}_scenecut_{i+1}_crf{crf}.mp4"
        out_path = SYNTH_DIR / out_name
        save_standardized_video(edited, out_path, fps1, crf)
        synthetic_records.append({
            "path": f"synthetic_dataset/{out_name}",
            "fold": fold_num,
            "scene": f"{src1['scene']}_{src2['scene']}",
            "class": "scene_cut",
            "sub_type": "scene_cut",
            "frame_count": len(edited),
            "fps": fps1,
            "crf": crf,
            "start": 40,
            "end": 41
        })

    # D. Short Insertions (3 videos: 5-25 frames inserted from another scene of SAME fold)
    insert_lens = [8, 15, 24]
    for i, ins_l in enumerate(insert_lens):
        src1, frames1, fps1 = valid_sources[i % len(valid_sources)]
        src2, frames2, fps2 = valid_sources[(i + 1) % len(valid_sources)]
        crf = COMPRESSION_CRFS[crf_counter % len(COMPRESSION_CRFS)]
        crf_counter += 1
        
        donor_block = frames2[20: 20 + ins_l]
        edited = frames1[:35] + donor_block + frames1[35:70]
        out_name = f"synth_fold{fold_num}_insertion_len{ins_l}_crf{crf}.mp4"
        out_path = SYNTH_DIR / out_name
        save_standardized_video(edited, out_path, fps1, crf)
        synthetic_records.append({
            "path": f"synthetic_dataset/{out_name}",
            "fold": fold_num,
            "scene": f"{src1['scene']}_{src2['scene']}",
            "class": "insertion",
            "sub_type": f"short_insertion_{ins_l}",
            "frame_count": len(edited),
            "fps": fps1,
            "crf": crf,
            "start": 36,
            "end": 35 + ins_l
        })

    # E. Short Deletions (3 videos: 1 micro [1-5 frames], 2 macro [5-25 frames])
    del_lens = [3, 10, 20]
    for i, d_l in enumerate(del_lens):
        src, frames, fps = valid_sources[(i+2) % len(valid_sources)]
        crf = COMPRESSION_CRFS[crf_counter % len(COMPRESSION_CRFS)]
        crf_counter += 1
        
        edited = frames[:35] + frames[35 + d_l: 80 + d_l]
        out_name = f"synth_fold{fold_num}_deletion_len{d_l}_crf{crf}.mp4"
        out_path = SYNTH_DIR / out_name
        save_standardized_video(edited, out_path, fps, crf)
        synthetic_records.append({
            "path": f"synthetic_dataset/{out_name}",
            "fold": fold_num,
            "scene": src["scene"],
            "class": "deletion",
            "sub_type": f"short_deletion_{d_l}",
            "frame_count": len(edited),
            "fps": fps,
            "crf": crf,
            "start": 36,
            "end": 36 + d_l - 1
        })

with open(OUT_DIR / "synthetic_videos_manifest.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["path", "fold", "scene", "class", "sub_type", "frame_count", "fps", "crf", "start", "end"])
    writer.writeheader()
    writer.writerows(synthetic_records)

print(f"\nGenerated {len(synthetic_records)} synthetic videos across 5 folds in {SYNTH_DIR}.")

# Print proof of compression level counts per class
print("\n==================== SYNTHETIC COMPRESSION LEVEL COUNTS PER CLASS ====================")
comp_table = defaultdict(lambda: Counter())
for r in synthetic_records:
    comp_table[r["class"]][f"CRF_{r['crf']}"] += 1

print(f"{'Class':<16} | {'CRF 18 (High)':<15} | {'CRF 23 (Med)':<15} | {'CRF 28 (Low)':<15} | {'Total':<8}")
print("-" * 75)
for cls in sorted(comp_table.keys()):
    c18 = comp_table[cls]["CRF_18"]
    c23 = comp_table[cls]["CRF_23"]
    c28 = comp_table[cls]["CRF_28"]
    tot = c18 + c23 + c28
    print(f"{cls:<16} | {c18:<15} | {c23:<15} | {c28:<15} | {tot:<8}")
