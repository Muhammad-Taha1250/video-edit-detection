import csv
import json
import re
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

INVENTORY_CSV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")

with open(INVENTORY_CSV, "r", encoding="utf-8") as f:
    inventory = list(csv.DictReader(f))

# Helper to normalize scene id
def get_base_scene(raw):
    norm = re.sub(r'\s+', ' ', raw.strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    if m:
        return norm[:m.start()].strip()
    return norm

# Precompute edit and clean windows per video
T = 32
STRIDE = 8
MARGIN = 32

video_data = []
for r in inventory:
    N = int(r["frame_count"])
    s = int(r["start"])
    e = int(r["end"])
    cls = r["label"]
    base_scene = get_base_scene(r["scene_id"])
    
    num_total_windows = max(0, (N - T) // STRIDE + 1)
    edit_win_count = 0
    for k in range(num_total_windows):
        w_start = k * STRIDE + 1
        w_end = k * STRIDE + T
        if cls == "deletion":
            if w_start <= s - 1 and w_end >= s:
                edit_win_count += 1
        elif cls in ["duplication", "insertion"]:
            if max(w_start, s) <= min(w_end, e):
                edit_win_count += 1
                
    clean_segments = []
    if cls == "deletion":
        clean_segments = [max(0, s - MARGIN - 1), max(0, N - (s + MARGIN) + 1)]
    elif cls in ["duplication", "insertion"]:
        clean_segments = [max(0, s - MARGIN - 1), max(0, N - (e + MARGIN + 1) + 1)]
        
    clean_win_count = sum([((L - T) // STRIDE + 1) if L >= T else 0 for L in clean_segments])
    
    video_data.append({
        "path": r["path"],
        "class": cls,
        "base_scene": base_scene,
        "edit_windows": edit_win_count,
        "clean_windows": clean_win_count
    })

# Setup StratifiedGroupKFold
X = np.arange(len(video_data))
y = np.array([v["class"] for v in video_data])
groups = np.array([v["base_scene"] for v in video_data])

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

fold_summaries = []

print("==================== 5-FOLD STRATIFIED GROUP K-FOLD PREVIEW ====================")
print("Grouping column: normalized base scene id (90 unique base scenes)")
print("Random seed: 42 (fixed)\n")

for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups), 1):
    val_vids = [video_data[i] for i in val_idx]
    
    # Aggregate per class for this fold (validation partition)
    class_stats = defaultdict(lambda: {
        "scenes": set(),
        "videos": 0,
        "edit_windows": 0,
        "clean_windows": 0
    })
    all_scenes = set()
    
    for v in val_vids:
        cls = v["class"]
        sc = v["base_scene"]
        class_stats[cls]["scenes"].add(sc)
        class_stats[cls]["videos"] += 1
        class_stats[cls]["edit_windows"] += v["edit_windows"]
        class_stats[cls]["clean_windows"] += v["clean_windows"]
        all_scenes.add(sc)
        
    print(f"--- FOLD {fold_idx} (Val Split: {len(val_vids)} videos across {len(all_scenes)} scenes) ---")
    header = f"{'Class':<14} | {'Scenes':<7} | {'Videos':<7} | {'Edit Windows':<13} | {'Clean Windows (Mined)':<22}"
    print(header)
    print("-" * len(header))
    
    fold_dict = {"fold": fold_idx, "total_scenes": len(all_scenes), "total_videos": len(val_vids), "classes": {}}
    
    for cls in sorted(["deletion", "duplication", "insertion"]):
        st = class_stats[cls]
        num_sc = len(st["scenes"])
        print(f"{cls:<14} | {num_sc:<7d} | {st['videos']:<7d} | {st['edit_windows']:<13d} | {st['clean_windows']:<22d}")
        fold_dict["classes"][cls] = {
            "scenes": num_sc,
            "videos": st["videos"],
            "edit_windows": st["edit_windows"],
            "clean_windows": st["clean_windows"]
        }
    print()
    fold_summaries.append(fold_dict)

with open(OUT_DIR / "stratified_group_kfold_preview.json", "w") as f:
    json.dump(fold_summaries, f, indent=2)

print(f"Saved fold preview to {OUT_DIR / 'stratified_group_kfold_preview.json'}")
