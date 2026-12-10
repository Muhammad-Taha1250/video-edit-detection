import os
import sys
import csv
import json
import re
from pathlib import Path
from collections import defaultdict

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
OUT_DIR = AI_SERVICE / "training_csvted"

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

# Count clean segments of length >= 160
fold_clean_segs = defaultdict(list)

for r in csvted_inventory:
    sc = get_base_scene(r["scene_id"])
    fold = csvted_scene_to_fold.get(sc)
    if fold is None:
        continue
    
    s = int(r["start"])
    e = int(r["end"])
    N = int(r["frame_count"])
    
    # Margin 32 frames around edit
    # Segment 1: before edit [0 .. s - 33]
    len1 = (s - 32)
    if len1 >= 160:
        fold_clean_segs[fold].append({"video": r["path"], "scene": sc, "seg": (0, len1), "len": len1})
    
    # Segment 2: after edit [e + 32 .. N]
    len2 = N - (e + 32)
    if len2 >= 160:
        fold_clean_segs[fold].append({"video": r["path"], "scene": sc, "seg": (e + 32, N), "len": len2})

print("Available clean segments >= 160 frames from CSVTED per fold:")
for k in range(1, 6):
    total_len = sum(s["len"] for s in fold_clean_segs[k])
    unique_scenes = len(set(s["scene"] for s in fold_clean_segs[k]))
    print(f"  Fold {k}: {len(fold_clean_segs[k])} segments across {unique_scenes} scenes (total frames: {total_len})")
