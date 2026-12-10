import os
import sys
import csv
import json
import re
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
VIFFD_ROOT = Path("/Users/tahasmacbook/fyp_data/external/viffd")
OUT_DIR = AI_SERVICE / "training_csvted"

T = 32
STRIDE = 8
MARGIN = 32

def get_base_scene(raw):
    norm = re.sub(r'\s+', ' ', raw.strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    if m:
        return norm[:m.start()].strip()
    return norm

def get_viffd_scene_id(fname):
    stem = Path(fname).stem.lower().strip()
    stem = re.sub(r'\s*\(\s*1\s*\)$', '', stem)
    return stem

# ======================================================================
# 1. ASSIGN REAL FOLDS (CSVTED UNCHANGED + VIFFD ROUND-ROBIN)
# ======================================================================
# Re-generate exact scene_to_fold map using StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
    inventory = list(csv.DictReader(f))

X_idx = np.arange(len(inventory))
y_labels = np.array([r["label"] for r in inventory])
groups_scene = np.array([get_base_scene(r["scene_id"]) for r in inventory])

from sklearn.model_selection import StratifiedGroupKFold
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

scene_to_fold = {}
fold_to_scenes = defaultdict(set)

for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X_idx, y_labels, groups_scene), 1):
    val_scenes = set(groups_scene[val_idx])
    for sc in val_scenes:
        scene_to_fold[sc] = fold_idx
        fold_to_scenes[fold_idx].add(sc)

# Load VIFFD clean scenes
train_dir = VIFFD_ROOT / "Training Data"
test_dir = VIFFD_ROOT / "Testing Data"

viffd_train_files = [f for f in os.listdir(train_dir) if not f.startswith(".")] if train_dir.exists() else []
viffd_test_files = [f for f in os.listdir(test_dir) if not f.startswith(".")] if test_dir.exists() else []

# Leaked scenes to strictly exclude from training
LEAKED_SCENES = {"anwar walk 2", "baby 3"}

viffd_train_scenes = sorted(list({get_viffd_scene_id(f) for f in viffd_train_files if get_viffd_scene_id(f) not in LEAKED_SCENES}))
viffd_test_scenes = sorted(list({get_viffd_scene_id(f) for f in viffd_test_files}))

# Assign VIFFD train scenes round-robin across folds 1..5 by sorted scene id
viffd_scene_to_fold = {}
for idx, sc in enumerate(viffd_train_scenes):
    f_num = (idx % 5) + 1
    viffd_scene_to_fold[sc] = f_num
    fold_to_scenes[f_num].add(f"viffd_{sc}")

# Save full fold assignments
fold_assignment_record = {
    "csvted_scenes_count": len(scene_to_fold),
    "viffd_clean_train_scenes_count": len(viffd_train_scenes),
    "leaked_scenes_excluded": list(LEAKED_SCENES),
    "viffd_test_scenes_count": len(viffd_test_scenes),
    "scene_to_fold_csvted": scene_to_fold,
    "scene_to_fold_viffd_train": viffd_scene_to_fold,
    "viffd_test_scenes": viffd_test_scenes,
    "scenes_per_fold": {f"Fold_{k}": sorted(list(fold_to_scenes[k])) for k in range(1, 6)}
}

with open(OUT_DIR / "scene_fold_assignments.json", "w", encoding="utf-8") as f:
    json.dump(fold_assignment_record, f, indent=2)

print("\n==================== 1. REAL FOLD ASSIGNMENTS ====================")
print(f"CSVTED base scenes assigned:       {len(scene_to_fold)} (all in Folds 1..5)")
print(f"VIFFD clean train scenes assigned: {len(viffd_train_scenes)} (round-robin in Folds 1..5)")
print(f"VIFFD leaked scenes excluded:      {list(LEAKED_SCENES)}")
print(f"VIFFD test scenes (test-only):     {len(viffd_test_scenes)}")

# Verify mutual exclusivity of folds
all_fold_scenes = []
for k in range(1, 6):
    all_fold_scenes.extend(list(fold_to_scenes[k]))
assert len(all_fold_scenes) == len(set(all_fold_scenes)), "ERROR: Overlapping scenes detected across folds!"
print(f"PROOF: Total {len(all_fold_scenes)} scenes across 5 folds are 100% mutually disjoint (each scene in exactly one fold).\n")

# ======================================================================
# 2. REAL WINDOWS (TWO LABEL SCHEMES: JUNCTION-ONLY VS PLAIN-OVERLAP)
# ======================================================================
with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
    inventory = list(csv.DictReader(f))

windows_junction_only = []
windows_plain_overlap = []

stats_junction_only = defaultdict(lambda: Counter())
stats_plain_overlap = defaultdict(lambda: Counter())

for r in inventory:
    rel_path = r["path"]
    cls = r["label"]
    vset = r["set"]
    is_eop = "EOP" in vset
    sc = get_base_scene(r["scene_id"])
    fold = scene_to_fold[sc]
    N = int(r["frame_count"])
    s = int(r["start"])
    e = int(r["end"])
    
    num_windows = max(0, (N - T) // STRIDE + 1)
    
    # Identify clean intervals for this video
    clean_intervals = []
    if cls == "deletion":
        if (s - MARGIN - 1) >= 1: clean_intervals.append((1, s - MARGIN - 1))
        if (s + MARGIN) <= N: clean_intervals.append((s + MARGIN, N))
    elif cls in ["duplication", "insertion"]:
        if (s - MARGIN - 1) >= 1: clean_intervals.append((1, s - MARGIN - 1))
        if (e + MARGIN + 1) <= N: clean_intervals.append((e + MARGIN + 1, N))
        
    for k in range(num_windows):
        w_s = k * STRIDE + 1
        w_e = k * STRIDE + T
        
        # Check clean window condition (must lie entirely inside one of the clean intervals)
        is_clean = any(c_start <= w_s and w_e <= c_end for (c_start, c_end) in clean_intervals)
        
        # Check edit window condition
        if cls == "deletion":
            is_edit = (w_s <= s - 1 and w_e >= s)
            is_junc = is_edit
            is_int = False
        else:
            is_edit = max(w_s, s) <= min(w_e, e)
            has_entry = (w_s <= s - 1 and w_e >= s) if s > 1 else (w_s <= 1 and w_e >= 1)
            has_exit = (w_s <= e and w_e >= e + 1) if e < N else (w_s <= N and w_e >= N)
            is_junc = has_entry or has_exit
            is_int = is_edit and not is_junc
            
        win_info = {
            "path": rel_path,
            "scene": sc,
            "fold": fold,
            "class": cls,
            "window_idx": k,
            "start_frame": w_s,
            "end_frame": w_e,
            "is_eop": is_eop
        }
        
        # Scheme 1: Junction-only for long edits
        # For long (EOP) edits label ONLY windows containing a junction as edit class and mark interior windows "ignore"
        if is_clean:
            sch1_label = "original"
            sch1_ignore = 0
            sch1_type = "clean"
        elif is_edit:
            if is_eop:
                if is_junc:
                    sch1_label = cls
                    sch1_ignore = 0
                    sch1_type = "junction"
                else:
                    sch1_label = "ignore"
                    sch1_ignore = 1
                    sch1_type = "interior_ignored"
            else:
                sch1_label = cls
                sch1_ignore = 0
                sch1_type = "junction" if is_junc else "interior_short"
        else:
            # In buffer zone around junctions (neither clean margin nor edit)
            sch1_label = "buffer_ignore"
            sch1_ignore = 1
            sch1_type = "margin_buffer"
            
        w_sch1 = dict(win_info)
        w_sch1["label"] = sch1_label
        w_sch1["is_ignore"] = sch1_ignore
        w_sch1["window_type"] = sch1_type
        windows_junction_only.append(w_sch1)
        stats_junction_only[fold][sch1_label] += 1
        
        # Scheme 2: Plain Overlap rule
        if is_clean:
            sch2_label = "original"
            sch2_ignore = 0
            sch2_type = "clean"
        elif is_edit:
            sch2_label = cls
            sch2_ignore = 0
            sch2_type = "edit_overlap"
        else:
            sch2_label = "buffer_ignore"
            sch2_ignore = 1
            sch2_type = "margin_buffer"
            
        w_sch2 = dict(win_info)
        w_sch2["label"] = sch2_label
        w_sch2["is_ignore"] = sch2_ignore
        w_sch2["window_type"] = sch2_type
        windows_plain_overlap.append(w_sch2)
        stats_plain_overlap[fold][sch2_label] += 1

# Save both window manifests
with open(OUT_DIR / "real_windows_junction_only.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["path", "scene", "fold", "class", "window_idx", "start_frame", "end_frame", "is_eop", "label", "is_ignore", "window_type"])
    writer.writeheader()
    writer.writerows(windows_junction_only)

with open(OUT_DIR / "real_windows_plain_overlap.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["path", "scene", "fold", "class", "window_idx", "start_frame", "end_frame", "is_eop", "label", "is_ignore", "window_type"])
    writer.writeheader()
    writer.writerows(windows_plain_overlap)

print("Saved real_windows_junction_only.csv and real_windows_plain_overlap.csv.")

# Print comparative summary
print("\n==================== 2. REAL WINDOW COUNTS COMPARISON ====================")
print("SCHEME 1: JUNCTION-ONLY (Long EOP interior marked ignore)")
print(f"{'Fold':<8} | {'Original':<10} | {'Deletion':<10} | {'Duplication':<12} | {'Insertion':<10} | {'Ignore (EOP int)':<18} | {'Buffer Ignore':<14}")
print("-" * 95)
for f_num in range(1, 6):
    st = stats_junction_only[f_num]
    print(f"Fold {f_num:<3} | {st['original']:<10} | {st['deletion']:<10} | {st['duplication']:<12} | {st['insertion']:<10} | {st['ignore']:<18} | {st['buffer_ignore']:<14}")
tot1 = Counter()
for f_num in range(1, 6): tot1.update(stats_junction_only[f_num])
print("-" * 95)
print(f"{'Total':<8} | {tot1['original']:<10} | {tot1['deletion']:<10} | {tot1['duplication']:<12} | {tot1['insertion']:<10} | {tot1['ignore']:<18} | {tot1['buffer_ignore']:<14}")

print("\nSCHEME 2: PLAIN OVERLAP (All overlapping windows labeled edit class)")
print(f"{'Fold':<8} | {'Original':<10} | {'Deletion':<10} | {'Duplication':<12} | {'Insertion':<10} | {'Buffer Ignore':<14}")
print("-" * 75)
for f_num in range(1, 6):
    st = stats_plain_overlap[f_num]
    print(f"Fold {f_num:<3} | {st['original']:<10} | {st['deletion']:<10} | {st['duplication']:<12} | {st['insertion']:<10} | {st['buffer_ignore']:<14}")
tot2 = Counter()
for f_num in range(1, 6): tot2.update(stats_plain_overlap[f_num])
print("-" * 75)
print(f"{'Total':<8} | {tot2['original']:<10} | {tot2['deletion']:<10} | {tot2['duplication']:<12} | {tot2['insertion']:<10} | {tot2['buffer_ignore']:<14}")
