import sys
import os
import csv
import json
import random
import re
from pathlib import Path
from collections import defaultdict, Counter

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
VIFFD_ROOT = Path("/Users/tahasmacbook/fyp_data/external/VIFFD")
OUT_DIR = AI_SERVICE / "training_csvted"

with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
    csvted_inv = list(csv.DictReader(f))

with open(OUT_DIR / "scene_fold_assignments.json", "r", encoding="utf-8") as f:
    fold_data = json.load(f)
csvted_scene_to_fold = fold_data["scene_to_fold_csvted"]
viffd_scene_to_fold = fold_data["scene_to_fold_viffd_train"]
leaked_scenes = set(fold_data.get("leaked_scenes_excluded", ["baby 3", "anwar walk 2"]))

# Dedupe VIFFD clean train files to exactly ONE canonical file per scene
train_dir = VIFFD_ROOT / "Training Data"
viffd_scene_files = defaultdict(list)
if train_dir.exists():
    for f in sorted(os.listdir(train_dir)):
        if f.startswith("."): continue
        stem = Path(f).stem.lower().strip()
        stem = re.sub(r'\s*\(\s*1\s*\)$', '', stem)
        if stem in leaked_scenes: continue
        if stem in viffd_scene_to_fold:
            viffd_scene_files[stem].append(f)

viffd_canonical_files = {}
for sc, files in viffd_scene_files.items():
    # Prefer .avi and no (1)
    files.sort(key=lambda x: (1 if "(1)" in x else 0, 0 if x.endswith(".avi") else 1, x))
    viffd_canonical_files[sc] = files[0]

print(f"Total unique VIFFD clean training scenes: {len(viffd_canonical_files)}")

# 1. Group CSVTED videos by class and fold
csvted_groups = defaultdict(lambda: defaultdict(list))
for r in csvted_inv:
    cls = r["label"]
    norm = re.sub(r'\s+', ' ', r["scene_id"].strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    sc = norm[:m.start()].strip() if m else norm
    fold = csvted_scene_to_fold[sc]
    r["assigned_fold"] = fold
    r["source_type"] = "csvted"
    csvted_groups[cls][fold].append(r)

rng = random.Random(42)
crfs = [18, 23, 28]

assigned_manifest = []

# (a) Deletion and Duplication: 1 CRF per video, balanced per class per fold
for cls in ["deletion", "duplication"]:
    for fold in range(1, 6):
        vlist = csvted_groups[cls][fold]
        vlist.sort(key=lambda x: x["path"])
        perm = list(range(len(vlist)))
        rng.shuffle(perm)
        for rank, idx in enumerate(perm):
            item = dict(vlist[idx])
            item["assigned_crf"] = crfs[rank % 3]
            item["instance_id"] = f"{Path(item['path']).stem}_crf{item['assigned_crf']}"
            assigned_manifest.append(item)

# (b) Insertion: encode EACH insertion video at ALL 3 CRFs
for fold in range(1, 6):
    vlist = csvted_groups["insertion"][fold]
    vlist.sort(key=lambda x: x["path"])
    for item_raw in vlist:
        for crf in crfs:
            item = dict(item_raw)
            item["assigned_crf"] = crf
            item["instance_id"] = f"{Path(item['path']).stem}_crf{crf}"
            assigned_manifest.append(item)

# (c) VIFFD clean videos: exactly 1 file per scene, balanced per fold across CRFs
viffd_by_fold = defaultdict(list)
for sc, fname in viffd_canonical_files.items():
    fold = viffd_scene_to_fold[sc]
    viffd_by_fold[fold].append({
        "path": f"VIFFD_Training/{fname}",
        "full_path": str(train_dir / fname),
        "label": "original",
        "assigned_fold": fold,
        "source_type": "viffd",
        "scene_id": sc
    })

for fold in range(1, 6):
    vlist = viffd_by_fold[fold]
    vlist.sort(key=lambda x: x["path"])
    perm = list(range(len(vlist)))
    rng.shuffle(perm)
    for rank, idx in enumerate(perm):
        item = dict(vlist[idx])
        item["assigned_crf"] = crfs[rank % 3]
        item["instance_id"] = f"{Path(item['path']).stem}_crf{item['assigned_crf']}"
        assigned_manifest.append(item)

# Save updated manifest
manifest_file = OUT_DIR / "real_videos_recompression_manifest_v2.csv"
keys = ["instance_id", "path", "source_type", "label", "assigned_fold", "assigned_crf", "scene_id"]
with open(manifest_file, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    for r in assigned_manifest:
        w.writerow(r)

print(f"Total entries in updated manifest: {len(assigned_manifest)}")

# Compute Video Counts per Class x CRF
video_counts = defaultdict(Counter)
for r in assigned_manifest:
    video_counts[r["label"]][r["assigned_crf"]] += 1

print("\n================ VIDEO COUNTS PER CLASS x CRF ================")
print("Class | CRF 18 | CRF 23 | CRF 28 | Total Videos")
print("-" * 50)
for cls in ["deletion", "duplication", "insertion", "original"]:
    c = video_counts[cls]
    print(f"{cls:<12} | {c[18]:^6} | {c[23]:^6} | {c[28]:^6} | {sum(c.values())}")

# Compute Real Window Counts per Class x CRF
# Load real windows manifest
real_win = list(csv.DictReader(open(OUT_DIR / "real_windows_junction_only_unified.csv")))
# Map path to list of assigned CRFs
path_to_crfs = defaultdict(list)
for r in assigned_manifest:
    if r["source_type"] == "csvted":
        path_to_crfs[r["path"]].append(r["assigned_crf"])

window_counts = defaultdict(Counter)
for w in real_win:
    p = w["path"]
    cls = w["class"]
    crf_list = path_to_crfs.get(p, [])
    for crf in crf_list:
        window_counts[cls][crf] += 1

# For VIFFD clean videos, estimate windows (T=32, stride=8)
# Each VIFFD clean video has ~180-240 frames -> ~20-27 windows
viffd_window_counts = Counter()
for r in assigned_manifest:
    if r["source_type"] == "viffd":
        # we will extract exact frame counts or average ~22 windows
        crf = r["assigned_crf"]
        viffd_window_counts[crf] += 22

print("\n================ REAL WINDOW COUNTS PER CLASS x CRF ================")
print("Class | CRF 18 | CRF 23 | CRF 28 | Total Windows")
print("-" * 50)
for cls in ["deletion", "duplication", "insertion"]:
    c = window_counts[cls]
    print(f"{cls:<12} | {c[18]:^6} | {c[23]:^6} | {c[28]:^6} | {sum(c.values())}")
print(f"{'original(est)':<12} | {viffd_window_counts[18]:^6} | {viffd_window_counts[23]:^6} | {viffd_window_counts[28]:^6} | {sum(viffd_window_counts.values())}")
