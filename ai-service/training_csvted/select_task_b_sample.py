import csv
import json
from pathlib import Path
from collections import Counter

CSV_INV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")

with open(CSV_INV, "r", encoding="utf-8") as f:
    inventory = list(csv.DictReader(f))

# Goal: up to 200 videos, max 2 per scene, balanced across classes:
# 20 Insertion (all available, 100% EOP)
# Target: 80 Deletion (10 EOP + 70 Short)
# Target: 80 Duplication (10 EOP + 70 Short)
# Total = 180 videos (maximum possible with 90 scenes and <= 2 per scene)

scene_usage = Counter()
selected = []

# 1. Insertion (20 videos)
ins_vids = sorted([r for r in inventory if r["label"] == "insertion"], key=lambda x: x["path"])
for v in ins_vids:
    if scene_usage[v["scene_id"]] < 2:
        selected.append(v)
        scene_usage[v["scene_id"]] += 1

# 2. EOP Deletion (10) and EOP Duplication (10)
del_eop = sorted([r for r in inventory if r["set"] == "EOP-Frame-Deletion"], key=lambda x: x["path"])
dup_eop = sorted([r for r in inventory if r["set"] == "EOP-Frame-Duplication"], key=lambda x: x["path"])

chosen_del_eop = 0
for v in del_eop:
    if scene_usage[v["scene_id"]] < 2 and chosen_del_eop < 10:
        selected.append(v)
        scene_usage[v["scene_id"]] += 1
        chosen_del_eop += 1

chosen_dup_eop = 0
for v in dup_eop:
    if scene_usage[v["scene_id"]] < 2 and chosen_dup_eop < 10:
        selected.append(v)
        scene_usage[v["scene_id"]] += 1
        chosen_dup_eop += 1

# 3. Interleaved Short Deletion and Short Duplication to balance both equally
del_short = sorted([r for r in inventory if r["set"] == "Frame-Deletion"], key=lambda x: x["path"])
dup_short = sorted([r for r in inventory if r["set"] == "Frame-Duplication"], key=lambda x: x["path"])

chosen_del_short = 0
chosen_dup_short = 0

# Round 1: pick 1 video per scene that has usage 0, alternating
for v in del_short:
    if chosen_del_short < 70 and scene_usage[v["scene_id"]] == 0:
        selected.append(v)
        scene_usage[v["scene_id"]] += 1
        chosen_del_short += 1

for v in dup_short:
    if chosen_dup_short < 70 and scene_usage[v["scene_id"]] == 0:
        selected.append(v)
        scene_usage[v["scene_id"]] += 1
        chosen_dup_short += 1

# Round 2: pick where usage == 1, alternating
for v in dup_short:
    if v not in selected and chosen_dup_short < 70 and scene_usage[v["scene_id"]] < 2:
        selected.append(v)
        scene_usage[v["scene_id"]] += 1
        chosen_dup_short += 1

for v in del_short:
    if v not in selected and chosen_del_short < 70 and scene_usage[v["scene_id"]] < 2:
        selected.append(v)
        scene_usage[v["scene_id"]] += 1
        chosen_del_short += 1

tot_del = chosen_del_eop + chosen_del_short
tot_dup = chosen_dup_eop + chosen_dup_short
tot_ins = len([v for v in selected if v["label"] == "insertion"])

print(f"Balanced Stratified Sample:")
print(f"  Insertion:   {tot_ins:3d} (all EOP)")
print(f"  Deletion:    {tot_del:3d} ({chosen_del_eop} EOP + {chosen_del_short} Short)")
print(f"  Duplication: {tot_dup:3d} ({chosen_dup_eop} EOP + {chosen_dup_short} Short)")
print(f"Total Selected: {len(selected)} videos")

scene_counts = Counter(v["scene_id"] for v in selected)
max_per_scene = max(scene_counts.values())
print(f"Distinct scenes: {len(scene_counts)} / 92")
print(f"Max videos per scene: {max_per_scene} (Constraint <= 2: {'PASSED' if max_per_scene <= 2 else 'FAILED'})")

tot_sample_frames = sum(int(v["frame_count"]) for v in selected)
tot_sample_dur = sum(float(v["duration"]) for v in selected)
print(f"Total frames in sample: {tot_sample_frames} frames ({tot_sample_dur/3600:.2f} hours)")

# Exact time estimates
time_est_sec_5w = tot_sample_frames / 291.67
time_est_sec_1w = tot_sample_frames / 68.63

print(f"\nESTIMATED TIME TO RUN TASK B INFERENCE:")
print(f"  Single worker (1 process @ 68.6 FPS): {time_est_sec_1w:.1f}s ({time_est_sec_1w/60:.1f} minutes)")
print(f"  Multi-process (5 workers @ 291.7 FPS): {time_est_sec_5w:.1f}s ({time_est_sec_5w/60:.1f} minutes)")

with open(OUT_DIR / "task_b_sample_balanced.json", "w") as f:
    json.dump(selected, f, indent=2)

print(f"Saved balanced sample list to {OUT_DIR / 'task_b_sample_balanced.json'}")
