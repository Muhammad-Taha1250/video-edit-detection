import csv
import json
import ast
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")
manifest = list(csv.DictReader(open(OUT_DIR / "synthetic_v3_manifest.csv")))

classes = ["original", "deletion", "insertion", "scene_cut", "frame_drop"]
by_fps = defaultdict(Counter)
by_src = defaultdict(Counter)
scene_usage = defaultdict(Counter)

for r in manifest:
    cls = r["class"]
    by_fps[cls][r["fps_group"]] += 1
    by_src[cls][r["source_dataset"]] += 1
    scene_usage[cls][r["source_scene"]] += 1

print("================ SYNTHETIC DATASET V3 SUMMARY ================")
print(f"Total clips generated: {len(manifest)}")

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
    counts = list(scene_usage[cls].values())
    print(f"{cls:<12} | {min(counts):^3} | {np.mean(counts):^4.2f} | {max(counts):^3}")

T = 32
STRIDE = 8
MARGIN = 32

window_counts = defaultdict(lambda: defaultdict(Counter))
for r in manifest:
    fold = int(r["fold"])
    c_cls = r["class"]
    N = int(r["final_frames"])
    raw_junc = r["junctions"]
    junctions = ast.literal_eval(raw_junc) if raw_junc else []
    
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

out_summary = {
    "total_clips": len(manifest),
    "fps_mix": {cls: dict(by_fps[cls]) for cls in classes},
    "source_mix": {cls: dict(by_src[cls]) for cls in classes},
    "scene_usage": {cls: {"mean": round(float(np.mean(list(scene_usage[cls].values()))), 2), "max": int(max(scene_usage[cls].values()))} for cls in classes},
    "overall_window_counts": {cls: dict(totals[cls]) for cls in classes},
    "per_fold_counts": {fold: {cls: dict(window_counts[fold][cls]) for cls in classes} for fold in range(1, 6)}
}
with open(OUT_DIR / "synthetic_v3_window_counts.json", "w", encoding="utf-8") as f:
    json.dump(out_summary, f, indent=2)
