import os
import sys
import csv
import json
import re
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
OUT_DIR = AI_SERVICE / "training_csvted"

def get_base_scene(raw):
    norm = re.sub(r'\s+', ' ', raw.strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    if m:
        return norm[:m.start()].strip()
    return norm

# Load real inventory
with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
    csvted_inventory = list(csv.DictReader(f))

# Load synthetic manifest
with open(OUT_DIR / "synthetic_videos_manifest.csv", "r", encoding="utf-8") as f:
    synth_inventory = list(csv.DictReader(f))

# ======================================================================
# 1. PER-CLASS DISTRIBUTIONS OF LENGTH, FPS, AND RESOLUTION
# ======================================================================
print("\n==================== 1. REAL CSVTED PER-CLASS DISTRIBUTIONS ====================")
real_by_class = defaultdict(list)
for r in csvted_inventory:
    real_by_class[r["label"]].append({
        "fps": float(r["fps"]),
        "res": r["resolution"],
        "frames": int(r["frame_count"]),
        "duration": float(r["duration"])
    })

real_dist_report = {}
print(f"{'Class':<14} | {'N':<5} | {'FPS (min/median/max)':<22} | {'Resolutions':<25} | {'Frames (min/med/max)':<22}")
print("-" * 95)
for cls in sorted(real_by_class.keys()):
    v_list = real_by_class[cls]
    fps_vals = [v["fps"] for v in v_list]
    res_vals = Counter(v["res"] for v in v_list)
    fc_vals = [v["frames"] for v in v_list]
    
    fps_str = f"{min(fps_vals):.1f} / {np.median(fps_vals):.1f} / {max(fps_vals):.1f}"
    top_res = ", ".join([f"{k}({c})" for k, c in res_vals.most_common(2)])
    fc_str = f"{min(fc_vals)} / {int(np.median(fc_vals))} / {max(fc_vals)}"
    
    print(f"{cls:<14} | {len(v_list):<5} | {fps_str:<22} | {top_res:<25} | {fc_str:<22}")
    real_dist_report[cls] = {
        "count": len(v_list),
        "fps_min_med_max": [float(min(fps_vals)), float(np.median(fps_vals)), float(max(fps_vals))],
        "top_resolutions": dict(res_vals),
        "frames_min_med_max": [int(min(fc_vals)), int(np.median(fc_vals)), int(max(fc_vals))]
    }

print("\n==================== 2. SYNTHETIC DATASET PER-CLASS DISTRIBUTIONS ====================")
synth_by_class = defaultdict(list)
for r in synth_inventory:
    synth_by_class[r["class"]].append({
        "fps": float(r["fps"]),
        "frames": int(r["frame_count"])
    })

synth_dist_report = {}
print(f"{'Class':<14} | {'N':<5} | {'FPS (min/median/max)':<22} | {'Resolution':<15} | {'Frames (min/med/max)':<22}")
print("-" * 85)
for cls in sorted(synth_by_class.keys()):
    v_list = synth_by_class[cls]
    fps_vals = [v["fps"] for v in v_list]
    fc_vals = [v["frames"] for v in v_list]
    
    fps_str = f"{min(fps_vals):.1f} / {np.median(fps_vals):.1f} / {max(fps_vals):.1f}"
    fc_str = f"{min(fc_vals)} / {int(np.median(fc_vals))} / {max(fc_vals)}"
    
    print(f"{cls:<14} | {len(v_list):<5} | {fps_str:<22} | {'320-res standard':<15} | {fc_str:<22}")
    synth_dist_report[cls] = {
        "count": len(v_list),
        "fps_min_med_max": [float(min(fps_vals)), float(np.median(fps_vals)), float(max(fps_vals))],
        "resolution": "320-res standard",
        "frames_min_med_max": [int(min(fc_vals)), int(np.median(fc_vals)), int(max(fc_vals))]
    }

# ======================================================================
# 3. CLEAN-REAL VS CLEAN-SYNTHETIC DISCRIMINATOR
# ======================================================================
# Objective: Train a classifier to predict whether a clean clip is REAL or SYNTHETIC
# using metadata strictly WITHOUT frame count or duration.
# Features: [fps, width, height, container]
container_map = {"mp4": 0, "mov": 1, "avi": 2}

disc_X = []
disc_y = []
disc_groups = []

# Take real clean clips (from CSVTED videos that have clean segments)
for r in csvted_inventory:
    fps = float(r["fps"])
    w, h = map(int, r["resolution"].split("x"))
    cont = container_map.get(r["container"].lower(), 0)
    sc = get_base_scene(r["scene_id"])
    
    disc_X.append([fps, w, h, cont])
    disc_y.append("real")
    disc_groups.append(sc)

# Take synthetic clean clips (class = 'original')
for r in synth_inventory:
    fps = float(r["fps"])
    w, h = 320, 180 # standardized 320-scale
    cont = 0 # mp4
    sc = r["scene"]
    
    disc_X.append([fps, w, h, cont])
    disc_y.append("synthetic")
    disc_groups.append(sc)

X_d = np.array(disc_X, dtype=np.float32)
y_d = np.array(disc_y)
groups_d = np.array(disc_groups)

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.empty(len(y_d), dtype=object)

for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X_d, y_d, groups_d), 1):
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    rf.fit(X_d[train_idx], y_d[train_idx])
    oof_preds[val_idx] = rf.predict(X_d[val_idx])

acc_disc = accuracy_score(y_d, oof_preds) * 100.0
bal_acc_disc = balanced_accuracy_score(y_d, oof_preds) * 100.0

prior_counts = Counter(y_d)
majority_class = prior_counts.most_common(1)[0][0]
majority_prior = (prior_counts[majority_class] / len(y_d)) * 100.0
balanced_chance = 50.0

recall_real = np.mean(oof_preds[y_d == "real"] == "real") * 100.0
recall_synth = np.mean(oof_preds[y_d == "synthetic"] == "synthetic") * 100.0

rf_full = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
rf_full.fit(X_d, y_d)
feat_names = ["fps", "width", "height", "container"]
importances = dict(zip(feat_names, [round(float(v), 4) for v in rf_full.feature_importances_]))

print("\n==================== 3. CLEAN-REAL VS CLEAN-SYNTHETIC DISCRIMINATOR ====================")
print(f"Total samples: {len(y_d)} (Real: {prior_counts['real']}, Synthetic: {prior_counts['synthetic']})")
print(f"Features: {feat_names} (Strictly NO frame count, NO duration)")
print(f"Majority-class Prior: {majority_prior:.2f}% (Class '{majority_class}')")
print(f"Balanced Chance:      {balanced_chance:.2f}%")
print(f"Overall Accuracy:     {acc_disc:.2f}%")
print(f"Balanced Accuracy:    {bal_acc_disc:.2f}%")
print(f"Recall Real:          {recall_real:.2f}%")
print(f"Recall Synthetic:     {recall_synth:.2f}%")
print(f"Feature Importances:  {importances}")

output_report = {
    "real_distributions": real_dist_report,
    "synthetic_distributions": synth_dist_report,
    "clean_real_vs_synthetic_discriminator": {
        "n_samples": len(y_d),
        "majority_class": majority_class,
        "majority_prior_pct": round(majority_prior, 2),
        "balanced_chance_pct": round(balanced_chance, 2),
        "overall_accuracy_pct": round(acc_disc, 2),
        "balanced_accuracy_pct": round(bal_acc_disc, 2),
        "recall_real": round(recall_real, 2),
        "recall_synthetic": round(recall_synth, 2),
        "feature_importances": importances
    }
}

with open(OUT_DIR / "shortcut_checks_results.json", "w", encoding="utf-8") as f:
    json.dump(output_report, f, indent=2)
