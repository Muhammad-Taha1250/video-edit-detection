import csv
import json
import re
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score

CSV_INV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")

with open(CSV_INV, "r", encoding="utf-8") as f:
    inventory = list(csv.DictReader(f))

def get_base_scene(raw):
    norm = re.sub(r'\s+', ' ', raw.strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    if m:
        return norm[:m.start()].strip()
    return norm

container_map = {"mp4": 0, "mov": 1, "avi": 2}
feat_names = ["fps", "width", "height", "container"]

# ======================================================================
# 1. THREE-CLASS EVALUATION (Deletion vs Duplication vs Insertion)
# ======================================================================
X_3c = []
y_3c = []
groups_3c = []

for r in inventory:
    fps = float(r["fps"])
    w, h = map(int, r["resolution"].split("x"))
    cont = container_map.get(r["container"].lower(), 0)
    
    # Strictly NO frame_count and NO duration
    X_3c.append([fps, w, h, cont])
    y_3c.append(r["label"])
    groups_3c.append(get_base_scene(r["scene_id"]))

X_3c = np.array(X_3c, dtype=np.float32)
y_3c = np.array(y_3c)
groups_3c = np.array(groups_3c)
classes_3c = sorted(list(set(y_3c))) # ['deletion', 'duplication', 'insertion']

sgkf_3c = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
oof_3c = np.empty(len(y_3c), dtype=object)

for fold_idx, (train_idx, val_idx) in enumerate(sgkf_3c.split(X_3c, y_3c, groups_3c), 1):
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    rf.fit(X_3c[train_idx], y_3c[train_idx])
    oof_3c[val_idx] = rf.predict(X_3c[val_idx])

# Baseline chances for 3-class
prior_counts_3c = Counter(y_3c)
majority_class_3c = prior_counts_3c.most_common(1)[0][0]
majority_prior_3c = (prior_counts_3c[majority_class_3c] / len(y_3c)) * 100.0
balanced_chance_3c = (1.0 / len(classes_3c)) * 100.0

overall_acc_3c = accuracy_score(y_3c, oof_3c) * 100.0
balanced_acc_3c = balanced_accuracy_score(y_3c, oof_3c) * 100.0

recall_3c = {}
for c in classes_3c:
    mask = (y_3c == c)
    recall_3c[c] = round(float(np.mean(oof_3c[mask] == c)) * 100.0, 2)

rf_3c_full = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
rf_3c_full.fit(X_3c, y_3c)
imp_3c = dict(zip(feat_names, [round(float(v), 4) for v in rf_3c_full.feature_importances_]))
cm_3c = confusion_matrix(y_3c, oof_3c, labels=classes_3c).tolist()

# ======================================================================
# 2. TWO-CLASS EVALUATION (Deletion vs Duplication Only)
# ======================================================================
X_2c = []
y_2c = []
groups_2c = []

for r in inventory:
    if r["label"] not in ["deletion", "duplication"]:
        continue
    fps = float(r["fps"])
    w, h = map(int, r["resolution"].split("x"))
    cont = container_map.get(r["container"].lower(), 0)
    
    # Strictly NO frame_count and NO duration
    X_2c.append([fps, w, h, cont])
    y_2c.append(r["label"])
    groups_2c.append(get_base_scene(r["scene_id"]))

X_2c = np.array(X_2c, dtype=np.float32)
y_2c = np.array(y_2c)
groups_2c = np.array(groups_2c)
classes_2c = sorted(list(set(y_2c))) # ['deletion', 'duplication']

sgkf_2c = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
oof_2c = np.empty(len(y_2c), dtype=object)

for fold_idx, (train_idx, val_idx) in enumerate(sgkf_2c.split(X_2c, y_2c, groups_2c), 1):
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    rf.fit(X_2c[train_idx], y_2c[train_idx])
    oof_2c[val_idx] = rf.predict(X_2c[val_idx])

prior_counts_2c = Counter(y_2c)
majority_class_2c = prior_counts_2c.most_common(1)[0][0]
majority_prior_2c = (prior_counts_2c[majority_class_2c] / len(y_2c)) * 100.0
balanced_chance_2c = 50.0

overall_acc_2c = accuracy_score(y_2c, oof_2c) * 100.0
balanced_acc_2c = balanced_accuracy_score(y_2c, oof_2c) * 100.0

recall_2c = {}
for c in classes_2c:
    mask = (y_2c == c)
    recall_2c[c] = round(float(np.mean(oof_2c[mask] == c)) * 100.0, 2)

rf_2c_full = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
rf_2c_full.fit(X_2c, y_2c)
imp_2c = dict(zip(feat_names, [round(float(v), 4) for v in rf_2c_full.feature_importances_]))
cm_2c = confusion_matrix(y_2c, oof_2c, labels=classes_2c).tolist()

output_data = {
    "three_class": {
        "n_samples": len(y_3c),
        "majority_prior_pct": round(majority_prior_3c, 2),
        "majority_class": majority_class_3c,
        "balanced_chance_pct": round(balanced_chance_3c, 2),
        "overall_accuracy_pct": round(overall_acc_3c, 2),
        "balanced_accuracy_pct": round(balanced_acc_3c, 2),
        "per_class_recall": recall_3c,
        "feature_importances": imp_3c,
        "confusion_matrix": cm_3c,
        "classes": classes_3c
    },
    "two_class_del_vs_dup": {
        "n_samples": len(y_2c),
        "majority_prior_pct": round(majority_prior_2c, 2),
        "majority_class": majority_class_2c,
        "balanced_chance_pct": round(balanced_chance_2c, 2),
        "overall_accuracy_pct": round(overall_acc_2c, 2),
        "balanced_accuracy_pct": round(balanced_acc_2c, 2),
        "per_class_recall": recall_2c,
        "feature_importances": imp_2c,
        "confusion_matrix": cm_2c,
        "classes": classes_2c
    }
}

with open(OUT_DIR / "metadata_shortcut_rf_redone.json", "w", encoding="utf-8") as f:
    json.dump(output_data, f, indent=2)

print("\n==================== 1. THREE-CLASS METADATA RF (NO FRAME_COUNT, NO DURATION) ====================")
print(f"Samples: {len(y_3c)} | Features: {feat_names}")
print(f"Majority-class Prior: {majority_prior_3c:.2f}% (Class '{majority_class_3c}')")
print(f"Balanced Chance:      {balanced_chance_3c:.2f}%")
print(f"Overall Accuracy:     {overall_acc_3c:.2f}%")
print(f"Balanced Accuracy:    {balanced_acc_3c:.2f}%")
print("\nPer-Class Recall:")
for c, rec in recall_3c.items():
    print(f"  {c:<12}: {rec:5.2f}% (N={prior_counts_3c[c]})")
print("\nFeature Importances:")
for fn, fimp in imp_3c.items():
    print(f"  {fn:<12}: {fimp:.4f}")

print("\n==================== 2. TWO-CLASS METADATA RF (DELETION VS DUPLICATION ONLY) ====================")
print(f"Samples: {len(y_2c)} | Features: {feat_names}")
print(f"Majority-class Prior: {majority_prior_2c:.2f}% (Class '{majority_class_2c}')")
print(f"Balanced Chance:      {balanced_chance_2c:.2f}%")
print(f"Overall Accuracy:     {overall_acc_2c:.2f}%")
print(f"Balanced Accuracy:    {balanced_acc_2c:.2f}%")
print("\nPer-Class Recall:")
for c, rec in recall_2c.items():
    print(f"  {c:<12}: {rec:5.2f}% (N={prior_counts_2c[c]})")
print("\nFeature Importances:")
for fn, fimp in imp_2c.items():
    print(f"  {fn:<12}: {fimp:.4f}")
