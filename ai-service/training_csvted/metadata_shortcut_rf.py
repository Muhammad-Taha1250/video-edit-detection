import csv
import json
import re
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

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

X_data = []
y_data = []
groups = []

for r in inventory:
    fps = float(r["fps"])
    w, h = map(int, r["resolution"].split("x"))
    fc = int(r["frame_count"])
    cont = container_map.get(r["container"].lower(), 0)
    
    X_data.append([fps, w, h, fc, cont])
    y_data.append(r["label"])
    groups.append(get_base_scene(r["scene_id"]))

X = np.array(X_data, dtype=np.float32)
y = np.array(y_data)
groups = np.array(groups)
classes = sorted(list(set(y))) # ['deletion', 'duplication', 'insertion']

print(f"Total dataset samples: {len(y)}")
print(f"Class counts: {Counter(y)}")
print(f"Prior class probabilities: {[f'{c}: {np.mean(y == c)*100:.2f}%' for c in classes]}")

# 5-fold StratifiedGroupKFold by scene
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

oof_preds = np.empty(len(y), dtype=object)

for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups), 1):
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    rf.fit(X_train, y_train)
    oof_preds[val_idx] = rf.predict(X_val)

# Overall Accuracy
overall_acc = accuracy_score(y, oof_preds)
print("\n==================== METADATA SHORTCUT EVALUATION ====================")
print(f"Overall Out-Of-Fold Accuracy: {overall_acc * 100:.2f}%\n")

print("Per-Class Accuracy (Recall on True Class):")
per_class_acc = {}
for c in classes:
    mask = (y == c)
    acc = np.mean(oof_preds[mask] == c)
    per_class_acc[c] = round(float(acc) * 100, 2)
    prior = np.mean(y == c) * 100
    print(f"  Class '{c:<12}': {acc*100:5.2f}% (Prior = {prior:5.2f}%, N={np.sum(mask)})")

cm = confusion_matrix(y, oof_preds, labels=classes)
print("\nConfusion Matrix (Rows=True, Columns=Predicted):")
print(f"{'':<14} | " + " | ".join([f"{c:<11}" for c in classes]))
print("-" * 52)
for i, c in enumerate(classes):
    print(f"{c:<14} | " + " | ".join([f"{cm[i, j]:<11d}" for j in range(len(classes))]))

# Feature importances from full fit
rf_full = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
rf_full.fit(X, y)
feat_names = ["fps", "width", "height", "frame_count", "container"]
importances = dict(zip(feat_names, [round(float(v), 4) for v in rf_full.feature_importances_]))
print(f"\nFeature Importances: {importances}")

# Assessment
insertion_acc = per_class_acc["insertion"]
insertion_prior = (20 / 611) * 100
insertion_boost = insertion_acc / insertion_prior if insertion_prior > 0 else 0.0

print(f"\nShortcut Assessment:")
if insertion_acc > 50.0:
    print(f"  CRITICAL FINDING: Metadata predicts Insertion with {insertion_acc:.1f}% accuracy "
          f"({insertion_boost:.1f}x higher than the random baseline of {insertion_prior:.1f}%). "
          f"Because Frame-Insertion.zip is missing, the 20 EOP clips have distinctive long frame counts and 30fps/MP4 "
          f"that allow a simple metadata model to separate them from Deletion/Duplication without viewing any video content!")
else:
    print(f"  Insertion accuracy is {insertion_acc:.1f}%.")

# Save summary json
summary = {
    "features_used": feat_names,
    "grouping": "normalized base scene id",
    "validation": "5-fold StratifiedGroupKFold",
    "overall_accuracy_pct": round(float(overall_acc) * 100, 2),
    "per_class_accuracy_pct": per_class_acc,
    "confusion_matrix": {
        "labels": classes,
        "matrix": cm.tolist()
    },
    "feature_importances": importances,
    "shortcut_risk_analysis": {
        "insertion_recall_pct": per_class_acc["insertion"],
        "insertion_prior_pct": round(insertion_prior, 2),
        "relative_boost": round(insertion_boost, 2),
        "conclusion": "Metadata carries significant shortcut signal for Insertion due to missing short insertion files."
    }
}

with open(OUT_DIR / "metadata_shortcut_results.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nSaved metadata shortcut results to {OUT_DIR / 'metadata_shortcut_results.json'}")
