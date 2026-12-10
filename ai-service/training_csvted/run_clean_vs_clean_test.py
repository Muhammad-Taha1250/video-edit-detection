import sys
import csv
import json
import re
import time
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

from pipeline.features_v2 import compute_features_from_frames, FEATURE_NAMES_V2

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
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

def process_video_clean_windows(vinfo: dict):
    rel_path = vinfo["path"]
    full_path = DATA_ROOT / rel_path
    cls = vinfo["label"]
    sc = get_base_scene(vinfo["scene_id"])
    s = int(vinfo["start"]) # 1-based
    e = int(vinfo["end"])   # 1-based
    
    cap = cv2.VideoCapture(str(full_path))
    frames = []
    while True:
        ok, raw = cap.read()
        if not ok or raw is None:
            break
        # Fast 160x90 grayscale for clean window benchmark
        g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA)
        # convert back to 3-channel for compute_features_from_frames compatibility
        bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        frames.append(bgr)
    cap.release()
    
    N = len(frames)
    if N < T:
        return []
        
    # Extract features for the video
    feats_mat = compute_features_from_frames(frames, n_workers=1)
    if len(feats_mat) < T - 1:
        return []
        
    # Identify clean segments (1-based frame indices)
    clean_intervals = []
    if cls == "deletion":
        if (s - MARGIN - 1) >= 1:
            clean_intervals.append((1, s - MARGIN - 1))
        if (s + MARGIN) <= N:
            clean_intervals.append((s + MARGIN, N))
    elif cls in ["duplication", "insertion"]:
        if (s - MARGIN - 1) >= 1:
            clean_intervals.append((1, s - MARGIN - 1))
        if (e + MARGIN + 1) <= N:
            clean_intervals.append((e + MARGIN + 1, N))
            
    window_samples = []
    for (c_start, c_end) in clean_intervals:
        seg_len = c_end - c_start + 1
        if seg_len < T:
            continue
        num_wins = (seg_len - T) // STRIDE + 1
        for k in range(num_wins):
            w_s = c_start + k * STRIDE  # 1-based start frame
            w_e = w_s + T - 1          # 1-based end frame
            
            # Transition pairs in 0-based indices: [w_s - 1, w_e - 2]
            p_start = w_s - 1
            p_end = w_e - 1 # non-inclusive slice
            
            w_feats = feats_mat[p_start:p_end]
            if len(w_feats) == T - 1:
                # 27-feature window summary: mean across the 31 transition pairs
                w_summary = np.mean(w_feats, axis=0).astype(np.float32)
                window_samples.append({
                    "features": w_summary.tolist(),
                    "class": cls,
                    "scene": sc,
                    "video": rel_path
                })
                
    return window_samples

def main():
    with open(OUT_DIR / "task_b_sample_balanced.json", "r", encoding="utf-8") as f:
        sample_videos = json.load(f)

    print(f"Loaded {len(sample_videos)} sample videos for Clean-vs-Clean test.")
    print("Starting clean window 27-feature extraction across 5 workers...")
    t0 = time.time()

    all_samples = []
    with ProcessPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(process_video_clean_windows, v): v for v in sample_videos}
        done_cnt = 0
        for fut in as_completed(futures):
            vinfo = futures[fut]
            try:
                res = fut.result()
                all_samples.extend(res)
            except Exception as exc:
                print(f"Error on {vinfo['path']}: {exc}")
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(sample_videos):
                el = time.time() - t0
                print(f"  [{done_cnt:3d}/{len(sample_videos)}] extracted in {el:.1f}s (accumulated {len(all_samples)} clean windows)...")

    el_tot = time.time() - t0
    print(f"Extraction completed in {el_tot:.2f}s ({el_tot/60:.2f} minutes). Extracted {len(all_samples)} clean windows.")

    if not all_samples:
        print("ERROR: 0 clean windows extracted.")
        return

    X = np.array([s["features"] for s in all_samples], dtype=np.float32)
    y = np.array([s["class"] for s in all_samples])
    groups = np.array([s["scene"] for s in all_samples])
    classes = sorted(list(set(y)))

    prior_counts = Counter(y)
    majority_class = prior_counts.most_common(1)[0][0]
    majority_prior = (prior_counts[majority_class] / len(y)) * 100.0
    balanced_chance = (1.0 / len(classes)) * 100.0

    print(f"\nClean Windows Count: {len(y)}")
    print(f"Class breakdown: {dict(prior_counts)}")
    print(f"Majority-class Prior: {majority_prior:.2f}% (Class '{majority_class}')")
    print(f"Balanced Chance:      {balanced_chance:.2f}%")

    # Train Random Forest with 5-fold StratifiedGroupKFold by scene
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.empty(len(y), dtype=object)

    for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups), 1):
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
        rf.fit(X[train_idx], y[train_idx])
        oof_preds[val_idx] = rf.predict(X[val_idx])

    overall_acc = accuracy_score(y, oof_preds) * 100.0
    balanced_acc = balanced_accuracy_score(y, oof_preds) * 100.0

    recall_dict = {}
    for c in classes:
        mask = (y == c)
        rec = np.mean(oof_preds[mask] == c) * 100.0
        recall_dict[c] = round(float(rec), 2)

    # Full fit for feature importances
    rf_full = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    rf_full.fit(X, y)
    feat_names = FEATURE_NAMES_V2[:27]
    importances = dict(zip(feat_names, [round(float(v), 4) for v in rf_full.feature_importances_]))
    top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:5]

    cm = confusion_matrix(y, oof_preds, labels=classes).tolist()

    results = {
        "n_clean_windows": len(y),
        "majority_class": majority_class,
        "majority_prior_pct": round(majority_prior, 2),
        "balanced_chance_pct": round(balanced_chance, 2),
        "overall_accuracy_pct": round(overall_acc, 2),
        "balanced_accuracy_pct": round(balanced_acc, 2),
        "per_class_recall": recall_dict,
        "top_5_features": top_features,
        "all_feature_importances": importances,
        "confusion_matrix": cm,
        "classes": classes
    }

    with open(OUT_DIR / "clean_vs_clean_test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n==================== CLEAN-VS-CLEAN TEST RESULTS ====================")
    print(f"Total Mined Clean Windows: {len(y)}")
    print(f"Majority-class Prior:      {majority_prior:.2f}% (Class '{majority_class}')")
    print(f"Balanced Chance:           {balanced_chance:.2f}%")
    print(f"Overall Accuracy:          {overall_acc:.2f}%")
    print(f"Balanced Accuracy:         {balanced_acc:.2f}%")
    print("\nPer-Class Recall:")
    for c in classes:
        print(f"  {c:<12}: {recall_dict[c]:5.2f}% (N={prior_counts[c]})")
    print("\nTop 5 Most Discriminative Features:")
    for fname, fimp in top_features:
        print(f"  {fname:<16}: {fimp:.4f}")

if __name__ == "__main__":
    main()
