import sys
import csv
import json
import ast
import re
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

from pipeline.features_v2 import FEATURE_NAMES_V2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

OUT_DIR = AI_SERVICE / "training_csvted"
CACHE_DIR = OUT_DIR / "features_cache"
SYNTH_CACHE = CACHE_DIR / "synthetic_v3"
REAL_CACHE = CACHE_DIR / "real_recompressed"
TEST_CACHE = CACHE_DIR / "test_sets"

T = 32
STRIDE = 8
MARGIN = 32

def normalize_csvted_scene(raw: str) -> str:
    norm = re.sub(r'\s+', ' ', raw.strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    return norm[:m.start()].strip() if m else norm

def main():
    print("\n--- STAGE 4: EVALUATING DISCRIMINATORS & FINAL WINDOW COUNTS ---")

    # 1. Load Real Clean Windows and Final Unified Window Counts from cached .npy features
    with open(OUT_DIR / "real_videos_recompression_manifest_v2.csv", "r", encoding="utf-8") as f:
        real_manifest = list(csv.DictReader(f))

    real_win_annot = defaultdict(list)
    with open(OUT_DIR / "real_windows_junction_only_unified.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            real_win_annot[r["path"]].append(r)

    clean_real_samples = []
    real_window_counts_by_fold = defaultdict(lambda: Counter())
    real_unique_counts_by_fold = defaultdict(lambda: Counter())
    seen_csvted_paths = set()
    missing_real = 0

    for item in real_manifest:
        inst_id = item["instance_id"]
        feat_path = REAL_CACHE / f"{inst_id}.npy"
        if not feat_path.exists():
            missing_real += 1
            continue
        feats = np.load(str(feat_path))
        N_trans = len(feats)
        fold = int(item["assigned_fold"])
        sc = item["scene_id"]
        src = item["source_type"]

        if src == "viffd":
            norm_scene = f"viffd_{sc.lower().strip()}"
            w_start = 0
            while (w_start + 31) <= N_trans:
                w_feats = feats[w_start : w_start + 31]
                feat_mean = np.mean(w_feats, axis=0)
                clean_real_samples.append({
                    "features": feat_mean,
                    "scene": norm_scene,
                    "fold": fold,
                    "source": "VIFFD"
                })
                real_window_counts_by_fold[fold]["original"] += 1
                real_unique_counts_by_fold[fold]["original"] += 1
                w_start += STRIDE
        else:
            norm_scene = normalize_csvted_scene(sc)
            orig_path = item["path"]
            is_first_crf = orig_path not in seen_csvted_paths
            seen_csvted_paths.add(orig_path)

            annots = real_win_annot.get(orig_path, [])
            for a in annots:
                w_idx = int(a["window_idx"])
                w_start = w_idx * STRIDE
                if (w_start + 31) > N_trans:
                    continue
                lbl = a["label"]
                real_window_counts_by_fold[fold][lbl] += 1
                if is_first_crf:
                    real_unique_counts_by_fold[fold][lbl] += 1

                if a["window_type"] == "clean":
                    w_feats = feats[w_start : w_start + 31]
                    feat_mean = np.mean(w_feats, axis=0)
                    clean_real_samples.append({
                        "features": feat_mean,
                        "scene": norm_scene,
                        "fold": fold,
                        "source": "CSVTED"
                    })

    print(f"Real cached files loaded (missing={missing_real}). Total clean-real windows: {len(clean_real_samples)} "
          f"(CSVTED: {sum(1 for s in clean_real_samples if s['source']=='CSVTED')}, "
          f"VIFFD: {sum(1 for s in clean_real_samples if s['source']=='VIFFD')})")

    # 2. Load Synthetic Clean Windows and Unified Window Counts from cached .npy features
    with open(OUT_DIR / "synthetic_v3_manifest.csv", "r", encoding="utf-8") as f:
        synth_manifest = list(csv.DictReader(f))

    clean_synth_samples = []
    synth_window_counts_by_fold = defaultdict(lambda: Counter())
    missing_synth = 0

    for item in synth_manifest:
        clip_id = item["clip_id"]
        feat_path = SYNTH_CACHE / f"{clip_id}.npy"
        if not feat_path.exists():
            missing_synth += 1
            continue
        feats = np.load(str(feat_path))
        N_trans = len(feats)
        fold = int(item["fold"])
        sc = item["source_scene"]
        if item["source_dataset"] == "VIFFD":
            norm_scene = sc.lower().strip()  # already starts with viffd_
        else:
            norm_scene = normalize_csvted_scene(sc)

        c_cls = item["class"]
        raw_junc = item["junctions"]
        junctions = ast.literal_eval(raw_junc) if raw_junc else []

        w_start = 0
        while (w_start + 31) <= N_trans:
            w_end = w_start + 31
            if c_cls == "original" or not junctions:
                lbl = "original"
            else:
                has_junc = any(w_start <= j <= w_end for j in junctions)
                if has_junc:
                    lbl = c_cls
                else:
                    near_junc = any(abs(w_start - j) < MARGIN or abs(w_end - j) < MARGIN for j in junctions)
                    lbl = "buffer_ignore" if near_junc else "original"

            synth_window_counts_by_fold[fold][lbl] += 1

            if lbl == "original":
                w_feats = feats[w_start : w_start + 31]
                feat_mean = np.mean(w_feats, axis=0)
                clean_synth_samples.append({
                    "features": feat_mean,
                    "scene": norm_scene,
                    "fold": fold,
                    "source": "SYNTH"
                })
            w_start += STRIDE

    print(f"Synthetic cached files loaded (missing={missing_synth}). Total clean-synthetic windows: {len(clean_synth_samples)}")

    # ---------------------------------------------------------
    # DISCRIMINATOR 1: Clean-Real vs Clean-Synthetic
    # ---------------------------------------------------------
    print("\n--- Discriminator 1: Clean-Real vs. Clean-Synthetic (5-fold grouped by normalized scene) ---")
    rng = np.random.default_rng(42)
    n_sample = min(len(clean_real_samples), len(clean_synth_samples), 5000)
    idx_real = rng.choice(len(clean_real_samples), n_sample, replace=False)
    idx_synth = rng.choice(len(clean_synth_samples), n_sample, replace=False)
    sub_real = [clean_real_samples[i] for i in idx_real]
    sub_synth = [clean_synth_samples[i] for i in idx_synth]

    all_disc1 = sub_real + sub_synth
    X1 = np.array([s["features"] for s in all_disc1])
    y1 = np.array([0]*len(sub_real) + [1]*len(sub_synth))
    groups1 = np.array([s["scene"] for s in all_disc1])

    sgkf = StratifiedGroupKFold(n_splits=5)
    rf1 = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced", random_state=42, n_jobs=-1)

    baccs1 = []
    importances1 = []
    for train_idx, val_idx in sgkf.split(X1, y1, groups1):
        rf1.fit(X1[train_idx], y1[train_idx])
        preds = rf1.predict(X1[val_idx])
        baccs1.append(balanced_accuracy_score(y1[val_idx], preds))
        importances1.append(rf1.feature_importances_)

    mean_bacc1 = float(np.mean(baccs1)) * 100.0
    std_bacc1 = float(np.std(baccs1)) * 100.0
    mean_imp1 = np.mean(importances1, axis=0)
    top_indices1 = np.argsort(mean_imp1)[::-1][:10]
    top_feats1 = [(FEATURE_NAMES_V2[i], round(float(mean_imp1[i]), 4)) for i in top_indices1]

    print(f"Discriminator 1 (Real vs Synth) Balanced Accuracy: {mean_bacc1:.2f}% +/- {std_bacc1:.2f}% (Chance: 50.0%)")
    print(f"Per-fold Balanced Accuracy: {[round(b*100, 2) for b in baccs1]}")
    print(f"Top 10 Features: {top_feats1}")

    # ---------------------------------------------------------
    # DISCRIMINATOR 2: Clean-VIFFD vs Clean-CSVTED
    # ---------------------------------------------------------
    print("\n--- Discriminator 2: Clean-VIFFD vs. Clean-CSVTED (5-fold grouped by scene) ---")
    viffd_samples = [s for s in clean_real_samples if s["source"] == "VIFFD"]
    csvted_samples = [s for s in clean_real_samples if s["source"] == "CSVTED"]

    n_sample2 = min(len(viffd_samples), len(csvted_samples), 4000)
    idx_viffd = rng.choice(len(viffd_samples), n_sample2, replace=False)
    idx_csvted = rng.choice(len(csvted_samples), n_sample2, replace=False)
    sub_viffd = [viffd_samples[i] for i in idx_viffd]
    sub_csvted = [csvted_samples[i] for i in idx_csvted]

    all_disc2 = sub_viffd + sub_csvted
    X2 = np.array([s["features"] for s in all_disc2])
    y2 = np.array([0]*len(sub_viffd) + [1]*len(sub_csvted))
    groups2 = np.array([s["scene"] for s in all_disc2])

    baccs2 = []
    importances2 = []
    rf2 = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced", random_state=42, n_jobs=-1)
    for train_idx, val_idx in sgkf.split(X2, y2, groups2):
        rf2.fit(X2[train_idx], y2[train_idx])
        preds = rf2.predict(X2[val_idx])
        baccs2.append(balanced_accuracy_score(y2[val_idx], preds))
        importances2.append(rf2.feature_importances_)

    mean_bacc2 = float(np.mean(baccs2)) * 100.0
    std_bacc2 = float(np.std(baccs2)) * 100.0
    mean_imp2 = np.mean(importances2, axis=0)
    top_indices2 = np.argsort(mean_imp2)[::-1][:10]
    top_feats2 = [(FEATURE_NAMES_V2[i], round(float(mean_imp2[i]), 4)) for i in top_indices2]

    print(f"Discriminator 2 (VIFFD vs CSVTED) Balanced Accuracy: {mean_bacc2:.2f}% +/- {std_bacc2:.2f}% (Chance: 50.0%)")
    print(f"Per-fold Balanced Accuracy: {[round(b*100, 2) for b in baccs2]}")
    print(f"Top 10 Features: {top_feats2}")

    # 3. Print Final Window Counts per class x fold x (real / synthetic)
    print("\n================ FINAL CACHED WINDOW COUNTS (UNIFIED RULE) ================")
    all_classes = ["original", "deletion", "duplication", "insertion", "scene_cut", "frame_drop", "ignore", "buffer_ignore"]
    for fold in range(1, 6):
        print(f"\nFold {fold}:")
        for cls in all_classes:
            rc = real_window_counts_by_fold[fold][cls]
            ru = real_unique_counts_by_fold[fold][cls]
            sc_cnt = synth_window_counts_by_fold[fold][cls]
            if rc or sc_cnt:
                print(f"  {cls:<14}: Real(cached)={rc:<6} (Real(unique)={ru:<6}) | Synth={sc_cnt:<6} | Combined(cached)={rc+sc_cnt}")

    # 4. Compute Disk Space
    def get_dir_size_mb(path: Path):
        if not path.exists():
            return 0.0
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024)

    synth_cache_mb = get_dir_size_mb(SYNTH_CACHE)
    real_cache_mb = get_dir_size_mb(REAL_CACHE)
    test_cache_mb = get_dir_size_mb(TEST_CACHE)
    cache_mb = get_dir_size_mb(CACHE_DIR)
    synth_v3_mb = get_dir_size_mb(OUT_DIR / "synthetic_dataset_v3")
    total_disk_mb = cache_mb + synth_v3_mb

    results = {
        "clean_real_total_windows": len(clean_real_samples),
        "clean_real_csvted_windows": sum(1 for s in clean_real_samples if s["source"] == "CSVTED"),
        "clean_real_viffd_windows": sum(1 for s in clean_real_samples if s["source"] == "VIFFD"),
        "clean_synth_total_windows": len(clean_synth_samples),
        "missing_real_files": missing_real,
        "missing_synth_files": missing_synth,
        "discriminator_real_vs_synth": {
            "balanced_accuracy_pct": round(mean_bacc1, 2),
            "std_pct": round(std_bacc1, 2),
            "per_fold_pct": [round(b*100, 2) for b in baccs1],
            "top_features": top_feats1,
            "n_samples_each": n_sample
        },
        "discriminator_viffd_vs_csvted": {
            "balanced_accuracy_pct": round(mean_bacc2, 2),
            "std_pct": round(std_bacc2, 2),
            "per_fold_pct": [round(b*100, 2) for b in baccs2],
            "top_features": top_feats2,
            "n_samples_each": n_sample2
        },
        "window_counts_by_fold": {
            f"fold_{fold}": {
                "real_cached": dict(real_window_counts_by_fold[fold]),
                "real_unique": dict(real_unique_counts_by_fold[fold]),
                "synthetic": dict(synth_window_counts_by_fold[fold])
            }
            for fold in range(1, 6)
        },
        "disk_usage_mb": {
            "synthetic_v3_cache_mb": round(synth_cache_mb, 2),
            "real_recompressed_cache_mb": round(real_cache_mb, 2),
            "test_sets_cache_mb": round(test_cache_mb, 2),
            "features_cache_total_mb": round(cache_mb, 2),
            "synthetic_dataset_v3_videos_mb": round(synth_v3_mb, 2),
            "total_disk_mb": round(total_disk_mb, 2)
        }
    }

    with open(OUT_DIR / "d1_discriminator_and_disk_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nDisk Used: Total={total_disk_mb:.2f} MB (Features Cache={cache_mb:.2f} MB [synth={synth_cache_mb:.2f}, real={real_cache_mb:.2f}, test={test_cache_mb:.2f}], Synth v3 Videos={synth_v3_mb:.2f} MB)")

if __name__ == "__main__":
    main()
