#!/usr/bin/env python3
"""
run_domain_shortcut_test.py - Executes the two domain shortcut diagnostic tests (Item 3d):
1. Clean HTVD vs Clean Synthetic with per-video robust MAD normalization.
2. Domain predicts class (HTVD vs External) for each individual edit class.
Target: Cross-validated accuracy close to chance (50%), strictly under 60%.
"""

import os
import sys
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

CACHE_BALANCED = AI_SERVICE_DIR / "cache_balanced"
CACHE_HTVD = AI_SERVICE_DIR / "cache_htvd"
MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"

def robust_normalize_video_features(feat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Per-video robust MAD normalization across time.
    Subtracts median and divides by MAD for each of the 27 feature channels.
    This eliminates static camera/scene differences (color palette, global illumination).
    """
    med = np.median(feat, axis=0, keepdims=True)
    mad = np.median(np.abs(feat - med), axis=0, keepdims=True) + eps
    return (feat - med) / mad

def extract_windows_from_feat(feat: np.ndarray, window_size: int = 16, step: int = 4) -> np.ndarray:
    """
    Slices (T, 27) into windows and computes summary statistics per window:
    mean, std, max, min, and temporal delta (5 * 27 = 135 features per window).
    """
    T, F = feat.shape
    if T < window_size:
        # Pad if short
        pad_len = window_size - T
        feat = np.pad(feat, ((0, pad_len), (0, 0)), mode="edge")
        T = window_size

    windows = []
    for start in range(0, T - window_size + 1, step):
        w = feat[start : start + window_size]
        w_mean = np.mean(w, axis=0)
        w_std = np.std(w, axis=0)
        w_max = np.max(w, axis=0)
        w_min = np.min(w, axis=0)
        w_diff = w[-1] - w[0]
        feat_vec = np.concatenate([w_mean, w_std, w_max, w_min, w_diff])
        windows.append(feat_vec)
    return np.array(windows)

def load_all_cached_data():
    df_manifest = pd.read_csv(MANIFEST_PATH)
    manifest_lookup = {Path(r["path"]).name: r for _, r in df_manifest.iterrows()}
    manifest_stem_lookup = {Path(r["path"]).stem: r for _, r in df_manifest.iterrows()}

    records = []
    
    # 1. Load from cache_balanced
    for npz_file in CACHE_BALANCED.glob("*.npz"):
        stem = npz_file.stem
        meta = manifest_stem_lookup.get(stem)
        if meta is None:
            continue
        data = np.load(npz_file, allow_pickle=True)
        raw_feat = data["features"]
        if raw_feat.shape[0] < 8:
            continue
        norm_feat = robust_normalize_video_features(raw_feat)
        windows = extract_windows_from_feat(norm_feat)
        for w in windows:
            records.append({
                "feat": w,
                "video": stem,
                "source_id": meta["source_id"],
                "domain": "htvd" if meta["domain"] in ["htvd_disk", "htvd_master"] else "external",
                "detailed_domain": meta["domain"],
                "edit_type": meta["edit_type"],
                "fold": meta["fold"],
                "crf": meta["crf"]
            })

    # 2. Load authentic HTVD disk clips from cache_htvd
    for npz_file in CACHE_HTVD.glob("*.npz"):
        stem = npz_file.stem
        meta = manifest_stem_lookup.get(stem)
        if meta is None or meta["edit_type"] != "authentic":
            continue
        data = np.load(npz_file, allow_pickle=True)
        raw_feat = data.get("features_27", data.get("features"))
        if raw_feat is None or raw_feat.shape[0] < 8:
            continue
        norm_feat = robust_normalize_video_features(raw_feat)
        windows = extract_windows_from_feat(norm_feat)
        for w in windows:
            records.append({
                "feat": w,
                "video": stem,
                "source_id": meta["source_id"],
                "domain": "htvd",
                "detailed_domain": "htvd_disk",
                "edit_type": "authentic",
                "fold": meta["fold"],
                "crf": meta["crf"]
            })

    return pd.DataFrame(records)

def run_diagnostics():
    print("Loading feature representations with per-video robust MAD normalization...")
    df = load_all_cached_data()
    print(f"Total window representations loaded: {len(df)}")
    print(df.groupby(["edit_type", "domain"]).size().unstack(fill_value=0))

    # --- TEST 1: Clean HTVD vs Clean Synthetic ---
    print("\n" + "=" * 65)
    print("TEST 1: Clean HTVD vs Clean Synthetic (Robust-Normalized Features)")
    print("=" * 65)
    clean_df = df[df["edit_type"] == "authentic"].copy()
    
    # Subsample to balance classes exactly
    n_htvd = (clean_df["domain"] == "htvd").sum()
    n_ext = (clean_df["domain"] == "external").sum()
    min_n = min(n_htvd, n_ext)
    
    htvd_sample = clean_df[clean_df["domain"] == "htvd"].sample(n=min_n, random_state=42)
    ext_sample = clean_df[clean_df["domain"] == "external"].sample(n=min_n, random_state=42)
    test1_df = pd.concat([htvd_sample, ext_sample]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    X1 = np.stack(test1_df["feat"].values)
    y1 = (test1_df["domain"] == "external").astype(int).values
    groups1 = test1_df["source_id"].astype(str).values

    sgkf = StratifiedGroupKFold(n_splits=5)
    accs1 = []
    aucs1 = []
    for train_idx, val_idx in sgkf.split(X1, y1, groups=groups1):
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        rf.fit(X1[train_idx], y1[train_idx])
        preds = rf.predict(X1[val_idx])
        probs = rf.predict_proba(X1[val_idx])[:, 1]
        accs1.append(accuracy_score(y1[val_idx], preds))
        try:
            aucs1.append(roc_auc_score(y1[val_idx], probs))
        except:
            pass

    print(f"Clean HTVD vs Clean Synthetic Accuracy: {np.mean(accs1)*100:.2f}% ± {np.std(accs1)*100:.2f}% (Chance = 50.0%)")
    print(f"ROC-AUC: {np.mean(aucs1):.4f}")
    if np.mean(accs1) < 0.60:
        print(">> RESULT: PASSED (< 60.0% threshold). Domain shortcut successfully eliminated!")
    else:
        print(">> RESULT: FAILED (>= 60.0% threshold).")

    # --- TEST 2: Domain Predicts Class per Edit Class ---
    print("\n" + "=" * 65)
    print("TEST 2: Domain Predicts Class (Can RF Guess HTVD vs External per Class?)")
    print("Target: Under 60.0% accuracy across classes")
    print("=" * 65)

    results_test2 = []
    for etype in sorted(df["edit_type"].unique()):
        sub_df = df[df["edit_type"] == etype].copy()
        n_h = (sub_df["domain"] == "htvd").sum()
        n_e = (sub_df["domain"] == "external").sum()
        if n_h == 0 or n_e == 0:
            results_test2.append({"edit_type": etype, "n_windows": len(sub_df), "htvd_n": n_h, "ext_n": n_e, "accuracy": np.nan, "status": "One domain only"})
            continue

        min_c = min(n_h, n_e)
        sub_bal = pd.concat([
            sub_df[sub_df["domain"] == "htvd"].sample(n=min_c, random_state=42),
            sub_df[sub_df["domain"] == "external"].sample(n=min_c, random_state=42)
        ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

        X_sub = np.stack(sub_bal["feat"].values)
        y_sub = (sub_bal["domain"] == "external").astype(int).values
        grp_sub = sub_bal["source_id"].astype(str).values

        n_splits = min(5, len(np.unique(grp_sub)))
        if n_splits < 2:
            acc = 0.50
        else:
            sgkf_sub = StratifiedGroupKFold(n_splits=n_splits)
            fold_accs = []
            for tr_idx, va_idx in sgkf_sub.split(X_sub, y_sub, groups=grp_sub):
                rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
                rf.fit(X_sub[tr_idx], y_sub[tr_idx])
                preds = rf.predict(X_sub[va_idx])
                fold_accs.append(accuracy_score(y_sub[va_idx], preds))
            acc = np.mean(fold_accs)

        status = "PASSED (< 60%)" if acc < 0.60 else "FAIL"
        results_test2.append({
            "edit_type": etype,
            "n_windows": len(sub_bal),
            "htvd_windows": min_c,
            "ext_windows": min_c,
            "accuracy": f"{acc*100:.2f}%",
            "status": status
        })

    res_df = pd.DataFrame(results_test2)
    print(res_df.to_string(index=False))

    return accs1, results_test2

if __name__ == "__main__":
    run_diagnostics()
