#!/usr/bin/env python3
"""
eval_rf_v2_fixed.py - Evaluates old single-stage Window Random Forest V2 with fixed labels across 5 folds.
"""

from __future__ import annotations
import os, sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from training.train_v5_htvd import load_dataset, compute_v2_sample_weights, evaluate_video_level, CLASS_NAMES

def main():
    print("=" * 80)
    print("HONEST SINGLE-STAGE WINDOW RF V2 WITH FIXED LABELS (5-FOLD CV)")
    print("=" * 80)
    
    t0 = time.time()
    X_win, meta_df, video_sequences = load_dataset()
    print(f"Dataset loaded in {time.time() - t0:.1f}s: {len(meta_df):,} windows.")
    
    fold_results = []
    
    for fold in range(5):
        print(f"\n--- Evaluating Fold {fold} ---")
        train_mask = (meta_df["fold"] != fold).values
        test_mask = (meta_df["fold"] == fold).values
        
        X_train, y_train = X_win[train_mask], meta_df["label_idx"].values[train_mask]
        test_videos = meta_df[test_mask]["video"].unique().tolist()
        train_meta = meta_df[train_mask].reset_index(drop=True)
        
        weights_v2 = compute_v2_sample_weights(train_meta)
        
        rf_v2 = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1)
        t_fit0 = time.time()
        rf_v2.fit(X_train, y_train, sample_weight=weights_v2)
        print(f"  Fitted RF V2 in {time.time() - t_fit0:.1f}s.")
        
        res_vid = evaluate_video_level(video_sequences, test_videos, rf_v2.predict_proba)
        df_res = pd.DataFrame(res_vid)
        df_res["fold"] = fold
        fold_results.append(df_res)
        
        acc = (df_res["pred_class"] == df_res["true_class"]).mean()
        print(f"  Fold {fold} Video Accuracy: {acc*100:.1f}% ({int((df_res['pred_class'] == df_res['true_class']).sum())}/{len(df_res)})")
        
    all_res = pd.concat(fold_results, ignore_index=True)
    all_res.to_csv("ai-service/models/v5_htvd/report/rf_v2_fixed_results.csv", index=False)
    
    print("\n" + "=" * 80)
    print("OVERALL 5-FOLD VIDEO PERFORMANCE: FIXED WINDOW RF V2")
    print("=" * 80)
    
    overall_acc = (all_res["pred_class"] == all_res["true_class"]).mean()
    print(f"Overall Video Accuracy: {overall_acc*100:.1f}% ({int((all_res['pred_class'] == all_res['true_class']).sum())}/{len(all_res)})")
    
    print("\nPer-Class Video Recall (counts included):")
    for c in CLASS_NAMES:
        sub = all_res[all_res["true_class"] == c]
        if len(sub) == 0: continue
        hits = (sub["pred_class"] == c).sum()
        rec = hits / len(sub) * 100
        print(f"  {c:15s}: {rec:5.1f}% ({hits}/{len(sub)})")
        
    print("\nClean False Alarm Rates:")
    clean_real = all_res[(all_res["true_class"] == "authentic") & (all_res["domain"] == "htvd_disk")]
    clean_synth = all_res[(all_res["true_class"] == "authentic") & (all_res["domain"] != "htvd_disk")]
    if len(clean_real) > 0:
        far_real = (clean_real["pred_class"] != "authentic").mean() * 100
        print(f"  Clean Real HTVD False Alarm Rate:     {far_real:5.1f}% ({(clean_real['pred_class'] != 'authentic').sum()}/{len(clean_real)})")
    if len(clean_synth) > 0:
        far_synth = (clean_synth["pred_class"] != "authentic").mean() * 100
        print(f"  Clean Synthetic False Alarm Rate:     {far_synth:5.1f}% ({(clean_synth['pred_class'] != 'authentic').sum()}/{len(clean_synth)})")
        
    # Localization
    tampered_hits = all_res[(all_res["true_class"] != "authentic") & (all_res["pred_class"] == all_res["true_class"])]
    all_tampered = all_res[all_res["true_class"] != "authentic"]
    print(f"\nLocalization on Correctly Detected Tampered Videos (n={len(tampered_hits)}):")
    print(f"  Junction Hit (within +/-9 frames / 0.30s): {tampered_hits['junc_hit'].mean()*100:.1f}% ({int(tampered_hits['junc_hit'].sum())}/{len(tampered_hits)})")
    print(f"  Overall Tampered Junction Hit:             {all_tampered['junc_hit'].mean()*100:.1f}% ({int(all_tampered['junc_hit'].sum())}/{len(all_tampered)})")
    print(f"  Mean Span IoU:                             {tampered_hits['span_iou'].mean():.3f}")

if __name__ == "__main__":
    main()
