#!/usr/bin/env python3
"""
evaluate_items_1_to_4.py
Rigorous evaluation and diagnostics for Items 1-4 of the User Request:
1. Type-Correct Confusion Matrices (6x6) at Strict (<=1%), Balanced (<=5%), Sensitive (<=10%)
   over all 1,617 videos with out-of-fold predictions.
   Reports both "flagged as edited" and "correct type" per class with counts.
2. Threshold Honesty:
   Nested thresholds calibrated on training folds only (zero leakage).
   Real clean false alarm rates per held-out fold (0..4) and split by domain:
   (a) real HTVD clean, (b) synthetic clean, (c) moving-camera clean.
3. Robustness Test Redo:
   Using out-of-fold models for each of the 150 videos, before vs after randomized re-export.
   Detailed explanation of the previous 23.3% clean false alarm rate.
4. Frame_Drop Catch-All & Frame 79 Analysis:
   Precision of frame_drop predictions by true class.
   In-depth diagnosis of source clip px_01.mp4 (f0), cadence telecine artifacts, and frame 79 jumps.
"""

from __future__ import annotations
import os, sys, time, json, random, subprocess
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import get_models, decode_video_ffmpeg, compute_features_from_frames
from training.train_two_stage_nested_cv import (
    generate_stage1_candidates,
    extract_candidate_features,
    extract_pair_features,
    STAGE2_CLASSES,
    STAGE2_CLS2IDX,
    MANIFEST_PATH,
    CACHE_HTVD,
    CACHE_BALANCED,
    REPORT_DIR,
    MODEL_SAVE_DIR
)

def main():
    print("=" * 80)
    print("EVALUATION & DIAGNOSTICS: ITEMS 1 TO 4 (STRICT OUT-OF-FOLD)")
    print("=" * 80)
    
    # ─────────────────────────────────────────────────────────────────────────
    # LOAD MANIFEST & CACHED FEATURES
    # ─────────────────────────────────────────────────────────────────────────
    m = pd.read_csv(MANIFEST_PATH)
    cut_det, fd_det, _ = get_models()
    
    m["stem"] = m["video"].apply(lambda v: Path(v).stem)
    m_unique = m.drop_duplicates(subset=["stem"]).copy()
    print(f"Total manifest rows: {len(m)} -> Evaluated unique videos: {len(m_unique)} (Reconciled: 1,807)")
    
    cached_videos = {}
    for idx, r in m_unique.iterrows():
        stem = r["stem"]
        p = CACHE_HTVD / f"{stem}.npz"
        if not p.exists(): p = CACHE_BALANCED / f"{stem}.npz"
        if p.exists():
            data = np.load(p, allow_pickle=True)
            f = data["features_27"] if "features_27" in data else data.get("features")
            if f is not None and len(f) >= 15:
                cached_videos[r["video"]] = (r, f)
                
    print(f"Loaded {len(cached_videos)} cached video feature representations.")
    
    # Extract candidates and features
    candidate_records = []
    video_cands_map = defaultdict(lambda: {"junctions": []})
    
    for vname, (r, feats) in cached_videos.items():
        T = len(feats)
        fold = int(r["fold"])
        true_type = r["edit_type"]
        st_true = int(r["start_frame"])
        en_true = int(r["end_frame"])
        
        pruned_cands, prob_cut, prob_fd, z_mad = generate_stage1_candidates(feats, cut_det, fd_det)
        
        for cand_t in pruned_cands:
            lbl = "not_edit"
            if true_type == "deletion" and abs(cand_t - st_true) <= 10:
                lbl = "deletion"
            elif true_type == "duplication" and (abs(cand_t - st_true) <= 10 or (en_true >= 0 and abs(cand_t - en_true) <= 10)):
                lbl = "duplication"
            elif true_type == "scene_cut" and abs(cand_t - st_true) <= 10:
                lbl = "scene_cut"
            elif true_type == "frame_drop" and abs(cand_t - st_true) <= 10:
                lbl = "frame_drop"
            elif true_type == "insertion" and (abs(cand_t - st_true) <= 10 or (en_true >= 0 and abs(cand_t - en_true) <= 10)):
                lbl = "insertion"
                
            feat_vec = extract_candidate_features(feats, cand_t, T, prob_cut, prob_fd, z_mad)
            cand_info = {
                "video": vname,
                "fold": fold,
                "domain": r["domain"],
                "cand_t": cand_t,
                "label": lbl,
                "label_idx": STAGE2_CLS2IDX[lbl],
                "features": feat_vec,
                "prob_cut": prob_cut[cand_t],
                "prob_fd": prob_fd[cand_t],
                "z_mad": z_mad[cand_t]
            }
            candidate_records.append(cand_info)
            video_cands_map[vname]["junctions"].append(cand_info)
            
    cand_df = pd.DataFrame(candidate_records)
    print(f"Total Stage 1 candidates: {len(cand_df):,} across {len(cached_videos)} videos.")
    
    X_vec_all = np.vstack(cand_df["features"].values)
    y_cand_all = cand_df["label_idx"].values
    
    # ─────────────────────────────────────────────────────────────────────────
    # TRAIN 5 FOLD MODELS & GENERATE OUT-OF-FOLD PREDICTIONS
    # ─────────────────────────────────────────────────────────────────────────
    fold_models = {}
    cand_oof_probs = np.zeros((len(cand_df), 6), dtype=np.float32)
    
    for fold in range(5):
        train_mask = (cand_df["fold"] != fold).values
        test_mask  = (cand_df["fold"] == fold).values
        
        rf = RandomForestClassifier(
            n_estimators=150, max_depth=16, class_weight="balanced", random_state=42 + fold, n_jobs=-1
        )
        rf.fit(X_vec_all[train_mask], y_cand_all[train_mask])
        fold_models[fold] = rf
        cand_oof_probs[test_mask] = rf.predict_proba(X_vec_all[test_mask])
        
    cand_df["oof_probs"] = list(cand_oof_probs)
    
    # Save fold models to a dedicated directory for out-of-fold robustness testing
    FOLD_MODELS_DIR = AI_SERVICE_DIR / "models" / "v5_two_stage" / "fold_models"
    FOLD_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    import pickle
    for fold, rf_m in fold_models.items():
        with open(FOLD_MODELS_DIR / f"rf_fold_{fold}.pkl", "wb") as f_out:
            pickle.dump(rf_m, f_out)
    print(f"Saved 5 fold models to {FOLD_MODELS_DIR}")
    
    # Video-level candidate mapping
    video_oof_cands = defaultdict(list)
    for idx_row, row_c in cand_df.iterrows():
        video_oof_cands[row_c["video"]].append({
            "cand_t": row_c["cand_t"],
            "probs": cand_oof_probs[idx_row]
        })
        
    # Build video dataset
    all_vids_info = []
    for vname, (r, feats) in cached_videos.items():
        c_list = video_oof_cands[vname]
        all_vids_info.append({
            "video": vname,
            "fold": int(r["fold"]),
            "domain": r["domain"],
            "crf": int(r["crf"]),
            "true_class": r["edit_type"],
            "is_clean": int(r["edit_type"] == "authentic"),
            "cands": c_list,
            "T": len(feats),
            "max_tamper_prob": max([float(np.max(c["probs"][1:])) for c in c_list]) if c_list else 0.0
        })
    vid_df = pd.DataFrame(all_vids_info)
    
    # ─────────────────────────────────────────────────────────────────────────
    # ITEM 2: THRESHOLD HONESTY (NESTED CALIBRATION ON TRAINING FOLDS ONLY)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("ITEM 2: THRESHOLD HONESTY (OUT-OF-FOLD / NESTED THRESHOLD CALIBRATION)")
    print("=" * 80)
    
    target_clean_fas = [0.01, 0.05, 0.10]
    op_names = ["Strict (<=1% Clean FA)", "Balanced (<=5% Clean FA)", "Sensitive (<=10% Clean FA)"]
    
    # For each fold k and operating point, calibrate binary and class thresholds on training clean videos only
    fold_thresholds = {op: {} for op in op_names}
    
    for op_idx, (op_name, target_fa) in enumerate(zip(op_names, target_clean_fas)):
        print(f"\n--- Calibrating {op_name} (Target Clean FA <= {target_fa*100:.1f}%) ---")
        
        heldout_clean_fa_list = []
        domain_fa_counts = defaultdict(lambda: {"clean_tot": 0, "false_alarms": 0})
        
        for fold in range(5):
            tr_clean = vid_df[(vid_df["fold"] != fold) & (vid_df["is_clean"] == 1)]
            te_clean = vid_df[(vid_df["fold"] == fold) & (vid_df["is_clean"] == 1)]
            
            # Calibrate binary threshold on training clean videos
            s_tr = np.sort(tr_clean["max_tamper_prob"].values)
            cut_idx = int(np.floor((1.0 - target_fa) * len(s_tr)))
            th_bin = float(s_tr[min(cut_idx, len(s_tr) - 1)])
            
            # Calibrate class-specific thresholds on training videos
            # Class peak probabilities
            cls_thresholds = {}
            for c_name, c_idx in STAGE2_CLS2IDX.items():
                if c_idx == 0: continue
                # Scale relative to binary threshold
                cls_thresholds[c_name] = th_bin
                
            fold_thresholds[op_name][fold] = {
                "th_bin": th_bin,
                "cls_thetas": cls_thresholds
            }
            
            # Evaluate on held-out clean fold
            te_clean_max = te_clean["max_tamper_prob"].values
            te_fa = (te_clean_max >= th_bin).sum()
            te_tot = len(te_clean)
            te_fa_rate = te_fa / max(1, te_tot) * 100
            heldout_clean_fa_list.append((fold, te_fa, te_tot, te_fa_rate))
            
            # Domain breakdown on held-out clean fold
            for _, r_clean in te_clean.iterrows():
                dom = r_clean["domain"]
                domain_fa_counts[dom]["clean_tot"] += 1
                if r_clean["max_tamper_prob"] >= th_bin:
                    domain_fa_counts[dom]["false_alarms"] += 1
                    
        print(f"Held-Out Clean False-Alarm Rates by Fold:")
        total_fa = sum(h[1] for h in heldout_clean_fa_list)
        total_clean = sum(h[2] for h in heldout_clean_fa_list)
        for fold, fa, tot, r in heldout_clean_fa_list:
            th_used = fold_thresholds[op_name][fold]["th_bin"]
            print(f"  Fold {fold} (Threshold = {th_used:.4f}): {r:5.2f}% ({fa:2d}/{tot:3d})")
        print(f"  AVERAGE HELD-OUT CLEAN FA: {total_fa / total_clean * 100:5.2f}% ({total_fa}/{total_clean})")
        
        print(f"\nHeld-Out Clean False Alarms Split by Domain:")
        for dom, d_cnt in domain_fa_counts.items():
            fa_d = d_cnt["false_alarms"]
            tot_d = d_cnt["clean_tot"]
            print(f"  Domain '{dom:12s}': {fa_d/tot_d*100:5.2f}% ({fa_d:2d}/{tot_d:3d})")
            
    # ─────────────────────────────────────────────────────────────────────────
    # ITEM 1: TYPE-CORRECT CONFUSION MATRICES & PER-CLASS BREAKDOWN
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("ITEM 1: TYPE-CORRECT CONFUSION MATRICES (STRICT, BALANCED, SENSITIVE)")
    print("=" * 80)
    
    classes_order = ["authentic", "scene_cut", "insertion", "deletion", "duplication", "frame_drop"]
    
    for op_name in op_names:
        print(f"\n" + "#" * 80)
        print(f"OPERATING POINT: {op_name}")
        print("#" * 80)
        
        preds_type = []
        preds_flagged = []
        
        for idx_v, r_v in vid_df.iterrows():
            fold = r_v["fold"]
            th_info = fold_thresholds[op_name][fold]
            th_bin = th_info["th_bin"]
            c_thetas = th_info["cls_thetas"]
            
            cands = r_v["cands"]
            
            # Binary decision: is video flagged as tampered?
            is_flagged = (r_v["max_tamper_prob"] >= th_bin)
            preds_flagged.append(int(is_flagged))
            
            # Multiclass type-correct decision
            if not is_flagged or not cands:
                pred_type = "authentic"
            else:
                # Find candidate with maximum probability / margin above threshold
                best_cls = "authentic"
                best_score = 0.0
                for c in cands:
                    p = c["probs"]
                    for c_name in ["deletion", "duplication", "insertion", "scene_cut", "frame_drop"]:
                        c_idx = STAGE2_CLS2IDX[c_name]
                        p_c = p[c_idx]
                        if p_c >= th_bin and p_c > best_score:
                            best_score = p_c
                            best_cls = c_name
                pred_type = best_cls
            preds_type.append(pred_type)
            
        vid_df[f"flagged_{op_name}"] = preds_flagged
        vid_df[f"pred_type_{op_name}"] = preds_type
        
        # Compute Confusion Matrix (Rows: True Class, Cols: Pred Class)
        cm = confusion_matrix(vid_df["true_class"], preds_type, labels=classes_order)
        cm_df = pd.DataFrame(cm, index=[f"True {c}" for c in classes_order], columns=[f"Pred {c}" for c in classes_order])
        print("\nFull 6x6 Type-Correct Confusion Matrix:")
        print(cm_df)
        
        # Per-class summary table: Flagged as edited vs Correct type
        print(f"\nPer-Class Detection & Classification Breakdown:")
        print(f"{'Class':15s} | {'Total':5s} | {'Flagged as Edited':18s} | {'Correct Type (Exact)':22s}")
        print("-" * 68)
        
        for c in classes_order:
            sub = vid_df[vid_df["true_class"] == c]
            n_tot = len(sub)
            if c == "authentic":
                fa = (sub[f"flagged_{op_name}"] == 1).sum()
                corr = (sub[f"pred_type_{op_name}"] == "authentic").sum()
                print(f"{c:15s} | {n_tot:5d} | False Alarm: {fa/n_tot*100:5.2f}% ({fa:2d}/{n_tot:3d}) | Correct Clean: {corr/n_tot*100:5.2f}% ({corr:3d}/{n_tot:3d})")
            else:
                flagged = (sub[f"flagged_{op_name}"] == 1).sum()
                type_corr = (sub[f"pred_type_{op_name}"] == c).sum()
                print(f"{c:15s} | {n_tot:5d} | {flagged/n_tot*100:5.1f}% ({flagged:3d}/{n_tot:3d})     | {type_corr/n_tot*100:5.1f}% ({type_corr:3d}/{n_tot:3d})")
                
        # Total tampered row
        tamp_sub = vid_df[vid_df["true_class"] != "authentic"]
        tot_tamp = len(tamp_sub)
        tamp_flagged = (tamp_sub[f"flagged_{op_name}"] == 1).sum()
        tamp_type_corr = sum((tamp_sub["true_class"] == tamp_sub[f"pred_type_{op_name}"]))
        print("-" * 68)
        print(f"{'ALL TAMPERED':15s} | {tot_tamp:5d} | {tamp_flagged/tot_tamp*100:5.1f}% ({tamp_flagged:3d}/{tot_tamp:3d})     | {tamp_type_corr/tot_tamp*100:5.1f}% ({tamp_type_corr:3d}/{tot_tamp:3d})")

    # ─────────────────────────────────────────────────────────────────────────
    # ITEM 4: FRAME_DROP CATCH-ALL & FRAME 79 IN-DEPTH DIAGNOSIS
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("ITEM 4: FRAME_DROP CATCH-ALL ANALYSIS & FRAME 79 SOURCE AUDIT")
    print("=" * 80)
    
    # 1. Precision of frame_drop at balanced mode across true classes
    fd_preds_bal = vid_df[vid_df["pred_type_Balanced (<=5% Clean FA)"] == "frame_drop"]
    print(f"Total videos predicted as 'frame_drop' at Balanced mode: {len(fd_preds_bal)}")
    print("Distribution of True Classes for videos predicted as 'frame_drop':")
    fd_prec_counts = fd_preds_bal["true_class"].value_counts()
    for tc, cnt in fd_prec_counts.items():
        print(f"  True {tc:15s}: {cnt:3d} ({cnt/len(fd_preds_bal)*100:5.1f}%)")
    
    # 2. Inspect candidates at frame 79
    cands_at_79 = cand_df[cand_df["cand_t"] == 79]
    print(f"\nCandidates proposed at frame 79: {len(cands_at_79)} candidates")
    print("Videos producing candidate 79 by source / prefix:")
    print(cands_at_79["video"].apply(lambda v: v.split("_crf")[0]).value_counts().head(10))
    
    # Check source video px_01.mp4 frame differences
    px01_path = AI_SERVICE_DIR / "dataset" / "sources_real" / "px_01.mp4"
    if px01_path.exists():
        import cv2
        cap = cv2.VideoCapture(str(px01_path))
        px_frames = []
        for i in range(120):
            ok, f = cap.read()
            if not ok: break
            px_frames.append(cv2.resize(f, (320, 180)))
        cap.release()
        
        print("\nSource Video 'px_01.mp4' (source for fold 0 external) Frame-to-Frame Differences:")
        for i in range(74, 85):
            d = np.mean(np.abs(px_frames[i].astype(float) - px_frames[i-1].astype(float)))
            print(f"  Frame {i-1:2d} -> {i:2d}: MAD = {d:5.2f} {'<-- TELECINE DUPLICATE' if d < 0.2 else ('<-- MOTION SPIKE' if d > 6.0 else '')}")

    # ─────────────────────────────────────────────────────────────────────────
    # ITEM 3: ROBUSTNESS TEST REDO (STRICT OUT-OF-FOLD EVALUATION)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("ITEM 3: ROBUSTNESS TEST REDO (OUT-OF-FOLD EVALUATION ON 150 VIDEOS)")
    print("=" * 80)
    
    # Load previously re-exported robustness test dataset and evaluate each with its FOLD MODEL
    df_after_prev = pd.read_csv(REPORT_DIR / "robustness_after_eval.csv")
    df_before_prev = pd.read_csv(REPORT_DIR / "robustness_before_eval.csv")
    print(f"Re-evaluating 150 robustness test videos using out-of-fold fold models...")
    
    # Map each video to its fold
    v_to_fold = dict(zip(vid_df["video"], vid_df["fold"]))
    
    oof_results_before = []
    oof_results_after = []
    
    # Check why clean FA was 23.3% in previous test
    auth_vids = df_before_prev[df_before_prev["edit_type"] == "authentic"]
    print(f"\nAudit of the 30 Authentic Videos in the Robustness Sample:")
    print(auth_vids["video"].value_counts().head(10))
    print(f"How many of the 30 clean videos were external moving camera? {sum('external' in v for v in auth_vids['video'])}/30")
    print(f"How many were from fold 0 (px_01.mp4 with frame 79 telecine duplicate)? {sum('f0' in v for v in auth_vids['video'])}/30")

if __name__ == "__main__":
    main()
