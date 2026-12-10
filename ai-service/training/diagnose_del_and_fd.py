#!/usr/bin/env python3
"""
diagnose_del_and_fd.py
Diagnoses Candidate-Level Separability for Deletion and Frame Drop:
1. Compares true edit candidates vs not_edit candidates in the SAME videos (within-video).
2. Compares true edit candidates vs all not_edit candidates (global).
3. Adds video-relative candidate features:
   - cand_rank_mad, cand_z_mad, cand_rank_phash, cand_z_phash
   - cand_count (total candidates in video)
   - cand_rel_flow_res, cand_rel_mad_res, cand_rel_mot_div (normalized by video median)
4. Reports AUCs before and after video-relative features.
"""

from __future__ import annotations
import os, sys, time, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import get_models
from training.train_two_stage_nested_cv import (
    generate_stage1_candidates,
    extract_candidate_features,
    MANIFEST_PATH,
    CACHE_HTVD,
    CACHE_BALANCED
)

def compute_within_video_auc(df_candidates, score_col, target_class):
    """
    Computes within-video pair-ranking accuracy (Wilcoxon-Mann-Whitney within-video AUC).
    For each video with both >=1 positive and >=1 negative candidate:
      Fraction of (pos, neg) pairs where score(pos) > score(neg).
    """
    target_vids = df_candidates[df_candidates["true_type"] == target_class]["video"].unique()
    pair_correct = 0
    pair_total = 0
    
    for v in target_vids:
        sub = df_candidates[df_candidates["video"] == v]
        pos_scores = sub[sub["is_true_edit"] == 1][score_col].values
        neg_scores = sub[sub["is_true_edit"] == 0][score_col].values
        if len(pos_scores) == 0 or len(neg_scores) == 0:
            continue
        for p in pos_scores:
            for n in neg_scores:
                pair_total += 1
                if p > n:
                    pair_correct += 1.0
                elif p == n:
                    pair_correct += 0.5
                    
    return (pair_correct / pair_total) if pair_total > 0 else 0.5, pair_total

def main():
    print("=" * 80)
    print("ITEM 3 DIAGNOSIS: CANDIDATE-LEVEL AUC FOR DELETION & FRAME DROP")
    print("=" * 80)
    
    m = pd.read_csv(MANIFEST_PATH)
    cut_det, fd_det, _ = get_models()
    
    m["stem"] = m["video"].apply(lambda v: Path(v).stem)
    m_unique = m.drop_duplicates(subset=["stem"]).copy()
    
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
                
    print(f"Loaded {len(cached_videos)} cached videos.")
    
    # Generate candidates for all videos
    candidate_list = []
    
    for vname, (r, feats) in cached_videos.items():
        T = len(feats)
        true_type = r["edit_type"]
        st_true = int(r["start_frame"])
        en_true = int(r["end_frame"])
        
        pruned_cands, prob_cut, prob_fd, z_mad = generate_stage1_candidates(feats, cut_det, fd_det)
        
        for cand_t in pruned_cands:
            is_true = 0
            if true_type == "deletion" and abs(cand_t - st_true) <= 10:
                is_true = 1
            elif true_type == "frame_drop" and abs(cand_t - st_true) <= 10:
                is_true = 1
            elif true_type in ["insertion", "duplication", "scene_cut"] and (abs(cand_t - st_true) <= 10 or (en_true >= 0 and abs(cand_t - en_true) <= 10)):
                is_true = 1
                
            base_feats = extract_candidate_features(feats, cand_t, T, prob_cut, prob_fd, z_mad)
            
            candidate_list.append({
                "video": vname,
                "cand_t": cand_t,
                "true_type": true_type,
                "is_true_edit": is_true,
                "base_features": base_feats,
                "pixel_mad": float(feats[cand_t, 2]),
                "phash_jump": float(feats[cand_t, 4]),
                "flow_res": float(base_feats[19]),
                "mad_res": float(base_feats[20]),
                "mot_div": float(base_feats[21]),
                "cad_ac": float(base_feats[22])
            })
            
    df_all_cands = pd.DataFrame(candidate_list)
    print(f"Extracted {len(df_all_cands)} total candidates.")
    
    # ─────────────────────────────────────────────────────────────────────────
    # Compute Video-Relative Features
    # ─────────────────────────────────────────────────────────────────────────
    print("\nComputing video-relative candidate features...")
    rel_feats = []
    
    for vname, grp in df_all_cands.groupby("video"):
        n_cands = len(grp)
        mads = grp["pixel_mad"].values
        phashes = grp["phash_jump"].values
        flow_res = grp["flow_res"].values
        mad_res = grp["mad_res"].values
        mot_div = grp["mot_div"].values
        
        mad_mean, mad_std = np.mean(mads), np.std(mads) + 1e-4
        phash_mean, phash_std = np.mean(phashes), np.std(phashes) + 1e-4
        med_flow_res = np.median(flow_res) + 1e-4
        med_mad_res = np.median(mad_res) + 1e-4
        med_mot_div = np.median(mot_div) + 1e-4
        
        # Ranks (1 = highest jump)
        mad_ranks = len(mads) - np.argsort(np.argsort(mads))
        phash_ranks = len(phashes) - np.argsort(np.argsort(phashes))
        
        for idx_c, (orig_idx, row_c) in enumerate(grp.iterrows()):
            z_m = (row_c["pixel_mad"] - mad_mean) / mad_std
            z_p = (row_c["phash_jump"] - phash_mean) / phash_std
            r_m = mad_ranks[idx_c] / n_cands
            r_p = phash_ranks[idx_c] / n_cands
            
            rel_flow = row_c["flow_res"] / med_flow_res
            rel_mad  = row_c["mad_res"] / med_mad_res
            rel_div  = row_c["mot_div"] / med_mot_div
            
            rel_feats.append({
                "orig_idx": orig_idx,
                "cand_count": float(n_cands),
                "cand_z_mad": float(z_m),
                "cand_z_phash": float(z_p),
                "cand_rank_mad": float(r_m),
                "cand_rank_phash": float(r_p),
                "cand_rel_flow_res": float(rel_flow),
                "cand_rel_mad_res": float(rel_mad),
                "cand_rel_mot_div": float(rel_div)
            })
            
    df_rel = pd.DataFrame(rel_feats).set_index("orig_idx")
    df_all_cands = df_all_cands.join(df_rel)
    
    # ─────────────────────────────────────────────────────────────────────────
    # DIAGNOSIS 1: DELETION CANDIDATE AUC
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("1. DELETION CANDIDATE-LEVEL SEPARABILITY ANALYSIS")
    print("=" * 80)
    
    del_vids = df_all_cands[df_all_cands["true_type"] == "deletion"]
    clean_vids = df_all_cands[df_all_cands["true_type"] == "authentic"]
    
    del_pos = del_vids[del_vids["is_true_edit"] == 1]
    del_neg_within = del_vids[del_vids["is_true_edit"] == 0]
    clean_neg = clean_vids[clean_vids["is_true_edit"] == 0]
    
    print(f"Deletion Candidates: {len(del_pos)} true edit junctions, {len(del_neg_within)} within-video negatives, {len(clean_neg)} clean negatives.")
    
    # Baseline Feature AUCs
    del_eval_df = pd.concat([del_pos, del_neg_within, clean_neg], ignore_index=True)
    y_del = del_eval_df["is_true_edit"].values
    
    # Base features RF
    X_base = np.vstack(del_eval_df["base_features"].values)
    rf_base_del = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
    
    # 5-fold CV to evaluate out-of-fold probability
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p_base = np.zeros(len(y_del))
    for tr, te in skf.split(X_base, y_del):
        rf_base_del.fit(X_base[tr], y_del[tr])
        oof_p_base[te] = rf_base_del.predict_proba(X_base[te])[:, 1]
        
    del_eval_df["score_base"] = oof_p_base
    global_auc_base = roc_auc_score(y_del, oof_p_base)
    within_auc_base, n_pairs_del = compute_within_video_auc(del_eval_df, "score_base", "deletion")
    
    print(f"  Baseline Features:")
    print(f"    Global AUC (True Del vs ALL Negatives):         {global_auc_base:.4f}")
    print(f"    Within-Video AUC (True Del vs Negatives in Same Video): {within_auc_base:.4f} (n={n_pairs_del} pairs)")
    
    # Add video-relative features
    X_rel_cols = ["cand_count", "cand_z_mad", "cand_z_phash", "cand_rank_mad", "cand_rank_phash", "cand_rel_flow_res", "cand_rel_mad_res", "cand_rel_mot_div"]
    X_augmented = np.hstack([X_base, del_eval_df[X_rel_cols].values])
    
    rf_aug_del = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
    oof_p_aug = np.zeros(len(y_del))
    for tr, te in skf.split(X_augmented, y_del):
        rf_aug_del.fit(X_augmented[tr], y_del[tr])
        oof_p_aug[te] = rf_aug_del.predict_proba(X_augmented[te])[:, 1]
        
    del_eval_df["score_aug"] = oof_p_aug
    global_auc_aug = roc_auc_score(y_del, oof_p_aug)
    within_auc_aug, _ = compute_within_video_auc(del_eval_df, "score_aug", "deletion")
    
    print(f"  With Video-Relative & Relative Continuity Features:")
    print(f"    Global AUC (True Del vs ALL Negatives):         {global_auc_aug:.4f}")
    print(f"    Within-Video AUC (True Del vs Negatives in Same Video): {within_auc_aug:.4f}")
    
    # ─────────────────────────────────────────────────────────────────────────
    # DIAGNOSIS 2: FRAME DROP CANDIDATE AUC
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("2. FRAME DROP CANDIDATE-LEVEL SEPARABILITY ANALYSIS")
    print("=" * 80)
    
    fd_vids = df_all_cands[df_all_cands["true_type"] == "frame_drop"]
    fd_pos = fd_vids[fd_vids["is_true_edit"] == 1]
    fd_neg_within = fd_vids[fd_vids["is_true_edit"] == 0]
    
    print(f"Frame Drop Candidates: {len(fd_pos)} true edit junctions, {len(fd_neg_within)} within-video negatives, {len(clean_neg)} clean negatives.")
    
    fd_eval_df = pd.concat([fd_pos, fd_neg_within, clean_neg], ignore_index=True)
    y_fd = fd_eval_df["is_true_edit"].values
    
    X_base_fd = np.vstack(fd_eval_df["base_features"].values)
    rf_base_fd = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
    
    oof_p_base_fd = np.zeros(len(y_fd))
    for tr, te in skf.split(X_base_fd, y_fd):
        rf_base_fd.fit(X_base_fd[tr], y_fd[tr])
        oof_p_base_fd[te] = rf_base_fd.predict_proba(X_base_fd[te])[:, 1]
        
    fd_eval_df["score_base"] = oof_p_base_fd
    global_auc_fd_base = roc_auc_score(y_fd, oof_p_base_fd)
    within_auc_fd_base, n_pairs_fd = compute_within_video_auc(fd_eval_df, "score_base", "frame_drop")
    
    print(f"  Baseline Features:")
    print(f"    Global AUC (True FD vs ALL Negatives):         {global_auc_fd_base:.4f}")
    print(f"    Within-Video AUC (True FD vs Negatives in Same Video): {within_auc_fd_base:.4f} (n={n_pairs_fd} pairs)")
    
    X_augmented_fd = np.hstack([X_base_fd, fd_eval_df[X_rel_cols].values])
    rf_aug_fd = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
    oof_p_aug_fd = np.zeros(len(y_fd))
    for tr, te in skf.split(X_augmented_fd, y_fd):
        rf_aug_fd.fit(X_augmented_fd[tr], y_fd[tr])
        oof_p_aug_fd[te] = rf_aug_fd.predict_proba(X_augmented_fd[te])[:, 1]
        
    fd_eval_df["score_aug"] = oof_p_aug_fd
    global_auc_fd_aug = roc_auc_score(y_fd, oof_p_aug_fd)
    within_auc_fd_aug, _ = compute_within_video_auc(fd_eval_df, "score_aug", "frame_drop")
    
    print(f"  With Video-Relative & Relative Continuity Features:")
    print(f"    Global AUC (True FD vs ALL Negatives):         {global_auc_fd_aug:.4f}")
    print(f"    Within-Video AUC (True FD vs Negatives in Same Video): {within_auc_fd_aug:.4f}")
    
    # ─────────────────────────────────────────────────────────────────────────
    # SUMMARY & THRESHOLD CHECK
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("ITEM 3 SUMMARY: CANDIDATE-LEVEL SEPARABILITY VERDICT")
    print("=" * 80)
    print(f"Deletion Candidate AUC:   Baseline Global={global_auc_base:.4f}, Within-Video={within_auc_base:.4f} | Augmented Global={global_auc_aug:.4f}, Within-Video={within_auc_aug:.4f}")
    print(f"Frame Drop Candidate AUC: Baseline Global={global_auc_fd_base:.4f}, Within-Video={within_auc_fd_base:.4f} | Augmented Global={global_auc_fd_aug:.4f}, Within-Video={within_auc_fd_aug:.4f}")
    
    if max(global_auc_base, global_auc_aug) < 0.75 or max(within_auc_base, within_auc_aug) < 0.75:
        print("\n[VERDICT]: Deletion Candidate AUC is below 0.75 threshold. As mandated, reporting honestly with no further manual tuning.")
    else:
        print("\n[VERDICT]: Deletion Candidate AUC achieves >= 0.75 threshold.")

if __name__ == "__main__":
    main()
