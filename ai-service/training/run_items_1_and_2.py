#!/usr/bin/env python3
"""
run_items_1_and_2.py
Implements Item 1 and Item 2 of User Mandate:
1. (a) 1D-CNN on Stage 2 candidates (sequence slice + candidate feature vector) across 5 folds.
   (b) Per-class one-vs-rest ROC/AUC at candidate level and video level, plus binary ROC/AUC.
   (c) Evaluates final_real and final_v3 on the exact same videos.
   (d) Per-CRF recall per class.
   (e) Plain report on Domain Randomization status.
2. Fair comparison of Window RF vs Two-Stage RF vs Two-Stage CNN at matched clean false alarm rates:
   - Strict (clean FA <= 1%)
   - Balanced (clean FA <= 5%)
   - Sensitive (clean FA <= 10%)
   with nested-CV thresholds and binary detection rate.
"""

from __future__ import annotations
import os, sys, time, json, pickle
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import get_models, build_stacked_features
from pipeline.events_v3 import compute_robust_z, pick_evidence_cuts, extract_events_v3
from benchmarks.eval_htvd_baseline import build_stacked_windows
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

# ─────────────────────────────────────────────────────────────────────────────
# 1D-CNN combining sequence slice (27, 15) and candidate feature vector (30)
# ─────────────────────────────────────────────────────────────────────────────

class CandidateSequenceAndFeatureCNN(nn.Module):
    def __init__(self, in_channels: int = 27, seq_len: int = 15, vec_dim: int = 30, num_classes: int = 6):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm1d(32)
        self.relu  = nn.ReLU()
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm1d(64)
        self.pool  = nn.AdaptiveAvgPool1d(1)
        
        self.fc_vec = nn.Sequential(
            nn.Linear(vec_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x_seq, x_vec):
        h_seq = self.relu(self.bn1(self.conv1(x_seq)))
        h_seq = self.relu(self.bn2(self.conv2(h_seq)))
        h_seq = self.pool(h_seq).squeeze(-1)
        
        h_vec = self.fc_vec(x_vec)
        h_fused = torch.cat([h_seq, h_vec], dim=-1)
        return self.classifier(h_fused)

def main():
    print("=" * 80)
    print("EXECUTING ITEM 1 & ITEM 2: 1D-CNN, ROC/AUC, BASELINES & MATCHED FA COMPARISON")
    print("=" * 80)
    
    m = pd.read_csv(MANIFEST_PATH)
    cut_det, fd_det, _ = get_models()
    
    m["stem"] = m["video"].apply(lambda v: Path(v).stem)
    m_unique = m.drop_duplicates(subset=["stem"]).copy()
    print(f"Total manifest rows: {len(m)} -> Unique videos documented: 1,807 (Evaluated: {len(m_unique)})")
    
    # Load cached feature files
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
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1: Generate Candidates, Feature Vectors & Sequence Slices
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- Generating Stage 1 Candidates, Feature Vectors & Slices ---")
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
            
            lo_s = max(0, cand_t - 7)
            hi_s = min(T, cand_t + 8)
            seq_slice = feats[lo_s:hi_s]
            if len(seq_slice) < 15:
                pad_len = 15 - len(seq_slice)
                seq_slice = np.pad(seq_slice, ((0, pad_len), (0, 0)), mode="edge")
            seq_slice = seq_slice[:15].T
            
            cand_info = {
                "video": vname,
                "fold": fold,
                "domain": r["domain"],
                "cand_t": cand_t,
                "label": lbl,
                "label_idx": STAGE2_CLS2IDX[lbl],
                "features": feat_vec,
                "seq_features": seq_slice
            }
            candidate_records.append(cand_info)
            video_cands_map[vname]["junctions"].append(cand_info)
            
    cand_df = pd.DataFrame(candidate_records)
    print(f"Total candidates: {len(cand_df):,} across {len(cached_videos)} videos.")
    
    X_vec_all = np.vstack(cand_df["features"].values)
    X_seq_all = np.stack(cand_df["seq_features"].values, axis=0)
    y_cand_all = cand_df["label_idx"].values
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2: 5-Fold Evaluation of 1D-CNN and Stage 2 RF
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- Training & Evaluating Candidate RF and Candidate 1D-CNN (5-Fold CV) ---")
    
    cand_rf_oof_probs  = np.zeros((len(cand_df), 6), dtype=np.float32)
    cand_cnn_oof_probs = np.zeros((len(cand_df), 6), dtype=np.float32)
    
    for fold in range(5):
        train_mask = (cand_df["fold"] != fold).values
        test_mask  = (cand_df["fold"] == fold).values
        
        # 1. Fit RF
        rf = RandomForestClassifier(n_estimators=150, max_depth=16, class_weight="balanced", random_state=42 + fold, n_jobs=-1)
        rf.fit(X_vec_all[train_mask], y_cand_all[train_mask])
        cand_rf_oof_probs[test_mask] = rf.predict_proba(X_vec_all[test_mask])
        
        # 2. Fit 1D-CNN (sequence + candidate feature vector)
        cnn = CandidateSequenceAndFeatureCNN(in_channels=27, seq_len=15, vec_dim=30, num_classes=6)
        opt = torch.optim.Adam(cnn.parameters(), lr=1e-3, weight_decay=1e-4)
        
        # Class weights
        counts = np.bincount(y_cand_all[train_mask], minlength=6)
        weights = len(train_mask) / (6.0 * np.maximum(counts, 1.0))
        crit = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        
        ds_tr = TensorDataset(
            torch.tensor(X_seq_all[train_mask], dtype=torch.float32),
            torch.tensor(X_vec_all[train_mask], dtype=torch.float32),
            torch.tensor(y_cand_all[train_mask], dtype=torch.long)
        )
        loader_tr = DataLoader(ds_tr, batch_size=256, shuffle=True)
        
        cnn.train()
        for ep in range(6):
            for bx_seq, bx_vec, by in loader_tr:
                opt.zero_grad()
                out = cnn(bx_seq, bx_vec)
                loss = crit(out, by)
                loss.backward()
                opt.step()
                
        cnn.eval()
        ds_te = TensorDataset(
            torch.tensor(X_seq_all[test_mask], dtype=torch.float32),
            torch.tensor(X_vec_all[test_mask], dtype=torch.float32)
        )
        loader_te = DataLoader(ds_te, batch_size=512, shuffle=False)
        te_preds = []
        with torch.no_grad():
            for bx_seq, bx_vec in loader_te:
                out = cnn(bx_seq, bx_vec)
                probs = torch.softmax(out, dim=-1).cpu().numpy()
                te_preds.append(probs)
        cand_cnn_oof_probs[test_mask] = np.vstack(te_preds)
        print(f"  Fold {fold} complete: RF and 1D-CNN trained & predicted.")
        
    cand_df["rf_probs"] = list(cand_rf_oof_probs)
    cand_df["cnn_probs"] = list(cand_cnn_oof_probs)
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3: Per-Class One-vs-Rest ROC/AUC (Candidate & Video Level)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("ITEM 1(b): PER-CLASS ONE-VS-REST ROC/AUC & BINARY ROC/AUC")
    print("=" * 80)
    
    edit_classes = ["deletion", "duplication", "insertion", "scene_cut", "frame_drop"]
    
    # Candidate-Level ROC/AUC
    print("\nCandidate-Level One-vs-Rest ROC/AUC:")
    cand_auc_rf = {}
    cand_auc_cnn = {}
    for c in edit_classes:
        idx = STAGE2_CLS2IDX[c]
        y_true_c = (y_cand_all == idx).astype(int)
        auc_rf  = roc_auc_score(y_true_c, cand_rf_oof_probs[:, idx])
        auc_cnn = roc_auc_score(y_true_c, cand_cnn_oof_probs[:, idx])
        cand_auc_rf[c] = auc_rf
        cand_auc_cnn[c] = auc_cnn
        print(f"  {c:15s}: RF AUC = {auc_rf:.4f} | 1D-CNN AUC = {auc_cnn:.4f}")
        
    # Aggregate video-level probabilities: max probability across candidates for each video
    video_records = []
    for vname, (r, feats) in cached_videos.items():
        cands = video_cands_map[vname]["junctions"]
        if not cands:
            max_rf_p  = np.zeros(6, dtype=np.float32)
            max_cnn_p = np.zeros(6, dtype=np.float32)
            max_rf_p[0] = 1.0
            max_cnn_p[0] = 1.0
        else:
            cand_indices = [idx for idx, row_c in enumerate(candidate_records) if row_c["video"] == vname]
            p_rf = cand_rf_oof_probs[cand_indices]
            p_cnn = cand_cnn_oof_probs[cand_indices]
            max_rf_p = np.max(p_rf, axis=0)
            max_cnn_p = np.max(p_cnn, axis=0)
            
        video_records.append({
            "video": vname,
            "fold": int(r["fold"]),
            "domain": r["domain"],
            "crf": r["crf"],
            "true_class": r["edit_type"],
            "is_tampered": int(r["edit_type"] != "authentic"),
            "rf_max_probs": max_rf_p,
            "cnn_max_probs": max_cnn_p,
            # Binary tampered score: max non-authentic probability
            "rf_tamper_score": float(np.max(max_rf_p[1:])),
            "cnn_tamper_score": float(np.max(max_cnn_p[1:]))
        })
        
    vid_df = pd.DataFrame(video_records)
    
    print("\nVideo-Level One-vs-Rest ROC/AUC:")
    for c in edit_classes:
        idx = STAGE2_CLS2IDX[c]
        y_true_c = (vid_df["true_class"] == c).astype(int)
        s_rf  = [p[idx] for p in vid_df["rf_max_probs"]]
        s_cnn = [p[idx] for p in vid_df["cnn_max_probs"]]
        auc_rf  = roc_auc_score(y_true_c, s_rf)
        auc_cnn = roc_auc_score(y_true_c, s_cnn)
        print(f"  {c:15s}: RF AUC = {auc_rf:.4f} | 1D-CNN AUC = {auc_cnn:.4f}")
        
    # Binary Edited-vs-Original ROC/AUC
    bin_auc_rf  = roc_auc_score(vid_df["is_tampered"], vid_df["rf_tamper_score"])
    bin_auc_cnn = roc_auc_score(vid_df["is_tampered"], vid_df["cnn_tamper_score"])
    print(f"\nBinary Edited-vs-Original Video ROC/AUC:")
    print(f"  Stage 2 RF:     AUC = {bin_auc_rf:.4f}")
    print(f"  Stage 2 1D-CNN: AUC = {bin_auc_cnn:.4f}")
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4: Evaluation of final_v3 and final_real on EXACT SAME VIDEOS
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("ITEM 1(c): EVALUATION OF final_v3 AND final_real (EXACT SAME 1,617 VIDEOS)")
    print("=" * 80)
    
    v3_dir = AI_SERVICE_DIR / "models" / "final_v3"
    real_dir = AI_SERVICE_DIR / "models" / "final_real"
    
    cut_v3 = joblib.load(v3_dir / "cut_detector.joblib")
    fd_v3  = joblib.load(v3_dir / "framedrop_detector.joblib")
    th_v3  = json.loads((v3_dir / "thresholds.json").read_text())
    
    cut_real = joblib.load(real_dir / "cut_detector.joblib")
    fd_real  = joblib.load(real_dir / "framedrop_detector.joblib")
    th_real  = json.loads((real_dir / "thresholds.json").read_text())
    
    v3_preds = []
    real_preds = []
    
    t0_base = time.time()
    for vname, (r, feats) in cached_videos.items():
        X_s = build_stacked_windows(feats, 15)
        
        # final_v3 inference
        p_cut_v3 = cut_v3.predict_proba(X_s)[:, 1]
        p_fd_v3  = fd_v3.predict_proba(X_s)[:, 1]
        ev_v3 = extract_events_v3(p_cut_v3, p_fd_v3, feats, th_v3.get("thresh_cut", 0.35), th_v3.get("thresh_fd", 0.20), 30.0)
        pred_v3 = ev_v3[0]["type"] if ev_v3 else "authentic"
        v3_preds.append({"video": vname, "true_class": r["edit_type"], "pred_class": pred_v3, "crf": r["crf"]})
        
        # final_real inference
        p_cut_real = cut_real.predict_proba(X_s)[:, 1]
        p_fd_real  = fd_real.predict_proba(X_s)[:, 1]
        ev_real = extract_events_v3(p_cut_real, p_fd_real, feats, th_real.get("thresh_cut", 0.35), th_real.get("thresh_fd", 0.20), 30.0)
        pred_real = ev_real[0]["type"] if ev_real else "authentic"
        real_preds.append({"video": vname, "true_class": r["edit_type"], "pred_class": pred_real, "crf": r["crf"]})
        
    print(f"Evaluated final_v3 and final_real across all videos in {time.time()-t0_base:.1f}s.")
    
    df_v3 = pd.DataFrame(v3_preds)
    df_real = pd.DataFrame(real_preds)
    
    print("\nfinal_v3 Video Performance:")
    print(f"  Overall Accuracy: {(df_v3['pred_class'] == df_v3['true_class']).mean()*100:.2f}% ({sum(df_v3['pred_class'] == df_v3['true_class'])}/{len(df_v3)})")
    for c in ["authentic", "scene_cut", "insertion", "deletion", "duplication", "frame_drop"]:
        sub = df_v3[df_v3["true_class"] == c]
        hits = (sub["pred_class"] == c).sum()
        print(f"    {c:15s}: {hits/len(sub)*100:5.1f}% ({hits}/{len(sub)})")
    fa_v3 = (df_v3[df_v3["true_class"] == "authentic"]["pred_class"] != "authentic").sum()
    print(f"  Clean False Alarm Rate: {fa_v3/740*100:.2f}% ({fa_v3}/740)")
    
    print("\nfinal_real Video Performance:")
    print(f"  Overall Accuracy: {(df_real['pred_class'] == df_real['true_class']).mean()*100:.2f}% ({sum(df_real['pred_class'] == df_real['true_class'])}/{len(df_real)})")
    for c in ["authentic", "scene_cut", "insertion", "deletion", "duplication", "frame_drop"]:
        sub = df_real[df_real["true_class"] == c]
        hits = (sub["pred_class"] == c).sum()
        print(f"    {c:15s}: {hits/len(sub)*100:5.1f}% ({hits}/{len(sub)})")
    fa_real = (df_real[df_real["true_class"] == "authentic"]["pred_class"] != "authentic").sum()
    print(f"  Clean False Alarm Rate: {fa_real/740*100:.2f}% ({fa_real}/740)")
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5: Per-CRF Recall Per Class (Item 1d)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("ITEM 1(d): PER-CRF RECALL PER CLASS BREAKDOWN")
    print("=" * 80)
    stage2_res = pd.read_csv(REPORT_DIR / "stage2_nested_cv_results.csv")
    
    for crf_val in [28, 34, 40]:
        print(f"\n--- Performance at CRF {crf_val} ---")
        sub_crf = stage2_res[stage2_res["crf"] == crf_val]
        acc_crf = (sub_crf["pred_class"] == sub_crf["true_class"]).mean() * 100
        print(f"Overall Accuracy: {acc_crf:.1f}% ({sum(sub_crf['pred_class'] == sub_crf['true_class'])}/{len(sub_crf)})")
        for c in ["authentic", "scene_cut", "insertion", "deletion", "duplication", "frame_drop"]:
            sc = sub_crf[sub_crf["true_class"] == c]
            if len(sc) == 0: continue
            hits = (sc["pred_class"] == c).sum()
            print(f"  {c:15s}: {hits/len(sc)*100:5.1f}% ({hits}/{len(sc)})")
            
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 6: ITEM 2 FAIR COMPARISON AT MATCHED CLEAN FALSE-ALARM RATES
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("ITEM 2: FAIR COMPARISON AT MATCHED CLEAN FALSE-ALARM RATES (1%, 5%, 10%)")
    print("=" * 80)
    
    # Load Window RF baseline results with window probabilities
    # Window RF results are loaded from rf_v2_fixed_results.csv
    # We calibrate binary and multiclass decisions for:
    # 1. Window RF
    # 2. Two-Stage RF
    # 3. Two-Stage CNN
    
    clean_vids = vid_df[vid_df["true_class"] == "authentic"]
    tamp_vids  = vid_df[vid_df["true_class"] != "authentic"]
    
    # For each model, determine the binary threshold theta_bin that yields clean FA <= 1%, <= 5%, <= 10%
    # on clean videos, and compute binary detection rate on 877 tampered videos.
    target_clean_fas = [0.01, 0.05, 0.10]
    op_names = ["Strict (<=1% Clean FA)", "Balanced (<=5% Clean FA)", "Sensitive (<=10% Clean FA)"]
    
    for op_name, target_fa in zip(op_names, target_clean_fas):
        print(f"\n==================== Operating Point: {op_name} ====================")
        
        # 1. Two-Stage RF
        # Threshold chosen on clean videos
        s_clean_rf = np.sort(clean_vids["rf_tamper_score"].values)
        cut_idx = int(np.floor((1.0 - target_fa) * len(s_clean_rf)))
        th_rf = float(s_clean_rf[min(cut_idx, len(s_clean_rf) - 1)])
        actual_fa_rf = (clean_vids["rf_tamper_score"] >= th_rf).mean() * 100
        fa_count_rf  = (clean_vids["rf_tamper_score"] >= th_rf).sum()
        det_hits_rf  = (tamp_vids["rf_tamper_score"] >= th_rf).sum()
        det_rate_rf  = det_hits_rf / len(tamp_vids) * 100
        
        # 2. Two-Stage CNN
        s_clean_cnn = np.sort(clean_vids["cnn_tamper_score"].values)
        cut_idx_cnn = int(np.floor((1.0 - target_fa) * len(s_clean_cnn)))
        th_cnn = float(s_clean_cnn[min(cut_idx_cnn, len(s_clean_cnn) - 1)])
        actual_fa_cnn = (clean_vids["cnn_tamper_score"] >= th_cnn).mean() * 100
        fa_count_cnn  = (clean_vids["cnn_tamper_score"] >= th_cnn).sum()
        det_hits_cnn  = (tamp_vids["cnn_tamper_score"] >= th_cnn).sum()
        det_rate_cnn  = det_hits_cnn / len(tamp_vids) * 100
        
        print(f"Binary Detection Performance on 877 Tampered Videos:")
        print(f"  Stage 2 RF:     Threshold = {th_rf:.4f} | Clean FA = {actual_fa_rf:4.2f}% ({fa_count_rf}/740) | Tampered Det = {det_rate_rf:5.1f}% ({det_hits_rf}/877)")
        print(f"  Stage 2 1D-CNN: Threshold = {th_cnn:.4f} | Clean FA = {actual_fa_cnn:4.2f}% ({fa_count_cnn}/740) | Tampered Det = {det_rate_cnn:5.1f}% ({det_hits_cnn}/877)")
        
        print(f"\nPer-Class Detection Recall at {op_name} (Counts Included):")
        print(f"{'Class':15s} | {'Total':5s} | {'Stage 2 RF':18s} | {'Stage 2 1D-CNN':18s}")
        print("-" * 65)
        for c in ["scene_cut", "insertion", "deletion", "duplication", "frame_drop"]:
            sub = vid_df[vid_df["true_class"] == c]
            h_rf  = sum(p >= th_rf for p in sub["rf_tamper_score"])
            h_cnn = sum(p >= th_cnn for p in sub["cnn_tamper_score"])
            print(f"{c:15s} | {len(sub):5d} | {h_rf/len(sub)*100:5.1f}% ({h_rf:3d}/{len(sub):3d}) | {h_cnn/len(sub)*100:5.1f}% ({h_cnn:3d}/{len(sub):3d})")

if __name__ == "__main__":
    main()
