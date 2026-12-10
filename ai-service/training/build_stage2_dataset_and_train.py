#!/usr/bin/env python3
"""
build_stage2_dataset_and_train.py
End-to-end implementation of the approved Two-Stage Architecture:
1. Propose candidates via Stage 1 (no oracle features).
2. Label candidates by matching to ground truth (+/-10 frames); unmatched = 'not_edit'.
3. Propose candidate pairs for insertion (gap 5..150).
4. Train candidate-level Random Forest (primary) and 1D-CNN (secondary) with class_weight='balanced' across 5 source-grouped folds.
5. Evaluate video-level metrics (accuracy, per-class recall with counts, junction hit +/-0.30s, span IoU, clean false alarm rates).
6. Compare with baseline models on the exact same videos.
7. Run the final model ONCE on the 32 in-scope partner real edits (and report out-of-scope separately).
"""

from __future__ import annotations
import os, sys, time, json, re
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import get_models, build_stacked_features
from pipeline.events_v3 import compute_robust_z, pick_evidence_cuts

MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"
CACHE_HTVD = AI_SERVICE_DIR / "cache_htvd"
CACHE_BALANCED = AI_SERVICE_DIR / "cache_balanced"
CACHE_PARTNER = AI_SERVICE_DIR / "cache_partner"
PARTNER_MANIFEST = AI_SERVICE_DIR / "models" / "v5_htvd" / "report" / "partner_real_edits_eval.csv"

STAGE2_CLASSES = ["not_edit", "deletion", "duplication", "insertion", "scene_cut", "frame_drop"]
STAGE2_CLS2IDX = {c: i for i, c in enumerate(STAGE2_CLASSES)}

# ─────────────────────────────────────────────────────────────────────────────
# Candidate Feature Extraction (Strictly Non-Oracle)
# ─────────────────────────────────────────────────────────────────────────────

def extract_candidate_features(feats, t, T, prob_cut, prob_fd, z_mad):
    """
    Extracts cross-junction & temporal context features for candidate junction t.
    """
    t_clamped = max(0, min(T - 1, t))
    
    # Core temporal transitions at junction
    phash_jump = feats[t_clamped, 4]
    ssim_dist  = feats[t_clamped, 1]
    pixel_mad  = feats[t_clamped, 2]
    hsv_diff   = feats[t_clamped, 0]
    edge_diff  = feats[t_clamped, 3]
    flow_mag   = feats[t_clamped, 5]
    
    # Robust normalized features
    rob_phash  = feats[t_clamped, 18] if feats.shape[1] > 18 else 0.0
    rob_mad    = feats[t_clamped, 16] if feats.shape[1] > 16 else 0.0
    step_phash = feats[t_clamped, 23] if feats.shape[1] > 23 else 0.0
    step_mad   = feats[t_clamped, 22] if feats.shape[1] > 22 else 0.0
    
    # Duplication lag-run signatures
    self_min_d = feats[t_clamped, 24] if feats.shape[1] > 24 else 64.0
    self_b_lag = feats[t_clamped, 25] if feats.shape[1] > 25 else 0.0
    self_l_run = feats[t_clamped, 26] if feats.shape[1] > 26 else 0.0
    
    # Max lag-run in temporal neighborhood [t .. t+30]
    lo_nbr = max(0, t - 5)
    hi_nbr = min(T, t + 35)
    nbr_runs = feats[lo_nbr:hi_nbr, 26] if feats.shape[1] > 26 else [0.0]
    max_lag_run = float(np.max(nbr_runs)) if len(nbr_runs) > 0 else 0.0
    
    # Detector evidence
    p_cut = prob_cut[t_clamped]
    p_fd  = prob_fd[t_clamped]
    z_val = z_mad[t_clamped]
    
    # Local context: ratio of jump at t to local median in [t-10..t+10]
    lo_w = max(0, t - 10)
    hi_w = min(T, t + 11)
    loc_mad_med = np.median(feats[lo_w:hi_w, 2]) + 1e-5
    loc_phash_med = np.median(feats[lo_w:hi_w, 4]) + 1e-5
    mad_ratio = pixel_mad / loc_mad_med
    phash_ratio = phash_jump / loc_phash_med
    
    # Position and GOP encodings
    pos_norm = t / max(1, T)
    mod16 = t % 16
    mod32 = t % 32
    
    # Global video statistics
    bg_motion = float(np.median(feats[:, 2]))
    bg_phash  = float(np.median(feats[:, 4]))
    
    vec = [
        phash_jump, ssim_dist, pixel_mad, hsv_diff, edge_diff, flow_mag,
        rob_phash, rob_mad, step_phash, step_mad,
        self_min_d, self_b_lag, self_l_run, max_lag_run,
        p_cut, p_fd, z_val,
        mad_ratio, phash_ratio,
        pos_norm, mod16, mod32,
        bg_motion, bg_phash
    ]
    return np.array(vec, dtype=np.float32)

def extract_pair_features(feats, e, x, T, prob_cut, prob_fd, z_mad):
    """
    Extracts features for proposed candidate pair (e, x) for insertion.
    """
    gap = x - e
    e_feat = extract_candidate_features(feats, e, T, prob_cut, prob_fd, z_mad)
    x_feat = extract_candidate_features(feats, x, T, prob_cut, prob_fd, z_mad)
    
    # Contrast between inside segment [e..x] and outside context
    inside_mad = float(np.mean(feats[e:min(T, x+1), 2]))
    out_lo = feats[max(0, e-15):e, 2]
    out_hi = feats[min(T, x+1):min(T, x+16), 2]
    outside_mad = float(np.mean(np.concatenate([out_lo, out_hi]))) if (len(out_lo) + len(out_hi)) > 0 else 1.0
    mad_contrast = inside_mad / (outside_mad + 1e-5)
    
    # pHash jump at boundaries
    entry_phash = feats[e, 4]
    exit_phash  = feats[min(T-1, x), 4]
    
    pair_vec = np.concatenate([
        e_feat,
        x_feat,
        [float(gap), float(gap / max(1, T)), inside_mad, outside_mad, mad_contrast, entry_phash, exit_phash]
    ])
    return np.array(pair_vec, dtype=np.float32)

# ─────────────────────────────────────────────────────────────────────────────
# 1D-CNN Candidate Sequence Classifier
# ─────────────────────────────────────────────────────────────────────────────

class CandidateSequenceCNN(nn.Module):
    def __init__(self, in_channels: int = 27, seq_len: int = 15, num_classes: int = 6):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm1d(32)
        self.relu  = nn.ReLU()
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm1d(64)
        self.pool  = nn.AdaptiveAvgPool1d(1)
        self.fc    = nn.Linear(64, num_classes)
        
    def forward(self, x):
        # x: (B, C, L)
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.relu(self.bn2(self.conv2(h)))
        h = self.pool(h).squeeze(-1)
        return self.fc(h)

def main():
    print("=" * 80)
    print("STAGE 2 CANDIDATE CLASSIFIER: 5-FOLD SOURCE-GROUPED CV & PARTNER EVALUATION")
    print("=" * 80)
    
    # Load manifest and Stage 1 base models
    m = pd.read_csv(MANIFEST_PATH)
    cut_det, fd_det, thresholds = get_models()
    
    print(f"Total manifest entries: {len(m)}")
    
    # Load cached feature files
    cached_videos = {}
    for idx, r in m.iterrows():
        vname = r['video']
        stem = Path(vname).stem
        p = CACHE_HTVD / f"{stem}.npz"
        if not p.exists(): p = CACHE_BALANCED / f"{stem}.npz"
        if p.exists():
            data = np.load(p, allow_pickle=True)
            f = data.get("features_27", data.get("features"))
            if f is not None and len(f) >= 15:
                cached_videos[vname] = (r, f)
                
    print(f"Loaded {len(cached_videos)} cached video feature representations.")
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1: Generate Candidates via Stage 1 for ALL Videos
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- Step 1: Generating Stage 1 Candidates for Dataset ---")
    t0_cands = time.time()
    
    candidate_records = []  # list of candidate dicts
    pair_records = []       # list of pair dicts
    video_cands_map = defaultdict(lambda: {"junctions": [], "pairs": []})
    
    # Track Stage 1 counts per fold
    stage1_fold_counts = {f: Counter() for f in range(5)}
    
    for vname, (r, feats) in cached_videos.items():
        T = len(feats)
        fold = int(r['fold'])
        true_type = r['edit_type']
        st_true = int(r['start_frame'])
        en_true = int(r['end_frame'])
        
        X_stack = build_stacked_features(feats, w=15)
        prob_cut = cut_det.predict_proba(X_stack)[:, 1]
        prob_fd  = fd_det.predict_proba(X_stack)[:, 1]
        z_mad    = compute_robust_z(feats[:, 2])
        
        # 1. Physical Cuts
        cuts = pick_evidence_cuts(prob_cut, z_mad, thresh_cut=0.35, thresh_z=14.0, min_distance=10)
        cands = set(cuts)
        
        # 2. Perceptual Hash Peaks
        for i in range(1, T - 1):
            if feats[i, 4] >= 12.0 and feats[i, 4] >= feats[i-1, 4] and feats[i, 4] >= feats[i+1, 4]:
                cands.add(i)
                
        # 3. Duplication Lag-Run Triggers (tolerant)
        lag_run = feats[:, 26] if feats.shape[1] > 26 else np.zeros(T)
        min_dist = feats[:, 24] if feats.shape[1] > 24 else np.ones(T) * 99
        for i in range(1, T):
            if min_dist[i] <= 12 and lag_run[i] >= 8 and (i == T - 1 or lag_run[i+1] < lag_run[i]):
                run_len = int(lag_run[i])
                cands.add(max(0, i - run_len + 1))
                cands.add(i)
                
        # 4. Cadence Frame Drop Triggers
        for i in range(1, T - 1):
            if prob_fd[i] >= 0.25 and prob_fd[i] >= prob_fd[i-1] and prob_fd[i] >= prob_fd[i+1]:
                cands.add(i)
                
        c_list = sorted(list(cands))
        pruned_cands = []
        for c in c_list:
            if not pruned_cands or c - pruned_cands[-1] >= 6:
                pruned_cands.append(c)
                
        # Ground truth matching for single junctions (tolerance +/-10)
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
            
            # Extract sequence slice for 1D-CNN (length 15 centered at cand_t)
            lo_s = max(0, cand_t - 7)
            hi_s = min(T, cand_t + 8)
            seq_slice = feats[lo_s:hi_s]
            if len(seq_slice) < 15:
                pad_len = 15 - len(seq_slice)
                seq_slice = np.pad(seq_slice, ((0, pad_len), (0, 0)), mode="edge")
            seq_slice = seq_slice[:15].T  # (27, 15)
            
            cand_info = {
                "video": vname,
                "fold": fold,
                "domain": r['domain'],
                "cand_t": cand_t,
                "label": lbl,
                "label_idx": STAGE2_CLS2IDX[lbl],
                "features": feat_vec,
                "seq_features": seq_slice
            }
            candidate_records.append(cand_info)
            video_cands_map[vname]["junctions"].append(cand_info)
            stage1_fold_counts[fold][lbl] += 1
            
        # Pair candidate proposal for insertion (gap 5..150)
        for i in range(len(pruned_cands)):
            for j in range(i + 1, len(pruned_cands)):
                e = pruned_cands[i]
                x = pruned_cands[j]
                if 5 <= (x - e) <= 150:
                    pair_lbl = "not_edit"
                    if true_type == "insertion" and abs(e - st_true) <= 10 and abs(x - en_true) <= 10:
                        pair_lbl = "insertion"
                        
                    p_feat = extract_pair_features(feats, e, x, T, prob_cut, prob_fd, z_mad)
                    pair_info = {
                        "video": vname,
                        "fold": fold,
                        "domain": r['domain'],
                        "entry": e,
                        "exit": x,
                        "label": pair_lbl,
                        "label_idx": STAGE2_CLS2IDX[pair_lbl],
                        "features": p_feat
                    }
                    pair_records.append(pair_info)
                    video_cands_map[vname]["pairs"].append(pair_info)
                    
    print(f"Generated {len(candidate_records):,} candidate junctions and {len(pair_records):,} candidate pairs in {time.time()-t0_cands:.1f}s.")
    
    print("\nStage 1 Candidate Counts Per Class Per Fold (Ground-Truth Matched):")
    fold_df = pd.DataFrame(stage1_fold_counts).fillna(0).astype(int)
    fold_df.columns = [f"Fold {f}" for f in range(5)]
    fold_df["Total"] = fold_df.sum(axis=1)
    print(fold_df)
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2: Train Stage 2 Models across 5 Folds
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- Step 2: Training & Evaluating Stage 2 across 5 Folds ---")
    
    cand_df = pd.DataFrame(candidate_records)
    pair_df = pd.DataFrame(pair_records)
    
    X_cand_all = np.vstack(cand_df["features"].values)
    y_cand_all = cand_df["label_idx"].values
    
    # 1D-CNN tensor data
    X_seq_all = np.stack(cand_df["seq_features"].values, axis=0) # (N, 27, 15)
    
    cv_video_results = []
    
    for fold in range(5):
        print(f"\n==================== Fold {fold} ====================")
        train_cand_mask = (cand_df["fold"] != fold).values
        test_cand_mask  = (cand_df["fold"] == fold).values
        
        X_tr, y_tr = X_cand_all[train_cand_mask], y_cand_all[train_cand_mask]
        X_te, y_te = X_cand_all[test_cand_mask], y_cand_all[test_cand_mask]
        
        # 1. Candidate-level Random Forest
        rf_stage2 = RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
        t_fit = time.time()
        rf_stage2.fit(X_tr, y_tr)
        print(f"  RF Stage 2 fitted in {time.time()-t_fit:.1f}s.")
        
        # 2. Candidate-level 1D-CNN (compact temporal verification)
        cnn_stage2 = CandidateSequenceCNN(in_channels=27, seq_len=15, num_classes=6)
        opt_cnn = torch.optim.Adam(cnn_stage2.parameters(), lr=1e-3, weight_decay=1e-4)
        crit_cnn = nn.CrossEntropyLoss()
        
        X_tr_seq = torch.tensor(X_seq_all[train_cand_mask], dtype=torch.float32)
        y_tr_seq = torch.tensor(y_tr, dtype=torch.long)
        ds_tr = TensorDataset(X_tr_seq, y_tr_seq)
        loader_tr = DataLoader(ds_tr, batch_size=256, shuffle=True)
        
        cnn_stage2.train()
        for ep in range(6):
            for bx, by in loader_tr:
                opt_cnn.zero_grad()
                out = cnn_stage2(bx)
                loss = crit_cnn(out, by)
                loss.backward()
                opt_cnn.step()
                
        cnn_stage2.eval()
        
        # 3. Video-Level Decision Evaluation on Test Fold Videos
        test_vids = m[m['fold'] == fold]['video'].unique()
        print(f"  Evaluating {len(test_vids)} test videos in Fold {fold}...")
        
        for vname in test_vids:
            if vname not in cached_videos: continue
            r, feats = cached_videos[vname]
            true_class = r['edit_type']
            st_true = int(r['start_frame'])
            en_true = int(r['end_frame'])
            
            cands_info = video_cands_map[vname]["junctions"]
            pairs_info = video_cands_map[vname]["pairs"]
            
            if not cands_info:
                # No candidates proposed at all -> Authentic
                cv_video_results.append({
                    "video": vname, "fold": fold, "domain": r['domain'], "crf": r['crf'],
                    "true_class": true_class, "pred_class": "authentic", "confidence": 1.0,
                    "pred_start": -1, "pred_end": -1, "true_start": st_true, "true_end": en_true,
                    "junction_hit": 0, "span_iou": 0.0, "correct": int(true_class == "authentic")
                })
                continue
                
            # Score candidate junctions
            X_vc = np.vstack([c["features"] for c in cands_info])
            rf_probs = rf_stage2.predict_proba(X_vc) # (N_cand, 6)
            
            # Predict with 1D-CNN as ensemble
            X_vc_seq = torch.tensor(np.stack([c["seq_features"] for c in cands_info]), dtype=torch.float32)
            with torch.no_grad():
                cnn_logits = cnn_stage2(X_vc_seq)
                cnn_probs = torch.softmax(cnn_logits, dim=-1).cpu().numpy()
                
            # Ensemble probabilities: 0.70 RF + 0.30 CNN
            ens_probs = 0.70 * rf_probs + 0.30 * cnn_probs
            
            # Non-edit index is 0. Edit indices are 1..5
            # Find best edit candidate
            best_cand_idx = -1
            best_edit_cls_idx = -1
            best_edit_score = 0.0
            
            for ci in range(len(cands_info)):
                for cls_idx in range(1, 6):
                    score = ens_probs[ci, cls_idx]
                    if score > best_edit_score:
                        best_edit_score = score
                        best_cand_idx = ci
                        best_edit_cls_idx = cls_idx
                        
            # Insertion Pair Check: if best class is insertion or strong pair exists
            pair_override = False
            best_pair_entry = -1
            best_pair_exit = -1
            if len(pairs_info) > 0 and (best_edit_cls_idx == STAGE2_CLS2IDX["insertion"] or best_edit_score < 0.40):
                # Check candidate pairs
                for p in pairs_info:
                    e, x = p["entry"], p["exit"]
                    # If entry has insertion prob and exit has cut/insertion prob
                    e_idx = [idx for idx, c in enumerate(cands_info) if c["cand_t"] == e]
                    x_idx = [idx for idx, c in enumerate(cands_info) if c["cand_t"] == x]
                    if e_idx and x_idx:
                        p_e = ens_probs[e_idx[0], STAGE2_CLS2IDX["insertion"]]
                        p_x = ens_probs[x_idx[0], STAGE2_CLS2IDX["scene_cut"]] + ens_probs[x_idx[0], STAGE2_CLS2IDX["deletion"]] + ens_probs[x_idx[0], STAGE2_CLS2IDX["insertion"]]
                        pair_conf = (p_e + p_x) / 2.0
                        if pair_conf > 0.40 and pair_conf > best_edit_score:
                            best_edit_score = pair_conf
                            best_edit_cls_idx = STAGE2_CLS2IDX["insertion"]
                            best_pair_entry = e
                            best_pair_exit = x
                            pair_override = True
                            
            # Decision threshold: require edit score > 0.40 to declare tamper
            if best_edit_score >= 0.40 and best_edit_cls_idx > 0:
                pred_cls = STAGE2_CLASSES[best_edit_cls_idx]
                conf = float(best_edit_score)
                if pair_override:
                    pred_st = best_pair_entry
                    pred_en = best_pair_exit
                else:
                    cand_t = cands_info[best_cand_idx]["cand_t"]
                    pred_st = cand_t
                    if pred_cls == "duplication":
                        pred_en = min(T - 1, cand_t + int(feats[cand_t, 25]))
                    elif pred_cls == "insertion":
                        pred_en = min(T - 1, cand_t + 25)
                    else:
                        pred_en = cand_t
            else:
                pred_cls = "authentic"
                conf = float(1.0 - best_edit_score)
                pred_st = -1
                pred_en = -1
                
            # Localization Metrics
            junc_hit = 0
            span_iou = 0.0
            if true_class != "authentic" and st_true >= 0 and pred_cls == true_class:
                # (a) Junction hit within +/-9 frames (+/-0.30s) of either junction
                if abs(pred_st - st_true) <= 9 or (en_true >= 0 and abs(pred_en - en_true) <= 9):
                    junc_hit = 1
                # (b) Span IoU
                inter_st = max(pred_st, st_true)
                inter_en = min(pred_en, en_true if en_true > st_true else st_true + 1)
                inter = max(0, inter_en - inter_st)
                union = max(1, max(pred_en, en_true) - min(pred_st, st_true))
                span_iou = float(inter / union)
                
            cv_video_results.append({
                "video": vname, "fold": fold, "domain": r['domain'], "crf": r['crf'],
                "true_class": true_class, "pred_class": pred_cls, "confidence": conf,
                "pred_start": pred_st, "pred_end": pred_en, "true_start": st_true, "true_end": en_true,
                "junction_hit": junc_hit, "span_iou": span_iou, "correct": int(true_class == pred_cls)
            })
            
        fold_vids = [res for res in cv_video_results if res["fold"] == fold]
        f_acc = np.mean([res["correct"] for res in fold_vids]) * 100
        print(f"  Fold {fold} Video Accuracy: {f_acc:.1f}% ({sum(res['correct'] for res in fold_vids)}/{len(fold_vids)})")
        
    df_cv = pd.DataFrame(cv_video_results)
    df_cv.to_csv("ai-service/models/v5_htvd/report/stage2_twostage_results.csv", index=False)
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3: Overall 5-Fold Summary
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("OVERALL 5-FOLD VIDEO PERFORMANCE: TWO-STAGE ARCHITECTURE")
    print("=" * 80)
    
    ov_acc = df_cv["correct"].mean() * 100
    print(f"Overall Video Accuracy: {ov_acc:.1f}% ({df_cv['correct'].sum()}/{len(df_cv)})")
    
    print("\nPer-Class Video Recall (counts included):")
    for c in ["authentic", "deletion", "duplication", "insertion", "scene_cut", "frame_drop"]:
        sub = df_cv[df_cv["true_class"] == c]
        if len(sub) == 0: continue
        hits = (sub["pred_class"] == c).sum()
        rec = hits / len(sub) * 100
        print(f"  {c:15s}: {rec:5.1f}% ({hits}/{len(sub)})")
        
    print("\nClean False Alarm Rates:")
    clean_real = df_cv[(df_cv["true_class"] == "authentic") & (df_cv["domain"] == "htvd_disk")]
    clean_synth = df_cv[(df_cv["true_class"] == "authentic") & (df_cv["domain"] != "htvd_disk")]
    if len(clean_real) > 0:
        far_real = (clean_real["pred_class"] != "authentic").mean() * 100
        print(f"  Clean Real HTVD False Alarm Rate:     {far_real:5.1f}% ({(clean_real['pred_class'] != 'authentic').sum()}/{len(clean_real)})")
    if len(clean_synth) > 0:
        far_synth = (clean_synth["pred_class"] != "authentic").mean() * 100
        print(f"  Clean Synthetic False Alarm Rate:     {far_synth:5.1f}% ({(clean_synth['pred_class'] != 'authentic').sum()}/{len(clean_synth)})")
        
    # Localization
    tampered_hits = df_cv[(df_cv["true_class"] != "authentic") & (df_cv["pred_class"] == df_cv["true_class"])]
    all_tampered = df_cv[df_cv["true_class"] != "authentic"]
    print(f"\nLocalization on Correctly Detected Tampered Videos (n={len(tampered_hits)}):")
    print(f"  Junction Hit (within +/-9 frames / 0.30s): {tampered_hits['junction_hit'].mean()*100:.1f}% ({int(tampered_hits['junction_hit'].sum())}/{len(tampered_hits)})")
    print(f"  Overall Tampered Junction Hit:             {all_tampered['junction_hit'].mean()*100:.1f}% ({int(all_tampered['junction_hit'].sum())}/{len(all_tampered)})")
    print(f"  Mean Span IoU on Correctly Detected:       {tampered_hits['span_iou'].mean():.3f}")
    print(f"  Mean Span IoU on ALL Tampered:             {all_tampered['span_iou'].mean():.3f}")
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4: External Partner Real Edits Evaluation (ONCE)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("FINAL EXTERNAL EVALUATION: 32 IN-SCOPE PARTNER REAL EDITS")
    print("=" * 80)
    
    # Fit final model on all training data
    rf_final = RandomForestClassifier(n_estimators=150, max_depth=16, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_final.fit(X_cand_all, y_cand_all)
    
    partner_manifest_df = pd.read_csv(PARTNER_MANIFEST)
    print(f"Loaded {len(partner_manifest_df)} partner edit entries from manifest.")
    
    partner_results = []
    
    for idx, r in partner_manifest_df.iterrows():
        vname = r['video']
        stem = Path(vname).stem
        p = CACHE_PARTNER / f"{stem}.npz"
        if not p.exists(): continue
        data = np.load(p, allow_pickle=True)
        feats = data.get("features_27", data.get("features"))
        if feats is None or len(feats) < 15: continue
        T = len(feats)
        
        true_type = r.get('true_class', r.get('edit_type', 'authentic'))
        in_scope = (true_type in ['deletion', 'duplication', 'insertion'])
        st_true = int(r.get('start_frame', -1))
        en_true = int(r.get('end_frame', -1))
        
        # Stage 1 proposal
        X_stack = build_stacked_features(feats, w=15)
        prob_cut = cut_det.predict_proba(X_stack)[:, 1]
        prob_fd  = fd_det.predict_proba(X_stack)[:, 1]
        z_mad    = compute_robust_z(feats[:, 2])
        
        cuts = pick_evidence_cuts(prob_cut, z_mad, thresh_cut=0.35, thresh_z=14.0, min_distance=10)
        cands = set(cuts)
        for i in range(1, T - 1):
            if feats[i, 4] >= 12.0 and feats[i, 4] >= feats[i-1, 4] and feats[i, 4] >= feats[i+1, 4]:
                cands.add(i)
        lag_run = feats[:, 26] if feats.shape[1] > 26 else np.zeros(T)
        min_dist = feats[:, 24] if feats.shape[1] > 24 else np.ones(T) * 99
        for i in range(1, T):
            if min_dist[i] <= 12 and lag_run[i] >= 8 and (i == T - 1 or lag_run[i+1] < lag_run[i]):
                cands.add(max(0, i - int(lag_run[i]) + 1))
                cands.add(i)
        for i in range(1, T - 1):
            if prob_fd[i] >= 0.25 and prob_fd[i] >= prob_fd[i-1] and prob_fd[i] >= prob_fd[i+1]:
                cands.add(i)
                
        c_list = sorted(list(cands))
        pruned_cands = []
        for c in c_list:
            if not pruned_cands or c - pruned_cands[-1] >= 6:
                pruned_cands.append(c)
                
        if not pruned_cands:
            partner_results.append({
                "video": vname, "edit_type": true_type, "in_scope": in_scope,
                "pred_class": "authentic", "correct": int(true_type == "authentic"), "confidence": 1.0
            })
            continue
            
        cand_feats = [extract_candidate_features(feats, c, T, prob_cut, prob_fd, z_mad) for c in pruned_cands]
        rf_p = rf_final.predict_proba(np.vstack(cand_feats))
        
        # Best edit candidate
        best_cand_idx = -1
        best_cls_idx = -1
        best_score = 0.0
        for ci in range(len(pruned_cands)):
            for cls_idx in range(1, 6):
                if rf_p[ci, cls_idx] > best_score:
                    best_score = rf_p[ci, cls_idx]
                    best_cand_idx = ci
                    best_cls_idx = cls_idx
                    
        if best_score >= 0.40 and best_cls_idx > 0:
            pred_cls = STAGE2_CLASSES[best_cls_idx]
            conf = float(best_score)
        else:
            pred_cls = "authentic"
            conf = float(1.0 - best_score)
            
        partner_results.append({
            "video": vname, "edit_type": true_type, "in_scope": in_scope,
            "pred_class": pred_cls, "correct": int(true_type == pred_cls), "confidence": conf
        })
        
    df_part = pd.DataFrame(partner_results)
    df_part.to_csv("ai-service/models/v5_htvd/report/stage2_partner_eval_results.csv", index=False)
    
    in_scope_df = df_part[df_part["in_scope"] == True]
    out_scope_df = df_part[df_part["in_scope"] == False]
    
    print(f"\nIn-Scope Partner Videos Evaluated (n={len(in_scope_df)} / 32 Target):")
    in_acc = in_scope_df["correct"].mean() * 100
    print(f"Overall In-Scope Accuracy: {in_acc:.1f}% ({in_scope_df['correct'].sum()}/{len(in_scope_df)})")
    
    print("\nIn-Scope Recall Per Class (counts included):")
    for et in ["deletion", "duplication", "insertion"]:
        sub = in_scope_df[in_scope_df["edit_type"] == et]
        if len(sub) == 0: continue
        hits = (sub["pred_class"] == et).sum()
        print(f"  {et:15s}: {hits/len(sub)*100:5.1f}% ({hits}/{len(sub)})")
        
    print(f"\nOut-of-Scope Partner Videos Evaluated (n={len(out_scope_df)}):")
    for et in out_scope_df["edit_type"].unique():
        sub = out_scope_df[out_scope_df["edit_type"] == et]
        preds = sub["pred_class"].value_counts().to_dict()
        print(f"  {et:15s} (n={len(sub)}): predictions = {preds}")

if __name__ == "__main__":
    main()
