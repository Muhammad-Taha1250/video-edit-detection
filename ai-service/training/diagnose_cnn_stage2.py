#!/usr/bin/env python3
"""
diagnose_cnn_stage2.py
Item E1: Diagnostic check on the Stage 2 1D-CNN (max 45 minutes).
Checks:
1. Label alignment and class counts across 5 source-grouped folds.
2. Feature scale distributions across X_vec (30 dims) and X_seq (27x15).
3. Trains two fixed variants per fold (strictly fitting StandardScaler on training fold only,
   source-grouped inner validation early stopping, AdamW + CosineAnnealingLR + sqrt-balanced weights):
   - Fixed Scaled Hybrid 1D-CNN (sequence slice + candidate vector)
   - Scaled Tabular MLP Ablation (candidate vector only)
4. Compares 5-fold OOF Candidate OvR AUC, Video OvR AUC, and Binary Video AUC against
   the previous unscaled CNN and Stage 2 RF.
"""

from __future__ import annotations
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import get_models
from pipeline.two_stage_v5 import (
    STAGE2_CLASSES,
    STAGE2_CLS2IDX,
    extract_candidate_features,
    generate_stage1_candidates,
)

MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"
CACHE_HTVD = AI_SERVICE_DIR / "cache_htvd"
CACHE_BALANCED = AI_SERVICE_DIR / "cache_balanced"
REPORT_PATH = AI_SERVICE_DIR / "models" / "v5_htvd" / "report" / "cnn_diagnostic_results.json"


class FixedHybridCNN(nn.Module):
    def __init__(self, in_channels: int = 27, vec_dim: int = 30, num_classes: int = 6):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 48, kernel_size=3, padding=1),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Conv1d(48, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.vec_mlp = nn.Sequential(
            nn.Linear(vec_dim, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x_seq, x_vec):
        h_seq = self.conv(x_seq).squeeze(-1)
        h_vec = self.vec_mlp(x_vec)
        return self.head(torch.cat([h_seq, h_vec], dim=-1))


class TabularMLP(nn.Module):
    def __init__(self, vec_dim: int = 30, num_classes: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vec_dim, 96),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(96, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, _x_seq, x_vec):
        return self.net(x_vec)


def train_torch_model(model_cls, X_seq_tr, X_vec_tr, y_tr, X_seq_val, X_vec_val, y_val, X_seq_te, X_vec_te, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Fit scalers strictly on training subset
    vec_scaler = StandardScaler()
    X_vec_tr_s = np.clip(np.nan_to_num(vec_scaler.fit_transform(X_vec_tr), 0.0), -10.0, 10.0).astype(np.float32)
    X_vec_val_s = np.clip(np.nan_to_num(vec_scaler.transform(X_vec_val), 0.0), -10.0, 10.0).astype(np.float32)
    X_vec_te_s = np.clip(np.nan_to_num(vec_scaler.transform(X_vec_te), 0.0), -10.0, 10.0).astype(np.float32)

    # Channel-wise sequence scaling strictly on training subset
    seq_mean = X_seq_tr.mean(axis=(0, 2), keepdims=True)
    seq_std = X_seq_tr.std(axis=(0, 2), keepdims=True) + 1e-5
    X_seq_tr_s = np.clip(np.nan_to_num((X_seq_tr - seq_mean) / seq_std, 0.0), -10.0, 10.0).astype(np.float32)
    X_seq_val_s = np.clip(np.nan_to_num((X_seq_val - seq_mean) / seq_std, 0.0), -10.0, 10.0).astype(np.float32)
    X_seq_te_s = np.clip(np.nan_to_num((X_seq_te - seq_mean) / seq_std, 0.0), -10.0, 10.0).astype(np.float32)

    # Sqrt-tempered class weights to avoid gradient explosion on rare classes
    counts = np.bincount(y_tr, minlength=6)
    raw_w = len(y_tr) / (6.0 * np.maximum(counts, 1.0))
    soft_w = np.sqrt(raw_w)
    soft_w = soft_w / soft_w.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(soft_w, dtype=torch.float32))

    model = model_cls()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35, eta_min=1e-5)

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(X_seq_tr_s), torch.tensor(X_vec_tr_s), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=128,
        shuffle=True,
    )

    best_val_loss = float("inf")
    best_state = None
    patience = 7
    wait = 0

    val_seq_t = torch.tensor(X_seq_val_s)
    val_vec_t = torch.tensor(X_vec_val_s)
    val_y_t = torch.tensor(y_val, dtype=torch.long)

    for ep in range(35):
        model.train()
        for bx_s, bx_v, by in tr_loader:
            opt.zero_grad()
            logits = model(bx_s, bx_v)
            loss = crit(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(val_seq_t, val_vec_t)
            v_loss = float(crit(v_logits, val_y_t).item())

        if v_loss < best_val_loss - 1e-4:
            best_val_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        te_logits = model(torch.tensor(X_seq_te_s), torch.tensor(X_vec_te_s))
        te_probs = torch.softmax(te_logits, dim=-1).cpu().numpy()
    return te_probs, ep + 1


def compute_aucs(cand_df, y_cand_all, probs, vid_df):
    edit_classes = ["deletion", "duplication", "insertion", "scene_cut", "frame_drop"]
    cand_aucs = {}
    for c in edit_classes:
        idx = STAGE2_CLS2IDX[c]
        cand_aucs[c] = round(float(roc_auc_score((y_cand_all == idx).astype(int), probs[:, idx])), 4)

    vid_probs = defaultdict(list)
    for i, row in cand_df.iterrows():
        vid_probs[row["video"]].append(probs[i])

    max_mat = []
    tamper_scores = []
    for _, rv in vid_df.iterrows():
        plist = vid_probs[rv["video"]]
        if not plist:
            mp = np.zeros(6, dtype=np.float32)
            mp[0] = 1.0
        else:
            mp = np.max(np.vstack(plist), axis=0)
        max_mat.append(mp)
        tamper_scores.append(float(np.max(mp[1:])))
    max_mat = np.vstack(max_mat)

    vid_aucs = {}
    for c in edit_classes:
        idx = STAGE2_CLS2IDX[c]
        vid_aucs[c] = round(float(roc_auc_score((vid_df["true_class"] == c).astype(int), max_mat[:, idx])), 4)

    bin_auc = round(float(roc_auc_score(vid_df["is_tampered"].values, tamper_scores)), 4)
    return {"candidate_ovr_auc": cand_aucs, "video_ovr_auc": vid_aucs, "binary_video_auc": bin_auc}


def main():
    t0 = time.time()
    print("=" * 80)
    print("ITEM E1: STAGE 2 1D-CNN DIAGNOSTIC (SCALING, ALIGNMENT & EARLY STOPPING)")
    print("=" * 80)

    m = pd.read_csv(MANIFEST_PATH)
    m["stem"] = m["video"].apply(lambda v: Path(v).stem)
    m_unique = m.drop_duplicates(subset=["stem"]).copy()
    cut_det, fd_det, _ = get_models()

    cached_videos = {}
    for _, r in m_unique.iterrows():
        stem = r["stem"]
        p = CACHE_HTVD / f"{stem}.npz"
        if not p.exists():
            p = CACHE_BALANCED / f"{stem}.npz"
        if p.exists():
            data = np.load(p, allow_pickle=True)
            f = data["features_27"] if "features_27" in data else data.get("features")
            if f is not None and len(f) >= 15:
                cached_videos[r["video"]] = (r, f)

    candidate_records = []
    for vname, (r, feats) in cached_videos.items():
        T = len(feats)
        fold = int(r["fold"])
        true_type = r["edit_type"]
        st_true = int(r["start_frame"])
        en_true = int(r["end_frame"])
        pruned_cands, prob_cut, prob_fd, z_mad = generate_stage1_candidates(feats, cut_det, fd_det, mask_fd_gop=False)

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
                seq_slice = np.pad(seq_slice, ((0, 15 - len(seq_slice)), (0, 0)), mode="edge")
            seq_slice = seq_slice[:15].T

            candidate_records.append({
                "video": vname,
                "fold": fold,
                "cand_t": cand_t,
                "label": lbl,
                "label_idx": STAGE2_CLS2IDX[lbl],
                "features": feat_vec,
                "seq_features": seq_slice,
            })

    cand_df = pd.DataFrame(candidate_records)
    X_vec_all = np.vstack(cand_df["features"].values)
    X_seq_all = np.stack(cand_df["seq_features"].values, axis=0)
    y_cand_all = cand_df["label_idx"].values

    # Check label alignment and raw feature scale disparities
    print("\n1. Label Alignment & Candidate Counts:")
    print(cand_df["label"].value_counts().to_dict())
    print("\n2. Raw Feature Scale Disparity Check (X_vec):")
    print(f"  Min/Max across X_vec: {X_vec_all.min():.4f} to {X_vec_all.max():.4f}")
    print(f"  Std per feature min={X_vec_all.std(axis=0).min():.4f}, max={X_vec_all.std(axis=0).max():.4f}")
    print(f"  X_seq NaN/Inf count: {np.isnan(X_seq_all).sum() + np.isinf(X_seq_all).sum()}")
    print(f"  X_vec NaN/Inf count: {np.isnan(X_vec_all).sum() + np.isinf(X_vec_all).sum()}")

    vid_df = pd.DataFrame([
        {
            "video": vname,
            "true_class": r["edit_type"],
            "is_tampered": int(r["edit_type"] != "authentic"),
        }
        for vname, (r, _) in cached_videos.items()
    ])

    rf_oof = np.zeros((len(cand_df), 6), dtype=np.float32)
    cnn_oof = np.zeros((len(cand_df), 6), dtype=np.float32)
    mlp_oof = np.zeros((len(cand_df), 6), dtype=np.float32)
    epochs_ran = []

    print("\n3. Training 5-Fold OOF RF, Fixed Scaled Hybrid 1D-CNN, and Scaled Tabular MLP...")
    for fold in range(5):
        te_mask = (cand_df["fold"] == fold).values
        rem_folds = [f for f in range(5) if f != fold]
        val_fold = rem_folds[0]
        tr_folds = rem_folds[1:]

        tr_full_mask = (cand_df["fold"] != fold).values
        tr_sub_mask = cand_df["fold"].isin(tr_folds).values
        val_mask = (cand_df["fold"] == val_fold).values

        rf = RandomForestClassifier(n_estimators=150, max_depth=16, class_weight="balanced", random_state=42 + fold, n_jobs=-1)
        rf.fit(X_vec_all[tr_full_mask], y_cand_all[tr_full_mask])
        rf_oof[te_mask] = rf.predict_proba(X_vec_all[te_mask])

        p_cnn, ep_cnn = train_torch_model(
            FixedHybridCNN,
            X_seq_all[tr_sub_mask], X_vec_all[tr_sub_mask], y_cand_all[tr_sub_mask],
            X_seq_all[val_mask], X_vec_all[val_mask], y_cand_all[val_mask],
            X_seq_all[te_mask], X_vec_all[te_mask],
            seed=42 + fold,
        )
        cnn_oof[te_mask] = p_cnn

        p_mlp, ep_mlp = train_torch_model(
            TabularMLP,
            X_seq_all[tr_sub_mask], X_vec_all[tr_sub_mask], y_cand_all[tr_sub_mask],
            X_seq_all[val_mask], X_vec_all[val_mask], y_cand_all[val_mask],
            X_seq_all[te_mask], X_vec_all[te_mask],
            seed=142 + fold,
        )
        mlp_oof[te_mask] = p_mlp
        epochs_ran.append({"fold": fold, "cnn_epochs": ep_cnn, "mlp_epochs": ep_mlp})
        print(f"  Fold {fold} complete (CNN early-stopped at ep {ep_cnn}, MLP at ep {ep_mlp})")

    res_rf = compute_aucs(cand_df, y_cand_all, rf_oof, vid_df)
    res_cnn = compute_aucs(cand_df, y_cand_all, cnn_oof, vid_df)
    res_mlp = compute_aucs(cand_df, y_cand_all, mlp_oof, vid_df)

    print("\n" + "=" * 80)
    print("CNN DIAGNOSTIC RESULTS (5-FOLD OOF ROC/AUC)")
    print("=" * 80)
    print("Candidate-Level OvR AUC:")
    for c in ["scene_cut", "insertion", "duplication", "deletion", "frame_drop"]:
        print(f"  {c:12s} | RF: {res_rf['candidate_ovr_auc'][c]:.4f} | Fixed CNN: {res_cnn['candidate_ovr_auc'][c]:.4f} | Scaled MLP: {res_mlp['candidate_ovr_auc'][c]:.4f}")
    print("\nVideo-Level OvR AUC:")
    for c in ["scene_cut", "insertion", "duplication", "deletion", "frame_drop"]:
        print(f"  {c:12s} | RF: {res_rf['video_ovr_auc'][c]:.4f} | Fixed CNN: {res_cnn['video_ovr_auc'][c]:.4f} | Scaled MLP: {res_mlp['video_ovr_auc'][c]:.4f}")
    print(f"\nBinary Video AUC: RF={res_rf['binary_video_auc']:.4f} | Fixed CNN={res_cnn['binary_video_auc']:.4f} | Scaled MLP={res_mlp['binary_video_auc']:.4f}")
    print(f"Elapsed: {time.time() - t0:.1f}s")

    out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "raw_scale_min": float(X_vec_all.min()),
        "raw_scale_max": float(X_vec_all.max()),
        "raw_std_ratio": float(X_vec_all.std(axis=0).max() / max(1e-6, X_vec_all.std(axis=0).min())),
        "epochs": epochs_ran,
        "rf": res_rf,
        "fixed_scaled_cnn": res_cnn,
        "scaled_mlp_ablation": res_mlp,
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved CNN diagnostic results to {REPORT_PATH}")


if __name__ == "__main__":
    main()
