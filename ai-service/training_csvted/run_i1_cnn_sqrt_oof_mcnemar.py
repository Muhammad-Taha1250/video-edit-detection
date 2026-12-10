#!/usr/bin/env python3
"""I1: Refit the 5 OOF fold CNNs (sqrt weights, exact G0 config/seeds) and run McNemar tests on 157 Task B videos."""

from __future__ import annotations

import copy
import datetime
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(4)
torch.manual_seed(42)
np.random.seed(42)

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))
sys.path.insert(0, str(AI_SERVICE / "training_csvted"))

from f2_data import CLASSES, CLASS_TO_IDX, N_PAIRS, STRIDE, T, build_datasets

OUT_DIR = AI_SERVICE / "training_csvted"
MODELS_OUT = AI_SERVICE / "models" / "v5_csvted"
REPORT_DIR = MODELS_OUT / "report"
RUNLOG_PATH = OUT_DIR / "RUNLOG.md"


def log_msg(msg: str) -> None:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}\n"
    print(line, end="", flush=True)
    with open(RUNLOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)


class TempCNN1D(nn.Module):
    def __init__(self, in_ch: int = 27, num_classes: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x).mean(dim=-1))


def predict_cnn_probs(model: nn.Module, X_seq: np.ndarray, mean: np.ndarray, std: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    X_norm = np.clip((np.transpose(X_seq, (0, 2, 1)) - mean) / std, -20.0, 20.0).astype(np.float32)
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_norm), batch_size):
            probs.append(torch.softmax(model(torch.from_numpy(X_norm[i : i + batch_size])), dim=-1).numpy())
    return np.vstack(probs) if probs else np.zeros((0, len(CLASSES)), dtype=np.float32)


def train_cnn_sqrt(X_seq_train: np.ndarray, y_train: np.ndarray, groups_train: np.ndarray, max_epochs: int = 35, patience: int = 7, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    sgkf = StratifiedGroupKFold(n_splits=4)
    tr_i, va_i = next(sgkf.split(X_seq_train, y_train, groups_train))

    X_tr_raw = np.transpose(X_seq_train[tr_i], (0, 2, 1))
    X_va_raw = np.transpose(X_seq_train[va_i], (0, 2, 1))
    mean = X_tr_raw.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = (X_tr_raw.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)

    X_tr_norm = torch.from_numpy(np.clip((X_tr_raw - mean) / std, -20.0, 20.0).astype(np.float32))
    y_tr_t = torch.from_numpy(y_train[tr_i].astype(np.int64))
    X_va_norm = torch.from_numpy(np.clip((X_va_raw - mean) / std, -20.0, 20.0).astype(np.float32))
    y_va_np = y_train[va_i]

    counts = np.maximum(np.bincount(y_train[tr_i], minlength=len(CLASSES)).astype(np.float32), 1.0)
    weights = np.sqrt(len(y_train[tr_i]) / (len(CLASSES) * counts))
    weights = weights / weights.mean()
    crit = nn.CrossEntropyLoss(weight=torch.from_numpy(weights.astype(np.float32)))

    dl = DataLoader(TensorDataset(X_tr_norm, y_tr_t), batch_size=256, shuffle=True)
    model = TempCNN1D(in_ch=27, num_classes=len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    best_f1, best_state, best_epoch, no_imp = -1.0, None, 0, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_pred = np.concatenate([model(X_va_norm[j : j + 512]).argmax(dim=-1).numpy() for j in range(0, len(X_va_norm), 512)])
        val_f1 = float(f1_score(y_va_np, va_pred, average="macro", zero_division=0))
        if val_f1 > best_f1 + 1e-4:
            best_f1, best_state, best_epoch, no_imp = val_f1, copy.deepcopy(model.state_dict()), ep, 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, mean, std, {"best_epoch": best_epoch, "ran_epochs": ep, "best_inner_macro_f1": round(best_f1, 4)}


def video_pred_from_windows(win_preds: np.ndarray, min_consec: int = 1) -> str:
    orig_idx = CLASS_TO_IDX["original"]
    n = len(win_preds)
    if n == 0:
        return "original"
    if min_consec <= 1:
        non_orig = [CLASSES[c] for c in win_preds if c != orig_idx]
        return Counter(non_orig).most_common(1)[0][0] if non_orig else "original"
    cls_counts = Counter()
    i = 0
    while i < n:
        c = int(win_preds[i])
        if c == orig_idx:
            i += 1
            continue
        j = i
        while j + 1 < n and int(win_preds[j + 1]) == c:
            j += 1
        if (j - i + 1) >= min_consec:
            cls_counts[CLASSES[c]] += (j - i + 1)
        i = j + 1
    return cls_counts.most_common(1)[0][0] if cls_counts else "original"


def mcnemar_exact(a_correct: np.ndarray, b_correct: np.ndarray) -> dict:
    a = a_correct.astype(int)
    b = b_correct.astype(int)
    n11 = int(((a == 1) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n00 = int(((a == 0) & (b == 0)).sum())
    disc = n10 + n01
    p_val = float(binomtest(min(n10, n01), disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    return {
        "n": int(len(a)),
        "both_correct": n11,
        "only_A_correct": n10,
        "only_B_correct": n01,
        "both_wrong": n00,
        "discordant_total": disc,
        "p_value_exact_two_sided": p_val,
    }


def main() -> None:
    t0 = time.time()
    log_msg("=== I1: REFIT 5 OOF FOLD CNN-SQRT MODELS + SAVE 157 TASK B PREDS + MCNEMAR ===")

    X_arr, meta_df, video_records = build_datasets()
    mask_A = meta_df["variant"].values == "A"
    df_A = meta_df[mask_A].reset_index(drop=True)
    X_A_seq = X_arr[mask_A]
    y_A = df_A["label_idx"].values
    g_A = df_A["scene"].values
    f_A = df_A["fold"].values

    vid_A = [r for r in video_records if r["variant"] == "A"]
    vid_win_preds: dict[str, np.ndarray] = {}
    vid_win_probs: dict[str, np.ndarray] = {}
    fold_epochs = {}

    for fold in range(1, 6):
        t_f = time.time()
        tr_A = f_A != fold
        cnn_sq, m_sq, s_sq, info_sq = train_cnn_sqrt(X_A_seq[tr_A], y_A[tr_A], g_A[tr_A], seed=42 + fold)
        fold_epochs[f"fold_{fold}"] = info_sq

        for rec in vid_A:
            if rec["fold"] != fold or not rec["is_unique_eval"]:
                continue
            feats = rec["feats"]
            N_trans = len(feats)
            if N_trans < N_PAIRS:
                continue
            wins_seq = [feats[k * STRIDE : k * STRIDE + N_PAIRS] for k in range((N_trans - N_PAIRS) // STRIDE + 1)]
            Xw_seq = np.array(wins_seq, dtype=np.float32)
            probs = predict_cnn_probs(cnn_sq, Xw_seq, m_sq, s_sq)
            iid = rec["instance_id"]
            vid_win_probs[iid] = probs
            vid_win_preds[iid] = np.argmax(probs, axis=1)

        log_msg(f"  I1 Fold {fold}/5 done in {(time.time()-t_f)/60:.2f}m | best_ep={info_sq['best_epoch']}/{info_sq['ran_epochs']} inner_f1={info_sq['best_inner_macro_f1']}")

    # Save all unique-eval CV videos OOF predictions (for I5 demo_clips.md and reproducibility)
    all_cv_rows = []
    for rec in vid_A:
        if not rec["is_unique_eval"]:
            continue
        iid = rec["instance_id"]
        if iid in vid_win_preds:
            pr = vid_win_preds[iid]
            pb = vid_win_probs[iid]
            p_raw = video_pred_from_windows(pr, min_consec=1)
            p_c3 = video_pred_from_windows(pr, min_consec=3)
            n_w = int(len(pr))
            top_non_orig = float(np.max(pb[:, 1:])) if len(pb) else 0.0
        else:
            p_raw, p_c3, n_w, top_non_orig = "original", "original", 0, 0.0
        all_cv_rows.append({
            "source_domain": rec["source_domain"],
            "video_id": rec["video_id"],
            "instance_id": iid,
            "fold": int(rec["fold"]),
            "scene": rec["scene"],
            "true_class": rec["true_class"],
            "fps": float(rec["fps"]),
            "n_windows": n_w,
            "cnn_A_sqrt_raw_pred": p_raw,
            "cnn_A_sqrt_consec3_pred": p_c3,
            "top_non_orig_prob": round(top_non_orig, 4),
        })
    pd.DataFrame(all_cv_rows).to_csv(REPORT_DIR / "i1_all_cv_videos_cnn_sqrt_oof.csv", index=False)

    # Evaluate on the 157 Task B videos (exact same lookup as run_g0_fast_finish.py)
    task_b_data = json.load(open(OUT_DIR / "task_b_baseline_results.json"))
    task_b_rows_raw = [r for r in task_b_data["sample_video_predictions"] if "error" not in r]
    rec_by_vidid = {r["video_id"]: r for r in vid_A if r["is_unique_eval"]}

    tb_out = []
    for row in task_b_rows_raw:
        p = row["path"]
        rec = rec_by_vidid[p]
        iid = rec["instance_id"]
        if iid in vid_win_preds:
            pr = vid_win_preds[iid]
            pb = vid_win_probs[iid]
            vp_raw = video_pred_from_windows(pr, min_consec=1)
            vp_c3 = video_pred_from_windows(pr, min_consec=3)
            n_w = int(len(pr))
            top_p = float(np.max(pb[:, 1:])) if len(pb) else 0.0
        else:
            vp_raw, vp_c3, n_w, top_p = "original", "original", 0, 0.0
        gt = row["gt_label"]
        fr_pred = row["final_real"]["predicted_label"]
        fr_ok = int(bool(row["final_real"]["is_correct"]))
        fv_pred = row["final_v3"]["predicted_label"]
        fv_ok = int(bool(row["final_v3"]["is_correct"]))
        tb_out.append({
            "path": p,
            "set": row["set"],
            "is_eop": bool(row["is_eop"]),
            "scene_id": row["scene_id"],
            "fold": int(rec["fold"]),
            "instance_id": iid,
            "gt_label": gt,
            "n_windows": n_w,
            "cnn_A_sqrt_raw_pred": vp_raw,
            "cnn_A_sqrt_raw_correct": int(vp_raw == gt),
            "cnn_A_sqrt_consec3_pred": vp_c3,
            "cnn_A_sqrt_consec3_correct": int(vp_c3 == gt),
            "top_non_orig_prob": round(top_p, 4),
            "final_real_pred": fr_pred,
            "final_real_correct": fr_ok,
            "final_v3_pred": fv_pred,
            "final_v3_correct": fv_ok,
        })

    df_tb = pd.DataFrame(tb_out)
    df_tb.to_csv(REPORT_DIR / "i1_task_b_157_cnn_sqrt_oof.csv", index=False)

    raw_k = int(df_tb["cnn_A_sqrt_raw_correct"].sum())
    c3_k = int(df_tb["cnn_A_sqrt_consec3_correct"].sum())
    fr_k = int(df_tb["final_real_correct"].sum())
    fv_k = int(df_tb["final_v3_correct"].sum())
    n_tb = int(len(df_tb))

    res = {
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
        "fold_epochs": fold_epochs,
        "reproduction_check": {
            "n_videos": n_tb,
            "expected_g0_raw": "89/157 (56.69%)",
            "observed_raw": f"{raw_k}/{n_tb} ({raw_k/n_tb*100:.2f}%)",
            "raw_matches_exact": (raw_k == 89 and n_tb == 157),
            "expected_g0_consec3": "82/157 (52.23%)",
            "observed_consec3": f"{c3_k}/{n_tb} ({c3_k/n_tb*100:.2f}%)",
            "consec3_matches_exact": (c3_k == 82 and n_tb == 157),
            "final_real": f"{fr_k}/{n_tb} ({fr_k/n_tb*100:.2f}%)",
            "final_v3": f"{fv_k}/{n_tb} ({fv_k/n_tb*100:.2f}%)",
        },
        "mcnemar_exact_two_sided": {
            "cnn_A_sqrt_raw_vs_final_real": mcnemar_exact(df_tb["cnn_A_sqrt_raw_correct"].values, df_tb["final_real_correct"].values),
            "cnn_A_sqrt_raw_vs_final_v3": mcnemar_exact(df_tb["cnn_A_sqrt_raw_correct"].values, df_tb["final_v3_correct"].values),
            "cnn_A_sqrt_consec3_vs_final_real": mcnemar_exact(df_tb["cnn_A_sqrt_consec3_correct"].values, df_tb["final_real_correct"].values),
            "cnn_A_sqrt_consec3_vs_final_v3": mcnemar_exact(df_tb["cnn_A_sqrt_consec3_correct"].values, df_tb["final_v3_correct"].values),
        },
    }
    with open(REPORT_DIR / "i1_mcnemar_results.json", "w") as f:
        json.dump(res, f, indent=2)

    log_msg(f"=== I1 COMPLETE IN {res['elapsed_minutes']:.2f} MIN ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
