import sys
import os
import csv
import json
import time
import copy
import datetime
import threading
import subprocess
from pathlib import Path
from collections import defaultdict, Counter

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, confusion_matrix

torch.set_num_threads(4)
torch.manual_seed(42)
np.random.seed(42)

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))
sys.path.insert(0, str(AI_SERVICE / "training_csvted"))

from f2_data import build_datasets, CLASSES, CLASS_TO_IDX, N_PAIRS, STRIDE, T
from f2_eval_utils import (
    compute_oof_summary, evaluate_video_localisation,
    save_confusion_and_roc_plots, compute_window_metrics
)

OUT_DIR = AI_SERVICE / "training_csvted"
MODELS_OUT = AI_SERVICE / "models" / "v5_csvted"
REPORT_DIR = MODELS_OUT / "report"
MODELS_OUT.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
RUNLOG_PATH = OUT_DIR / "RUNLOG.md"

def log_msg(msg: str):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}\n"
    print(line, end="", flush=True)
    with open(RUNLOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)

class CPULoggerThread(threading.Thread):
    def __init__(self, interval_sec=600):
        super().__init__(daemon=True)
        self.interval = interval_sec
        self.stop_event = threading.Event()

    def run(self):
        while not self.stop_event.wait(self.interval):
            try:
                res = subprocess.run(["ps", "-A", "-o", "pid,%cpu,comm", "-r"], capture_output=True, text=True, check=True)
                lines = res.stdout.strip().split("\n")[1:6]
                procs = []
                for l in lines:
                    p = l.split(None, 2)
                    if len(p) >= 3:
                        procs.append(f"{p[0]}({p[1]}%):{Path(p[2]).name}")
                log_msg(f"F2 Top 5 CPU processes: {', '.join(procs)}")
            except Exception:
                pass

    def stop(self):
        self.stop_event.set()

class TempCNN1D(nn.Module):
    def __init__(self, in_ch=27, num_classes=6):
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
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        h = self.net(x).mean(dim=-1)
        return self.head(h)

def predict_cnn_probs(model, X_seq, mean, std, batch_size=512):
    model.eval()
    X_norm = np.clip((np.transpose(X_seq, (0, 2, 1)) - mean) / std, -20.0, 20.0).astype(np.float32)
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_norm), batch_size):
            xb = torch.from_numpy(X_norm[i : i + batch_size])
            logits = model(xb)
            p = torch.softmax(logits, dim=-1).numpy()
            probs.append(p)
    return np.vstack(probs) if probs else np.zeros((0, len(CLASSES)), dtype=np.float32)

def train_cnn_with_early_stopping(X_seq_train, y_train, groups_train, max_epochs=35, patience=7, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Inner scene-grouped split (~25% val)
    sgkf = StratifiedGroupKFold(n_splits=4)
    tr_i, va_i = next(sgkf.split(X_seq_train, y_train, groups_train))

    X_tr_raw = np.transpose(X_seq_train[tr_i], (0, 2, 1))  # (N, 27, 31)
    X_va_raw = np.transpose(X_seq_train[va_i], (0, 2, 1))
    mean = X_tr_raw.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = (X_tr_raw.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)

    X_tr_norm = torch.from_numpy(np.clip((X_tr_raw - mean) / std, -20.0, 20.0).astype(np.float32))
    y_tr_t = torch.from_numpy(y_train[tr_i].astype(np.int64))
    X_va_norm = torch.from_numpy(np.clip((X_va_raw - mean) / std, -20.0, 20.0).astype(np.float32))
    y_va_np = y_train[va_i]

    counts = np.bincount(y_train[tr_i], minlength=len(CLASSES)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(y_train[tr_i]) / (len(CLASSES) * counts)
    weights = weights / weights.mean()
    crit = nn.CrossEntropyLoss(weight=torch.from_numpy(weights.astype(np.float32)))

    dl = DataLoader(TensorDataset(X_tr_norm, y_tr_t), batch_size=256, shuffle=True)
    model = TempCNN1D(in_ch=27, num_classes=len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    no_imp = 0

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
            va_preds = []
            for j in range(0, len(X_va_norm), 512):
                va_preds.append(model(X_va_norm[j : j + 512]).argmax(dim=-1).numpy())
            va_pred = np.concatenate(va_preds)
        val_f1 = float(f1_score(y_va_np, va_pred, average="macro", zero_division=0))

        if val_f1 > best_f1 + 1e-4:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, mean, std, {"best_epoch": best_epoch, "ran_epochs": ep, "best_inner_macro_f1": round(best_f1, 4)}

def tune_rf_inner_cv(X_flat, y, groups, unique_mask):
    """
    Inner 3-fold StratifiedGroupKFold on Variant A training fold:
    grid: max_depth in {None, 20} x min_samples_leaf in {1, 3}, n_estimators=200.
    Scores on unique_mask inside inner val folds.
    """
    grid = [
        {"max_depth": md, "min_samples_leaf": msl, "n_estimators": 200}
        for md in [None, 20]
        for msl in [1, 3]
    ]
    sgkf = StratifiedGroupKFold(n_splits=3)
    splits = list(sgkf.split(X_flat, y, groups))
    best_cfg = None
    best_score = -1.0
    cfg_scores = []

    for cfg in grid:
        fold_f1s = []
        for tr_i, va_i in splits:
            rf = RandomForestClassifier(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                class_weight="balanced",
                random_state=42,
                n_jobs=5
            )
            rf.fit(X_flat[tr_i], y[tr_i])
            # Score unique eval rows inside inner val fold
            va_uniq = va_i[unique_mask[va_i]]
            if len(va_uniq) == 0:
                va_uniq = va_i
            preds = rf.predict(X_flat[va_uniq])
            fold_f1s.append(f1_score(y[va_uniq], preds, average="macro", zero_division=0))
        mean_f1 = float(np.mean(fold_f1s))
        cfg_scores.append({"cfg": cfg, "inner_macro_f1": round(mean_f1, 4)})
        if mean_f1 > best_score:
            best_score = mean_f1
            best_cfg = cfg
    return best_cfg, best_score, cfg_scores

def run_video_predictions_rf(rf, video_records, target_fold, drop_self=False):
    preds_map = {}
    for rec in video_records:
        if target_fold is not None and rec["fold"] != target_fold:
            continue
        if not rec["is_unique_eval"] or rec["true_class"] == "original":
            continue
        feats = rec["feats"]
        if drop_self:
            feats = feats[:, :24]
        N_trans = len(feats)
        wins = []
        k = 0
        while (k * STRIDE + N_PAIRS) <= N_trans:
            wins.append(feats[k * STRIDE : k * STRIDE + N_PAIRS].reshape(-1))
            k += 1
        if wins:
            Xw = np.array(wins, dtype=np.float32)
            preds_map[rec["instance_id"]] = rf.predict(Xw)
    return preds_map

def run_video_predictions_cnn(model, mean, std, video_records, target_fold):
    preds_map = {}
    for rec in video_records:
        if target_fold is not None and rec["fold"] != target_fold:
            continue
        if not rec["is_unique_eval"] or rec["true_class"] == "original":
            continue
        feats = rec["feats"]
        N_trans = len(feats)
        wins = []
        k = 0
        while (k * STRIDE + N_PAIRS) <= N_trans:
            wins.append(feats[k * STRIDE : k * STRIDE + N_PAIRS])
            k += 1
        if wins:
            Xw = np.array(wins, dtype=np.float32)
            probs = predict_cnn_probs(model, Xw, mean, std)
            preds_map[rec["instance_id"]] = np.argmax(probs, axis=1)
    return preds_map

def main():
    t_all_start = time.time()
    cpu_logger = CPULoggerThread(interval_sec=600)
    cpu_logger.start()

    log_msg("=== STARTING F2 TRAINING & EVALUATION PIPELINE (80-MIN CAP) ===")

    # 1. Load cached datasets
    X_arr, meta_df, video_records = build_datasets()
    mask_A = (meta_df["variant"].values == "A")
    df_A = meta_df[mask_A].reset_index(drop=True)
    X_A_seq = X_arr[mask_A]
    X_A_flat = X_A_seq.reshape(-1, 837)
    X_A_noself = X_A_seq[:, :, :24].reshape(-1, 744)
    y_A = df_A["label_idx"].values
    g_A = df_A["scene"].values
    f_A = df_A["fold"].values
    u_A = df_A["is_unique_eval"].values

    df_B = meta_df.reset_index(drop=True)
    X_B_seq = X_arr
    X_B_flat = X_B_seq.reshape(-1, 837)
    y_B = df_B["label_idx"].values
    f_B = df_B["fold"].values
    u_B = df_B["is_unique_eval"].values

    vid_A = [r for r in video_records if r["variant"] == "A"]
    vid_B = video_records

    n_A = len(df_A)
    n_B = len(df_B)
    oof_preds_rf_A = np.zeros(n_A, dtype=np.int64)
    oof_proba_rf_A = np.zeros((n_A, len(CLASSES)), dtype=np.float32)
    oof_preds_rf_Anoself = np.zeros(n_A, dtype=np.int64)
    oof_proba_rf_Anoself = np.zeros((n_A, len(CLASSES)), dtype=np.float32)
    oof_preds_cnn_A = np.zeros(n_A, dtype=np.int64)
    oof_proba_cnn_A = np.zeros((n_A, len(CLASSES)), dtype=np.float32)

    oof_preds_rf_B = np.zeros(n_B, dtype=np.int64)
    oof_proba_rf_B = np.zeros((n_B, len(CLASSES)), dtype=np.float32)

    loc_preds_rf_A, loc_preds_rf_B, loc_preds_rf_Anoself, loc_preds_cnn_A = {}, {}, {}, {}
    fold_configs = {}
    cnn_epochs_info = {}
    rf_A_importances = []
    rf_Anoself_importances = []

    # 2. Outer 5-Fold CV Loop
    for fold in range(1, 6):
        t_f0 = time.time()
        log_msg(f"--- Outer Fold {fold}/5 ---")
        tr_A = (f_A != fold)
        te_A = (f_A == fold)

        # Inner 3-fold tuning on Variant A only
        best_cfg, best_inner_f1, cfg_scores = tune_rf_inner_cv(
            X_A_flat[tr_A], y_A[tr_A], g_A[tr_A], u_A[tr_A]
        )
        fold_configs[f"fold_{fold}"] = {"best_cfg": best_cfg, "inner_macro_f1": round(best_inner_f1, 4), "all_configs": cfg_scores}
        log_msg(f"  Fold {fold} chosen config (Variant A inner CV): {best_cfg} (inner macro_f1={best_inner_f1:.4f})")

        # Refit RF Variant A
        rf_A = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=5, **best_cfg)
        rf_A.fit(X_A_flat[tr_A], y_A[tr_A])
        oof_proba_rf_A[te_A] = rf_A.predict_proba(X_A_flat[te_A])
        oof_preds_rf_A[te_A] = np.argmax(oof_proba_rf_A[te_A], axis=1)
        rf_A_importances.append(rf_A.feature_importances_)
        loc_preds_rf_A.update(run_video_predictions_rf(rf_A, vid_A, fold, drop_self=False))

        # Refit RF Variant A without self_* using SAME fold config
        rf_Anoself = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=5, **best_cfg)
        rf_Anoself.fit(X_A_noself[tr_A], y_A[tr_A])
        oof_proba_rf_Anoself[te_A] = rf_Anoself.predict_proba(X_A_noself[te_A])
        oof_preds_rf_Anoself[te_A] = np.argmax(oof_proba_rf_Anoself[te_A], axis=1)
        rf_Anoself_importances.append(rf_Anoself.feature_importances_)
        loc_preds_rf_Anoself.update(run_video_predictions_rf(rf_Anoself, vid_A, fold, drop_self=True))

        # Refit RF Variant B using SAME fold config
        tr_B = (f_B != fold)
        te_B = (f_B == fold)
        rf_B = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=5, **best_cfg)
        rf_B.fit(X_B_flat[tr_B], y_B[tr_B])
        oof_proba_rf_B[te_B] = rf_B.predict_proba(X_B_flat[te_B])
        oof_preds_rf_B[te_B] = np.argmax(oof_proba_rf_B[te_B], axis=1)
        loc_preds_rf_B.update(run_video_predictions_rf(rf_B, vid_B, fold, drop_self=False))

        # Train 1D-CNN Variant A with early stopping on inner scene-grouped split
        cnn_model, c_mean, c_std, c_info = train_cnn_with_early_stopping(
            X_A_seq[tr_A], y_A[tr_A], g_A[tr_A], max_epochs=35, patience=7, seed=42 + fold
        )
        cnn_epochs_info[f"fold_{fold}"] = c_info
        log_msg(f"  Fold {fold} 1D-CNN epochs: best={c_info['best_epoch']}, ran={c_info['ran_epochs']}, inner_macro_f1={c_info['best_inner_macro_f1']}")
        oof_proba_cnn_A[te_A] = predict_cnn_probs(cnn_model, X_A_seq[te_A], c_mean, c_std)
        oof_preds_cnn_A[te_A] = np.argmax(oof_proba_cnn_A[te_A], axis=1)
        loc_preds_cnn_A.update(run_video_predictions_cnn(cnn_model, c_mean, c_std, vid_A, fold))

        fold_sec = time.time() - t_f0
        log_msg(f"  Fold {fold} finished in {fold_sec/60.0:.2f} min.")

        # Check 80-min budget after Fold 1
        if fold == 1:
            proj_total_min = (fold_sec * 6.2) / 60.0  # 5 folds + 1 final all-folds tuning+fits (~1.2x fold)
            log_msg(f"Measured Fold 1 total time: {fold_sec/60.0:.2f} min -> Projected full F2 time: {proj_total_min:.2f} min [ESTIMATE] (Cap: 80.0 min)")
            if proj_total_min > 80.0:
                log_msg(f"[ABORT F2: >80 MIN CAP] Projected F2 runtime {proj_total_min:.2f} min exceeds 80 min cap!")
                cpu_logger.stop()
                sys.exit(2)

    # 3. Train final all-folds models (tuned via inner 3-fold on all 5 folds, never touching test-only sets)
    log_msg("--- Training Final All-Folds Models (for Test-Only Evaluation) ---")
    final_cfg, final_inner_f1, final_scores = tune_rf_inner_cv(X_A_flat, y_A, g_A, u_A)
    fold_configs["all_folds_final"] = {"best_cfg": final_cfg, "inner_macro_f1": round(final_inner_f1, 4), "all_configs": final_scores}
    log_msg(f"Final all-folds chosen config: {final_cfg} (inner macro_f1={final_inner_f1:.4f})")

    final_rf_A = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=5, **final_cfg).fit(X_A_flat, y_A)
    final_rf_Anoself = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=5, **final_cfg).fit(X_A_noself, y_A)
    final_rf_B = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=5, **final_cfg).fit(X_B_flat, y_B)

    final_cnn_A, f_cmean, f_cstd, f_cinfo = train_cnn_with_early_stopping(X_A_seq, y_A, g_A, max_epochs=35, patience=7, seed=42)
    cnn_epochs_info["all_folds_final"] = f_cinfo
    log_msg(f"Final 1D-CNN epochs: best={f_cinfo['best_epoch']}, ran={f_cinfo['ran_epochs']}")

    # Save trained models
    joblib.dump(final_rf_A, MODELS_OUT / "rf_variant_a.joblib")
    joblib.dump(final_rf_B, MODELS_OUT / "rf_variant_b.joblib")
    joblib.dump(final_rf_Anoself, MODELS_OUT / "rf_variant_a_noself.joblib")
    torch.save(final_cnn_A.state_dict(), MODELS_OUT / "cnn_variant_a.pt")
    with open(MODELS_OUT / "cnn_variant_a_meta.json", "w") as f:
        json.dump({"mean": f_cmean.tolist(), "std": f_cstd.tolist(), "classes": CLASSES, "epochs": f_cinfo}, f, indent=2)

    # 4. Compute all CV Metrics, Localisation, Plots
    log_msg("--- Computing CV Metrics, Per-Source Breakdowns, Localisation & Plots ---")
    summary_rf_A = compute_oof_summary(df_A, oof_preds_rf_A, oof_proba_rf_A, u_A)
    summary_rf_Anoself = compute_oof_summary(df_A, oof_preds_rf_Anoself, oof_proba_rf_Anoself, u_A)
    summary_cnn_A = compute_oof_summary(df_A, oof_preds_cnn_A, oof_proba_cnn_A, u_A)
    summary_rf_B = compute_oof_summary(df_B, oof_preds_rf_B, oof_proba_rf_B, u_B)

    loc_sum_rf_A, loc_df_rf_A = evaluate_video_localisation(vid_A, loc_preds_rf_A)
    loc_sum_rf_Anoself, loc_df_rf_Anoself = evaluate_video_localisation(vid_A, loc_preds_rf_Anoself)
    loc_sum_cnn_A, loc_df_cnn_A = evaluate_video_localisation(vid_A, loc_preds_cnn_A)
    loc_sum_rf_B, loc_df_rf_B = evaluate_video_localisation(vid_B, loc_preds_rf_B)

    # Save confusion matrices (pooled + per-source) and ROC plots for each model
    model_eval_bundles = [
        ("rf_variant_a", "RF Variant A (Real + Synth v3)", df_A, u_A, oof_preds_rf_A, oof_proba_rf_A),
        ("rf_variant_b", "RF Variant B (A + Synth v4_dup)", df_B, u_B, oof_preds_rf_B, oof_proba_rf_B),
        ("rf_variant_a_noself", "RF Variant A (No self_*)", df_A, u_A, oof_preds_rf_Anoself, oof_proba_rf_Anoself),
        ("cnn_variant_a", "1D-CNN Variant A", df_A, u_A, oof_preds_cnn_A, oof_proba_cnn_A),
    ]
    for prefix, title, mdf, umask, opreds, oproba in model_eval_bundles:
        save_confusion_and_roc_plots(mdf["label_idx"].values[umask], opreds[umask], oproba[umask], REPORT_DIR, prefix, title)
        for src in ["CSVTED", "VIFFD"]:
            smask = umask & (mdf["orig_dataset"].values == src)
            if np.any(smask):
                cm = confusion_matrix(mdf["label_idx"].values[smask], opreds[smask], labels=list(range(len(CLASSES))))
                pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(REPORT_DIR / f"{prefix}_{src.lower()}_confusion_matrix.csv")

    # Save OOF video predictions for Task B 157 baseline comparison
    task_b_data = json.load(open(OUT_DIR / "task_b_baseline_results.json"))
    task_b_paths = {r["path"]: r for r in task_b_data["sample_video_predictions"]}

    comp_rows = []
    loc_A_map = loc_df_rf_A.set_index("video_id").to_dict("index")
    loc_B_map = loc_df_rf_B.set_index("video_id").to_dict("index")
    loc_ns_map = loc_df_rf_Anoself.set_index("video_id").to_dict("index")
    loc_cnn_map = loc_df_cnn_A.set_index("video_id").to_dict("index")

    for path, tb_row in task_b_paths.items():
        if "error" in tb_row:
            continue
        row_out = {
            "path": path,
            "gt_label": tb_row["gt_label"],
            "is_eop": tb_row["is_eop"],
            "final_real_pred": tb_row["final_real"]["predicted_label"],
            "final_real_correct": int(tb_row["final_real"]["is_correct"]),
            "final_real_junc_hit": int(tb_row["final_real"]["found_junction_0_30s"]),
            "final_v3_pred": tb_row["final_v3"]["predicted_label"],
            "final_v3_correct": int(tb_row["final_v3"]["is_correct"]),
            "final_v3_junc_hit": int(tb_row["final_v3"]["found_junction_0_30s"]),
        }
        for name, lmap in [("rf_A", loc_A_map), ("rf_B", loc_B_map), ("rf_Anoself", loc_ns_map), ("cnn_A", loc_cnn_map)]:
            lres = lmap.get(path)
            if lres:
                row_out[f"{name}_pred"] = lres["pred_video_class"]
                row_out[f"{name}_correct"] = lres["video_correct"]
                row_out[f"{name}_junc_edge_hit"] = lres["edge_hit_same_cls"]
                row_out[f"{name}_junc_mid_hit"] = lres["mid_hit_same_cls"]
                row_out[f"{name}_span_iou"] = lres["span_iou"]
        comp_rows.append(row_out)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(REPORT_DIR / "task_b_157_videos_comparison.csv", index=False)

    # Save master CV metrics JSON
    all_metrics = {
        "fold_configs": fold_configs,
        "cnn_epochs_info": cnn_epochs_info,
        "models": {
            "rf_variant_a": {"window_metrics": summary_rf_A, "localisation": loc_sum_rf_A},
            "rf_variant_b": {"window_metrics": summary_rf_B, "localisation": loc_sum_rf_B},
            "rf_variant_a_noself": {"window_metrics": summary_rf_Anoself, "localisation": loc_sum_rf_Anoself},
            "cnn_variant_a": {"window_metrics": summary_cnn_A, "localisation": loc_sum_cnn_A},
        },
        "task_b_157_summary": {
            "n_videos": int(len(comp_df)),
            "final_real_acc_pct": round(float(comp_df["final_real_correct"].mean()*100), 2),
            "final_real_junc_pct": round(float(comp_df["final_real_junc_hit"].mean()*100), 2),
            "final_v3_acc_pct": round(float(comp_df["final_v3_correct"].mean()*100), 2),
            "final_v3_junc_pct": round(float(comp_df["final_v3_junc_hit"].mean()*100), 2),
            "rf_A_acc_pct": round(float(comp_df["rf_A_correct"].mean()*100), 2),
            "rf_A_junc_edge_pct": round(float(comp_df["rf_A_junc_edge_hit"].mean()*100), 2),
            "rf_A_junc_mid_pct": round(float(comp_df["rf_A_junc_mid_hit"].mean()*100), 2),
            "rf_B_acc_pct": round(float(comp_df["rf_B_correct"].mean()*100), 2),
            "rf_B_junc_edge_pct": round(float(comp_df["rf_B_junc_edge_hit"].mean()*100), 2),
            "rf_B_junc_mid_pct": round(float(comp_df["rf_B_junc_mid_hit"].mean()*100), 2),
            "rf_Anoself_acc_pct": round(float(comp_df["rf_Anoself_correct"].mean()*100), 2),
            "cnn_A_acc_pct": round(float(comp_df["cnn_A_correct"].mean()*100), 2),
            "cnn_A_junc_edge_pct": round(float(comp_df["cnn_A_junc_edge_hit"].mean()*100), 2),
            "cnn_A_junc_mid_pct": round(float(comp_df["cnn_A_junc_mid_hit"].mean()*100), 2),
        },
        "total_training_minutes": round((time.time() - t_all_start) / 60.0, 2)
    }

    with open(REPORT_DIR / "f2_cv_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    cpu_logger.stop()
    log_msg(f"=== F2 CV TRAINING & EVALUATION COMPLETE IN {(time.time()-t_all_start)/60.0:.2f} MIN ===")
    print("Task B 157 Comparison:", json.dumps(all_metrics["task_b_157_summary"], indent=2))

if __name__ == "__main__":
    main()
