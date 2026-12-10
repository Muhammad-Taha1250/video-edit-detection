import sys
import json
import time
import copy
import datetime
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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
from numpy.lib.stride_tricks import sliding_window_view

torch.set_num_threads(4)
torch.manual_seed(42)
np.random.seed(42)

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))
sys.path.insert(0, str(AI_SERVICE / "training_csvted"))

from f2_data import build_datasets, CLASSES, CLASS_TO_IDX, N_PAIRS, STRIDE, T
from f2_eval_utils import merge_consecutive_windows_to_spans
from pipeline.events_v3 import extract_events_v3

OUT_DIR = AI_SERVICE / "training_csvted"
MODELS_OUT = AI_SERVICE / "models" / "v5_csvted"
REPORT_DIR = MODELS_OUT / "report"
RUNLOG_PATH = OUT_DIR / "RUNLOG.md"

def log_msg(msg: str):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}\n"
    print(line, end="", flush=True)
    with open(RUNLOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)

def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(p * 100.0, 2), round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))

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
        return self.head(self.net(x).mean(dim=-1))

def predict_cnn_probs(model, X_seq, mean, std, batch_size=512):
    model.eval()
    X_norm = np.clip((np.transpose(X_seq, (0, 2, 1)) - mean) / std, -20.0, 20.0).astype(np.float32)
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_norm), batch_size):
            probs.append(torch.softmax(model(torch.from_numpy(X_norm[i : i + batch_size])), dim=-1).numpy())
    return np.vstack(probs) if probs else np.zeros((0, len(CLASSES)), dtype=np.float32)

def train_cnn_sqrt(X_seq_train, y_train, groups_train, max_epochs=35, patience=7, seed=42):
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

def build_stacked_features(mat: np.ndarray, w: int = 15) -> np.ndarray:
    n, d = mat.shape
    padded = np.pad(mat, ((w, w), (0, 0)), mode="edge")
    return sliding_window_view(padded, (2 * w + 1, d))[:, 0, :, :].reshape(n, (2 * w + 1) * d).astype(np.float32)

def compute_subset_metrics(y_true, y_pred, present_classes):
    acc = float(accuracy_score(y_true, y_pred))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), average=None, zero_division=0
    )
    present_idx = [CLASS_TO_IDX[c] for c in present_classes]
    return {
        "n_windows": int(len(y_true)),
        "accuracy": round(acc, 4),
        "present_classes": present_classes,
        "macro_precision_present": round(float(np.mean([p_cls[i] for i in present_idx])), 4),
        "macro_recall_present": round(float(np.mean([r_cls[i] for i in present_idx])), 4),
        "macro_f1_present": round(float(np.mean([f1_cls[i] for i in present_idx])), 4),
        "macro_f1_all6": round(float(np.mean(f1_cls)), 4),
        "per_class": {
            c: {"precision": round(float(p_cls[i]), 4), "recall": round(float(r_cls[i]), 4),
                "f1": round(float(f1_cls[i]), 4), "support": int(sup_cls[i])}
            for i, c in enumerate(CLASSES)
        }
    }

def video_pred_from_windows(win_preds, min_consec=1):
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

def main():
    t_start = time.time()
    log_msg("=== G0 FAST FINISH: BASELINES + CNN-SQRT + RF-A/B OOF + TEST-ONLY ===")

    X_arr, meta_df, video_records = build_datasets()
    mask_A = (meta_df["variant"].values == "A")
    df_A = meta_df[mask_A].reset_index(drop=True)
    X_A_seq = X_arr[mask_A]
    X_A_flat = X_A_seq.reshape(-1, 837)
    y_A = df_A["label_idx"].values
    g_A = df_A["scene"].values
    f_A = df_A["fold"].values
    u_A = df_A["is_unique_eval"].values

    df_B = meta_df.reset_index(drop=True)
    X_B_flat = X_arr.reshape(-1, 837)
    y_B = df_B["label_idx"].values
    f_B = df_B["fold"].values
    u_B = df_B["is_unique_eval"].values

    vid_A = [r for r in video_records if r["variant"] == "A"]
    vid_B = video_records
    cfg = {"max_depth": 20, "min_samples_leaf": 3, "n_estimators": 200}

    oof_cnn_sq = np.zeros(len(df_A), dtype=np.int64)
    vid_win_preds = defaultdict(dict)
    vid_win_probs = defaultdict(dict)
    cnn_sqrt_epochs = {}

    for fold in range(1, 6):
        t_f0 = time.time()
        tr_A, te_A = (f_A != fold), (f_A == fold)
        tr_B, te_B = (f_B != fold), (f_B == fold)

        rf_A = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=5, **cfg).fit(X_A_flat[tr_A], y_A[tr_A])
        rf_B = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=5, **cfg).fit(X_B_flat[tr_B], y_B[tr_B])

        cnn_sq, m_sq, s_sq, info_sq = train_cnn_sqrt(X_A_seq[tr_A], y_A[tr_A], g_A[tr_A], seed=42 + fold)
        cnn_sqrt_epochs[f"fold_{fold}"] = info_sq
        oof_cnn_sq[te_A] = np.argmax(predict_cnn_probs(cnn_sq, X_A_seq[te_A], m_sq, s_sq), axis=1)

        for rec in vid_B:
            if rec["fold"] != fold or not rec["is_unique_eval"]:
                continue
            feats = rec["feats"]
            N_trans = len(feats)
            if N_trans < N_PAIRS:
                continue
            wins_seq = [feats[k * STRIDE : k * STRIDE + N_PAIRS] for k in range((N_trans - N_PAIRS) // STRIDE + 1)]
            Xw_seq = np.array(wins_seq, dtype=np.float32)
            Xw_flat = Xw_seq.reshape(-1, 837)
            iid = rec["instance_id"]

            pB = rf_B.predict_proba(Xw_flat)
            vid_win_probs["rf_B"][iid] = pB
            vid_win_preds["rf_B"][iid] = np.argmax(pB, axis=1)

            if rec["variant"] == "A":
                pA = rf_A.predict_proba(Xw_flat)
                vid_win_probs["rf_A"][iid] = pA
                vid_win_preds["rf_A"][iid] = np.argmax(pA, axis=1)

                pCS = predict_cnn_probs(cnn_sq, Xw_seq, m_sq, s_sq)
                vid_win_probs["cnn_A_sqrt"][iid] = pCS
                vid_win_preds["cnn_A_sqrt"][iid] = np.argmax(pCS, axis=1)

        log_msg(f"  Fold {fold} (rf_A, rf_B, cnn_sqrt) done in {(time.time()-t_f0)/60:.2f}m | cnn_sqrt best_ep={info_sq['best_epoch']}/{info_sq['ran_epochs']}")

    # Load already-saved final_cnn_sq
    f_meta_sq = json.load(open(MODELS_OUT / "cnn_variant_a_sqrt_meta.json"))
    f_msq = np.array(f_meta_sq["mean"], dtype=np.float32)
    f_ssq = np.array(f_meta_sq["std"], dtype=np.float32)
    final_cnn_sq = TempCNN1D(in_ch=27, num_classes=len(CLASSES))
    final_cnn_sq.load_state_dict(torch.load(MODELS_OUT / "cnn_variant_a_sqrt.pt", map_location="cpu"))
    final_cnn_sq.eval()
    cnn_sqrt_epochs["all_folds_final"] = f_meta_sq["epochs"]

    # Baselines final_real & final_v3 on CV windows & synthetic videos
    log_msg("--- Evaluating final_real & final_v3 on CV windows & synthetic videos ---")
    cut_real = joblib.load(AI_SERVICE / "models/final_real/cut_detector.joblib")
    fd_real = joblib.load(AI_SERVICE / "models/final_real/framedrop_detector.joblib")
    th_real = json.load(open(AI_SERVICE / "models/final_real/thresholds.json"))
    cut_v3 = joblib.load(AI_SERVICE / "models/final_v3/cut_detector.joblib")
    fd_v3 = joblib.load(AI_SERVICE / "models/final_v3/framedrop_detector.joblib")
    th_v3 = json.load(open(AI_SERVICE / "models/final_v3/thresholds.json"))

    base_win_real, base_win_v3, base_vid_real, base_vid_v3 = {}, {}, {}, {}
    for rec in vid_B:
        if not rec["is_unique_eval"]:
            continue
        iid, feats, fps = rec["instance_id"], rec["feats"], rec["fps"]
        N_trans = len(feats)
        if N_trans < N_PAIRS:
            continue
        X_st = build_stacked_features(feats, w=15)
        ev_r = extract_events_v3(cut_real.predict_proba(X_st)[:, 1], fd_real.predict_proba(X_st)[:, 1], feats,
                                 th_real.get("thresh_cut", 0.35), th_real.get("thresh_fd", 0.20), fps=fps, frames=None)
        ev_v = extract_events_v3(cut_v3.predict_proba(X_st)[:, 1], fd_v3.predict_proba(X_st)[:, 1], feats,
                                 th_v3.get("thresh_cut", 0.35), th_v3.get("thresh_fd", 0.20), fps=fps, frames=None)

        def map_ev(events):
            n_win = (N_trans - N_PAIRS) // STRIDE + 1
            wp = np.full(n_win, CLASS_TO_IDX["original"], dtype=np.int64)
            for k in range(n_win):
                ws, we = k * STRIDE + 1, k * STRIDE + T
                for ev in events:
                    et = ev.get("edit_type", "original")
                    if et not in CLASS_TO_IDX: continue
                    sf, ef = int(ev.get("start_frame", -1)), int(ev.get("end_frame", -1))
                    if (ws <= sf <= we) or (ws <= ef <= we):
                        wp[k] = CLASS_TO_IDX[et]
                        break
            vp = "original" if not events else sorted(events, key=lambda x: x.get("confidence", 0.0), reverse=True)[0].get("edit_type", "original")
            return wp, vp

        base_win_real[iid], base_vid_real[iid] = map_ev(ev_r)
        base_win_v3[iid], base_vid_v3[iid] = map_ev(ev_v)

    # G0.1 Window metrics (from f2_cv_metrics.json for existing models + computed for cnn_A_sqrt, final_real, final_v3, always_original)
    f2_prev = json.load(open(REPORT_DIR / "f2_cv_metrics.json"))
    real_present = ["original", "deletion", "duplication", "insertion"]
    synth_A_present = ["original", "deletion", "insertion", "scene_cut", "frame_drop"]
    synth_B_present = ["original", "deletion", "duplication", "insertion", "scene_cut", "frame_drop"]

    real_mask_A = u_A & (df_A["is_real"].values == True)
    synth_mask_A = u_A & (df_A["is_real"].values == False)
    real_mask_B = u_B & (df_B["is_real"].values == True)
    synth_mask_B = u_B & (df_B["is_real"].values == False)

    def convert_prev(prev_dict, present):
        pc = prev_dict["per_class"]
        p_idx = [c for c in present]
        return {
            "n_windows": int(sum(pc[c]["support"] for c in CLASSES)),
            "accuracy": prev_dict["accuracy"],
            "present_classes": present,
            "macro_precision_present": round(float(np.mean([pc[c]["precision"] for c in p_idx])), 4),
            "macro_recall_present": round(float(np.mean([pc[c]["recall"] for c in p_idx])), 4),
            "macro_f1_present": round(float(np.mean([pc[c]["f1"] for c in p_idx])), 4),
            "macro_f1_all6": prev_dict["macro_f1"],
            "per_class": pc
        }

    g0_1 = {"real_windows": {}, "synth_windows": {}}
    for m_prev, key in [("rf_variant_a", "rf_A"), ("rf_variant_a_noself", "rf_Anoself"), ("cnn_variant_a", "cnn_A")]:
        g0_1["real_windows"][key] = convert_prev(f2_prev["models"][m_prev]["window_metrics"]["real_only_pooled"], real_present)
        g0_1["synth_windows"][key] = convert_prev(f2_prev["models"][m_prev]["window_metrics"]["synth_only_pooled"], synth_A_present)
    g0_1["real_windows"]["rf_B"] = convert_prev(f2_prev["models"]["rf_variant_b"]["window_metrics"]["real_only_pooled"], real_present)
    g0_1["synth_windows"]["rf_B"] = convert_prev(f2_prev["models"]["rf_variant_b"]["window_metrics"]["synth_only_pooled"], synth_B_present)

    g0_1["real_windows"]["cnn_A_sqrt"] = compute_subset_metrics(y_A[real_mask_A], oof_cnn_sq[real_mask_A], real_present)
    g0_1["synth_windows"]["cnn_A_sqrt"] = compute_subset_metrics(y_A[synth_mask_A], oof_cnn_sq[synth_mask_A], synth_A_present)
    g0_1["real_windows"]["always_original"] = compute_subset_metrics(y_A[real_mask_A], np.full(int(np.sum(real_mask_A)), 0), real_present)
    g0_1["synth_windows"]["always_original_v3"] = compute_subset_metrics(y_A[synth_mask_A], np.full(int(np.sum(synth_mask_A)), 0), synth_A_present)
    g0_1["synth_windows"]["always_original_v3_plus_v4"] = compute_subset_metrics(y_B[synth_mask_B], np.full(int(np.sum(synth_mask_B)), 0), synth_B_present)

    def eval_base_win(df_sub, mask, wmap, present):
        yt, yp = [], []
        for idx in np.where(mask)[0]:
            iid, wk = df_sub.iloc[idx]["instance_id"], int(df_sub.iloc[idx]["w_idx"])
            if iid in wmap and wk < len(wmap[iid]):
                yt.append(df_sub.iloc[idx]["label_idx"])
                yp.append(wmap[iid][wk])
        return compute_subset_metrics(np.array(yt), np.array(yp), present)

    g0_1["real_windows"]["final_real"] = eval_base_win(df_A, real_mask_A, base_win_real, real_present)
    g0_1["real_windows"]["final_v3"] = eval_base_win(df_A, real_mask_A, base_win_v3, real_present)
    g0_1["synth_windows"]["final_real"] = eval_base_win(df_A, synth_mask_A, base_win_real, synth_A_present)
    g0_1["synth_windows"]["final_v3"] = eval_base_win(df_A, synth_mask_A, base_win_v3, synth_A_present)

    # G0.2 & G0.6 Video-level CV metrics (safe handling of <32-frame videos)
    task_b_data = json.load(open(OUT_DIR / "task_b_baseline_results.json"))
    task_b_paths = {r["path"]: r for r in task_b_data["sample_video_predictions"] if "error" not in r}
    rec_by_vidid = {r["video_id"]: r for r in vid_B if r["is_unique_eval"]}
    synth_v3_recs = [r for r in vid_A if r["source_domain"] == "synth_v3"]
    synth_all_recs = [r for r in vid_B if r["source_domain"] in ("synth_v3", "synth_v4_dup")]
    real_viffd_recs = [r for r in vid_A if r["source_domain"] == "real_viffd"]

    g0_2_and_6 = {"task_b_157": {}, "synth_v3_1000": {}, "synth_v3_v4_1200": {}, "cv_clean_viffd_far": {}, "cv_clean_synth_orig_far": {}}
    for m in ["rf_A", "rf_B", "cnn_A_sqrt"]:
        for min_c in [1, 3]:
            tag = f"{m}__raw" if min_c == 1 else f"{m}__consec3"
            tb_ok, tb_n = 0, 0
            for p, row in task_b_paths.items():
                rec = rec_by_vidid[p]
                iid = rec["instance_id"]
                if iid not in vid_win_preds[m]:
                    vp = "original"
                else:
                    vp = video_pred_from_windows(vid_win_preds[m][iid], min_consec=min_c)
                tb_n += 1
                if vp == row["gt_label"]:
                    tb_ok += 1
            g0_2_and_6["task_b_157"][tag] = round(tb_ok / tb_n * 100.0, 2)

            target_synth = synth_all_recs if m == "rf_B" else synth_v3_recs
            s_ok, s_orig_fa, s_orig_n = 0, 0, 0
            for rec in target_synth:
                iid = rec["instance_id"]
                vp = video_pred_from_windows(vid_win_preds[m][iid], min_consec=min_c) if iid in vid_win_preds[m] else "original"
                if vp == rec["true_class"]: s_ok += 1
                if rec["true_class"] == "original":
                    s_orig_n += 1
                    if vp != "original": s_orig_fa += 1
            dest = "synth_v3_v4_1200" if m == "rf_B" else "synth_v3_1000"
            g0_2_and_6[dest][tag] = round(s_ok / len(target_synth) * 100.0, 2)
            g0_2_and_6["cv_clean_synth_orig_far"][tag] = round(s_orig_fa / s_orig_n * 100.0, 2)

            v_fa = sum(1 for rec in real_viffd_recs if (video_pred_from_windows(vid_win_preds[m][rec["instance_id"]], min_consec=min_c) if rec["instance_id"] in vid_win_preds[m] else "original") != "original")
            g0_2_and_6["cv_clean_viffd_far"][tag] = round(v_fa / len(real_viffd_recs) * 100.0, 2)

    g0_2_and_6["task_b_157"]["final_real"] = task_b_data["final_real"]["overall"]["accuracy"]
    g0_2_and_6["task_b_157"]["final_v3"] = task_b_data["final_v3"]["overall"]["accuracy"]
    g0_2_and_6["task_b_157"]["always_original"] = 0.0
    g0_2_and_6["synth_v3_1000"]["final_real"] = round(sum(1 for r in synth_v3_recs if base_vid_real.get(r["instance_id"], "original") == r["true_class"]) / len(synth_v3_recs) * 100.0, 2)
    g0_2_and_6["synth_v3_1000"]["final_v3"] = round(sum(1 for r in synth_v3_recs if base_vid_v3.get(r["instance_id"], "original") == r["true_class"]) / len(synth_v3_recs) * 100.0, 2)
    g0_2_and_6["synth_v3_1000"]["always_original"] = round(sum(1 for r in synth_v3_recs if r["true_class"] == "original") / len(synth_v3_recs) * 100.0, 2)
    g0_2_and_6["synth_v3_v4_1200"]["always_original"] = round(sum(1 for r in synth_all_recs if r["true_class"] == "original") / len(synth_all_recs) * 100.0, 2)

    # G0.5 Localisation (Edge hit, Midpoint hit, Highest-prob window centre hit)
    g0_5 = {}
    for m in ["rf_A", "rf_B", "cnn_A_sqrt"]:
        recs = vid_B if m == "rf_B" else vid_A
        edited = [r for r in recs if r["is_unique_eval"] and r["true_class"] != "original" and r["instance_id"] in vid_win_preds[m]]
        edge_h, mid_h, peak_h = 0, 0, 0
        for rec in edited:
            iid, fps, t_cls, gt_j = rec["instance_id"], rec["fps"], rec["true_class"], rec["gt_juncs_s"]
            preds, probs = vid_win_preds[m][iid], vid_win_probs[m][iid]
            spans = [sp for sp in merge_consecutive_windows_to_spans(preds, fps) if sp["class"] == t_cls]
            if any(abs(sp["start_s"] - gj) <= 0.30 or abs(sp["end_s"] - gj) <= 0.30 for sp in spans for gj in gt_j):
                edge_h += 1
            if any(abs(sp["mid_s"] - gj) <= 0.30 for sp in spans for gj in gt_j):
                mid_h += 1
            best_k = int(np.argmax(np.max(probs[:, 1:], axis=1)))
            peak_center_s = ((best_k * STRIDE) + (T - 1) / 2.0) / fps
            if any(abs(peak_center_s - gj) <= 0.30 for gj in gt_j):
                peak_h += 1
        g0_5[m] = {
            "n_edited_videos": len(edited),
            "junction_edge_hit_pct": round(edge_h / len(edited) * 100.0, 2),
            "midpoint_hit_pct": round(mid_h / len(edited) * 100.0, 2),
            "highest_prob_window_center_hit_pct": round(peak_h / len(edited) * 100.0, 2)
        }

    # G0.3, G0.4, G0.6 on Test-Only Sets (all 5 final models + baselines)
    TEST_CACHE = OUT_DIR / "features_cache" / "test_sets"
    df_test_prev = pd.read_csv(REPORT_DIR / "test_only_per_video_predictions.csv")
    rf_A_fin = joblib.load(MODELS_OUT / "rf_variant_a.joblib")
    rf_B_fin = joblib.load(MODELS_OUT / "rf_variant_b.joblib")
    rf_ns_fin = joblib.load(MODELS_OUT / "rf_variant_a_noself.joblib")
    cnn_meta_inv = json.load(open(MODELS_OUT / "cnn_variant_a_meta.json"))
    cnn_inv_fin = TempCNN1D(in_ch=27, num_classes=len(CLASSES))
    cnn_inv_fin.load_state_dict(torch.load(MODELS_OUT / "cnn_variant_a.pt", map_location="cpu"))
    cnn_inv_fin.eval()
    cmean_inv = np.array(cnn_meta_inv["mean"], dtype=np.float32)
    cstd_inv = np.array(cnn_meta_inv["std"], dtype=np.float32)

    enriched = []
    for _, r in df_test_prev.iterrows():
        grp, fname, mode = r["group"], r["filename"], r["mode"]
        stem = Path(fname).stem
        if grp.startswith("partner_edits"): prefix = f"partner_edit_{stem}"
        elif grp == "partner_originals": prefix = f"partner_orig_{stem}"
        elif grp == "viffd_test_duplication": prefix = f"viffd_test_dup_{stem}"
        elif grp == "viffd_test_clean": prefix = f"viffd_test_clean_{stem}"
        else: prefix = f"viffd_test_leaked_{stem}"

        feats = np.load(str(TEST_CACHE / f"{prefix}_{mode}.npy")).astype(np.float32)
        N_trans = len(feats)
        wins_seq = [feats[k * STRIDE : k * STRIDE + N_PAIRS] for k in range((N_trans - N_PAIRS) // STRIDE + 1)]
        row_d = dict(r)
        if wins_seq:
            Xw_seq = np.array(wins_seq, dtype=np.float32)
            Xw_flat = Xw_seq.reshape(-1, 837)
            Xw_ns = Xw_seq[:, :, :24].reshape(-1, 744)
            m_preds = {
                "rf_A": np.argmax(rf_A_fin.predict_proba(Xw_flat), axis=1),
                "rf_B": np.argmax(rf_B_fin.predict_proba(Xw_flat), axis=1),
                "rf_Anoself": np.argmax(rf_ns_fin.predict_proba(Xw_ns), axis=1),
                "cnn_A": np.argmax(predict_cnn_probs(cnn_inv_fin, Xw_seq, cmean_inv, cstd_inv), axis=1),
                "cnn_A_sqrt": np.argmax(predict_cnn_probs(final_cnn_sq, Xw_seq, f_msq, f_ssq), axis=1),
            }
            for mn, pr in m_preds.items():
                row_d[f"{mn}_pred"] = video_pred_from_windows(pr, min_consec=1)
                row_d[f"{mn}_consec3_pred"] = video_pred_from_windows(pr, min_consec=3)
        enriched.append(row_d)

    df_test_full = pd.DataFrame(enriched)
    df_test_full.to_csv(REPORT_DIR / "test_only_per_video_predictions_g0.csv", index=False)

    # G0.3 Partner real edits with 95% Wilson CIs
    partner_edit_summary = {}
    for (grp, mode), sub in df_test_full[df_test_full["group"].str.startswith("partner_edits")].groupby(["group", "mode"]):
        key = f"{grp}__{mode}"
        t_lbl = sub["true_label"].iloc[0]
        partner_edit_summary[key] = {"n": int(len(sub)), "true_label": t_lbl, "models": {}}
        for col in ["rf_A_pred", "rf_A_consec3_pred", "rf_B_pred", "rf_B_consec3_pred", "rf_Anoself_pred", "rf_Anoself_consec3_pred",
                    "cnn_A_pred", "cnn_A_consec3_pred", "cnn_A_sqrt_pred", "cnn_A_sqrt_consec3_pred", "final_real_pred", "final_v3_pred"]:
            pc = dict(Counter(sub[col]))
            if t_lbl == "reversed_oos":
                partner_edit_summary[key]["models"][col] = {"preds": pc}
            else:
                kc = int(np.sum(sub[col] == t_lbl))
                acc, lo, hi = wilson_ci(kc, len(sub))
                partner_edit_summary[key]["models"][col] = {"correct": kc, "n": int(len(sub)), "acc_pct": acc, "wilson_95ci": [lo, hi], "preds": pc}

    # G0.4 Clip-length hypothesis on partner originals & VIFFD clean test
    clean_test_df = df_test_full[df_test_full["group"].isin(["partner_originals", "viffd_test_clean"])].copy()
    clean_len_analysis = {}
    for mcol in ["rf_A_pred", "rf_A_consec3_pred", "cnn_A_pred", "cnn_A_consec3_pred", "cnn_A_sqrt_pred", "cnn_A_sqrt_consec3_pred", "rf_Anoself_pred", "rf_B_pred", "rf_B_consec3_pred"]:
        fa_m = (clean_test_df[mcol] != "original")
        fd_m = (clean_test_df[mcol] == "frame_drop")
        sh_m = (clean_test_df["n_frames"] < 150)
        lg_m = (clean_test_df["n_frames"] >= 150)
        clean_len_analysis[mcol] = {
            "overall_far_pct": round(float(fa_m.mean() * 100.0), 2),
            "short_lt150_n": int(sh_m.sum()),
            "short_lt150_far_pct": round(float(fa_m[sh_m].mean() * 100.0), 2),
            "short_lt150_framedrop_pct": round(float(fd_m[sh_m].mean() * 100.0), 2),
            "long_ge150_n": int(lg_m.sum()),
            "long_ge150_far_pct": round(float(fa_m[lg_m].mean() * 100.0), 2),
            "long_ge150_framedrop_pct": round(float(fd_m[lg_m].mean() * 100.0), 2),
        }

    # G0.7 Comparison: CNN A (inv) vs CNN A (sqrt)
    g0_7_cnn = {}
    viffd_orig = real_mask_A & (df_A["orig_dataset"].values == "VIFFD") & (y_A == 0)
    csvted_orig = real_mask_A & (df_A["orig_dataset"].values == "CSVTED") & (y_A == 0)
    synth_orig_v = synth_mask_A & (df_A["orig_dataset"].values == "VIFFD") & (y_A == 0)
    synth_orig_c = synth_mask_A & (df_A["orig_dataset"].values == "CSVTED") & (y_A == 0)

    g0_7_cnn["cnn_A_inv"] = {
        "overall_pooled_6class_macro_f1": f2_prev["models"]["cnn_variant_a"]["window_metrics"]["pooled"]["macro_f1"],
        "real_4class_macro_f1": g0_1["real_windows"]["cnn_A"]["macro_f1_present"],
        "synth_5class_macro_f1": g0_1["synth_windows"]["cnn_A"]["macro_f1_present"],
        "far_viffd_all_clean_pct": f2_prev["models"]["cnn_variant_a"]["window_metrics"]["clean_far"]["by_source_all_clean"]["VIFFD"]["far_pct"],
        "far_csvted_all_clean_pct": f2_prev["models"]["cnn_variant_a"]["window_metrics"]["clean_far"]["by_source_all_clean"]["CSVTED"]["far_pct"],
    }
    g0_7_cnn["cnn_A_sqrt"] = {
        "overall_pooled_6class_macro_f1": compute_subset_metrics(y_A[u_A], oof_cnn_sq[u_A], CLASSES)["macro_f1_present"],
        "real_4class_macro_f1": g0_1["real_windows"]["cnn_A_sqrt"]["macro_f1_present"],
        "synth_5class_macro_f1": g0_1["synth_windows"]["cnn_A_sqrt"]["macro_f1_present"],
        "far_viffd_all_clean_pct": round(float(np.mean(oof_cnn_sq[u_A & (df_A["orig_dataset"].values == "VIFFD") & (y_A == 0)] != 0) * 100.0), 2),
        "far_csvted_all_clean_pct": round(float(np.mean(oof_cnn_sq[u_A & (df_A["orig_dataset"].values == "CSVTED") & (y_A == 0)] != 0) * 100.0), 2),
        "far_viffd_real_clean_pct": round(float(np.mean(oof_cnn_sq[viffd_orig] != 0) * 100.0), 2),
        "far_csvted_real_clean_pct": round(float(np.mean(oof_cnn_sq[csvted_orig] != 0) * 100.0), 2),
    }

    out_json = {
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
        "cnn_sqrt_epochs": cnn_sqrt_epochs,
        "g0_1_window_metrics": g0_1,
        "g0_2_and_6_video_metrics": g0_2_and_6,
        "g0_3_partner_edits": partner_edit_summary,
        "g0_4_clip_length_hypothesis": clean_len_analysis,
        "g0_5_localisation": g0_5,
        "g0_7_cnn_comparison": g0_7_cnn,
    }
    with open(REPORT_DIR / "g0_full_results.json", "w") as f:
        json.dump(out_json, f, indent=2)

    log_msg(f"=== G0 FAST FINISH COMPLETE IN {out_json['elapsed_minutes']:.2f} MIN ===")
    print("G0.7 CNN:", json.dumps(g0_7_cnn, indent=2))
    print("G0.5 Loc:", json.dumps(g0_5, indent=2))
    print("G0.2&6 Vid:", json.dumps(g0_2_and_6, indent=2))

if __name__ == "__main__":
    main()
