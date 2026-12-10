import sys
import os
import csv
import json
import subprocess
from pathlib import Path
from collections import Counter

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

torch.set_num_threads(4)

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))
sys.path.insert(0, str(AI_SERVICE / "training_csvted"))

from pipeline.events_v3 import extract_events_v3
from pipeline.features_v2 import FEATURE_NAMES_V2
from f2_data import CLASSES, CLASS_TO_IDX, N_PAIRS, STRIDE, T
from f2_eval_utils import merge_consecutive_windows_to_spans
from run_f2_training import TempCNN1D, predict_cnn_probs

OUT_DIR = AI_SERVICE / "training_csvted"
MODELS_OUT = AI_SERVICE / "models" / "v5_csvted"
REPORT_DIR = MODELS_OUT / "report"
TEST_CACHE = OUT_DIR / "features_cache" / "test_sets"

PARTNER_EDITS = Path("/Users/tahasmacbook/fyp_data/real_edits_test")
PARTNER_ORIG = Path("/Users/tahasmacbook/fyp_data/test_source_material")
VIFFD_TEST = Path("/Users/tahasmacbook/fyp_data/external/VIFFD/Testing Data")

def build_stacked_features(mat: np.ndarray, w: int = 15) -> np.ndarray:
    n, d = mat.shape
    padded = np.pad(mat, ((w, w), (0, 0)), mode="edge")
    windows = sliding_window_view(padded, (2 * w + 1, d))[:, 0, :, :]
    return windows.reshape(n, (2 * w + 1) * d).astype(np.float32)

def decode_frames_for_baseline(vpath: Path, crf23=False):
    cap = cv2.VideoCapture(str(vpath))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, raw = cap.read()
        if not ok or raw is None:
            break
        h, w = raw.shape[:2]
        scale = 320.0 / max(h, w)
        nw = int(round(w * scale / 2) * 2)
        nh = int(round(h * scale / 2) * 2)
        frames.append(cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA))
    cap.release()
    if not crf23 or len(frames) < 2:
        return frames, fps
    tmp_p = TEST_CACHE / f"tmp_base_{vpath.stem}.mp4"
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", str(tmp_p)
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    rcap = cv2.VideoCapture(str(tmp_p))
    rframes = []
    while True:
        ok, rf = rcap.read()
        if not ok or rf is None:
            break
        rframes.append(rf)
    rcap.release()
    if tmp_p.exists():
        tmp_p.unlink()
    return rframes, fps

def summarize_baseline_events(events, gt_junc_s=None):
    if not events:
        return "original", 0.0, False
    sorted_ev = sorted(events, key=lambda x: x.get("confidence", 0.0), reverse=True)
    junc_hit = False
    if gt_junc_s is not None:
        for ev in events:
            if abs(ev.get("start_time", -99) - gt_junc_s) <= 0.30 or abs(ev.get("end_time", -99) - gt_junc_s) <= 0.30:
                junc_hit = True
    return sorted_ev[0].get("edit_type", "unknown"), round(float(sorted_ev[0].get("confidence", 0.0)), 4), junc_hit

def summarize_v5_video_preds(win_preds, win_probs, fps, gt_junc_s=None):
    orig_idx = CLASS_TO_IDX["original"]
    non_orig = [CLASSES[c] for c in win_preds if c != orig_idx]
    if not non_orig:
        max_non_orig_p = float(np.max(win_probs[:, 1:])) if len(win_probs) > 0 else 0.0
        return "original", round(max_non_orig_p, 4), [], False, False
    cnt = Counter(non_orig)
    pred_cls = cnt.most_common(1)[0][0]
    spans = merge_consecutive_windows_to_spans(win_preds, fps)
    max_p = float(np.max(win_probs[:, CLASS_TO_IDX[pred_cls]]))
    edge_hit = False
    mid_hit = False
    if gt_junc_s is not None:
        for sp in spans:
            if abs(sp["start_s"] - gt_junc_s) <= 0.30 or abs(sp["end_s"] - gt_junc_s) <= 0.30:
                edge_hit = True
            if abs(sp["mid_s"] - gt_junc_s) <= 0.30 or (sp["start_s"] <= gt_junc_s <= sp["end_s"]):
                mid_hit = True
    return pred_cls, round(max_p, 4), spans, edge_hit, mid_hit

def render_source_cm_pngs():
    for prefix in ["rf_variant_a", "rf_variant_b", "rf_variant_a_noself", "cnn_variant_a"]:
        for src in ["csvted", "viffd"]:
            csv_p = REPORT_DIR / f"{prefix}_{src}_confusion_matrix.csv"
            if not csv_p.exists():
                continue
            df_cm = pd.read_csv(csv_p, index_col=0)
            cm = df_cm.values
            cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            fig, ax = plt.subplots(figsize=(7.5, 6))
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_xticks(range(len(df_cm.columns)))
            ax.set_yticks(range(len(df_cm.index)))
            ax.set_xticklabels(df_cm.columns, rotation=35, ha="right")
            ax.set_yticklabels(df_cm.index)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"{prefix} ({src.upper()}-source) Confusion Matrix")
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    col = "white" if cm_norm[i, j] > 0.5 else "black"
                    ax.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]*100:.1f}%)", ha="center", va="center", color=col, fontsize=8)
            plt.tight_layout()
            fig.savefig(REPORT_DIR / f"{prefix}_{src}_confusion_matrix.png", dpi=140)
            plt.close(fig)

def inspect_failure_examples(df_test, rf_A, rf_B):
    """
    Inspects concrete failing example videos on test-only sets and CV comparison
    to verify hypotheses about why errors occur.
    """
    examples = []
    # Check missed partner deletions, false-positive VIFFD clean, and missed VIFFD test duplications
    for grp, mode_check, target in [
        ("partner_edits_deletion", "crf23", "deletion"),
        ("viffd_test_duplication", "crf23", "duplication"),
        ("viffd_test_clean", "crf23", "original"),
        ("partner_originals", "crf23", "original")
    ]:
        sub = df_test[(df_test["group"] == grp) & (df_test["mode"] == mode_check)]
        wrong = sub[sub["rf_A_pred"] != target]
        sample_rows = wrong.head(2) if len(wrong) > 0 else sub.head(1)
        for _, row in sample_rows.iterrows():
            stem_prefix = {
                "partner_edits_deletion": "partner_edit_",
                "viffd_test_duplication": "viffd_test_dup_",
                "viffd_test_clean": "viffd_test_clean_",
                "partner_originals": "partner_orig_"
            }[grp]
            fname_stem = Path(row["filename"]).stem
            feats = np.load(str(TEST_CACHE / f"{stem_prefix}{fname_stem}_{mode_check}.npy"))
            mad_vals = feats[:, FEATURE_NAMES_V2.index("pixel_mad")]
            rob_mad = feats[:, FEATURE_NAMES_V2.index("rob_mad")]
            self_lag_run = feats[:, FEATURE_NAMES_V2.index("self_lag_run")]
            self_min_dist = feats[:, FEATURE_NAMES_V2.index("self_min_dist")]

            # Predict per window with RF A & B
            wins = []
            k = 0
            while (k * STRIDE + N_PAIRS) <= len(feats):
                wins.append(feats[k * STRIDE : k * STRIDE + N_PAIRS].reshape(-1))
                k += 1
            Xw = np.array(wins, dtype=np.float32) if wins else np.zeros((0, 837), dtype=np.float32)
            pA = rf_A.predict_proba(Xw) if len(Xw) > 0 else np.zeros((0, 6))
            pB = rf_B.predict_proba(Xw) if len(Xw) > 0 else np.zeros((0, 6))

            examples.append({
                "group": grp,
                "filename": row["filename"],
                "mode": mode_check,
                "true_label": target,
                "rf_A_pred": row["rf_A_pred"],
                "rf_B_pred": row["rf_B_pred"],
                "final_real_pred": row["final_real_pred"],
                "final_v3_pred": row["final_v3_pred"],
                "n_frames": int(row["n_frames"]),
                "max_pixel_mad": round(float(np.max(mad_vals)), 3),
                "median_pixel_mad": round(float(np.median(mad_vals)), 3),
                "max_rob_mad": round(float(np.max(rob_mad)), 3),
                "max_self_lag_run": round(float(np.max(self_lag_run)), 2),
                "min_self_min_dist": round(float(np.min(self_min_dist)), 2),
                "rf_A_max_class_probs": {CLASSES[i]: round(float(np.max(pA[:, i])), 3) for i in range(len(CLASSES))} if len(pA) > 0 else {},
                "rf_B_max_class_probs": {CLASSES[i]: round(float(np.max(pB[:, i])), 3) for i in range(len(CLASSES))} if len(pB) > 0 else {},
            })
    return examples

def main():
    print("Loading final all-folds models from models/v5_csvted/...")
    rf_A = joblib.load(MODELS_OUT / "rf_variant_a.joblib")
    rf_B = joblib.load(MODELS_OUT / "rf_variant_b.joblib")
    rf_Anoself = joblib.load(MODELS_OUT / "rf_variant_a_noself.joblib")

    cnn_meta = json.load(open(MODELS_OUT / "cnn_variant_a_meta.json"))
    cnn_mean = np.array(cnn_meta["mean"], dtype=np.float32)
    cnn_std = np.array(cnn_meta["std"], dtype=np.float32)
    cnn_A = TempCNN1D(in_ch=27, num_classes=len(CLASSES))
    cnn_A.load_state_dict(torch.load(MODELS_OUT / "cnn_variant_a.pt", map_location="cpu"))
    cnn_A.eval()

    cut_real = joblib.load(AI_SERVICE / "models/final_real/cut_detector.joblib")
    fd_real = joblib.load(AI_SERVICE / "models/final_real/framedrop_detector.joblib")
    thresh_real = json.load(open(AI_SERVICE / "models/final_real/thresholds.json"))

    cut_v3 = joblib.load(AI_SERVICE / "models/final_v3/cut_detector.joblib")
    fd_v3 = joblib.load(AI_SERVICE / "models/final_v3/framedrop_detector.joblib")
    thresh_v3 = json.load(open(AI_SERVICE / "models/final_v3/thresholds.json"))

    gt_partner = {}
    gt_csv = Path("/Users/tahasmacbook/fyp_data/labels/real_edits_ground_truth.csv")
    if gt_csv.exists():
        for r in csv.DictReader(open(gt_csv)):
            gt_partner[r["filename"]] = r

    test_catalog = []
    if PARTNER_EDITS.exists():
        for f in sorted(os.listdir(PARTNER_EDITS)):
            if not f.lower().endswith(".mp4"):
                continue
            gt_row = gt_partner.get(f, {})
            raw_gt = gt_row.get("edit_type", "unknown")
            expected = "deletion" if raw_gt == "deletion" else ("original" if raw_gt == "dimmed" else "reversed_oos")
            junc_s = float(gt_row["edit_start_s"]) if raw_gt == "deletion" and gt_row.get("edit_start_s") else None
            test_catalog.append({
                "group": f"partner_edits_{raw_gt}",
                "cache_stem": f"partner_edit_{Path(f).stem}",
                "filename": f,
                "vpath": PARTNER_EDITS / f,
                "true_label": expected,
                "gt_junc_s": junc_s
            })

    if PARTNER_ORIG.exists():
        for f in sorted(os.listdir(PARTNER_ORIG)):
            if f.lower().endswith(".mp4"):
                test_catalog.append({
                    "group": "partner_originals",
                    "cache_stem": f"partner_orig_{Path(f).stem}",
                    "filename": f,
                    "vpath": PARTNER_ORIG / f,
                    "true_label": "original",
                    "gt_junc_s": None
                })

    if VIFFD_TEST.exists():
        for f in sorted(os.listdir(VIFFD_TEST)):
            if f.startswith("."):
                continue
            fl = f.lower()
            if fl.startswith("copy"):
                grp, prefix, lbl = "viffd_test_duplication", "viffd_test_dup", "duplication"
            elif fl.startswith("canon") or fl.startswith("cannon"):
                grp, prefix, lbl = "viffd_test_clean", "viffd_test_clean", "original"
            else:
                grp, prefix, lbl = "viffd_test_leaked_pair", "viffd_test_leaked", "original_leaked_pair"
            test_catalog.append({
                "group": grp,
                "cache_stem": f"{prefix}_{Path(f).stem}",
                "filename": f,
                "vpath": VIFFD_TEST / f,
                "true_label": lbl,
                "gt_junc_s": None
            })

    per_video_rows = []
    for item in test_catalog:
        for mode in ["raw", "crf23"]:
            npy_p = TEST_CACHE / f"{item['cache_stem']}_{mode}.npy"
            if not npy_p.exists():
                continue
            feats = np.load(str(npy_p)).astype(np.float32)
            frames, fps = decode_frames_for_baseline(item["vpath"], crf23=(mode == "crf23"))

            N_trans = len(feats)
            wins_seq = []
            k = 0
            while (k * STRIDE + N_PAIRS) <= N_trans:
                wins_seq.append(feats[k * STRIDE : k * STRIDE + N_PAIRS])
                k += 1

            gj = item["gt_junc_s"]
            if wins_seq:
                Xw_seq = np.array(wins_seq, dtype=np.float32)
                Xw_flat = Xw_seq.reshape(-1, 837)
                Xw_noself = Xw_seq[:, :, :24].reshape(-1, 744)

                pA = rf_A.predict_proba(Xw_flat)
                predA, confA, _, ehA, mhA = summarize_v5_video_preds(np.argmax(pA, axis=1), pA, fps, gj)

                pB = rf_B.predict_proba(Xw_flat)
                predB, confB, _, ehB, mhB = summarize_v5_video_preds(np.argmax(pB, axis=1), pB, fps, gj)

                pNS = rf_Anoself.predict_proba(Xw_noself)
                predNS, confNS, _, ehNS, mhNS = summarize_v5_video_preds(np.argmax(pNS, axis=1), pNS, fps, gj)

                pCNN = predict_cnn_probs(cnn_A, Xw_seq, cnn_mean, cnn_std)
                predCNN, confCNN, _, ehCNN, mhCNN = summarize_v5_video_preds(np.argmax(pCNN, axis=1), pCNN, fps, gj)
            else:
                predA = predB = predNS = predCNN = "too_short"
                confA = confB = confNS = confCNN = 0.0
                ehA = ehB = ehNS = ehCNN = False
                mhA = mhB = mhNS = mhCNN = False

            X_stack = build_stacked_features(feats, w=15)
            ev_real = extract_events_v3(
                cut_real.predict_proba(X_stack)[:, 1], fd_real.predict_proba(X_stack)[:, 1],
                feats, thresh_real.get("thresh_cut", 0.35), thresh_real.get("thresh_fd", 0.20),
                fps=fps, frames=frames
            )
            ev_v3 = extract_events_v3(
                cut_v3.predict_proba(X_stack)[:, 1], fd_v3.predict_proba(X_stack)[:, 1],
                feats, thresh_v3.get("thresh_cut", 0.35), thresh_v3.get("thresh_fd", 0.20),
                fps=fps, frames=frames
            )
            pred_real_b, conf_real_b, jh_real_b = summarize_baseline_events(ev_real, gj)
            pred_v3_b, conf_v3_b, jh_v3_b = summarize_baseline_events(ev_v3, gj)

            per_video_rows.append({
                "group": item["group"],
                "filename": item["filename"],
                "mode": mode,
                "fps": round(float(fps), 2),
                "n_frames": len(frames),
                "n_windows": len(wins_seq),
                "true_label": item["true_label"],
                "gt_junc_s": gj,
                "rf_A_pred": predA, "rf_A_conf": confA, "rf_A_junc_edge": int(ehA), "rf_A_junc_mid": int(mhA),
                "rf_B_pred": predB, "rf_B_conf": confB, "rf_B_junc_edge": int(ehB), "rf_B_junc_mid": int(mhB),
                "rf_Anoself_pred": predNS, "rf_Anoself_conf": confNS, "rf_Anoself_junc_edge": int(ehNS),
                "cnn_A_pred": predCNN, "cnn_A_conf": confCNN, "cnn_A_junc_edge": int(ehCNN), "cnn_A_junc_mid": int(mhCNN),
                "final_real_pred": pred_real_b, "final_real_conf": conf_real_b, "final_real_junc": int(jh_real_b),
                "final_v3_pred": pred_v3_b, "final_v3_conf": conf_v3_b, "final_v3_junc": int(jh_v3_b),
            })

    df_test = pd.DataFrame(per_video_rows)
    df_test.to_csv(REPORT_DIR / "test_only_per_video_predictions.csv", index=False)

    agg = {}
    for (grp, mode), sub in df_test.groupby(["group", "mode"]):
        key = f"{grp}__{mode}"
        row_acc = {"n": int(len(sub)), "true_label": sub["true_label"].iloc[0]}
        for mcol in ["rf_A_pred", "rf_B_pred", "rf_Anoself_pred", "cnn_A_pred", "final_real_pred", "final_v3_pred"]:
            if sub["true_label"].iloc[0] == "reversed_oos":
                row_acc[mcol] = dict(Counter(sub[mcol]))
            else:
                tgt = "original" if "leaked" in sub["true_label"].iloc[0] else sub["true_label"].iloc[0]
                row_acc[mcol + "_acc_pct"] = round(float((sub[mcol] == tgt).mean() * 100.0), 2)
                row_acc[mcol + "_preds"] = dict(Counter(sub[mcol]))
        agg[key] = row_acc

    with open(REPORT_DIR / "test_only_summary.json", "w") as f:
        json.dump(agg, f, indent=2)

    render_source_cm_pngs()
    failure_examples = inspect_failure_examples(df_test, rf_A, rf_B)
    with open(REPORT_DIR / "failure_examples_verified.json", "w") as f:
        json.dump(failure_examples, f, indent=2)

    print("Test-only evaluation, per-source CM PNGs, and failure analysis complete!")
    print(json.dumps(agg, indent=2))

if __name__ == "__main__":
    main()
