import json
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    roc_auc_score, roc_curve
)
from sklearn.preprocessing import label_binarize

from f2_data import CLASSES, CLASS_TO_IDX, N_PAIRS, STRIDE, T

def compute_window_metrics(y_true, y_pred, y_proba):
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), average="macro", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))

    # One-vs-rest ROC AUC
    aucs = {}
    y_bin = label_binarize(y_true, classes=list(range(len(CLASSES))))
    valid_aucs = []
    for i, cname in enumerate(CLASSES):
        if np.sum(y_bin[:, i]) > 0 and np.sum(y_bin[:, i]) < len(y_true):
            auc_val = float(roc_auc_score(y_bin[:, i], y_proba[:, i]))
            aucs[cname] = round(auc_val, 4)
            valid_aucs.append(auc_val)
        else:
            aucs[cname] = None
    macro_auc = float(np.mean(valid_aucs)) if valid_aucs else 0.0

    per_class = {}
    for i, cname in enumerate(CLASSES):
        per_class[cname] = {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
            "roc_auc": aucs[cname]
        }

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "macro_auc": round(macro_auc, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist()
    }

def compute_oof_summary(meta_df: pd.DataFrame, oof_preds: np.ndarray, oof_proba: np.ndarray, eval_mask: np.ndarray):
    """
    Computes fold-by-fold mean +/- std and pooled metrics across:
      - Overall unique evaluation windows
      - Real vs Synthetic subsets
      - Per-CRF subsets (18, 23, 28)
      - Clean False-Alarm Rates per CRF & source dataset
    """
    sub_df = meta_df[eval_mask].reset_index(drop=True)
    y_true = sub_df["label_idx"].values
    y_pred = oof_preds[eval_mask]
    y_proba = oof_proba[eval_mask]

    pooled = compute_window_metrics(y_true, y_pred, y_proba)

    fold_metrics = []
    for f in sorted(sub_df["fold"].unique()):
        m = (sub_df["fold"].values == f)
        fold_metrics.append(compute_window_metrics(y_true[m], y_pred[m], y_proba[m]))

    mean_std = {}
    for k in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc"]:
        vals = [fm[k] for fm in fold_metrics]
        mean_std[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    per_class_mean_std = {}
    for c in CLASSES:
        per_class_mean_std[c] = {}
        for metric_k in ["precision", "recall", "f1"]:
            vals = [fm["per_class"][c][metric_k] for fm in fold_metrics]
            per_class_mean_std[c][metric_k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4)
            }

    # Subsets: Real only vs Synthetic only (using unique_eval mask)
    real_m = sub_df["is_real"].values == True
    synth_m = sub_df["is_real"].values == False
    real_pooled = compute_window_metrics(y_true[real_m], y_pred[real_m], y_proba[real_m]) if np.any(real_m) else None
    synth_pooled = compute_window_metrics(y_true[synth_m], y_pred[synth_m], y_proba[synth_m]) if np.any(synth_m) else None

    # Per-CRF breakdown: NOTE on ALL instances (including all 3 insertion CRF copies for that CRF)
    crf_metrics = {}
    for crf_val in [18, 23, 28]:
        cmask = (meta_df["crf"].values == crf_val)
        if np.any(cmask):
            crf_metrics[f"crf_{crf_val}"] = compute_window_metrics(
                meta_df["label_idx"].values[cmask],
                oof_preds[cmask],
                oof_proba[cmask]
            )

    # Clean Window False-Alarm Rates (FAR = P(pred != original | true == original))
    orig_idx = CLASS_TO_IDX["original"]
    clean_far = {}
    unique_orig_mask = eval_mask & (meta_df["label_idx"].values == orig_idx)

    def calc_far(mask):
        n = int(np.sum(mask))
        if n == 0:
            return {"n": 0, "fa": 0, "far_pct": None}
        fa = int(np.sum(oof_preds[mask] != orig_idx))
        return {"n": n, "fa": fa, "far_pct": round(fa / n * 100.0, 2)}

    # By clean_group x CRF
    for grp in ["viffd_clean", "synth_original", "real_csvted_clean", "synth_edit_clean"]:
        clean_far[grp] = {"overall": calc_far(unique_orig_mask & (meta_df["clean_group"].values == grp))}
        for crf_val in [18, 23, 28]:
            clean_far[grp][f"crf_{crf_val}"] = calc_far(
                unique_orig_mask & (meta_df["clean_group"].values == grp) & (meta_df["crf"].values == crf_val)
            )

    # By source dataset (VIFFD vs CSVTED) on all clean original windows & synthetic originals separately
    clean_far["by_source_all_clean"] = {
        "VIFFD": calc_far(unique_orig_mask & (meta_df["orig_dataset"].values == "VIFFD")),
        "CSVTED": calc_far(unique_orig_mask & (meta_df["orig_dataset"].values == "CSVTED")),
    }
    for crf_val in [18, 23, 28]:
        clean_far["by_source_all_clean"][f"VIFFD_crf_{crf_val}"] = calc_far(
            unique_orig_mask & (meta_df["orig_dataset"].values == "VIFFD") & (meta_df["crf"].values == crf_val)
        )
        clean_far["by_source_all_clean"][f"CSVTED_crf_{crf_val}"] = calc_far(
            unique_orig_mask & (meta_df["orig_dataset"].values == "CSVTED") & (meta_df["crf"].values == crf_val)
        )

    clean_far["by_source_synth_original"] = {
        "VIFFD": calc_far(unique_orig_mask & (meta_df["clean_group"].values == "synth_original") & (meta_df["orig_dataset"].values == "VIFFD")),
        "CSVTED": calc_far(unique_orig_mask & (meta_df["clean_group"].values == "synth_original") & (meta_df["orig_dataset"].values == "CSVTED")),
    }

    # Counts of scenes & unique videos per test fold per class, flagging < 5 videos
    fold_video_scene_counts = {}
    low_count_flags = []
    for f in sorted(sub_df["fold"].unique()):
        fdf = sub_df[sub_df["fold"] == f]
        fold_video_scene_counts[f"fold_{f}"] = {}
        for cname in CLASSES:
            cdf = fdf[fdf["label_str"] == cname]
            n_vid = int(cdf["video_id"].nunique())
            n_sc = int(cdf["scene"].nunique())
            n_win = int(len(cdf))
            flagged = bool(0 < n_vid < 5)
            if flagged:
                low_count_flags.append({"fold": int(f), "class": cname, "videos": n_vid, "scenes": n_sc, "windows": n_win})
            fold_video_scene_counts[f"fold_{f}"][cname] = {
                "windows": n_win,
                "videos": n_vid,
                "scenes": n_sc,
                "lt5_videos_flag": flagged
            }

    # Change 4: Per-source breakdown (CSVTED vs VIFFD confusion matrices & per-class metrics)
    per_source_breakdown = {}
    for src_name in ["CSVTED", "VIFFD"]:
        sm = (sub_df["orig_dataset"].values == src_name)
        if np.any(sm):
            per_source_breakdown[src_name] = compute_window_metrics(y_true[sm], y_pred[sm], y_proba[sm])

    return {
        "pooled": pooled,
        "fold_mean_std": mean_std,
        "per_class_mean_std": per_class_mean_std,
        "per_fold": fold_metrics,
        "real_only_pooled": real_pooled,
        "synth_only_pooled": synth_pooled,
        "per_crf": crf_metrics,
        "clean_far": clean_far,
        "fold_video_scene_counts": fold_video_scene_counts,
        "low_count_flags_lt5_videos": low_count_flags,
        "per_source_breakdown": per_source_breakdown
    }

def merge_consecutive_windows_to_spans(win_preds: np.ndarray, fps: float):
    """
    Consecutive windows k, k+1, ... of the same predicted non-original class
    are merged into contiguous spans (start_s, end_s, class_name).
    Window k covers frames [k*STRIDE, k*STRIDE + T - 1] (0-based), so
    start_s = (k_start * STRIDE) / fps, end_s = (k_end * STRIDE + T - 1) / fps.
    """
    orig_idx = CLASS_TO_IDX["original"]
    spans = []
    n = len(win_preds)
    i = 0
    while i < n:
        c = int(win_preds[i])
        if c == orig_idx:
            i += 1
            continue
        j = i
        while j + 1 < n and int(win_preds[j + 1]) == c:
            j += 1
        st_s = (i * STRIDE) / fps
        en_s = (j * STRIDE + T - 1) / fps
        spans.append({
            "class": CLASSES[c],
            "k_start": i,
            "k_end": j,
            "start_s": st_s,
            "end_s": en_s,
            "mid_s": 0.5 * (st_s + en_s)
        })
        i = j + 1
    return spans

def evaluate_video_localisation(video_records: list, video_win_preds: dict):
    """
    Evaluates span merging, junction hit (+-0.30s), and span IoU (duplication & insertion only)
    for unique test-fold edited videos.
    """
    per_video = []
    for rec in video_records:
        if not rec["is_unique_eval"] or rec["true_class"] == "original":
            continue
        inst_id = rec["instance_id"]
        if inst_id not in video_win_preds:
            continue
        preds = video_win_preds[inst_id]
        fps = rec["fps"]
        spans = merge_consecutive_windows_to_spans(preds, fps)
        t_cls = rec["true_class"]
        gt_juncs = rec["gt_juncs_s"]
        gt_span = rec["gt_span_s"]

        # Spans matching true class vs any non-original span
        same_cls_spans = [sp for sp in spans if sp["class"] == t_cls]
        any_edit_spans = spans

        # Junction hit: predicted span start or end within +-0.30s of either true junction
        edge_hit_same = False
        edge_hit_any = False
        mid_hit_same = False
        contains_hit_same = False

        for sp in same_cls_spans:
            for gj in gt_juncs:
                if abs(sp["start_s"] - gj) <= 0.30 or abs(sp["end_s"] - gj) <= 0.30:
                    edge_hit_same = True
                if abs(sp["mid_s"] - gj) <= 0.30:
                    mid_hit_same = True
                if sp["start_s"] <= gj <= sp["end_s"]:
                    contains_hit_same = True

        for sp in any_edit_spans:
            for gj in gt_juncs:
                if abs(sp["start_s"] - gj) <= 0.30 or abs(sp["end_s"] - gj) <= 0.30:
                    edge_hit_any = True

        # Span IoU for duplication and insertion only (deletion has no span)
        iou_val = None
        if t_cls in ("duplication", "insertion") and gt_span is not None:
            g_s, g_e = gt_span
            if not same_cls_spans:
                iou_val = 0.0
            else:
                # Compute IoU between union of predicted same-class frame intervals (or best matching span) and true span
                # Best individual span IoU & union span IoU: use exact union over predicted seconds
                # Since intervals can be merged/overlapped in 0.01s grid or exact segments:
                # Take union of all same_cls_spans if multiple entry/exit spans, or max single-span IoU:
                # Let's check exact interval union IoU:
                def interval_union_len(iv_list):
                    if not iv_list:
                        return 0.0
                    sorted_iv = sorted(iv_list)
                    tot = 0.0
                    cs, ce = sorted_iv[0]
                    for ns, ne in sorted_iv[1:]:
                        if ns <= ce:
                            ce = max(ce, ne)
                        else:
                            tot += (ce - cs)
                            cs, ce = ns, ne
                    tot += (ce - cs)
                    return tot

                pred_ivs = [(sp["start_s"], sp["end_s"]) for sp in same_cls_spans]
                inter_ivs = []
                for ps, pe in pred_ivs:
                    is_ = max(ps, g_s)
                    ie_ = min(pe, g_e)
                    if ie_ > is_:
                        inter_ivs.append((is_, ie_))
                inter_len = interval_union_len(inter_ivs)
                union_len = interval_union_len(pred_ivs + [(g_s, g_e)])
                iou_val = float(inter_len / union_len) if union_len > 0 else 0.0

        # Video-level majority/dominant predicted class (among non-original spans, or original if none)
        if not any_edit_spans:
            vid_pred_cls = "original"
        else:
            # longest span or highest count of windows
            cnt = Counter(CLASSES[c] for c in preds if c != CLASS_TO_IDX["original"])
            vid_pred_cls = cnt.most_common(1)[0][0]

        per_video.append({
            "instance_id": inst_id,
            "video_id": rec["video_id"],
            "fold": rec["fold"],
            "is_real": rec["is_real"],
            "source_domain": rec["source_domain"],
            "true_class": t_cls,
            "pred_video_class": vid_pred_cls,
            "video_correct": int(vid_pred_cls == t_cls),
            "edge_hit_same_cls": int(edge_hit_same),
            "edge_hit_any_edit": int(edge_hit_any),
            "mid_hit_same_cls": int(mid_hit_same),
            "contains_hit_same_cls": int(contains_hit_same),
            "span_iou": round(iou_val, 4) if iou_val is not None else None,
            "n_spans": len(any_edit_spans)
        })

    df_loc = pd.DataFrame(per_video)
    summary = {
        "total_edited_videos": int(len(df_loc)),
        "video_acc_pct": round(float(df_loc["video_correct"].mean() * 100.0), 2),
        "junction_edge_hit_same_cls_pct": round(float(df_loc["edge_hit_same_cls"].mean() * 100.0), 2),
        "junction_edge_hit_any_edit_pct": round(float(df_loc["edge_hit_any_edit"].mean() * 100.0), 2),
        "junction_mid_hit_same_cls_pct": round(float(df_loc["mid_hit_same_cls"].mean() * 100.0), 2),
        "junction_contains_same_cls_pct": round(float(df_loc["contains_hit_same_cls"].mean() * 100.0), 2),
        "by_class": {},
        "by_real_vs_synth": {}
    }
    for c in sorted(df_loc["true_class"].unique()):
        sub = df_loc[df_loc["true_class"] == c]
        ious = sub["span_iou"].dropna()
        summary["by_class"][c] = {
            "n": int(len(sub)),
            "video_acc_pct": round(float(sub["video_correct"].mean() * 100.0), 2),
            "edge_hit_same_cls_pct": round(float(sub["edge_hit_same_cls"].mean() * 100.0), 2),
            "edge_hit_any_edit_pct": round(float(sub["edge_hit_any_edit"].mean() * 100.0), 2),
            "mid_hit_same_cls_pct": round(float(sub["mid_hit_same_cls"].mean() * 100.0), 2),
            "mean_span_iou": round(float(ious.mean()), 4) if len(ious) > 0 else None,
            "median_span_iou": round(float(ious.median()), 4) if len(ious) > 0 else None,
        }
    for flag, lbl in [(True, "real"), (False, "synthetic")]:
        sub = df_loc[df_loc["is_real"] == flag]
        if len(sub) > 0:
            ious = sub["span_iou"].dropna()
            summary["by_real_vs_synth"][lbl] = {
                "n": int(len(sub)),
                "video_acc_pct": round(float(sub["video_correct"].mean() * 100.0), 2),
                "edge_hit_same_cls_pct": round(float(sub["edge_hit_same_cls"].mean() * 100.0), 2),
                "edge_hit_any_edit_pct": round(float(sub["edge_hit_any_edit"].mean() * 100.0), 2),
                "mean_span_iou": round(float(ious.mean()), 4) if len(ious) > 0 else None
            }
    return summary, df_loc

def save_confusion_and_roc_plots(y_true, y_pred, y_proba, out_dir: Path, prefix: str, title_prefix: str):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    cm_df = pd.DataFrame(cm, index=CLASSES, columns=CLASSES)
    cm_df.to_csv(out_dir / f"{prefix}_confusion_matrix.csv")

    # Normalized confusion matrix PNG
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=35, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{title_prefix} - Confusion Matrix (Counts & Row %)")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)", ha="center", va="center", color=color, fontsize=8)
    plt.tight_layout()
    fig.savefig(out_dir / f"{prefix}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # One-vs-Rest ROC curves PNG
    y_bin = label_binarize(y_true, classes=list(range(len(CLASSES))))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i, cname in enumerate(CLASSES):
        if np.sum(y_bin[:, i]) > 0 and np.sum(y_bin[:, i]) < len(y_true):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            auc_v = roc_auc_score(y_bin[:, i], y_proba[:, i])
            ax.plot(fpr, tpr, lw=1.8, label=f"{cname} (AUC={auc_v:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{title_prefix} - One-vs-Rest ROC Curves")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / f"{prefix}_roc_curves.png", dpi=150)
    plt.close(fig)
