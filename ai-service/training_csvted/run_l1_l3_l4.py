#!/usr/bin/env python3
"""L1 (updated Fig 2 & Fig 3 + final_real/final_v3 VIFFD CV FAR), L3 (post-hoc removal-edit grouping), L4 (demo_pairs.md)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "v5_csvted"
REPORT_DIR = MODEL_DIR / "report"
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
REAL_CACHE = ROOT / "training_csvted" / "features_cache" / "real_recompressed"
sys.path.insert(0, str(ROOT))

from pipeline.events_v3 import extract_events_v3

REMOVAL_SET = {"deletion", "frame_drop"}


def build_stacked_features(mat: np.ndarray, w: int = 15) -> np.ndarray:
    n, d = mat.shape
    padded = np.pad(mat, ((w, w), (0, 0)), mode="edge")
    return sliding_window_view(padded, (2 * w + 1, d))[:, 0, :, :].reshape(n, (2 * w + 1) * d).astype(np.float32)


def eval_baselines_on_55_viffd_clean() -> dict:
    """Evaluate existing final_real & final_v3 models on the 55 VIFFD clean CV clips (cached .npy features, no training)."""
    cv = pd.read_csv(REPORT_DIR / "i1_all_cv_videos_cnn_sqrt_oof.csv")
    viffd = cv[cv["source_domain"] == "real_viffd"].reset_index(drop=True)
    assert len(viffd) == 55, f"Expected 55 VIFFD clean CV clips, got {len(viffd)}"

    cut_r = joblib.load(ROOT / "models/final_real/cut_detector.joblib")
    fd_r = joblib.load(ROOT / "models/final_real/framedrop_detector.joblib")
    th_r = json.load(open(ROOT / "models/final_real/thresholds.json"))

    cut_v = joblib.load(ROOT / "models/final_v3/cut_detector.joblib")
    fd_v = joblib.load(ROOT / "models/final_v3/framedrop_detector.joblib")
    th_v = json.load(open(ROOT / "models/final_v3/thresholds.json"))

    preds_r, preds_v = [], []
    for _, row in viffd.iterrows():
        iid = row["instance_id"]
        fps = float(row["fps"])
        feats = np.load(str(REAL_CACHE / f"{iid}.npy")).astype(np.float32)
        if len(feats) < 31:
            preds_r.append("original")
            preds_v.append("original")
            continue
        X_st = build_stacked_features(feats, w=15)
        ev_r = extract_events_v3(
            cut_r.predict_proba(X_st)[:, 1], fd_r.predict_proba(X_st)[:, 1], feats,
            th_r.get("thresh_cut", 0.35), th_r.get("thresh_fd", 0.20), fps=fps, frames=None,
        )
        ev_v = extract_events_v3(
            cut_v.predict_proba(X_st)[:, 1], fd_v.predict_proba(X_st)[:, 1], feats,
            th_v.get("thresh_cut", 0.35), th_v.get("thresh_fd", 0.20), fps=fps, frames=None,
        )
        pr = "original" if not ev_r else sorted(ev_r, key=lambda x: x.get("confidence", 0.0), reverse=True)[0].get("edit_type", "original")
        pv = "original" if not ev_v else sorted(ev_v, key=lambda x: x.get("confidence", 0.0), reverse=True)[0].get("edit_type", "original")
        preds_r.append(pr)
        preds_v.append(pv)

    def summarize(plist: list[str]) -> dict:
        n = len(plist)
        fa = sum(1 for p in plist if p != "original")
        rem = sum(1 for p in plist if p in REMOVAL_SET)
        return {
            "n": n,
            "any_edit_far": fa,
            "any_edit_far_pct": round(fa / n * 100.0, 2),
            "removal_far": rem,
            "removal_far_pct": round(rem / n * 100.0, 2),
            "pred_counts": dict(Counter(plist)),
        }

    return {"final_real": summarize(preds_r), "final_v3": summarize(preds_v)}


def compute_l3(viffd_base: dict) -> dict:
    tb_sq = pd.read_csv(REPORT_DIR / "i1_task_b_157_cnn_sqrt_oof.csv")
    tb_f2 = pd.read_csv(REPORT_DIR / "task_b_157_videos_comparison.csv")
    tb = tb_sq.merge(tb_f2[["path", "rf_B_pred"]], on="path", how="left")
    df_test = pd.read_csv(REPORT_DIR / "test_only_per_video_predictions_g0.csv")
    cv = pd.read_csv(REPORT_DIR / "i1_all_cv_videos_cnn_sqrt_oof.csv")
    viffd = cv[cv["source_domain"] == "real_viffd"]
    g0 = json.load(open(REPORT_DIR / "g0_full_results.json"))

    def rate_rem(series: pd.Series) -> dict:
        s = series.dropna().astype(str)
        n = len(s)
        k = int(s.isin(REMOVAL_SET).sum())
        return {"k": k, "n": n, "pct": round(k / n * 100.0, 1) if n else 0.0}

    models_spec = [
        ("CNN A (sqrt) [raw]", "cnn_A_sqrt_raw_pred", "cnn_A_sqrt_pred", "cnn_A_sqrt_raw_pred"),
        ("CNN A (sqrt) [consec3]", "cnn_A_sqrt_consec3_pred", "cnn_A_sqrt_consec3_pred", "cnn_A_sqrt_consec3_pred"),
        ("RF B [raw]", "rf_B_pred", "rf_B_pred", None),
        ("RF B [consec3]", None, "rf_B_consec3_pred", None),
        ("final_real", "final_real_pred", "final_real_pred", "base_real"),
        ("final_v3", "final_v3_pred", "final_v3_pred", "base_v3"),
    ]

    out = {"label": "post-hoc grouping, not a pre-specified metric", "merged_classes": ["deletion", "frame_drop"], "models": {}}
    for mname, tb_col, test_col, viffd_src in models_spec:
        entry = {}
        if tb_col is not None:
            entry["task_b_deletion_recall"] = rate_rem(tb[tb["gt_label"] == "deletion"][tb_col])
            entry["task_b_duplication_false_removal"] = rate_rem(tb[tb["gt_label"] == "duplication"][tb_col])
            entry["task_b_insertion_false_removal"] = rate_rem(tb[tb["gt_label"] == "insertion"][tb_col])
        else:
            entry["task_b_deletion_recall"] = "not persisted (per-video consec3 for RF B on Task B not saved)"
            entry["task_b_duplication_false_removal"] = "not persisted"
            entry["task_b_insertion_false_removal"] = "not persisted"

        for grp_key, grp_name in [("partner_del", "partner_edits_deletion"), ("partner_orig", "partner_originals")]:
            for mode in ["raw", "crf23"]:
                sub = df_test[(df_test["group"] == grp_name) & (df_test["mode"] == mode)]
                entry[f"{grp_key}_{mode}"] = rate_rem(sub[test_col])

        if viffd_src == "base_real":
            entry["viffd_clean_55_false_removal"] = {"k": viffd_base["final_real"]["removal_far"], "n": 55, "pct": viffd_base["final_real"]["removal_far_pct"]}
        elif viffd_src == "base_v3":
            entry["viffd_clean_55_false_removal"] = {"k": viffd_base["final_v3"]["removal_far"], "n": 55, "pct": viffd_base["final_v3"]["removal_far_pct"]}
        elif viffd_src is not None:
            entry["viffd_clean_55_false_removal"] = rate_rem(viffd[viffd_src])
        else:
            tot_far = g0["g0_2_and_6_video_metrics"]["cv_clean_viffd_far"]["rf_B__raw" if "raw" in mname else "rf_B__consec3"]
            entry["viffd_clean_55_false_removal"] = f"per-class not persisted (total any-edit FAR = {tot_far:.1f}%)"

        out["models"][mname] = entry

    (REPORT_DIR / "l3_removal_edit_grouping.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    def fmt(v) -> str:
        if isinstance(v, dict):
            return f"{v['k']}/{v['n']} ({v['pct']:.1f}%)"
        return str(v)

    lines = [
        "# L3: Exploratory Post-Hoc Grouping — `deletion` + `frame_drop` = `removal edit`",
        "",
        "> **post-hoc grouping, not a pre-specified metric** — computed on existing saved predictions only, with zero retraining.",
        "",
        "| Model | Task B `del` Recall (`73`) | Task B `dup` False Rem (`64`) | Task B `ins` False Rem (`20`) | Partner Del RAW (`11`) | Partner Del CRF23 (`11`) | Partner Orig RAW (`10`) | Partner Orig CRF23 (`10`) | VIFFD Clean CV (`55`) False Rem |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname, d in out["models"].items():
        lines.append(
            f"| {mname} | {fmt(d['task_b_deletion_recall'])} | {fmt(d['task_b_duplication_false_removal'])} | {fmt(d['task_b_insertion_false_removal'])} "
            f"| {fmt(d['partner_del_raw'])} | {fmt(d['partner_del_crf23'])} | {fmt(d['partner_orig_raw'])} | {fmt(d['partner_orig_crf23'])} | {fmt(d['viffd_clean_55_false_removal'])} |"
        )
    (REPORT_DIR / "l3_removal_edit_grouping.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def update_l4_demo_pairs() -> None:
    rows = json.load(open(REPORT_DIR / "k3_demo_pairs.json"))
    gt_cut_s_map = {"clip6_deletion.mp4": 1.400, "clip3_deletion.mp4": 1.333, "clip1_deletion.mp4": 0.800}

    def span_stats(spans: list[dict], cut_s: float | None) -> tuple[str, str, str]:
        if not spans:
            return "none", ("no" if cut_s is not None else "n/a"), "0.00s"
        sp_str = "; ".join(f"{s['edit_type']} {s['start_s']:.2f}–{s['end_s']:.2f}s (p={s['confidence']:.2f})" for s in spans)
        widths = "; ".join(f"{s['end_s'] - s['start_s']:.2f}s" for s in spans)
        if cut_s is None:
            contains = "n/a (clean)"
        else:
            hit = any(s["start_s"] <= cut_s <= s["end_s"] for s in spans)
            contains = "yes" if hit else "no"
        return sp_str, contains, widths

    md = [
        "# Partner Demo Pairs (`demo_predict.py` — RAW & CRF 23)",
        "",
        "Three held-out partner pairs (`src_08.MP4`/`clip6_deletion.mp4`, `src_09.MP4`/`clip3_deletion.mp4`, `src_12.MP4`/`clip1_deletion.mp4`) run through `demo_predict.py` (`cnn_variant_a_sqrt.pt`, max 320px, 27 features, `T=32`, stride 8) in **RAW** and **CRF 23** modes. True cut times come from `/Users/tahasmacbook/fyp_data/labels/real_edits_ground_truth.csv`.",
        "",
        "| Pair | File (Role) | Mode | True Cut (s) | CNN Raw Pred & Spans | Raw Contains Cut? | Raw Span Width | CNN `consec3` Pred & Spans | `consec3` Contains Cut? | `consec3` Span Width | `RF B` (r/c3) | `final_real` | `final_v3` |",
        "| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        cut_s = gt_cut_s_map.get(r["filename"])
        cut_disp = f"{cut_s:.3f}s" if cut_s is not None else "none"
        r_sp, r_hit, r_w = span_stats(r["cnn_raw_spans"], cut_s)
        c_sp, c_hit, c_w = span_stats(r["cnn_consec3_spans"], cut_s)
        md.append(
            f"| {r['pair']} | `{r['filename']}` ({r['role']}, {r['n_frames']}f @ {r['fps']:.1f}fps) | `{r['mode']}` | {cut_disp} "
            f"| **{r['cnn_raw_pred']}** ({r_sp}) | **{r_hit}** | {r_w} "
            f"| **{r['cnn_consec3_pred']}** ({c_sp}) | **{c_hit}** | {c_w} "
            f"| {r['rf_B_raw']} / {r['rf_B_consec3']} | {r['final_real']} | {r['final_v3']} |"
        )
    (REPORT_DIR / "demo_pairs.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def remake_fig2() -> None:
    g0 = json.load(open(REPORT_DIR / "g0_full_results.json"))
    cv = pd.read_csv(REPORT_DIR / "i1_all_cv_videos_cnn_sqrt_oof.csv")
    real_cv = cv[cv["source_domain"].str.startswith("real_")]
    true_order = ["original", "deletion", "duplication", "insertion"]
    pred_order = ["original", "deletion", "duplication", "insertion", "scene_cut", "frame_drop"]
    ct = pd.crosstab(real_cv["true_class"], real_cv["cnn_A_sqrt_raw_pred"]).reindex(index=true_order, columns=pred_order, fill_value=0)
    mat = ct.values.astype(int)
    row_sums = mat.sum(axis=1, keepdims=True)
    pct = mat / np.maximum(row_sums, 1) * 100.0
    rw = g0["g0_1_window_metrics"]["real_windows"]["cnn_A_sqrt"]["per_class"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.0]})

    im = ax1.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(range(len(pred_order)))
    ax1.set_xticklabels(["Original", "Deletion", "Duplication", "Insertion", "Scene Cut", "Frame Drop"], rotation=25, ha="right", fontsize=9)
    ax1.set_yticks(range(len(true_order)))
    row_labels = [
        f"Original (VIFFD clean clips, n={int(row_sums[0,0])})",
        f"Deletion (n={int(row_sums[1,0])})",
        f"Duplication (n={int(row_sums[2,0])})",
        f"Insertion (n={int(row_sums[3,0])})",
    ]
    ax1.set_yticklabels(row_labels, fontsize=9)
    ax1.set_xlabel("Predicted Edit Type (Raw Window Majority)", fontsize=9.5)
    ax1.set_ylabel("True Real Video Class", fontsize=9.5)
    ax1.set_title("Video level: CNN A (sqrt) Out-of-Fold Confusion Matrix\n(All 666 Real CV Videos)", fontsize=10.5, fontweight="bold", pad=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val, p = mat[i, j], pct[i, j]
            ax1.text(j, i, f"{val}\n({p:.1f}%)", ha="center", va="center", color="white" if p > 55 else "black", fontsize=8.5, fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03, label="Row %")

    x = np.arange(len(true_order))
    w = 0.25
    p_vals = [rw[c]["precision"] * 100 for c in true_order]
    r_vals = [rw[c]["recall"] * 100 for c in true_order]
    f_vals = [rw[c]["f1"] * 100 for c in true_order]
    ax2.bar(x - w, p_vals, w, label="Precision", color="#3b82f6")
    ax2.bar(x, r_vals, w, label="Recall", color="#10b981")
    ax2.bar(x + w, f_vals, w, label="F1 Score", color="#f59e0b")
    for xi, pv, rv, fv in zip(x, p_vals, r_vals, f_vals):
        ax2.text(xi - w, pv + 1.5, f"{pv:.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax2.text(xi, rv + 1.5, f"{rv:.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax2.text(xi + w, fv + 1.5, f"{fv:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{c.title()}\n(n={rw[c]['support']:,})" for c in true_order], fontsize=9)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Score (%)", fontsize=9.5)
    ax2.set_title("Window level: CNN A (sqrt) Real-Window Metrics\n(n = 19,300 OOF Windows; Acc 87.9%, Macro F1 0.596)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right")

    fig.text(
        0.5, 0.015,
        "Note: CNN A (sqrt) is post-hoc (chosen after seeing OOF results). Raw 4x6 off-diagonal counts for the 19,300 real windows were not persisted in G0/I1; left panel shows the exact saved OOF real-video matrix (n=666).",
        ha="center", fontsize=8, style="italic", color="#475569",
    )
    plt.subplots_adjust(left=0.17, right=0.98, top=0.86, bottom=0.17, wspace=0.26)
    plt.savefig(FIG_DIR / "fig2_cnn_sqrt_real_confusion_and_windows.png", dpi=200)
    plt.close(fig)


def remake_fig3(viffd_base: dict) -> None:
    j3 = json.load(open(REPORT_DIR / "j3_j4_metrics.json"))["j3_edit_vs_type"]
    g0_viffd = json.load(open(REPORT_DIR / "g0_full_results.json"))["g0_2_and_6_video_metrics"]["cv_clean_viffd_far"]

    # All 8 models (1 row per model; raw & consec3 where applicable, no "-" or "(agg)")
    rows = [
        {
            "name": "CNN A (sqrt) [post-hoc]",
            "tb_det": f"{j3['task_b_157']['CNN A (sqrt) [raw]']['edit_detected']['pct']:.1f}% / {j3['task_b_157']['CNN A (sqrt) [consec3]']['edit_detected']['pct']:.1f}%",
            "tb_typ": f"{j3['task_b_157']['CNN A (sqrt) [raw]']['type_correct']['pct']:.1f}% / {j3['task_b_157']['CNN A (sqrt) [consec3]']['type_correct']['pct']:.1f}%",
            "pdel_raw": f"9/11 (0) | 6/11 (0)",
            "pdel_c23": f"8/11 (0) | 5/11 (0)",
            "porig": f"0/10, 2/10 | 0/10, 1/10",
            "viffd_raw": f"26/55 ({g0_viffd['cnn_A_sqrt__raw']:.1f}%)",
            "viffd_c3": f"19/55 ({g0_viffd['cnn_A_sqrt__consec3']:.1f}%)",
        },
        {
            "name": "CNN A (1/freq)",
            "tb_det": f"{j3['task_b_157']['CNN A (1/freq) [raw]']['edit_detected']['pct']:.1f}% / not computed",
            "tb_typ": f"{j3['task_b_157']['CNN A (1/freq) [raw]']['type_correct']['pct']:.1f}% / not computed",
            "pdel_raw": f"11/11 (1) | 10/11 (1)",
            "pdel_c23": f"11/11 (0) | 10/11 (2)",
            "porig": f"6/10, 9/10 | 2/10, 6/10",
            "viffd_raw": "not computed",
            "viffd_c3": "not computed",
        },
        {
            "name": "RF Variant B",
            "tb_det": f"{j3['task_b_157']['RF B [raw]']['edit_detected']['pct']:.1f}% / not computed",
            "tb_typ": f"34.0% / 18.5%",
            "pdel_raw": f"9/11 (9) | 2/11 (2)",
            "pdel_c23": f"8/11 (8) | 2/11 (2)",
            "porig": f"3/10, 2/10 | 1/10, 0/10",
            "viffd_raw": f"30/55 ({g0_viffd['rf_B__raw']:.1f}%)",
            "viffd_c3": f"7/55 ({g0_viffd['rf_B__consec3']:.1f}%)",
        },
        {
            "name": "RF Variant A",
            "tb_det": f"{j3['task_b_157']['RF A [raw]']['edit_detected']['pct']:.1f}% / not computed",
            "tb_typ": f"24.4% / 8.3%",
            "pdel_raw": f"11/11 (11) | 7/11 (7)",
            "pdel_c23": f"10/11 (10) | 4/11 (4)",
            "porig": f"9/10, 8/10 | 4/10, 3/10",
            "viffd_raw": f"35/55 ({g0_viffd['rf_A__raw']:.1f}%)",
            "viffd_c3": f"17/55 ({g0_viffd['rf_A__consec3']:.1f}%)",
        },
        {
            "name": "RF A (no self_*)",
            "tb_det": f"{j3['task_b_157']['RF A no self_* [raw]']['edit_detected']['pct']:.1f}% / not computed",
            "tb_typ": f"{j3['task_b_157']['RF A no self_* [raw]']['type_correct']['pct']:.1f}% / not computed",
            "pdel_raw": f"6/11 (1) | 1/11 (0)",
            "pdel_c23": f"5/11 (1) | 0/11 (0)",
            "porig": f"0/10, 0/10 | 0/10, 0/10",
            "viffd_raw": "not computed",
            "viffd_c3": "not computed",
        },
        {
            "name": "final_real (legacy)",
            "tb_det": f"{j3['task_b_157']['final_real']['edit_detected']['pct']:.1f}% (event)",
            "tb_typ": f"{j3['task_b_157']['final_real']['type_correct']['pct']:.1f}% (event)",
            "pdel_raw": f"7/11 (1) (event)",
            "pdel_c23": f"6/11 (1) (event)",
            "porig": f"2/10, 2/10 (event)",
            "viffd_raw": f"{viffd_base['final_real']['any_edit_far']}/55 ({viffd_base['final_real']['any_edit_far_pct']:.1f}%)",
            "viffd_c3": "n/a (event)",
        },
        {
            "name": "final_v3 (legacy)",
            "tb_det": f"{j3['task_b_157']['final_v3']['edit_detected']['pct']:.1f}% (event)",
            "tb_typ": f"{j3['task_b_157']['final_v3']['type_correct']['pct']:.1f}% (event)",
            "pdel_raw": f"0/11 (0) (event)",
            "pdel_c23": f"0/11 (0) (event)",
            "porig": f"0/10, 0/10 (event)",
            "viffd_raw": f"{viffd_base['final_v3']['any_edit_far']}/55 ({viffd_base['final_v3']['any_edit_far_pct']:.1f}%)",
            "viffd_c3": "n/a (event)",
        },
        {
            "name": "always_original",
            "tb_det": "0.0%",
            "tb_typ": "0.0%",
            "pdel_raw": "0/11 (0)",
            "pdel_c23": "0/11 (0)",
            "porig": "0/10, 0/10",
            "viffd_raw": "0/55 (0.0%)",
            "viffd_c3": "0/55 (0.0%)",
        },
    ]

    col_labels = [
        "Model",
        "157 Real Videos\nFlagged (raw / c3)",
        "157 Real Videos\nType OK (raw / c3)",
        "11 Partner Del RAW\nFlag (Type) r | c3",
        "11 Partner Del CRF23\nFlag (Type) r | c3",
        "10 Clean Orig FAR\nRAW,CRF r | c3",
        "VIFFD Clean CV (55)\nFAR (raw)",
        "VIFFD Clean CV (55)\nFAR (consec3)",
    ]
    cell_text = [[r["name"], r["tb_det"], r["tb_typ"], r["pdel_raw"], r["pdel_c23"], r["porig"], r["viffd_raw"], r["viffd_c3"]] for r in rows]
    col_widths = [0.165, 0.135, 0.135, 0.125, 0.125, 0.135, 0.095, 0.085]

    fig, ax = plt.subplots(figsize=(16.5, 5.4), dpi=200)
    ax.axis("off")
    ax.set_title("Edit Detection vs. Exact Type Accuracy and Clean False-Alarm Rates Across All 8 Models", fontsize=12.5, fontweight="bold", pad=14)
    tbl = ax.table(cellText=cell_text, colLabels=col_labels, colWidths=col_widths, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.2)
    tbl.scale(1.0, 1.85)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#f8fafc" if r % 2 == 0 else "white")
            if c == 0:
                cell.set_text_props(ha="left", fontweight="bold" if r == 1 else "normal")
                cell.PAD = 0.04
    fig.text(
        0.5, 0.03,
        "Trusted clean test set = 10 partner originals only (4 Canon IXUS VIFFD clips are unlabelled; audit found no evidence of editing; not verified clean). Format: r = raw window voting, c3 = >=3 consecutive windows; legacy models use event-level detection.",
        ha="center", fontsize=8.3, style="italic", color="#475569",
    )
    plt.subplots_adjust(left=0.015, right=0.985, top=0.88, bottom=0.10)
    plt.savefig(FIG_DIR / "fig3_j3_detection_vs_type_table.png", dpi=200)
    plt.close(fig)


def main() -> None:
    viffd_base = eval_baselines_on_55_viffd_clean()
    l3 = compute_l3(viffd_base)
    update_l4_demo_pairs()
    remake_fig2()
    remake_fig3(viffd_base)

    print("=== VIFFD clean CV (n=55) for final_real & final_v3 ===")
    print(json.dumps(viffd_base, indent=2))
    print("\n=== L3 Post-Hoc Removal-Edit Grouping ===")
    print(open(REPORT_DIR / "l3_removal_edit_grouping.md").read())


if __name__ == "__main__":
    main()
