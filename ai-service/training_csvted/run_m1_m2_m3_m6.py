#!/usr/bin/env python3
"""M1 (strict Task B baseline + McNemar), M2 (strict L3), M3 (demo_pairs.md), M6 (updated fig1/fig3 + audit)."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "training_csvted"
MODEL_DIR = ROOT / "models" / "v5_csvted"
REPORT_DIR = MODEL_DIR / "report"
FIG_DIR = REPORT_DIR / "figures"

REMOVAL_SET = {"deletion", "frame_drop"}
NO_EDIT = {"original", "none_detected", ""}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "pct": 0.0, "ci95": [0.0, 0.0]}
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return {
        "k": int(k),
        "n": int(n),
        "pct": round(p * 100.0, 2),
        "ci95": [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)],
    }


def strict_pred_from_events(events: list[dict]) -> str:
    if not events:
        return "original"
    top = sorted(events, key=lambda x: x.get("confidence", 0.0), reverse=True)[0]
    return str(top.get("edit_type", "original"))


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    a = a.astype(int)
    b = b.astype(int)
    n11 = int(((a == 1) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n00 = int(((a == 0) & (b == 0)).sum())
    disc = n10 + n01
    p = float(binomtest(min(n10, n01), disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    return {
        "n": int(len(a)),
        "both_correct": n11,
        "only_A_correct": n10,
        "only_B_correct": n01,
        "both_wrong": n00,
        "discordant": disc,
        "p_value_exact_two_sided": p,
    }


def summarize_task_b(df: pd.DataFrame, pred_col: str) -> dict:
    res = {}
    for cls in ["deletion", "duplication", "insertion"]:
        sub = df[df["gt_label"] == cls]
        k = int((sub[pred_col] == cls).sum())
        res[cls] = wilson_ci(k, len(sub))
    ov_k = int((df[pred_col] == df["gt_label"]).sum())
    fl_k = int((~df[pred_col].isin(NO_EDIT)).sum())
    res["overall"] = wilson_ci(ov_k, len(df))
    res["any_edit_flagged"] = wilson_ci(fl_k, len(df))
    res["pred_counts"] = dict(Counter(df[pred_col]))
    return res


def compute_m1() -> tuple[pd.DataFrame, dict]:
    tb_raw = json.load(open(TRAIN_DIR / "task_b_baseline_results.json"))
    tb_sq = pd.read_csv(REPORT_DIR / "i1_task_b_157_cnn_sqrt_oof.csv")

    strict_map = {}
    for r in tb_raw["sample_video_predictions"]:
        if "error" in r:
            continue
        strict_map[r["path"]] = {
            "final_real_strict_pred": strict_pred_from_events(r["final_real"]["events"]),
            "final_v3_strict_pred": strict_pred_from_events(r["final_v3"]["events"]),
        }

    df = tb_sq.copy()
    df["final_real_strict_pred"] = df["path"].map(lambda p: strict_map[p]["final_real_strict_pred"])
    df["final_real_strict_correct"] = (df["final_real_strict_pred"] == df["gt_label"]).astype(int)
    df["final_v3_strict_pred"] = df["path"].map(lambda p: strict_map[p]["final_v3_strict_pred"])
    df["final_v3_strict_correct"] = (df["final_v3_strict_pred"] == df["gt_label"]).astype(int)

    df.to_csv(REPORT_DIR / "m1_task_b_157_strict_comparison.csv", index=False)

    m1 = {
        "per_model_task_b_157": {
            "final_real_strict": summarize_task_b(df, "final_real_strict_pred"),
            "final_real_lenient": summarize_task_b(df, "final_real_pred"),
            "final_v3_strict": summarize_task_b(df, "final_v3_strict_pred"),
            "final_v3_lenient": summarize_task_b(df, "final_v3_pred"),
            "cnn_A_sqrt_raw": summarize_task_b(df, "cnn_A_sqrt_raw_pred"),
            "cnn_A_sqrt_consec3": summarize_task_b(df, "cnn_A_sqrt_consec3_pred"),
        },
        "mcnemar_strict_exact_two_sided": {
            "cnn_A_sqrt_raw_vs_final_real_strict": mcnemar_exact(df["cnn_A_sqrt_raw_correct"].values, df["final_real_strict_correct"].values),
            "cnn_A_sqrt_raw_vs_final_v3_strict": mcnemar_exact(df["cnn_A_sqrt_raw_correct"].values, df["final_v3_strict_correct"].values),
            "cnn_A_sqrt_consec3_vs_final_real_strict": mcnemar_exact(df["cnn_A_sqrt_consec3_correct"].values, df["final_real_strict_correct"].values),
            "cnn_A_sqrt_consec3_vs_final_v3_strict": mcnemar_exact(df["cnn_A_sqrt_consec3_correct"].values, df["final_v3_strict_correct"].values),
        },
        "mcnemar_lenient_previous": json.load(open(REPORT_DIR / "i1_mcnemar_results.json"))["mcnemar_exact_two_sided"],
    }
    (REPORT_DIR / "m1_strict_task_b_results.json").write_text(json.dumps(m1, indent=2), encoding="utf-8")
    return df, m1


def compute_m2_strict_l3(df_m1: pd.DataFrame) -> dict:
    l3 = json.load(open(REPORT_DIR / "l3_removal_edit_grouping.json"))

    def rate_rem(s: pd.Series) -> dict:
        s = s.dropna().astype(str)
        k = int(s.isin(REMOVAL_SET).sum())
        n = len(s)
        return {"k": k, "n": n, "pct": round(k / n * 100.0, 1) if n else 0.0}

    for mkey, pcol in [("final_real", "final_real_strict_pred"), ("final_v3", "final_v3_strict_pred")]:
        l3["models"][f"{mkey}_lenient_previous"] = {
            "task_b_deletion_recall": l3["models"][mkey]["task_b_deletion_recall"],
            "task_b_duplication_false_removal": l3["models"][mkey]["task_b_duplication_false_removal"],
            "task_b_insertion_false_removal": l3["models"][mkey]["task_b_insertion_false_removal"],
        }
        l3["models"][mkey]["task_b_deletion_recall"] = rate_rem(df_m1[df_m1["gt_label"] == "deletion"][pcol])
        l3["models"][mkey]["task_b_duplication_false_removal"] = rate_rem(df_m1[df_m1["gt_label"] == "duplication"][pcol])
        l3["models"][mkey]["task_b_insertion_false_removal"] = rate_rem(df_m1[df_m1["gt_label"] == "insertion"][pcol])

    l3["task_b_rule_note"] = "final_real and final_v3 Task B 157 rows updated to strict rule (highest-confidence event, original if none); previous lenient counts preserved under *_lenient_previous."
    (REPORT_DIR / "l3_removal_edit_grouping.json").write_text(json.dumps(l3, indent=2), encoding="utf-8")

    def fmt(v) -> str:
        return f"{v['k']}/{v['n']} ({v['pct']:.1f}%)" if isinstance(v, dict) else str(v)

    lines = [
        "# L3 / M2: Exploratory Post-Hoc Grouping — `deletion` + `frame_drop` = `removal edit`",
        "",
        "> **post-hoc grouping, not a pre-specified metric** — computed on existing saved predictions only, with zero retraining. `final_real` and `final_v3` use the **strict** rule (highest-confidence event; `original` if none) everywhere.",
        "",
        "| Model | Task B `del` Recall (`73`) | Task B `dup` False Rem (`64`) | Task B `ins` False Rem (`20`) | Partner Del RAW (`11`) | Partner Del CRF23 (`11`) | Partner Orig RAW (`10`) | Partner Orig CRF23 (`10`) | VIFFD Clean CV (`55`) False Rem |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname in ["CNN A (sqrt) [raw]", "CNN A (sqrt) [consec3]", "RF B [raw]", "RF B [consec3]", "final_real", "final_v3"]:
        d = l3["models"][mname]
        lines.append(
            f"| {mname} | {fmt(d['task_b_deletion_recall'])} | {fmt(d['task_b_duplication_false_removal'])} | {fmt(d['task_b_insertion_false_removal'])} "
            f"| {fmt(d['partner_del_raw'])} | {fmt(d['partner_del_crf23'])} | {fmt(d['partner_orig_raw'])} | {fmt(d['partner_orig_crf23'])} | {fmt(d['viffd_clean_55_false_removal'])} |"
        )
    lines.extend([
        "",
        "*Note on previous lenient Task B rule (uses ground truth):* `final_real` lenient was `64/73 (87.7%)` del recall, `25/64 (39.1%)` dup false rem, `6/20 (30.0%)` ins false rem; `final_v3` lenient was `52/73 (71.2%)`, `12/64 (18.8%)`, `4/20 (20.0%)`.",
    ])
    (REPORT_DIR / "l3_removal_edit_grouping.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return l3


def update_j3_j4_and_figures(df_m1: pd.DataFrame, m1: dict) -> dict:
    # Update j3_j4_metrics.json with strict final_real and final_v3 on Task B 157
    j34 = json.load(open(REPORT_DIR / "j3_j4_metrics.json"))
    for mk, m1k in [("final_real", "final_real_strict"), ("final_v3", "final_v3_strict")]:
        src = m1["per_model_task_b_157"][m1k]
        j34["j3_edit_vs_type"]["task_b_157"][mk] = {
            "edit_detected": src["any_edit_flagged"],
            "type_correct": src["overall"],
            "pred_counts": src["pred_counts"],
            "rule": "strict (highest-confidence event, original if none)",
        }
        for cls in ["deletion", "duplication", "insertion", "overall"]:
            j34["j4_task_b_per_class"][mk][cls]["type_correct"] = src[cls]
    (REPORT_DIR / "j3_j4_metrics.json").write_text(json.dumps(j34, indent=2), encoding="utf-8")

    # Regenerate Fig 1 with strict final_real & final_v3
    j4 = j34["j4_task_b_per_class"]
    classes = ["deletion", "duplication", "insertion", "overall"]
    labels = ["Deletion\n(n=73)", "Duplication\n(n=64)", "Insertion\n(n=20)", "Overall\n(n=157)"]
    models = [
        ("CNN A (sqrt) [raw] (post-hoc)", "CNN A (sqrt) [raw]", "#2563eb"),
        ("final_real (strict rule)", "final_real", "#ea580c"),
        ("final_v3 (strict rule)", "final_v3", "#64748b"),
    ]
    x = np.arange(len(classes))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=200)
    for idx, (disp, key, color) in enumerate(models):
        vals = [j4[key][c]["type_correct"]["pct"] for c in classes]
        ks = [f"{j4[key][c]['type_correct']['k']}/{j4[key][c]['type_correct']['n']}" for c in classes]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=disp, color=color, edgecolor="white")
        for b, v, ktxt in zip(bars, vals, ks):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%\n({ktxt})", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylabel("Video-Level Type Accuracy (%)")
    ax.set_title("Per-Class Video Accuracy on 157 Real Tampered Videos (CSVTED Task B, Strict Rule)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 92)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_task_b_per_class_accuracy.png", dpi=200)
    plt.close(fig)

    # Regenerate Fig 3 with strict final_real & final_v3 Task B numbers
    j3 = j34["j3_edit_vs_type"]
    g0_viffd = json.load(open(REPORT_DIR / "g0_full_results.json"))["g0_2_and_6_video_metrics"]["cv_clean_viffd_far"]

    rows = [
        {
            "name": "CNN A (sqrt) [post-hoc]",
            "tb_det": f"{j3['task_b_157']['CNN A (sqrt) [raw]']['edit_detected']['pct']:.1f}% / {j3['task_b_157']['CNN A (sqrt) [consec3]']['edit_detected']['pct']:.1f}%",
            "tb_typ": f"{j3['task_b_157']['CNN A (sqrt) [raw]']['type_correct']['pct']:.1f}% / {j3['task_b_157']['CNN A (sqrt) [consec3]']['type_correct']['pct']:.1f}%",
            "pdel_raw": "9/11 (0) | 6/11 (0)",
            "pdel_c23": "8/11 (0) | 5/11 (0)",
            "porig": "0/10, 2/10 | 0/10, 1/10",
            "viffd_raw": f"26/55 ({g0_viffd['cnn_A_sqrt__raw']:.1f}%)",
            "viffd_c3": f"19/55 ({g0_viffd['cnn_A_sqrt__consec3']:.1f}%)",
        },
        {
            "name": "CNN A (1/freq)",
            "tb_det": f"{j3['task_b_157']['CNN A (1/freq) [raw]']['edit_detected']['pct']:.1f}% / not computed",
            "tb_typ": f"{j3['task_b_157']['CNN A (1/freq) [raw]']['type_correct']['pct']:.1f}% / not computed",
            "pdel_raw": "11/11 (1) | 10/11 (1)",
            "pdel_c23": "11/11 (0) | 10/11 (2)",
            "porig": "6/10, 9/10 | 2/10, 6/10",
            "viffd_raw": "not computed",
            "viffd_c3": "not computed",
        },
        {
            "name": "RF Variant B",
            "tb_det": f"{j3['task_b_157']['RF B [raw]']['edit_detected']['pct']:.1f}% / not computed",
            "tb_typ": "34.0% / 18.5%",
            "pdel_raw": "9/11 (9) | 2/11 (2)",
            "pdel_c23": "8/11 (8) | 2/11 (2)",
            "porig": "3/10, 2/10 | 1/10, 0/10",
            "viffd_raw": f"30/55 ({g0_viffd['rf_B__raw']:.1f}%)",
            "viffd_c3": f"7/55 ({g0_viffd['rf_B__consec3']:.1f}%)",
        },
        {
            "name": "RF Variant A",
            "tb_det": f"{j3['task_b_157']['RF A [raw]']['edit_detected']['pct']:.1f}% / not computed",
            "tb_typ": "24.4% / 8.3%",
            "pdel_raw": "11/11 (11) | 7/11 (7)",
            "pdel_c23": "10/11 (10) | 4/11 (4)",
            "porig": "9/10, 8/10 | 4/10, 3/10",
            "viffd_raw": f"35/55 ({g0_viffd['rf_A__raw']:.1f}%)",
            "viffd_c3": f"17/55 ({g0_viffd['rf_A__consec3']:.1f}%)",
        },
        {
            "name": "RF A (no self_*)",
            "tb_det": f"{j3['task_b_157']['RF A no self_* [raw]']['edit_detected']['pct']:.1f}% / not computed",
            "tb_typ": f"{j3['task_b_157']['RF A no self_* [raw]']['type_correct']['pct']:.1f}% / not computed",
            "pdel_raw": "6/11 (1) | 1/11 (0)",
            "pdel_c23": "5/11 (1) | 0/11 (0)",
            "porig": "0/10, 0/10 | 0/10, 0/10",
            "viffd_raw": "not computed",
            "viffd_c3": "not computed",
        },
        {
            "name": "final_real (strict)",
            "tb_det": f"{j3['task_b_157']['final_real']['edit_detected']['pct']:.1f}% (event)",
            "tb_typ": f"{j3['task_b_157']['final_real']['type_correct']['pct']:.1f}% (event)",
            "pdel_raw": "7/11 (1) (event)",
            "pdel_c23": "6/11 (1) (event)",
            "porig": "2/10, 2/10 (event)",
            "viffd_raw": "34/55 (61.8%)",
            "viffd_c3": "n/a (event)",
        },
        {
            "name": "final_v3 (strict)",
            "tb_det": f"{j3['task_b_157']['final_v3']['edit_detected']['pct']:.1f}% (event)",
            "tb_typ": f"{j3['task_b_157']['final_v3']['type_correct']['pct']:.1f}% (event)",
            "pdel_raw": "0/11 (0) (event)",
            "pdel_c23": "0/11 (0) (event)",
            "porig": "0/10, 0/10 (event)",
            "viffd_raw": "25/55 (45.5%)",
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

    fig3_title = "Edit Detection vs. Exact Type Accuracy and Clean False-Alarm Rates Across All 8 Models (Strict Rule)"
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
    ax.set_title(fig3_title, fontsize=12.2, fontweight="bold", pad=14)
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
        "Trusted clean test set = 10 partner originals only (4 Canon IXUS VIFFD clips are unlabelled; audit found no evidence of editing; not verified clean). Legacy final_real/final_v3 use strict highest-confidence event rule everywhere.",
        ha="center", fontsize=8.2, style="italic", color="#475569",
    )
    plt.subplots_adjust(left=0.015, right=0.985, top=0.88, bottom=0.10)
    plt.savefig(FIG_DIR / "fig3_j3_detection_vs_type_table.png", dpi=200)
    plt.close(fig)

    return {
        "fig2_path": str(FIG_DIR / "fig2_cnn_sqrt_real_confusion_and_windows.png"),
        "fig2_bytes": (FIG_DIR / "fig2_cnn_sqrt_real_confusion_and_windows.png").stat().st_size,
        "fig2_titles": [
            "Video level: CNN A (sqrt) Out-of-Fold Confusion Matrix (All 666 Real CV Videos)",
            "Window level: CNN A (sqrt) Real-Window Metrics (n = 19,300 OOF Windows; Acc 87.9%, Macro F1 0.596)",
        ],
        "fig2_headers_rows": [
            "Original (VIFFD clean clips, n=55)", "Deletion (n=280)", "Duplication (n=311)", "Insertion (n=20)",
        ],
        "fig2_headers_cols": ["Original", "Deletion", "Duplication", "Insertion", "Scene Cut", "Frame Drop"],
        "fig3_path": str(FIG_DIR / "fig3_j3_detection_vs_type_table.png"),
        "fig3_bytes": (FIG_DIR / "fig3_j3_detection_vs_type_table.png").stat().st_size,
        "fig3_title": fig3_title,
        "fig3_col_headers": [c.replace("\n", " ") for c in col_labels],
    }


def update_m3_demo_pairs() -> None:
    rows = json.load(open(REPORT_DIR / "k3_demo_pairs.json"))
    gt_cut_s_map = {"clip6_deletion.mp4": 1.400, "clip3_deletion.mp4": 1.333, "clip1_deletion.mp4": 0.800}

    def span_stats(spans: list[dict], cut_s: float | None, dur_s: float) -> tuple[str, str, str, str]:
        if not spans:
            return "none", ("no" if cut_s is not None else "n/a"), "0.00s", "0.0%"
        sp_str = "; ".join(f"{s['edit_type']} {s['start_s']:.2f}–{s['end_s']:.2f}s (p={s['confidence']:.2f})" for s in spans)
        widths = [s["end_s"] - s["start_s"] for s in spans]
        w_str = "; ".join(f"{w:.2f}s" for w in widths)
        # Union coverage fraction (handling any overlapping spans)
        intervals = sorted((max(0.0, s["start_s"]), min(dur_s, s["end_s"])) for s in spans)
        merged = []
        for st, en in intervals:
            if merged and st <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], en))
            else:
                merged.append((st, en))
        cov_s = sum(en - st for st, en in merged)
        frac_str = f"{cov_s / dur_s * 100.0:.1f}%" if dur_s > 0 else "0.0%"
        if cut_s is None:
            contains = "n/a (clean)"
        else:
            contains = "yes" if any(s["start_s"] <= cut_s <= s["end_s"] for s in spans) else "no"
        return sp_str, contains, w_str, frac_str

    md = [
        "# Partner Demo Pairs (`demo_predict.py` — RAW & CRF 23)",
        "",
        "Three held-out partner pairs (`src_08.MP4`/`clip6_deletion.mp4`, `src_09.MP4`/`clip3_deletion.mp4`, `src_12.MP4`/`clip1_deletion.mp4`) run through `demo_predict.py` (`cnn_variant_a_sqrt.pt`, max 320px, 27 features, `T=32`, stride 8) in **RAW** and **CRF 23** modes. True cut times come from `/Users/tahasmacbook/fyp_data/labels/real_edits_ground_truth.csv`.",
        "",
        "> **Minimum span width note:** With 32-frame windows (`T = 32`), stride `8`, and the 3-consecutive-window (`consec3`) rule, the shortest possible surviving span covers `k, k+1, k+2`, which is `(3 - 1) * 8 + 32 = 48` frames (`47` frame intervals). At `59` fps, that minimum span width is `48 / 59 = 0.814 s` (endpoint difference `47 / 59 = 0.797 s`, i.e., **about 0.81 s**; at `30` fps it is `48 / 30 = 1.60 s`). Because these short partner clips are only `1.6–2.4 s` long, a single `consec3` span inherently covers `~33%–82%` of the clip — localisation precision is roughly `1 s` (CV junction-edge hit within `±0.30 s` is `17.45%`).",
        "",
        "| Pair | File (Role) | Mode | Clip Length (s) | True Cut (s) | CNN Raw Pred & Spans | Raw Contains Cut? | Raw Span Width | Raw Clip Covered | CNN `consec3` Pred & Spans | `consec3` Contains Cut? | `consec3` Span Width | `consec3` Clip Covered | `RF B` (r/c3) | `final_real` | `final_v3` |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        cut_s = gt_cut_s_map.get(r["filename"])
        cut_disp = f"{cut_s:.3f}s" if cut_s is not None else "none"
        dur_s = float(r["duration_s"])
        r_sp, r_hit, r_w, r_cov = span_stats(r["cnn_raw_spans"], cut_s, dur_s)
        c_sp, c_hit, c_w, c_cov = span_stats(r["cnn_consec3_spans"], cut_s, dur_s)
        md.append(
            f"| {r['pair']} | `{r['filename']}` ({r['role']}, {r['n_frames']}f @ {r['fps']:.1f}fps) | `{r['mode']}` | {dur_s:.2f}s | {cut_disp} "
            f"| **{r['cnn_raw_pred']}** ({r_sp}) | **{r_hit}** | {r_w} | {r_cov} "
            f"| **{r['cnn_consec3_pred']}** ({c_sp}) | **{c_hit}** | {c_w} | {c_cov} "
            f"| {r['rf_B_raw']} / {r['rf_B_consec3']} | {r['final_real']} | {r['final_v3']} |"
        )
    (REPORT_DIR / "demo_pairs.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    df_m1, m1 = compute_m1()
    l3 = compute_m2_strict_l3(df_m1)
    m6 = update_j3_j4_and_figures(df_m1, m1)
    update_m3_demo_pairs()

    print("=== M1: Strict vs Lenient Task B 157 ===")
    for k in ["final_real_strict", "final_real_lenient", "final_v3_strict", "final_v3_lenient"]:
        d = m1["per_model_task_b_157"][k]
        print(
            f"  {k:20s}: del={d['deletion']['k']}/{d['deletion']['n']} ({d['deletion']['pct']:.1f}%), "
            f"dup={d['duplication']['k']}/{d['duplication']['n']} ({d['duplication']['pct']:.1f}%), "
            f"ins={d['insertion']['k']}/{d['insertion']['n']} ({d['insertion']['pct']:.1f}%), "
            f"overall={d['overall']['k']}/{d['overall']['n']} ({d['overall']['pct']:.1f}%), "
            f"flagged={d['any_edit_flagged']['k']}/{d['any_edit_flagged']['n']} ({d['any_edit_flagged']['pct']:.1f}%)"
        )
    print("\n=== M1: Strict McNemar Tests ===")
    print(json.dumps(m1["mcnemar_strict_exact_two_sided"], indent=2))
    print("\n=== M2: Strict L3 Old-Model Rows ===")
    for mk in ["final_real", "final_v3"]:
        d = l3["models"][mk]
        print(f"  {mk:10s} (strict): del_rec={d['task_b_deletion_recall']}, dup_frem={d['task_b_duplication_false_removal']}, ins_frem={d['task_b_insertion_false_removal']}")
    print("\n=== M6: Fig 2 & Fig 3 Audit ===")
    print(json.dumps(m6, indent=2))


if __name__ == "__main__":
    main()
