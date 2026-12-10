#!/usr/bin/env python3
"""K4: Generate plain-English figures in ai-service/models/v5_csvted/report/figures/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "models" / "v5_csvted" / "report"
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_fig1_task_b_bars(j4: dict) -> Path:
    classes = ["deletion", "duplication", "insertion", "overall"]
    labels = ["Deletion\n(n=73)", "Duplication\n(n=64)", "Insertion\n(n=20)", "Overall\n(n=157)"]
    models = [
        ("CNN A (sqrt) [raw] (post-hoc)", "CNN A (sqrt) [raw]", "#2563eb"),
        ("final_real (legacy baseline)", "final_real", "#ea580c"),
        ("final_v3 (legacy baseline)", "final_v3", "#64748b"),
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
    ax.set_title("Per-Class Video Accuracy on 157 Real Tampered Videos (CSVTED Task B)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 92)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    plt.tight_layout()
    out = FIG_DIR / "fig1_task_b_per_class_accuracy.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_fig2_cnn_sqrt_real(g0: dict) -> Path:
    # Exact OOF real-video confusion matrix (n=666 unique real CV videos) + exact OOF real-window P/R/F1 (n=19,300)
    cv = pd.read_csv(REPORT_DIR / "i1_all_cv_videos_cnn_sqrt_oof.csv")
    real_cv = cv[cv["source_domain"].str.startswith("real_")]
    true_order = ["original", "deletion", "duplication", "insertion"]
    pred_order = ["original", "deletion", "duplication", "insertion", "scene_cut", "frame_drop"]
    ct = pd.crosstab(real_cv["true_class"], real_cv["cnn_A_sqrt_raw_pred"]).reindex(index=true_order, columns=pred_order, fill_value=0)
    mat = ct.values.astype(int)
    row_sums = mat.sum(axis=1, keepdims=True)
    pct = mat / np.maximum(row_sums, 1) * 100.0

    rw = g0["g0_1_window_metrics"]["real_windows"]["cnn_A_sqrt"]["per_class"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.0]})

    im = ax1.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(range(len(pred_order)))
    ax1.set_xticklabels(["Original", "Deletion", "Duplication", "Insertion", "Scene Cut", "Frame Drop"], rotation=25, ha="right", fontsize=9)
    ax1.set_yticks(range(len(true_order)))
    ax1.set_yticklabels([f"{c.title()} (n={int(row_sums[i,0])})" for i, c in enumerate(true_order)], fontsize=9.5)
    ax1.set_xlabel("Predicted Edit Type (Raw Window Majority)")
    ax1.set_ylabel("True Real Video Class")
    ax1.set_title("CNN A (sqrt) Out-of-Fold Confusion Matrix\non All 666 Real CV Videos", fontsize=11, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            p = pct[i, j]
            txt_color = "white" if p > 55 else "black"
            ax1.text(j, i, f"{val}\n({p:.1f}%)", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03, label="Row %")

    # Right panel: Real-window P/R/F1 (n=19,300)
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
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("CNN A (sqrt) Real-Window Metrics\n(n = 19,300 OOF Windows; Acc 87.9%, Macro F1 0.596)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right")

    fig.text(
        0.5, 0.01,
        "Note: CNN A (sqrt) is post-hoc (chosen after seeing OOF results). Raw 4x6 off-diagonal counts for the 19,300 real windows were not persisted in G0/I1; left panel shows the exact saved OOF real-video matrix (n=666).",
        ha="center", fontsize=8, style="italic", color="#475569",
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out = FIG_DIR / "fig2_cnn_sqrt_real_confusion_and_windows.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_fig3_j3_table(j3: dict) -> Path:
    rows_spec = [
        ("CNN A (sqrt) [consec3] (post-hoc)", "CNN A (sqrt) [consec3]"),
        ("CNN A (sqrt) [raw] (post-hoc)", "CNN A (sqrt) [raw]"),
        ("RF B [raw]", "RF B [raw]"),
        ("RF B [consec3]", "RF B [consec3]"),
        ("RF A [raw]", "RF A [raw]"),
        ("RF A [consec3]", "RF A [consec3]"),
        ("RF A no self_* [raw]", "RF A no self_* [raw]"),
        ("final_real", "final_real"),
        ("final_v3", "final_v3"),
    ]
    col_labels = [
        "Model",
        "157 Real Videos\nAny Edit Flagged",
        "157 Real Videos\nExact Type Correct",
        "11 Partner Deletions\nRAW Flagged / Type",
        "11 Partner Deletions\nCRF23 Flagged / Type",
        "10 Clean Originals\nRAW / CRF23 False Alarm",
    ]
    cell_text = []
    for disp, key in rows_spec:
        tb = j3["task_b_157"].get(key)
        if tb:
            tb_det = f"{tb['edit_detected']['pct']:.1f}% [{tb['edit_detected']['ci95'][0]:.0f}–{tb['edit_detected']['ci95'][1]:.0f}]"
            tb_typ = f"{tb['type_correct']['pct']:.1f}% [{tb['type_correct']['ci95'][0]:.0f}–{tb['type_correct']['ci95'][1]:.0f}]"
        else:
            # RF A/B consec3 aggregate type accuracy from G0
            agg = j3["task_b_157_g0_aggregate_note"].get(f"{key} type_correct_pct_157")
            tb_det = "—"
            tb_typ = f"{agg:.1f}% (agg)" if agg is not None else "—"

        pdr = j3["partner_deletions_11"]["raw"][key]
        pdc = j3["partner_deletions_11"]["crf23"][key]
        por = j3["partner_originals_10"]["raw"][key]
        poc = j3["partner_originals_10"]["crf23"][key]
        cell_text.append([
            disp,
            tb_det,
            tb_typ,
            f"{pdr['edit_detected']['k']}/11 ({pdr['edit_detected']['pct']:.0f}%) / {pdr['type_correct']['k']}/11",
            f"{pdc['edit_detected']['k']}/11 ({pdc['edit_detected']['pct']:.0f}%) / {pdc['type_correct']['k']}/11",
            f"{por['edit_detected']['k']}/10 ({por['edit_detected']['pct']:.0f}%) / {poc['edit_detected']['k']}/10 ({poc['edit_detected']['pct']:.0f}%)",
        ])

    fig, ax = plt.subplots(figsize=(13.5, 4.8), dpi=200)
    ax.axis("off")
    ax.set_title("Edit Detection vs. Exact Type Accuracy and Trusted Clean False-Alarm Rates (95% Wilson CIs)", fontsize=12, fontweight="bold", pad=14)
    tbl = ax.table(cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 1.65)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#f8fafc" if r % 2 == 0 else "white")
            if c == 0:
                cell.set_text_props(ha="left", fontweight="bold" if r <= 2 else "normal")
    fig.text(
        0.5, 0.03,
        "Trusted clean test set = 10 partner originals only (4 Canon IXUS VIFFD clips are unlabelled; audit found no evidence of editing; not verified clean).",
        ha="center", fontsize=8.5, style="italic", color="#475569",
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    out = FIG_DIR / "fig3_j3_detection_vs_type_table.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    j34 = json.load(open(REPORT_DIR / "j3_j4_metrics.json"))
    g0 = json.load(open(REPORT_DIR / "g0_full_results.json"))
    f1 = make_fig1_task_b_bars(j34["j4_task_b_per_class"])
    f2 = make_fig2_cnn_sqrt_real(g0)
    f3 = make_fig3_j3_table(j34["j3_edit_vs_type"])
    print("Generated figures:")
    for f in [f1, f2, f3]:
        print(f"  {f} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
