#!/usr/bin/env python3
"""J1 (CSV relabelling), J3 (edit-detected vs type-correct + 95% Wilson CI), and J4 (Task B per-class)."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "models" / "v5_csvted" / "report"

CANON_LABEL = "VIFFD test, unlabelled (not verified clean)"
NO_EDIT_LABELS = {"original", "none_detected", ""}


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


def relabel_canon_csvs() -> dict:
    updated = {}
    for fname in ["test_only_per_video_predictions_g0.csv", "test_only_per_video_predictions.csv"]:
        p = REPORT_DIR / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        mask = df["filename"].str.lower().str.contains("canon|cannon", na=False) | (df["group"] == "viffd_test_clean")
        df.loc[mask, "group"] = CANON_LABEL
        df.loc[mask, "true_label"] = "unlabelled (not verified clean)"
        df.to_csv(p, index=False)
        updated[fname] = int(mask.sum())
    # Also update i2_partner_confusion_tables.md & json text cleanly
    for fname in ["i2_partner_confusion_tables.md", "i2_partner_confusion_tables.json"]:
        p = REPORT_DIR / fname
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            if "viffd_test_clean" in txt:
                p.write_text(txt.replace("viffd_test_clean", CANON_LABEL), encoding="utf-8")
                updated[fname] = txt.count("viffd_test_clean")
    return updated


def eval_rate_pair(preds: pd.Series, true_label: str | pd.Series) -> dict:
    valid = preds.notna()
    p_s = preds[valid].astype(str)
    n = len(p_s)
    edit_det = int((~p_s.isin(NO_EDIT_LABELS)).sum())
    if isinstance(true_label, str):
        if true_label == "original":
            type_ok = int(p_s.isin(NO_EDIT_LABELS).sum())
        else:
            type_ok = int((p_s == true_label).sum())
    else:
        t_s = true_label[valid].astype(str)
        type_ok = int((p_s == t_s).sum())
    return {
        "edit_detected": wilson_ci(edit_det, n),
        "type_correct": wilson_ci(type_ok, n),
        "pred_counts": dict(Counter(p_s)),
    }


def main() -> None:
    relabel_info = relabel_canon_csvs()

    # Load Task B 157 (CNN A sqrt + final_real + final_v3) merged with F2 RF/CNN-inv OOF
    tb_sq = pd.read_csv(REPORT_DIR / "i1_task_b_157_cnn_sqrt_oof.csv")
    tb_f2 = pd.read_csv(REPORT_DIR / "task_b_157_videos_comparison.csv")
    tb = tb_sq.merge(
        tb_f2[["path", "rf_A_pred", "rf_B_pred", "rf_Anoself_pred", "cnn_A_pred"]],
        on="path",
        how="left",
    )
    # Note: g0_full_results also has aggregate rf_A/rf_B raw & consec3 on 157, while per-video csv has raw for rf_A/rf_B/rf_Anoself/cnn_A (n=156) and raw+consec3 for cnn_A_sqrt (n=157)
    g0 = json.load(open(REPORT_DIR / "g0_full_results.json"))
    df_test = pd.read_csv(REPORT_DIR / "test_only_per_video_predictions_g0.csv")

    # J3: Edit detected vs type-correct across 157 Task B, 11 partner deletions, 10 partner originals
    j3 = {"task_b_157": {}, "partner_deletions_11": {"raw": {}, "crf23": {}}, "partner_originals_10": {"raw": {}, "crf23": {}}}

    tb_models = [
        ("CNN A (sqrt) [consec3]", "cnn_A_sqrt_consec3_pred"),
        ("CNN A (sqrt) [raw]", "cnn_A_sqrt_raw_pred"),
        ("CNN A (1/freq) [raw]", "cnn_A_pred"),
        ("RF A [raw]", "rf_A_pred"),
        ("RF B [raw]", "rf_B_pred"),
        ("RF A no self_* [raw]", "rf_Anoself_pred"),
        ("final_real", "final_real_pred"),
        ("final_v3", "final_v3_pred"),
    ]
    for label, col in tb_models:
        j3["task_b_157"][label] = eval_rate_pair(tb[col], tb["gt_label"])

    # Also record exact G0 157-video consec3 type-correct rates for RF A and RF B from g0_full_results (per-video consec3 for RF A/B wasn't saved in CSV)
    j3["task_b_157_g0_aggregate_note"] = {
        "RF A [consec3] type_correct_pct_157": g0["g0_2_and_6_video_metrics"]["task_b_157"]["rf_A__consec3"],
        "RF B [consec3] type_correct_pct_157": g0["g0_2_and_6_video_metrics"]["task_b_157"]["rf_B__consec3"],
        "note": "In task_b_157_videos_comparison.csv (F2), 1 clip (EOP_Del_018_185_Water Glass.mp4) had NaN for RF/CNN-inv (n=156); i1_task_b_157_cnn_sqrt_oof.csv covers all n=157 for CNN A (sqrt), final_real, final_v3.",
    }

    test_models = [
        ("CNN A (sqrt) [consec3]", "cnn_A_sqrt_consec3_pred"),
        ("CNN A (sqrt) [raw]", "cnn_A_sqrt_pred"),
        ("CNN A (1/freq) [consec3]", "cnn_A_consec3_pred"),
        ("CNN A (1/freq) [raw]", "cnn_A_pred"),
        ("RF A [consec3]", "rf_A_consec3_pred"),
        ("RF A [raw]", "rf_A_pred"),
        ("RF B [consec3]", "rf_B_consec3_pred"),
        ("RF B [raw]", "rf_B_pred"),
        ("RF A no self_* [consec3]", "rf_Anoself_consec3_pred"),
        ("RF A no self_* [raw]", "rf_Anoself_pred"),
        ("final_real", "final_real_pred"),
        ("final_v3", "final_v3_pred"),
    ]
    for mode in ["raw", "crf23"]:
        sub_del = df_test[(df_test["group"] == "partner_edits_deletion") & (df_test["mode"] == mode)]
        sub_org = df_test[(df_test["group"] == "partner_originals") & (df_test["mode"] == mode)]
        for label, col in test_models:
            j3["partner_deletions_11"][mode][label] = eval_rate_pair(sub_del[col], "deletion")
            j3["partner_originals_10"][mode][label] = eval_rate_pair(sub_org[col], "original")

    # J4: Per-class video accuracy on 157 Task B videos (deletion, duplication, insertion)
    j4 = {}
    j4_models = [
        ("CNN A (sqrt) [raw]", "cnn_A_sqrt_raw_pred"),
        ("CNN A (sqrt) [consec3]", "cnn_A_sqrt_consec3_pred"),
        ("final_real", "final_real_pred"),
        ("final_v3", "final_v3_pred"),
    ]
    for label, col in j4_models:
        j4[label] = {}
        for cls in ["deletion", "duplication", "insertion"]:
            sub = tb[tb["gt_label"] == cls]
            j4[label][cls] = eval_rate_pair(sub[col], cls)
        j4[label]["overall"] = eval_rate_pair(tb[col], tb["gt_label"])

    out_json = REPORT_DIR / "j3_j4_metrics.json"
    out_json.write_text(json.dumps({"j1_relabelled_counts": relabel_info, "j3_edit_vs_type": j3, "j4_task_b_per_class": j4}, indent=2), encoding="utf-8")

    # Save concise Markdown table for J3 & J4
    lines = ["# J3 & J4: Edit-Detected vs. Type-Correct Rates & Task B Per-Class Accuracy", "", "## J3: Edit Flagged (`!= original`) vs. Type-Correct (with 95% Wilson CIs)", ""]
    lines.append("### 157 Real Task B Videos (all true edits)")
    lines.append("| Model | Edit Flagged (95% CI) | Type-Correct (95% CI) |")
    lines.append("| :--- | :---: | :---: |")
    for m, d in j3["task_b_157"].items():
        ed, tc = d["edit_detected"], d["type_correct"]
        lines.append(f"| {m} | {ed['k']}/{ed['n']} = **{ed['pct']:.1f}%** `[{ed['ci95'][0]:.1f}, {ed['ci95'][1]:.1f}]` | {tc['k']}/{tc['n']} = **{tc['pct']:.1f}%** `[{tc['ci95'][0]:.1f}, {tc['ci95'][1]:.1f}]` |")

    for ds_name, ds_key in [("11 Partner Deletions", "partner_deletions_11"), ("10 Partner Originals (Trusted Clean Test; Edit Flagged = FAR)", "partner_originals_10")]:
        lines.extend(["", f"### {ds_name}", "| Model | RAW Edit Flagged (95% CI) | RAW Type-Correct (95% CI) | CRF23 Edit Flagged (95% CI) | CRF23 Type-Correct (95% CI) |", "| :--- | :---: | :---: | :---: | :---: |"])
        for m, _ in test_models:
            dr = j3[ds_key]["raw"][m]
            dc = j3[ds_key]["crf23"][m]
            lines.append(
                f"| {m} | {dr['edit_detected']['k']}/{dr['edit_detected']['n']} ({dr['edit_detected']['pct']:.1f}%, `[{dr['edit_detected']['ci95'][0]:.1f}, {dr['edit_detected']['ci95'][1]:.1f}]`) "
                f"| {dr['type_correct']['k']}/{dr['type_correct']['n']} ({dr['type_correct']['pct']:.1f}%, `[{dr['type_correct']['ci95'][0]:.1f}, {dr['type_correct']['ci95'][1]:.1f}]`) "
                f"| {dc['edit_detected']['k']}/{dc['edit_detected']['n']} ({dc['edit_detected']['pct']:.1f}%, `[{dc['edit_detected']['ci95'][0]:.1f}, {dc['edit_detected']['ci95'][1]:.1f}]`) "
                f"| {dc['type_correct']['k']}/{dc['type_correct']['n']} ({dc['type_correct']['pct']:.1f}%, `[{dc['type_correct']['ci95'][0]:.1f}, {dc['type_correct']['ci95'][1]:.1f}]`) |"
            )

    lines.extend(["", "## J4: Per-Class Video Accuracy on 157 Real Task B Videos", "| Model | `deletion` (`n=73`) | `duplication` (`n=64`) | `insertion` (`n=20`) | Overall (`n=157`) |", "| :--- | :---: | :---: | :---: | :---: |"])
    for m, d in j4.items():
        cells = []
        for cls in ["deletion", "duplication", "insertion", "overall"]:
            tc = d[cls]["type_correct"]
            cells.append(f"{tc['k']}/{tc['n']} = **{tc['pct']:.1f}%**")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")

    out_md = REPORT_DIR / "j3_j4_metrics.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Relabelled:", relabel_info)
    print("\n--- J4 Per-Class Task B 157 ---")
    for m, d in j4.items():
        s = ", ".join(f"{c}={d[c]['type_correct']['k']}/{d[c]['type_correct']['n']} ({d[c]['type_correct']['pct']:.1f}%)" for c in ["deletion", "duplication", "insertion", "overall"])
        print(f"  {m:24s}: {s}")
    print("\n--- J3 Key Lines (CNN-sqrt, RF A, RF B, final_real, final_v3) ---")
    for m in ["CNN A (sqrt) [consec3]", "CNN A (sqrt) [raw]", "RF A [raw]", "RF B [raw]", "final_real", "final_v3"]:
        tb_d = j3["task_b_157"][m]
        pd_r = j3["partner_deletions_11"]["raw"][m]
        po_r = j3["partner_originals_10"]["raw"][m]
        print(f"  {m:24s} | TB157 det={tb_d['edit_detected']['pct']:.1f}% type={tb_d['type_correct']['pct']:.1f}% | PDel(raw) det={pd_r['edit_detected']['k']}/11 type={pd_r['type_correct']['k']}/11 | POrig(raw) FAR={po_r['edit_detected']['k']}/10")


if __name__ == "__main__":
    main()
