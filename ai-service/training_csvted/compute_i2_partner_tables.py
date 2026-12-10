#!/usr/bin/env python3
"""I2: Partner set & VIFFD test confusion tables (raw & CRF 23) + partner deletion frame counts."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "models" / "v5_csvted" / "report"

# Directly observed from /Users/tahasmacbook/fyp_data/labels/real_edits_ground_truth.csv
PARTNER_GT_DEL = [
    ("clip1_deletion.mp4", "src_12.MP4", 0.800, 0.400, "high", "cut at 0.80s, removed 0.40s (dur diff: 0.38s)"),
    ("clip2_deletion.mp4", "none", 0.000, 0.000, "low", "source not found"),
    ("clip3_deletion.mp4", "src_09.MP4", 1.333, 0.467, "high", "cut at 1.33s, removed 0.47s (dur diff: 0.42s)"),
    ("clip4_deletion.mp4", "src_16.MP4", 1.133, 0.467, "high", "cut at 1.13s, removed 0.47s (dur diff: 0.44s)"),
    ("clip5_deletion.mp4", "src_15.MP4", 0.800, 0.400, "high", "cut at 0.80s, removed 0.40s (dur diff: 0.38s)"),
    ("clip6_deletion.mp4", "src_08.MP4", 1.400, 0.600, "high", "cut at 1.40s, removed 0.60s (dur diff: 0.57s)"),
    ("clip7_deletion.mp4", "src_14.MP4", 0.733, 0.400, "high", "cut at 0.73s, removed 0.40s (dur diff: 0.40s)"),
    ("clip8_deletion.mp4", "src_11.MP4", 0.867, 0.533, "high", "cut at 0.87s, removed 0.53s (dur diff: 0.48s)"),
    ("clip9_deletion.mp4", "src_17.MP4", 2.067, 0.667, "high", "cut at 2.07s, removed 0.67s (dur diff: 0.64s)"),
    ("clip10_deletion.mp4", "src_13.MP4", 0.800, 0.333, "high", "cut at 0.80s, removed 0.33s (dur diff: 0.28s)"),
    ("clip11_deletion.mp4", "src_10.MP4", 1.600, 0.667, "high", "cut at 1.60s, removed 0.67s (dur diff: 0.63s)"),
]

MODELS = [
    ("CNN A (sqrt) [raw-win]", "cnn_A_sqrt_pred"),
    ("CNN A (sqrt) [consec3]", "cnn_A_sqrt_consec3_pred"),
    ("RF A [raw-win]", "rf_A_pred"),
    ("RF A [consec3]", "rf_A_consec3_pred"),
    ("RF A no self_* [raw-win]", "rf_Anoself_pred"),
    ("RF A no self_* [consec3]", "rf_Anoself_consec3_pred"),
    ("RF B [raw-win]", "rf_B_pred"),
    ("RF B [consec3]", "rf_B_consec3_pred"),
    ("final_real", "final_real_pred"),
    ("final_v3", "final_v3_pred"),
]

GROUPS_ORDER = [
    "partner_edits_deletion",
    "partner_edits_dimmed",
    "partner_edits_reversed",
    "partner_originals",
    "viffd_test_clean",
    "viffd_test_duplication",
]

PRED_COLS = ["original", "deletion", "duplication", "insertion", "scene_cut", "frame_drop"]


def main() -> None:
    df = pd.read_csv(REPORT_DIR / "test_only_per_video_predictions_g0.csv")
    df_raw = df[df["mode"] == "raw"].copy()

    # 1. Partner deletion frame counts
    orig_frames = dict(zip(df_raw[df_raw["group"] == "partner_originals"]["filename"], df_raw[df_raw["group"] == "partner_originals"]["n_frames"]))
    dim_frames = dict(zip(df_raw[df_raw["group"] == "partner_edits_dimmed"]["filename"], df_raw[df_raw["group"] == "partner_edits_dimmed"]["n_frames"]))
    del_rows_df = df_raw[df_raw["group"] == "partner_edits_deletion"].set_index("filename")

    del_summary = []
    for fname, src, st_s, rem_s, conf, notes in PARTNER_GT_DEL:
        r = del_rows_df.loc[fname]
        del_nf = int(r["n_frames"])
        fps = float(r["fps"])
        dim_name = fname.replace("_deletion.mp4", "_dimmed.mp4")
        src_nf = int(orig_frames[src]) if src in orig_frames else None
        dim_nf = int(dim_frames[dim_name]) if dim_name in dim_frames else None
        removed_exact_vs_src = (src_nf - del_nf) if src_nf is not None else None
        removed_vs_dimmed = (dim_nf - del_nf) if dim_nf is not None else None
        removed_from_gt_s = round(rem_s * fps) if rem_s > 0 else None
        del_summary.append({
            "filename": fname,
            "source_file": src,
            "fps": fps,
            "deleted_clip_frames": del_nf,
            "source_clip_frames": src_nf,
            "dimmed_pair_frames": dim_nf,
            "gt_removed_s": rem_s,
            "est_frames_from_gt_s": removed_from_gt_s,
            "exact_frames_removed_src_minus_del": removed_exact_vs_src,
            "frames_diff_dimmed_minus_del": removed_vs_dimmed,
            "gt_confidence": conf,
            "notes": notes,
        })

    # 2. Confusion tables per model and mode
    conf_json = {}
    md_lines = [
        "# I2: Partner & VIFFD Test Set Confusion Tables and Deletion Lengths",
        "",
        "## 1. Frames Removed in the 11 Partner Deletions",
        "Source: `/Users/tahasmacbook/fyp_data/labels/real_edits_ground_truth.csv` cross-checked against decoded frame counts (`n_frames`) of the matched `src_*.MP4` original and `*_dimmed.mp4` clip in `test_only_per_video_predictions_g0.csv`. Note: the GT CSV records `removed_s` (seconds) rather than a raw frame count; `src_frames - del_frames` gives the exact decoded frame difference (for `clip2_deletion.mp4`, the GT CSV lists `source_file = none` / `source not found`, while `clip2_dimmed.mp4` minus `clip2_deletion.mp4` is `259 - 207 = 52` frames).",
        "",
        "| Clip | Source File | FPS | Del Frames | Src Frames | Exact Removed (`Src - Del`) | GT `removed_s` (`round(s*fps)`) | `Dimmed - Del` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for d in del_summary:
        src_nf_s = str(d["source_clip_frames"]) if d["source_clip_frames"] is not None else "N/A (not in GT)"
        ex_s = str(d["exact_frames_removed_src_minus_del"]) if d["exact_frames_removed_src_minus_del"] is not None else "N/A"
        gt_s = f"{d['gt_removed_s']:.3f}s ({d['est_frames_from_gt_s']})" if d["est_frames_from_gt_s"] is not None else "N/A (0.000s)"
        md_lines.append(
            f"| `{d['filename']}` | `{d['source_file']}` | {d['fps']:.1f} | {d['deleted_clip_frames']} | {src_nf_s} | **{ex_s}** | {gt_s} | {d['frames_diff_dimmed_minus_del']} |"
        )

    md_lines.extend(["", "## 2. Confusion Tables by Model and Mode (Rows = True Group, Columns = Predicted Label)", ""])
    for m_label, col in MODELS:
        conf_json[m_label] = {}
        md_lines.append(f"### {m_label}")
        for mode in ["raw", "crf23"]:
            sub_m = df[(df["mode"] == mode) & (df["group"].isin(GROUPS_ORDER))]
            extra_preds = sorted(set(sub_m[col].dropna().unique()) - set(PRED_COLS))
            cols_here = PRED_COLS + extra_preds
            ct = pd.crosstab(sub_m["group"], sub_m[col]).reindex(index=GROUPS_ORDER, columns=cols_here, fill_value=0)
            conf_json[m_label][mode] = ct.to_dict(orient="index")
            md_lines.append(f"**Mode: `{mode}`**")
            md_lines.append("| True Group (`n`) | " + " | ".join(cols_here) + " |")
            md_lines.append("| :--- | " + " | ".join([":---:"] * len(cols_here)) + " |")
            for grp in GROUPS_ORDER:
                n_g = int(ct.loc[grp].sum())
                vals = [str(int(ct.loc[grp, c])) for c in cols_here]
                md_lines.append(f"| `{grp}` (`{n_g}`) | " + " | ".join(vals) + " |")
            md_lines.append("")

    out_md = REPORT_DIR / "i2_partner_confusion_tables.md"
    out_json = REPORT_DIR / "i2_partner_confusion_tables.json"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps({"partner_deletions_frames_removed": del_summary, "confusion_tables": conf_json}, indent=2), encoding="utf-8")
    print(f"Wrote {out_md} and {out_json}")
    for d in del_summary:
        print(f"  {d['filename']:19s}: src={d['source_file']:10s} src-del={str(d['exact_frames_removed_src_minus_del']):4s} dim-del={d['frames_diff_dimmed_minus_del']} gt_s={d['gt_removed_s']:.3f}s")


if __name__ == "__main__":
    main()
