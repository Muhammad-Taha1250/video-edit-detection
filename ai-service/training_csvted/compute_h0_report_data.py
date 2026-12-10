#!/usr/bin/env python3
"""Compute H0.1-H0.4 verified metrics from existing G0/F2 artifacts (zero new training)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "models" / "v5_csvted" / "report"
TRAIN_DIR = ROOT / "training_csvted"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def compute_h0_1(g0: dict) -> dict:
    models = ["cnn_A_sqrt", "cnn_A", "rf_B", "final_v3", "final_real"]
    out = {"real_windows": {}, "synth_windows": {}}
    for subset in ["real_windows", "synth_windows"]:
        for m in models:
            d = g0["g0_1_window_metrics"][subset][m]
            out[subset][m] = {
                "n_windows": d["n_windows"],
                "accuracy": round(float(d["accuracy"]), 4),
                "macro_f1_present": round(float(d["macro_f1_present"]), 4),
                "macro_f1_all6": round(float(d["macro_f1_all6"]), 4),
                "present_classes": d["present_classes"],
                "per_class": {
                    cls: {
                        "precision": round(float(vals["precision"]), 4),
                        "recall": round(float(vals["recall"]), 4),
                        "f1": round(float(vals["f1"]), 4),
                        "support": int(vals["support"]),
                    }
                    for cls, vals in d["per_class"].items()
                    if vals["support"] > 0
                },
            }
    return out


def compute_h0_2(g0: dict) -> dict:
    tb = pd.read_csv(REPORT_DIR / "task_b_157_videos_comparison.csv")
    missing_rows = tb[tb["cnn_A_correct"].isna()]["path"].tolist()
    paired_saved = {}
    for mA in ["cnn_A_correct", "rf_B_correct"]:
        for mB in ["final_real_correct", "final_v3_correct"]:
            sub = tb[[mA, mB]].dropna()
            a = sub[mA].astype(int).values
            b = sub[mB].astype(int).values
            n11 = int(((a == 1) & (b == 1)).sum())
            n10 = int(((a == 1) & (b == 0)).sum())
            n01 = int(((a == 0) & (b == 1)).sum())
            n00 = int(((a == 0) & (b == 0)).sum())
            p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
            paired_saved[f"{mA}_vs_{mB}"] = {
                "n_paired": int(len(sub)),
                "both_correct": n11,
                "only_A_correct": n10,
                "only_B_correct": n01,
                "both_wrong": n00,
                "mcnemar_exact_p": p,
            }

    return {
        "cnn_A_sqrt_status": (
            "Per-video Task B OOF predictions for cnn_A_sqrt were not saved by run_g0_fast_finish.py "
            "(only aggregate Task B accuracy was recorded: 56.69% raw = 89/157 and 52.23% consec3 = 82/157; "
            "final_real = 41.40% = 65/157, final_v3 = 38.22% = 60/157). "
            "Because cnn_variant_a_sqrt.pt is the all-folds final model (in-sample on Task B) and no new training "
            "is permitted in H0, exact paired McNemar contingency counts for cnn_A_sqrt cannot be computed without "
            "re-running the 5-fold OOF CNN fit (~11-14 min)."
        ),
        "task_b_aggregate_accuracies_pct": g0["g0_2_and_6_video_metrics"]["task_b_157"],
        "missing_nan_path_in_saved_csv": missing_rows,
        "already_saved_oof_paired_mcnemar": paired_saved,
    }


def compute_h0_3(g0: dict) -> dict:
    df_test = pd.read_csv(REPORT_DIR / "test_only_per_video_predictions_g0.csv")
    partner_del = {}
    for mode in ["raw", "crf23"]:
        sub = df_test[(df_test["group"] == "partner_edits_deletion") & (df_test["mode"] == mode)]
        n = int(len(sub))
        k_raw = int((sub["rf_Anoself_pred"] == "deletion").sum())
        k_c3 = int((sub["rf_Anoself_consec3_pred"] == "deletion").sum())
        p_r, lo_r, hi_r = wilson_ci(k_raw, n)
        p_c, lo_c, hi_c = wilson_ci(k_c3, n)
        partner_del[mode] = {
            "n": n,
            "raw": {
                "correct": k_raw,
                "pct": round(p_r * 100.0, 2),
                "wilson_95_ci_pct": [round(lo_r * 100.0, 2), round(hi_r * 100.0, 2)],
                "pred_counts": sub["rf_Anoself_pred"].value_counts().to_dict(),
            },
            "consec3": {
                "correct": k_c3,
                "pct": round(p_c * 100.0, 2),
                "wilson_95_ci_pct": [round(lo_c * 100.0, 2), round(hi_c * 100.0, 2)],
                "pred_counts": sub["rf_Anoself_consec3_pred"].value_counts().to_dict(),
            },
        }

    cm = pd.read_csv(REPORT_DIR / "rf_variant_a_noself_confusion_matrix.csv", index_col=0)
    tot_all = int(cm.values.sum())
    orig_pred_all = int(cm.iloc[:, 0].sum())

    # Verify split across real and synthetic from g0_full_results precision & support
    real_noself = g0["g0_1_window_metrics"]["real_windows"]["rf_Anoself"]
    synth_noself = g0["g0_1_window_metrics"]["synth_windows"]["rf_Anoself"]

    # From confusion matrix split files (real datasets = CSVTED + VIFFD all/clean; check exact counts)
    cm_csvted = pd.read_csv(REPORT_DIR / "rf_variant_a_noself_csvted_confusion_matrix.csv", index_col=0)
    cm_viffd = pd.read_csv(REPORT_DIR / "rf_variant_a_noself_viffd_confusion_matrix.csv", index_col=0)

    return {
        "partner_deletions": partner_del,
        "all_windows_predicted_original": {
            "predicted_original": orig_pred_all,
            "total_windows": tot_all,
            "fraction": round(orig_pred_all / tot_all, 6),
            "pct": round(orig_pred_all / tot_all * 100.0, 2),
            "by_orig_dataset": {
                "csvted": {
                    "predicted_original": int(cm_csvted.iloc[:, 0].sum()),
                    "total": int(cm_csvted.values.sum()),
                    "pct": round(int(cm_csvted.iloc[:, 0].sum()) / int(cm_csvted.values.sum()) * 100.0, 2),
                },
                "viffd": {
                    "predicted_original": int(cm_viffd.iloc[:, 0].sum()),
                    "total": int(cm_viffd.values.sum()),
                    "pct": round(int(cm_viffd.iloc[:, 0].sum()) / int(cm_viffd.values.sum()) * 100.0, 2),
                },
            },
            "real_windows_original_precision": round(float(real_noself["per_class"]["original"]["precision"]), 4),
            "synth_windows_original_precision": round(float(synth_noself["per_class"]["original"]["precision"]), 4),
        },
    }


def _far_entry(k: int, n: int, unique_videos: int) -> dict:
    p, lo, hi = wilson_ci(k, n)
    return {
        "n_clips_evaluated": n,
        "unique_videos": unique_videos,
        "false_alarms": k,
        "far_pct": round(p * 100.0, 2),
        "wilson_95_ci_pct": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
    }


def compute_h0_4(g0: dict) -> dict:
    df_test = pd.read_csv(REPORT_DIR / "test_only_per_video_predictions_g0.csv")
    manifest = pd.read_csv(TRAIN_DIR / "real_videos_recompression_manifest_v2.csv")
    vc = manifest[(manifest["source_type"] == "viffd") & (manifest["label"] == "original")]
    sv3 = pd.read_csv(TRAIN_DIR / "synthetic_v3_manifest.csv")
    sv3_orig = sv3[sv3["class"] == "original"]

    # CV clean VIFFD clips (n=55) and synthetic originals (n=200) from g0_2_and_6
    viffd_cv_raw_pct = float(g0["g0_2_and_6_video_metrics"]["cv_clean_viffd_far"]["cnn_A_sqrt__raw"])
    viffd_cv_c3_pct = float(g0["g0_2_and_6_video_metrics"]["cv_clean_viffd_far"]["cnn_A_sqrt__consec3"])
    viffd_cv_raw_k = round(viffd_cv_raw_pct / 100.0 * 55)
    viffd_cv_c3_k = round(viffd_cv_c3_pct / 100.0 * 55)

    syn_raw_pct = float(g0["g0_2_and_6_video_metrics"]["cv_clean_synth_orig_far"]["cnn_A_sqrt__raw"])
    syn_c3_pct = float(g0["g0_2_and_6_video_metrics"]["cv_clean_synth_orig_far"]["cnn_A_sqrt__consec3"])
    syn_raw_k = round(syn_raw_pct / 100.0 * 200)
    syn_c3_k = round(syn_c3_pct / 100.0 * 200)

    # Partner originals (10 unique videos) & VIFFD clean test (4 unique videos)
    def test_group_stats(grp: str) -> dict:
        sub = df_test[df_test["group"] == grp]
        raw_df = sub[sub["mode"] == "raw"]
        crf_df = sub[sub["mode"] == "crf23"]
        u_n = int(sub["filename"].nunique())
        u_raw_any = int(sub.groupby("filename")["cnn_A_sqrt_pred"].apply(lambda s: (s != "original").any()).sum())
        u_c3_any = int(sub.groupby("filename")["cnn_A_sqrt_consec3_pred"].apply(lambda s: (s != "original").any()).sum())
        return {
            "unique_videos": u_n,
            "raw_mode": {
                "raw_filter_none": _far_entry(int((raw_df["cnn_A_sqrt_pred"] != "original").sum()), len(raw_df), u_n),
                "consec3": _far_entry(int((raw_df["cnn_A_sqrt_consec3_pred"] != "original").sum()), len(raw_df), u_n),
            },
            "crf23_mode": {
                "raw_filter_none": _far_entry(int((crf_df["cnn_A_sqrt_pred"] != "original").sum()), len(crf_df), u_n),
                "consec3": _far_entry(int((crf_df["cnn_A_sqrt_consec3_pred"] != "original").sum()), len(crf_df), u_n),
            },
            "unique_videos_flagged_in_either_mode": {
                "raw_filter_none": _far_entry(u_raw_any, u_n, u_n),
                "consec3": _far_entry(u_c3_any, u_n, u_n),
            },
            "clip_frames_min_med_max": [
                int(raw_df["n_frames"].min()),
                float(raw_df["n_frames"].median()),
                int(raw_df["n_frames"].max()),
            ],
            "n_windows_min_med_max": [
                int(raw_df["n_windows"].min()),
                float(raw_df["n_windows"].median()),
                int(raw_df["n_windows"].max()),
            ],
        }

    # Check VIFFD CV frame counts & tripod count
    cv_frames = []
    for iid in vc["instance_id"]:
        p = TRAIN_DIR / "features_cache" / "real_recompressed" / f"{iid}.npy"
        if p.exists():
            cv_frames.append(int(np.load(p).shape[0]))
    cv_frames_arr = np.array(cv_frames)
    cv_tripod = int(vc["path"].str.contains("tripod", case=False, na=False).sum())

    # Pooled partner + viffd test check (to explain 7.1%)
    pooled = df_test[df_test["group"].isin(["partner_originals", "viffd_test_clean"])]
    pooled_raw_k = int((pooled["cnn_A_sqrt_pred"] != "original").sum())
    pooled_c3_k = int((pooled["cnn_A_sqrt_consec3_pred"] != "original").sum())

    return {
        "viffd_clean_cv": {
            "unique_scenes": int(vc["scene_id"].nunique()),
            "raw_filter_none": _far_entry(viffd_cv_raw_k, 55, int(vc["path"].nunique())),
            "consec3": _far_entry(viffd_cv_c3_k, 55, int(vc["path"].nunique())),
            "clip_frames_min_med_max": [int(cv_frames_arr.min()), float(np.median(cv_frames_arr)), int(cv_frames_arr.max())],
            "tripod_named_count": cv_tripod,
        },
        "synth_originals_cv": {
            "unique_source_scenes": int(sv3_orig["source_scene"].nunique()),
            "raw_filter_none": _far_entry(syn_raw_k, 200, int(sv3_orig["clip_id"].nunique())),
            "consec3": _far_entry(syn_c3_k, 200, int(sv3_orig["clip_id"].nunique())),
            "clip_frames_median": float(sv3_orig["final_frames"].median()),
        },
        "partner_originals": test_group_stats("partner_originals"),
        "viffd_clean_test": test_group_stats("viffd_clean_test" if False else "viffd_test_clean"),
        "pooled_test_clean_explaining_7_14pct": {
            "total_clip_modes": int(len(pooled)),
            "unique_videos": int(pooled["filename"].nunique()),
            "raw_filter_none": _far_entry(pooled_raw_k, len(pooled), int(pooled["filename"].nunique())),
            "consec3": _far_entry(pooled_c3_k, len(pooled), int(pooled["filename"].nunique())),
        },
    }


def main() -> None:
    g0 = json.load(open(REPORT_DIR / "g0_full_results.json"))
    out = {
        "h0_1_window_metrics": compute_h0_1(g0),
        "h0_2_mcnemar": compute_h0_2(g0),
        "h0_3_rf_noself": compute_h0_3(g0),
        "h0_4_cnn_sqrt_clean_far": compute_h0_4(g0),
    }
    out_path = REPORT_DIR / "h0_metrics.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")
    print("H0.2 aggregate Task B:", json.dumps(out["h0_2_mcnemar"]["task_b_aggregate_accuracies_pct"]))
    print("H0.2 saved cnn_A vs final_real/v3:", json.dumps(out["h0_2_mcnemar"]["already_saved_oof_paired_mcnemar"], indent=2))
    print("H0.3 all windows predicted original:", json.dumps(out["h0_3_rf_noself"]["all_windows_predicted_original"]))
    print("H0.4 VIFFD CV vs test vs pooled:")
    print("  VIFFD CV consec3:", out["h0_4_cnn_sqrt_clean_far"]["viffd_clean_cv"]["consec3"])
    print("  VIFFD test raw_mode consec3:", out["h0_4_cnn_sqrt_clean_far"]["viffd_clean_test"]["raw_mode"]["consec3"])
    print("  VIFFD test crf23_mode consec3:", out["h0_4_cnn_sqrt_clean_far"]["viffd_clean_test"]["crf23_mode"]["consec3"])
    print("  Pooled test (partner+viffd) consec3:", out["h0_4_cnn_sqrt_clean_far"]["pooled_test_clean_explaining_7_14pct"]["consec3"])


if __name__ == "__main__":
    main()
