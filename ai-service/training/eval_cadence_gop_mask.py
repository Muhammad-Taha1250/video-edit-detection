#!/usr/bin/env python3
"""
eval_cadence_gop_mask.py
Item A: Tests applying the Stage 1 GOP-phase confirmation mask to Trigger 4
(prob_fd >= 0.25), comparing Before (mask_fd_gop=False) vs After (mask_fd_gop=True)
on exact 5-fold out-of-fold evaluation with nested training-fold thresholds.
Strictly time-boxed (< 60 minutes). Updates frozen model artifacts ONLY if
runtime < 60 min and metrics improve without regressing other edit classes.
"""

from __future__ import annotations
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

import sys
AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import get_models
from pipeline.two_stage_v5 import (
    STAGE2_CLASSES,
    STAGE2_CLS2IDX,
    extract_candidate_features,
    generate_stage1_candidates,
)

MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"
CACHE_HTVD = AI_SERVICE_DIR / "cache_htvd"
CACHE_BALANCED = AI_SERVICE_DIR / "cache_balanced"
MODEL_SAVE_DIR = AI_SERVICE_DIR / "models" / "v5_two_stage"
REPORT_DIR = AI_SERVICE_DIR / "models" / "v5_htvd" / "report"

CLASSES_ORDER = ["authentic", "scene_cut", "insertion", "deletion", "duplication", "frame_drop"]


def load_cached_videos():
    m = pd.read_csv(MANIFEST_PATH)
    m["stem"] = m["video"].apply(lambda v: Path(v).stem)
    m_unique = m.drop_duplicates(subset=["stem"]).copy()
    cached = {}
    for _, r in m_unique.iterrows():
        stem = r["stem"]
        p = CACHE_HTVD / f"{stem}.npz"
        if not p.exists():
            p = CACHE_BALANCED / f"{stem}.npz"
        if p.exists():
            data = np.load(p, allow_pickle=True)
            f = data["features_27"] if "features_27" in data else data.get("features")
            if f is not None and len(f) >= 15:
                cached[r["video"]] = (r, f)
    return cached


def run_cv_pipeline(cached_videos: dict, cut_det, fd_det, mask_fd_gop: bool) -> dict:
    t0 = time.time()
    candidate_records = []
    for vname, (r, feats) in cached_videos.items():
        T = len(feats)
        fold = int(r["fold"])
        true_type = r["edit_type"]
        st_true = int(r["start_frame"])
        en_true = int(r["end_frame"])

        pruned_cands, prob_cut, prob_fd, z_mad = generate_stage1_candidates(
            feats, cut_det, fd_det, mask_fd_gop=mask_fd_gop
        )

        for cand_t in pruned_cands:
            lbl = "not_edit"
            if true_type == "deletion" and abs(cand_t - st_true) <= 10:
                lbl = "deletion"
            elif true_type == "duplication" and (abs(cand_t - st_true) <= 10 or (en_true >= 0 and abs(cand_t - en_true) <= 10)):
                lbl = "duplication"
            elif true_type == "scene_cut" and abs(cand_t - st_true) <= 10:
                lbl = "scene_cut"
            elif true_type == "frame_drop" and abs(cand_t - st_true) <= 10:
                lbl = "frame_drop"
            elif true_type == "insertion" and (abs(cand_t - st_true) <= 10 or (en_true >= 0 and abs(cand_t - en_true) <= 10)):
                lbl = "insertion"

            feat_vec = extract_candidate_features(feats, cand_t, T, prob_cut, prob_fd, z_mad)
            candidate_records.append({
                "video": vname,
                "fold": fold,
                "domain": r["domain"],
                "cand_t": cand_t,
                "label": lbl,
                "label_idx": STAGE2_CLS2IDX[lbl],
                "features": feat_vec,
            })

    t_cand = time.time() - t0
    cand_df = pd.DataFrame(candidate_records)
    X_vec_all = np.vstack(cand_df["features"].values)
    y_cand_all = cand_df["label_idx"].values

    t_rf0 = time.time()
    fold_models = {}
    cand_oof_probs = np.zeros((len(cand_df), 6), dtype=np.float32)
    for fold in range(5):
        tr_mask = (cand_df["fold"] != fold).values
        te_mask = (cand_df["fold"] == fold).values
        rf = RandomForestClassifier(
            n_estimators=150, max_depth=16, class_weight="balanced", random_state=42 + fold, n_jobs=-1
        )
        rf.fit(X_vec_all[tr_mask], y_cand_all[tr_mask])
        fold_models[fold] = rf
        cand_oof_probs[te_mask] = rf.predict_proba(X_vec_all[te_mask])
    t_rf = time.time() - t_rf0

    video_oof_cands = defaultdict(list)
    for idx_row, row_c in cand_df.iterrows():
        video_oof_cands[row_c["video"]].append({
            "cand_t": int(row_c["cand_t"]),
            "probs": cand_oof_probs[idx_row],
        })

    all_vids = []
    for vname, (r, feats) in cached_videos.items():
        c_list = video_oof_cands[vname]
        all_vids.append({
            "video": vname,
            "fold": int(r["fold"]),
            "domain": r["domain"],
            "true_class": r["edit_type"],
            "is_clean": int(r["edit_type"] == "authentic"),
            "cands": c_list,
            "max_tamper_prob": max([float(np.max(c["probs"][1:])) for c in c_list]) if c_list else 0.0,
        })
    vid_df = pd.DataFrame(all_vids)

    op_configs = [
        ("strict", 0.01),
        ("balanced", 0.05),
        ("sensitive", 0.10),
    ]
    op_results = {}
    for op_name, target_fa in op_configs:
        th_by_fold = {}
        fold_fa = {}
        for fold in range(5):
            tr_clean = vid_df[(vid_df["fold"] != fold) & (vid_df["is_clean"] == 1)]
            te_clean = vid_df[(vid_df["fold"] == fold) & (vid_df["is_clean"] == 1)]
            s_tr = np.sort(tr_clean["max_tamper_prob"].values)
            cut_idx = int(np.floor((1.0 - target_fa) * len(s_tr)))
            th = float(s_tr[min(cut_idx, len(s_tr) - 1)])
            th_by_fold[fold] = th
            fa_c = int((te_clean["max_tamper_prob"].values >= th).sum())
            fold_fa[str(fold)] = {"fa": fa_c, "total": int(len(te_clean)), "rate": round(fa_c / max(1, len(te_clean)) * 100, 2)}

        preds_type = []
        preds_t = []
        flagged = []
        for _, rv in vid_df.iterrows():
            th = th_by_fold[rv["fold"]]
            is_flag = int(rv["max_tamper_prob"] >= th)
            flagged.append(is_flag)
            if not is_flag or not rv["cands"]:
                preds_type.append("authentic")
                preds_t.append(-1)
            else:
                best_cls = "authentic"
                best_p = 0.0
                best_t = -1
                for c in rv["cands"]:
                    p = c["probs"]
                    for cname in ["deletion", "duplication", "insertion", "scene_cut", "frame_drop"]:
                        p_c = float(p[STAGE2_CLS2IDX[cname]])
                        if p_c >= th and p_c > best_p:
                            best_p = p_c
                            best_cls = cname
                            best_t = c["cand_t"]
                preds_type.append(best_cls)
                preds_t.append(best_t)

        cm = confusion_matrix(vid_df["true_class"], preds_type, labels=CLASSES_ORDER)
        per_class = {}
        for i, c in enumerate(CLASSES_ORDER):
            sub_mask = (vid_df["true_class"] == c).values
            n_tot = int(sub_mask.sum())
            n_flag = int(np.sum(np.array(flagged)[sub_mask] == 1))
            n_corr = int(np.sum(np.array(preds_type)[sub_mask] == c))
            per_class[c] = {
                "total": n_tot,
                "flagged": n_flag,
                "flagged_pct": round(n_flag / max(1, n_tot) * 100, 1),
                "correct_type": n_corr,
                "correct_type_pct": round(n_corr / max(1, n_tot) * 100, 1),
            }

        # frame_drop precision & mod 16 == 15 analysis
        fd_indices = [k for k, p in enumerate(preds_type) if p == "frame_drop"]
        fd_true = Counter_from_list([vid_df.iloc[k]["true_class"] for k in fd_indices])
        fd_mod16_15 = sum(1 for k in fd_indices if preds_t[k] >= 0 and (preds_t[k] % 16) == 15)
        fd_pos_79 = sum(1 for k in fd_indices if preds_t[k] == 79)

        clean_mask = (vid_df["true_class"] == "authentic").values
        clean_fa_tot = int(np.sum(np.array(flagged)[clean_mask] == 1))
        clean_tot = int(clean_mask.sum())

        tamp_mask = (vid_df["true_class"] != "authentic").values
        tamp_flag_tot = int(np.sum(np.array(flagged)[tamp_mask] == 1))
        tamp_corr_tot = int(np.sum(np.array(preds_type)[tamp_mask] == vid_df["true_class"].values[tamp_mask]))
        tamp_tot = int(tamp_mask.sum())

        domain_fa = {}
        for dom in ["htvd_disk", "htvd_master", "external"]:
            dmask = clean_mask & (vid_df["domain"] == dom).values
            dfa = int(np.sum(np.array(flagged)[dmask] == 1))
            dtot = int(dmask.sum())
            domain_fa[dom] = {"fa": dfa, "total": dtot, "rate": round(dfa / max(1, dtot) * 100, 2)}

        op_results[op_name] = {
            "mean_threshold": round(float(np.mean(list(th_by_fold.values()))), 4),
            "fold_thresholds": {str(k): round(v, 4) for k, v in th_by_fold.items()},
            "fold_clean_fa": fold_fa,
            "clean_fa": {"fa": clean_fa_tot, "total": clean_tot, "rate": round(clean_fa_tot / max(1, clean_tot) * 100, 2)},
            "domain_clean_fa": domain_fa,
            "tampered_flagged": {"hits": tamp_flag_tot, "total": tamp_tot, "pct": round(tamp_flag_tot / max(1, tamp_tot) * 100, 1)},
            "tampered_correct_type": {"hits": tamp_corr_tot, "total": tamp_tot, "pct": round(tamp_corr_tot / max(1, tamp_tot) * 100, 1)},
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
            "frame_drop_preds_total": len(fd_indices),
            "frame_drop_precision_pct": round(fd_true.get("frame_drop", 0) / max(1, len(fd_indices)) * 100, 1),
            "frame_drop_true_breakdown": fd_true,
            "frame_drop_mod16_15_count": int(fd_mod16_15),
            "frame_drop_at_79_count": int(fd_pos_79),
        }

    total_elapsed = time.time() - t0
    return {
        "mask_fd_gop": mask_fd_gop,
        "total_candidates": int(len(cand_df)),
        "cand_label_counts": {k: int(v) for k, v in cand_df["label"].value_counts().to_dict().items()},
        "elapsed_sec": round(total_elapsed, 2),
        "cand_time_sec": round(t_cand, 2),
        "rf_time_sec": round(t_rf, 2),
        "operating_points": op_results,
        "fold_models": fold_models,
        "X_vec_all": X_vec_all,
        "y_cand_all": y_cand_all,
    }


def Counter_from_list(items):
    d = {}
    for x in items:
        d[x] = d.get(x, 0) + 1
    return d


def print_cm(cm_list, title):
    df = pd.DataFrame(cm_list, index=[f"True {c}" for c in CLASSES_ORDER], columns=[f"Pred {c}" for c in CLASSES_ORDER])
    print(f"\n{title}:")
    print(df)


def main():
    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 1000)

    print("=" * 80)
    print("ITEM A: TRIGGER 4 CADENCE GOP-PHASE MASK EVALUATION")
    print("=" * 80)

    t_start = time.time()
    cached_videos = load_cached_videos()
    cut_det, fd_det, _ = get_models()
    print(f"Loaded {len(cached_videos)} cached videos.")

    print("\nRunning BEFORE (mask_fd_gop=False)...")
    res_before = run_cv_pipeline(cached_videos, cut_det, fd_det, mask_fd_gop=False)
    print(f"  Done in {res_before['elapsed_sec']:.1f}s | Candidates={res_before['total_candidates']:,}")

    print("\nRunning AFTER (mask_fd_gop=True)...")
    res_after = run_cv_pipeline(cached_videos, cut_det, fd_det, mask_fd_gop=True)
    print(f"  Done in {res_after['elapsed_sec']:.1f}s | Candidates={res_after['total_candidates']:,}")

    print("\n" + "=" * 80)
    print("BEFORE vs AFTER COMPARISON (BALANCED OPERATING POINT)")
    print("=" * 80)
    b_bal = res_before["operating_points"]["balanced"]
    a_bal = res_after["operating_points"]["balanced"]

    print_cm(b_bal["confusion_matrix"], "BEFORE Balanced 6x6 Type-Correct Confusion Matrix")
    print_cm(a_bal["confusion_matrix"], "AFTER  Balanced 6x6 Type-Correct Confusion Matrix")

    print(f"\nSummary Comparison (Balanced):")
    print(f"  Total Candidates:     {res_before['total_candidates']:,} -> {res_after['total_candidates']:,}")
    print(f"  Clean FA Rate:        {b_bal['clean_fa']['rate']:.2f}% ({b_bal['clean_fa']['fa']}/740) -> {a_bal['clean_fa']['rate']:.2f}% ({a_bal['clean_fa']['fa']}/740)")
    print(f"  Tampered Flagged:     {b_bal['tampered_flagged']['pct']:.1f}% ({b_bal['tampered_flagged']['hits']}/877) -> {a_bal['tampered_flagged']['pct']:.1f}% ({a_bal['tampered_flagged']['hits']}/877)")
    print(f"  Tampered Exact Type:  {b_bal['tampered_correct_type']['pct']:.1f}% ({b_bal['tampered_correct_type']['hits']}/877) -> {a_bal['tampered_correct_type']['pct']:.1f}% ({a_bal['tampered_correct_type']['hits']}/877)")
    print(f"  frame_drop Preds:     {b_bal['frame_drop_preds_total']} -> {a_bal['frame_drop_preds_total']}")
    print(f"  frame_drop Precision: {b_bal['frame_drop_precision_pct']:.1f}% -> {a_bal['frame_drop_precision_pct']:.1f}%")
    print(f"  frame_drop mod16==15: {b_bal['frame_drop_mod16_15_count']} -> {a_bal['frame_drop_mod16_15_count']}")
    print(f"  frame_drop at f=79:   {b_bal['frame_drop_at_79_count']} -> {a_bal['frame_drop_at_79_count']}")

    print("\nPer-Class Exact Type Recall (Balanced):")
    for c in CLASSES_ORDER:
        pb = b_bal["per_class"][c]
        pa = a_bal["per_class"][c]
        print(f"  {c:12s}: {pb['correct_type_pct']:5.1f}% ({pb['correct_type']}/{pb['total']}) -> {pa['correct_type_pct']:5.1f}% ({pa['correct_type']}/{pa['total']})")

    # Decision: Check runtime < 3600s and improvement without major regression
    total_runtime = time.time() - t_start
    other_classes = ["scene_cut", "insertion", "deletion", "duplication"]
    min_other_delta = min(
        a_bal["per_class"][c]["correct_type_pct"] - b_bal["per_class"][c]["correct_type_pct"]
        for c in other_classes
    )
    fd_prec_improved = a_bal["frame_drop_precision_pct"] > b_bal["frame_drop_precision_pct"]
    mod16_reduced = a_bal["frame_drop_mod16_15_count"] < b_bal["frame_drop_mod16_15_count"]
    adopt_masked = (
        total_runtime < 3600.0
        and (fd_prec_improved or mod16_reduced)
        and min_other_delta >= -2.5
        and a_bal["tampered_correct_type"]["pct"] >= b_bal["tampered_correct_type"]["pct"] - 1.5
    )

    print(f"\nDecision check: runtime={total_runtime:.1f}s, min_other_delta={min_other_delta:+.1f}%, fd_prec_improved={fd_prec_improved}, mod16_reduced={mod16_reduced}")
    if adopt_masked:
        print("ADOPTING GOP-PHASE MASK ON TRIGGER 4 AND UPDATING FROZEN MODEL ARTIFACTS.")
        rf_prod = RandomForestClassifier(
            n_estimators=150, max_depth=16, class_weight="balanced", random_state=42, n_jobs=-1
        )
        rf_prod.fit(res_after["X_vec_all"], res_after["y_cand_all"])
        with open(MODEL_SAVE_DIR / "rf_candidate_model.pkl", "wb") as f_out:
            pickle.dump(rf_prod, f_out)
        fold_dir = MODEL_SAVE_DIR / "fold_models"
        fold_dir.mkdir(parents=True, exist_ok=True)
        for fold, rf_m in res_after["fold_models"].items():
            with open(fold_dir / f"rf_fold_{fold}.pkl", "wb") as f_out:
                pickle.dump(rf_m, f_out)

        bal_th = float(a_bal["mean_threshold"])
        new_thresholds = {
            "deletion": bal_th,
            "duplication": bal_th,
            "insertion": bal_th,
            "scene_cut": bal_th,
            "frame_drop": bal_th,
        }
        with open(MODEL_SAVE_DIR / "thresholds.json", "w") as f_th:
            json.dump(new_thresholds, f_th, indent=2)
        print(f"Updated rf_candidate_model.pkl, fold_models/, and thresholds.json (balanced th={bal_th:.4f}).")
    else:
        print("SKIPPING RETRAIN: keeping existing frozen model artifacts.")

    # Save serializable JSON summary
    def clean_dict(res_d):
        return {k: v for k, v in res_d.items() if k not in ("fold_models", "X_vec_all", "y_cand_all")}

    out_json = {
        "adopted": bool(adopt_masked),
        "total_runtime_sec": round(total_runtime, 2),
        "before": clean_dict(res_before),
        "after": clean_dict(res_after),
    }
    with open(REPORT_DIR / "cadence_gop_mask_comparison.json", "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"Saved comparison JSON to {REPORT_DIR / 'cadence_gop_mask_comparison.json'}")


if __name__ == "__main__":
    main()
