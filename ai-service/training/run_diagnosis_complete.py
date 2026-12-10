#!/usr/bin/env python3
"""
run_diagnosis_complete.py - Fast, comprehensive diagnosis covering Items 3, 4, 5 and Stage-1 audit.
"""

from __future__ import annotations

import os
import sys
import re
import json
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats
import cv2
import joblib

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"
CACHE_HTVD = AI_SERVICE_DIR / "cache_htvd"
CACHE_BALANCED = AI_SERVICE_DIR / "cache_balanced"
CACHE_PARTNER = AI_SERVICE_DIR / "cache_partner"
REPORT_DIR = AI_SERVICE_DIR / "models" / "v5_htvd" / "report"

from benchmarks.check_ground_truth_20 import load_edit_positions
from service.inference import get_models, build_stacked_features
from pipeline.events_v3 import compute_robust_z, pick_evidence_cuts, extract_events_v3
from training.train_v5_htvd import robust_normalize_video_features, extract_windows_for_video, CLASS_NAMES

def get_htvd_ground_truth(path_str: str, edit_pos: dict):
    p = Path(path_str)
    fname = p.name
    m_len = re.search(r"(\d+)", p.parent.name)
    elen = int(m_len.group(1)) if m_len else 25

    if "STFDup" in fname:
        m_id = re.search(r"STFDup(\d+)", fname)
        etype = "duplication"
    elif "STFD" in fname:
        m_id = re.search(r"STFD(\d+)", fname)
        etype = "delete"
    elif "STFI" in fname:
        m_id = re.search(r"STFI(\d+)", fname)
        etype = "insert"
    else:
        return -1, -1

    if not m_id:
        return -1, -1
    vid_id = int(m_id.group(1))
    st = edit_pos.get((etype, elen, vid_id), -1)
    if st > 0:
        return int(st) - 1, min(198, int(st) - 1 + elen)
    return -1, -1

def get_cached_features(stem: str):
    p = CACHE_HTVD / f"{stem}.npz"
    if not p.exists():
        p = CACHE_BALANCED / f"{stem}.npz"
    if not p.exists():
        return None
    data = np.load(p, allow_pickle=True)
    return data["features_27"] if "features_27" in data else data["features"]


# ─────────────────────────────────────────────────────────────────────────────
# ITEM 3: Cross-Junction & Lagged Separability Test
# ─────────────────────────────────────────────────────────────────────────────

def item3_separability():
    print("=" * 80)
    print("ITEM 3: LAGGED SIMILARITY & CROSS-JUNCTION SEPARABILITY TEST")
    print("=" * 80)

    edit_pos = load_edit_positions()
    manifest = pd.read_csv(MANIFEST_PATH)

    sampled_vids = {c: [] for c in ["deletion", "duplication", "insertion"]}
    htvd_df = manifest[manifest["domain"] == "htvd_disk"]
    for _, row in htvd_df.iterrows():
        etype = row["edit_type"]
        if etype in sampled_vids and len(sampled_vids[etype]) < 30:
            st, en = get_htvd_ground_truth(row["path"], edit_pos)
            if st > 0 and os.path.exists(row["path"]):
                sampled_vids[etype].append({
                    "video": row["video"], "path": row["path"],
                    "edit_type": etype, "start_frame": st, "end_frame": en
                })

    sc_df = manifest[manifest["edit_type"] == "scene_cut"]
    sc_vids = []
    for _, row in sc_df.iterrows():
        if len(sc_vids) < 30 and row["start_frame"] > 0 and os.path.exists(row["path"]):
            sc_vids.append({
                "video": row["video"], "path": row["path"],
                "edit_type": "scene_cut",
                "start_frame": int(row["start_frame"]),
                "end_frame": int(row["end_frame"])
            })
    sampled_vids["scene_cut"] = sc_vids

    print(f"Sampled videos: { {c: len(v) for c, v in sampled_vids.items()} }")

    def get_phash(gray):
        img = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        dct = cv2.dct(img)
        top = dct[:8, :8].flatten()
        mean = (top.sum() - top[0]) / 63.0
        bits = (top[1:] > mean)
        val = 0
        for bit in bits:
            val = (val << 1) | int(bit)
        return val

    def calc_hsv_hist(frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256]).astype(np.float32)
        s = h.sum()
        return h / s if s > 0 else h

    results = defaultdict(lambda: defaultdict(list))

    for c in ["deletion", "duplication", "insertion", "scene_cut"]:
        for item in sampled_vids[c]:
            cap = cv2.VideoCapture(item["path"])
            st = item["start_frame"]
            en = min(198, item["end_frame"])

            frames = []
            while len(frames) < 200:
                ret, frame = cap.read()
                if not ret: break
                frames.append(cv2.resize(frame, (160, 90)))
            cap.release()

            if len(frames) <= max(st + 2, 20):
                continue

            grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
            hashes = [get_phash(g) for g in grays]

            # (a) Pre-to-post junction jump
            f_pre = hashes[max(0, st - 1)]
            f_post = hashes[min(len(hashes) - 1, st + 1)]
            dist_jump = (f_pre ^ f_post).bit_count()
            results[c]["pre_post_phash"].append(dist_jump)

            # (b) Post-junction match to EARLIER history (0 to st-10) -> duplication test
            if st >= 15:
                early_hashes = hashes[:max(1, st - 10)]
                post_hashes = hashes[st:min(len(hashes), st + 25)]
                min_hist_dist = min((p ^ e).bit_count() for p in post_hashes for e in early_hashes)
            else:
                min_hist_dist = 64
            results[c]["post_to_history_min_dist"].append(min_hist_dist)

            # (c) Pre-entry to post-exit similarity -> insertion test
            if en + 1 < len(hashes):
                f_exit_post = hashes[en + 1]
                dist_across_span = (f_pre ^ f_exit_post).bit_count()
            else:
                dist_across_span = dist_jump
            results[c]["pre_entry_post_exit_dist"].append(dist_across_span)

            # (d) Global scene descriptor across junction: HSV hist diff
            h_pre = calc_hsv_hist(frames[max(0, st - 1)])
            h_post = calc_hsv_hist(frames[min(len(frames) - 1, st + 1)])
            hsv_dist = float(np.sum(np.abs(h_pre - h_post)))
            results[c]["hsv_dist_across_junc"].append(hsv_dist)

    print("\n--- SEPARABILITY METRICS COMPARISON (Mean ± Std across classes) ---")
    metrics = [
        ("pre_post_phash", "(a) Pre->Post Junction pHash Jump (Consecutive Jump)"),
        ("post_to_history_min_dist", "(b) Post-Junction Min pHash Dist to Earlier History (Duplication Signature)"),
        ("pre_entry_post_exit_dist", "(c) Pre-Entry to Post-Exit pHash Dist (Insertion Continuity Signature)"),
        ("hsv_dist_across_junc", "(d) Global HSV Color Dist Across Junction (Scene Cut vs Deletion)")
    ]

    for m_key, m_desc in metrics:
        print(f"\n{m_desc}:")
        row_str = "  "
        groups = []
        for c in ["deletion", "duplication", "insertion", "scene_cut"]:
            vals = results[c][m_key]
            groups.append(vals)
            row_str += f"{c}: {np.mean(vals):.2f} ± {np.std(vals):.2f} (n={len(vals)}) | "
        print(row_str)
        valid_groups = [g for g in groups if len(g) > 1]
        if len(valid_groups) >= 2:
            H, p = stats.kruskal(*valid_groups)
            sig = "HIGHLY SIGNIFICANT SEPARATION (p < 0.001)" if p < 0.001 else ("Significant (p < 0.05)" if p < 0.05 else "Not Significant")
            print(f"  Kruskal-Wallis H-test: H = {H:.2f}, p-value = {p:.2e} -> {sig}")


# ─────────────────────────────────────────────────────────────────────────────
# ITEM 4: Recompute Baseline vs V5 RF V2 on EXACTLY Same 120 Test Videos
# ─────────────────────────────────────────────────────────────────────────────

def item4_baseline_comparison():
    print("\n" + "=" * 80)
    print("ITEM 4: BASELINE (final_v3, final_real) VS V5 RF V2 ON EXACT SAME TEST VIDEOS")
    print("=" * 80)

    edit_pos = load_edit_positions()
    manifest = pd.read_csv(MANIFEST_PATH)
    test_fold0 = manifest[manifest["fold"] == 0]

    eval_set = []
    for c in ["authentic", "deletion", "duplication", "frame_drop", "insertion", "scene_cut"]:
        sub = test_fold0[test_fold0["edit_type"] == c]
        for _, r in sub.head(20).iterrows():
            st, en = get_htvd_ground_truth(r["path"], edit_pos) if r["domain"] == "htvd_disk" else (int(r["start_frame"]), int(r["end_frame"]))
            eval_set.append({
                "video": r["video"], "path": r["path"], "domain": r["domain"],
                "edit_type": r["edit_type"], "start_frame": st, "end_frame": en
            })

    eval_df = pd.DataFrame(eval_set)
    print(f"Total test videos evaluated in identical cohort: {len(eval_df)}")

    # Load Models
    os.environ["MODEL_SET"] = "final_v3"
    cut_v3, fd_v3, thr_v3 = get_models()

    os.environ["MODEL_SET"] = "final_real"
    cut_real, fd_real, thr_real = get_models()

    best_rf = joblib.load(REPORT_DIR.parent / "best_model_rf_v2.joblib")

    v3_preds, real_preds, v5_preds = [], [], []

    for _, r in eval_df.iterrows():
        stem = Path(r["video"]).stem
        feats = get_cached_features(stem)
        if feats is None:
            v3_preds.append({"pred_class": "authentic", "pred_start": -1})
            real_preds.append({"pred_class": "authentic", "pred_start": -1})
            v5_preds.append({"pred_class": "authentic", "pred_start": -1})
            continue

        # 1. Baseline final_v3
        X_stack = build_stacked_features(feats, w=15)
        p_cut_v3 = cut_v3.predict_proba(X_stack)[:, 1]
        p_fd_v3 = fd_v3.predict_proba(X_stack)[:, 1]
        ev_v3 = extract_events_v3(
            prob_cut=p_cut_v3, prob_fd=p_fd_v3, features_mat=feats,
            thresh_cut=thr_v3.get("thresh_cut", 0.35),
            thresh_fd=thr_v3.get("thresh_fd", 0.20), fps=30.0
        )
        if ev_v3:
            top_v3 = max(ev_v3, key=lambda x: x.get("confidence", 0.0))
            v3_preds.append({"pred_class": top_v3["type"], "pred_start": top_v3["start_frame"]})
        else:
            v3_preds.append({"pred_class": "authentic", "pred_start": -1})

        # 2. Baseline final_real
        p_cut_real = cut_real.predict_proba(X_stack)[:, 1]
        p_fd_real = fd_real.predict_proba(X_stack)[:, 1]
        ev_real = extract_events_v3(
            prob_cut=p_cut_real, prob_fd=p_fd_real, features_mat=feats,
            thresh_cut=thr_real.get("thresh_cut", 0.35),
            thresh_fd=thr_real.get("thresh_fd", 0.20), fps=30.0
        )
        if ev_real:
            top_real = max(ev_real, key=lambda x: x.get("confidence", 0.0))
            real_preds.append({"pred_class": top_real["type"], "pred_start": top_real["start_frame"]})
        else:
            real_preds.append({"pred_class": "authentic", "pred_start": -1})

        # 3. V5 RF V2
        norm_feat = robust_normalize_video_features(feats)
        w_feats, w_metas = extract_windows_for_video(norm_feat, {
            "video": r["video"], "source_id": "eval", "domain": r["domain"],
            "fold": 0, "crf": 28, "edit_type": r["edit_type"],
            "start_frame": r["start_frame"], "end_frame": r["end_frame"]
        })
        probs = best_rf.predict_proba(np.array(w_feats, dtype=np.float32))
        max_probs = np.max(probs, axis=0)
        non_auth_max = np.max(max_probs[1:])
        best_idx = np.argmax(max_probs[1:]) + 1
        pred_cls_v5 = CLASS_NAMES[best_idx] if non_auth_max > 0.35 else "authentic"
        pred_st_v5 = w_metas[np.argmax(probs[:, best_idx])]["window_start"] if pred_cls_v5 != "authentic" else -1
        v5_preds.append({"pred_class": pred_cls_v5, "pred_start": pred_st_v5})

    eval_df["v3_pred"] = [p["pred_class"] for p in v3_preds]
    eval_df["v3_start"] = [p["pred_start"] for p in v3_preds]
    eval_df["real_pred"] = [p["pred_class"] for p in real_preds]
    eval_df["real_start"] = [p["pred_start"] for p in real_preds]
    eval_df["v5_pred"] = [p["pred_class"] for p in v5_preds]
    eval_df["v5_start"] = [p["pred_start"] for p in v5_preds]

    def calc_exact_metrics(pred_col, start_col):
        acc = (eval_df["edit_type"] == eval_df[pred_col]).mean() * 100
        clean_far = (eval_df[eval_df["edit_type"] == "authentic"][pred_col] != "authentic").mean() * 100
        edits = eval_df[eval_df["edit_type"] != "authentic"]
        hits = []
        for _, r in edits.iterrows():
            st = r["start_frame"]
            pst = r[start_col]
            hits.append(int(st >= 0 and pst >= 0 and abs(st - pst) <= 9))
        junc = np.mean(hits) * 100 if hits else 0.0
        return acc, clean_far, junc

    real_acc, real_far, real_junc = calc_exact_metrics("real_pred", "real_start")
    v3_acc, v3_far, v3_junc = calc_exact_metrics("v3_pred", "v3_start")
    v5_acc, v5_far, v5_junc = calc_exact_metrics("v5_pred", "v5_start")

    comp_exact = pd.DataFrame([
        {"Model": "Baseline final_real", "Video Acc": f"{real_acc:.1f}%", "Clean FAR": f"{real_far:.1f}%", "Junction Hit (±0.30s)": f"{real_junc:.1f}%"},
        {"Model": "Baseline final_v3",   "Video Acc": f"{v3_acc:.1f}%",   "Clean FAR": f"{v3_far:.1f}%",   "Junction Hit (±0.30s)": f"{v3_junc:.1f}%"},
        {"Model": "V5 RF V2 (New)",      "Video Acc": f"{v5_acc:.1f}%",   "Clean FAR": f"{v5_far:.1f}%",   "Junction Hit (±0.30s)": f"{v5_junc:.1f}%"},
    ])
    print("\n=== MODEL COMPARISON ON EXACTLY IDENTICAL 120 TEST VIDEOS ===")
    print(comp_exact.to_string(index=False))

    print("\n--- Per-Class Video Recall on Exactly Identical Videos ---")
    for c in ["authentic", "deletion", "duplication", "frame_drop", "insertion", "scene_cut"]:
        sub = eval_df[eval_df["edit_type"] == c]
        r_real = (sub["real_pred"] == c).mean() * 100
        r_v3 = (sub["v3_pred"] == c).mean() * 100
        r_v5 = (sub["v5_pred"] == c).mean() * 100
        print(f"  {c:<14}: final_real={r_real:5.1f}% | final_v3={r_v3:5.1f}% | V5 RF V2={r_v5:5.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1 CANDIDATE DETECTOR AUDIT ON CV FOLDS
# ─────────────────────────────────────────────────────────────────────────────

def audit_stage1():
    print("\n" + "=" * 80)
    print("STAGE 1 CANDIDATE JUNCTION DETECTOR AUDIT (Recall & False Candidate Rate)")
    print("=" * 80)

    edit_pos = load_edit_positions()
    manifest = pd.read_csv(MANIFEST_PATH)
    test_fold0 = manifest[manifest["fold"] == 0]

    os.environ["MODEL_SET"] = "final_v3"
    cut_v3, _, thr_v3 = get_models()

    classes = ["authentic", "deletion", "duplication", "frame_drop", "insertion", "scene_cut"]
    recalls = defaultdict(list)
    cand_counts = defaultdict(list)

    for c in classes:
        sub = test_fold0[test_fold0["edit_type"] == c].head(20)
        for _, r in sub.iterrows():
            st, en = get_htvd_ground_truth(r["path"], edit_pos) if r["domain"] == "htvd_disk" else (int(r["start_frame"]), int(r["end_frame"]))
            stem = Path(r["video"]).stem
            feats = get_cached_features(stem)
            if feats is None: continue

            X_stack = build_stacked_features(feats, w=15)
            p_cut = cut_v3.predict_proba(X_stack)[:, 1]
            z = compute_robust_z(feats[:, 2])

            raw_cuts = pick_evidence_cuts(p_cut, z, thresh_cut=0.35, thresh_z=15.0, min_distance=9)
            cand_counts[c].append(len(raw_cuts))

            if c == "authentic":
                recalls[c].append(1 if len(raw_cuts) == 0 else 0)
            else:
                hit = 0
                for c_pos in raw_cuts:
                    if abs(c_pos - st) <= 9 or (en >= 0 and abs(c_pos - en) <= 9):
                        hit = 1
                        break
                recalls[c].append(hit)

    print(f"\n{'Class':<14} {'Stage-1 Junction Recall (±0.30s)':>32} {'Mean Candidates / Video':>26}")
    for c in classes:
        rec = np.mean(recalls[c]) * 100 if recalls[c] else 0.0
        n_cands = np.mean(cand_counts[c]) if cand_counts[c] else 0.0
        print(f"  {c:<14} {rec:30.1f}% {n_cands:24.2f}")


def main():
    item3_separability()
    item4_baseline_comparison()
    audit_stage1()

if __name__ == "__main__":
    main()
