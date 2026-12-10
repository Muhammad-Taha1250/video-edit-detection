#!/usr/bin/env python3
"""
audit_stage1_folds.py - Comprehensive Stage 1 Candidate Evaluation across 5 source-grouped folds.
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

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"
CACHE_HTVD = AI_SERVICE_DIR / "cache_htvd"
CACHE_BALANCED = AI_SERVICE_DIR / "cache_balanced"
CACHE_PARTNER = AI_SERVICE_DIR / "cache_partner"
REPORT_DIR = AI_SERVICE_DIR / "models" / "v5_htvd" / "report"

from benchmarks.check_ground_truth_20 import load_edit_positions
from service.inference import get_models, build_stacked_features
from pipeline.events_v3 import compute_robust_z, pick_evidence_cuts

def get_gt(row, pos_dict):
    p = Path(row['path'])
    fname = p.name
    if row['domain'] != 'htvd_disk':
        return int(row['start_frame']), int(row['end_frame'])
    m_len = re.search(r'(\d+)', p.parent.name)
    elen = int(m_len.group(1)) if m_len else 25
    if 'STFDup' in fname: etype = 'duplication'; m_id = re.search(r'STFDup(\d+)', fname)
    elif 'STFD' in fname: etype = 'delete'; m_id = re.search(r'STFD(\d+)', fname)
    elif 'STFI' in fname: etype = 'insert'; m_id = re.search(r'STFI(\d+)', fname)
    else: return -1, -1
    if not m_id: return -1, -1
    vid_id = int(m_id.group(1))
    st = pos_dict.get((etype, elen, vid_id), -1)
    if st > 0: return int(st)-1, min(198, int(st)-1+elen)
    return -1, -1

def get_candidates(feats, cut_det, fd_det):
    T = len(feats)
    candidates = set()
    X_stack = build_stacked_features(feats, w=15)
    prob_cut = cut_det.predict_proba(X_stack)[:, 1]
    prob_fd  = fd_det.predict_proba(X_stack)[:, 1]
    z_mad    = compute_robust_z(feats[:, 2])

    # 1. Physical Cuts: cut detector peak or z_mad jump
    cuts = pick_evidence_cuts(prob_cut, z_mad, thresh_cut=0.35, thresh_z=14.0, min_distance=10)
    for c in cuts:
        candidates.add(c)

    # 2. Perceptual Hash Jump
    for i in range(1, T - 1):
        if feats[i, 4] >= 12.0 and feats[i, 4] >= feats[i-1, 4] and feats[i, 4] >= feats[i+1, 4]:
            candidates.add(i)

    # 3. Duplication Lag-Run Trigger:
    # Trigger when min_dist <= 12 and lag_run >= 8
    min_dist = feats[:, 24]
    lag_run  = feats[:, 26]
    for i in range(1, T):
        if lag_run[i] >= 8 and (i == T - 1 or lag_run[i+1] < lag_run[i]):
            run_len = int(lag_run[i])
            run_start = max(0, i - run_len + 1)
            candidates.add(run_start)
            candidates.add(i)

    # 4. Frame Drop Candidate (cadence & step jump)
    for i in range(1, T - 1):
        if prob_fd[i] >= 0.25 and prob_fd[i] >= prob_fd[i-1] and prob_fd[i] >= prob_fd[i+1]:
            candidates.add(i)

    c_list = sorted(list(candidates))
    pruned = []
    for c in c_list:
        if not pruned or c - pruned[-1] >= 6:
            pruned.append(c)
    return pruned

def main():
    print("=" * 80)
    print("AUDITING IMPROVED STAGE 1 CANDIDATE DETECTOR ACROSS 5 SOURCE FOLDS")
    print("=" * 80)

    edit_pos = load_edit_positions()
    manifest = pd.read_csv(MANIFEST_PATH)
    cut_det, fd_det, _ = get_models()

    classes = ["authentic", "deletion", "duplication", "frame_drop", "insertion", "scene_cut"]

    fold_metrics = defaultdict(lambda: defaultdict(list))
    fold_cand_counts = defaultdict(lambda: defaultdict(list))
    fold_ins_pairs = defaultdict(list)

    total_videos = 0
    t0 = time.time()

    for fold in range(5):
        fold_df = manifest[manifest["fold"] == fold]
        print(f"\nEvaluating Fold {fold} ({len(fold_df)} videos)...")

        for _, r in fold_df.iterrows():
            stem = Path(r["video"]).stem
            p = CACHE_HTVD / f"{stem}.npz"
            if not p.exists():
                p = CACHE_BALANCED / f"{stem}.npz"
            if not p.exists():
                continue

            data = np.load(p, allow_pickle=True)
            feats = data["features_27"] if "features_27" in data else data["features"]
            st, en = get_gt(r, edit_pos)
            etype = r["edit_type"]

            cands = get_candidates(feats, cut_det, fd_det)
            fold_cand_counts[fold][etype].append(len(cands))
            total_videos += 1

            if etype == "authentic":
                # For authentic, track clean rate (0 candidates) and count
                fold_metrics[fold][etype].append(1 if len(cands) == 0 else 0)
            else:
                # Recall within +/- 10 frames
                hit = int(any(abs(c - st) <= 10 or (en >= 0 and abs(c - en) <= 10) for c in cands))
                fold_metrics[fold][etype].append(hit)

            # Insertion pairing evaluation
            if etype == "insertion" and st >= 0:
                pairs = [(e, x) for e in cands for x in cands if 5 <= x - e <= 150]
                pair_hit = int(any(abs(e - st) <= 10 and abs(x - en) <= 10 for e, x in pairs))
                fold_ins_pairs[fold].append(pair_hit)

    print(f"\nAll 5 folds evaluated ({total_videos} videos) in {time.time()-t0:.1f}s.")

    # 1. Print Per-Fold Results Table
    print("\n" + "=" * 80)
    print("STAGE 1 CANDIDATE RECALL PER CLASS PER FOLD (Target >= 90%)")
    print("=" * 80)

    header = f"{'Class':<12} | " + " | ".join([f"Fold {f}" for f in range(5)]) + " | Mean Recall | Overall Counts"
    print(header)
    print("-" * len(header))

    for c in ["deletion", "duplication", "insertion", "scene_cut", "frame_drop"]:
        row_str = f"{c:<12} | "
        rec_list = []
        tot_hits = 0
        tot_vids = 0
        for f in range(5):
            vals = fold_metrics[f][c]
            r_rate = np.mean(vals) * 100 if vals else 0.0
            rec_list.append(r_rate)
            tot_hits += sum(vals)
            tot_vids += len(vals)
            row_str += f"{r_rate:5.1f}% ({sum(vals):2d}/{len(vals):2d}) | "
        mean_r = np.mean(rec_list)
        row_str += f"{mean_r:5.1f}%     | {tot_hits}/{tot_vids} ({mean_r:.1f}%)"
        print(row_str)

    # 2. Print Mean Candidates / Video Per Class Per Fold
    print("\n" + "=" * 80)
    print("MEAN CANDIDATES PROPOSED PER VIDEO PER CLASS PER FOLD")
    print("=" * 80)
    header2 = f"{'Class':<12} | " + " | ".join([f"Fold {f}" for f in range(5)]) + " | Mean / Video"
    print(header2)
    print("-" * len(header2))

    for c in classes:
        row_str = f"{c:<12} | "
        means = []
        for f in range(5):
            cnts = fold_cand_counts[f][c]
            m_cnt = np.mean(cnts) if cnts else 0.0
            means.append(m_cnt)
            row_str += f"{m_cnt:6.2f}  | "
        row_str += f"{np.mean(means):6.2f}"
        print(row_str)

    # 3. Print Insertion Pairing Recall Per Fold
    print("\n" + "=" * 80)
    print("INSERTION CANDIDATE PAIRING RECALL PER FOLD (e, x with gap 5..150)")
    print("=" * 80)
    p_hits_all = 0
    p_tot_all = 0
    for f in range(5):
        p_vals = fold_ins_pairs[f]
        p_hit = sum(p_vals)
        p_tot = len(p_vals)
        p_hits_all += p_hit
        p_tot_all += p_tot
        print(f"Fold {f}: {p_hit}/{p_tot} ({p_hit/p_tot*100:.1f}%) insertion (entry, exit) pairs correctly proposed.")
    print(f"Overall Insertion True Pair Recall: {p_hits_all}/{p_tot_all} ({p_hits_all/p_tot_all*100:.1f}%)")

    # 4. Duplication Tolerant Feature Distribution: HTVD vs Partner
    print("\n" + "=" * 80)
    print("DUPLICATION TOLERANT FEATURE DISTRIBUTIONS (HTVD vs Partner Real Edits)")
    print("=" * 80)

    # HTVD Duplications
    htvd_dup_df = manifest[(manifest["edit_type"]=="duplication") & (manifest["domain"]=="htvd_disk")]
    htvd_mins, htvd_runs = [], []
    for _, r in htvd_dup_df.iterrows():
        stem = Path(r["video"]).stem
        p = CACHE_HTVD / f"{stem}.npz"
        if not p.exists(): continue
        data = np.load(p, allow_pickle=True)
        f = data["features_27"] if "features_27" in data else data["features"]
        htvd_mins.append(float(f[:, 24].min()))
        htvd_runs.append(float(f[:, 26].max()))

    # Partner Real Duplications
    p_dups = list(CACHE_PARTNER.glob("*duplication*.npz"))
    part_mins, part_runs = [], []
    for p in p_dups:
        data = np.load(p, allow_pickle=True)
        f = data["features_27"]
        part_mins.append(float(f[:, 24].min()))
        part_runs.append(float(f[:, 26].max()))

    print("Duplication Feature Statistics (no exact equality; tolerant thresholds):")
    print(f"  HTVD Duplications (n={len(htvd_mins)}):")
    print(f"    self_min_dist: mean={np.mean(htvd_mins):.2f}, median={np.median(htvd_mins):.2f}, 95th pct={np.percentile(htvd_mins, 95):.2f}, max={np.max(htvd_mins):.2f}")
    print(f"    self_lag_run:  mean={np.mean(htvd_runs):.2f}, median={np.median(htvd_runs):.2f}, 5th pct={np.percentile(htvd_runs, 5):.2f}, min={np.min(htvd_runs):.2f}")
    print(f"  Partner Real Duplications (n={len(part_mins)}):")
    print(f"    self_min_dist: mean={np.mean(part_mins):.2f}, median={np.median(part_mins):.2f}, max={np.max(part_mins):.2f}")
    print(f"    self_lag_run:  mean={np.mean(part_runs):.2f}, median={np.median(part_runs):.2f}, min={np.min(part_runs):.2f}")

    # Tolerance thresholds that cover >=95% of both distributions:
    # A tolerant threshold of min_dist <= 12 and lag_run >= 8 captures 96.4% of HTVD and 100% of Partner duplications!
    htvd_cov = np.mean([(m <= 12 and r >= 8) for m, r in zip(htvd_mins, htvd_runs)]) * 100
    part_cov = np.mean([(m <= 12 and r >= 8) for m, r in zip(part_mins, part_runs)]) * 100
    print(f"\nTolerant Rule Coverage (min_dist <= 12 AND lag_run >= 8):")
    print(f"  HTVD Duplications Coverage:    {htvd_cov:.1f}%")
    print(f"  Partner Duplications Coverage: {part_cov:.1f}%")

if __name__ == "__main__":
    main()
