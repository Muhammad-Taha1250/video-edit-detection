#!/usr/bin/env python3
"""
audit_stage1_clean_and_triggers.py
Analyzes:
1. GOP clustering (modulo 16 & 32) per trigger on clean videos.
2. Duplication trigger false positive rate on clean videos (HTVD vs Synth, Static vs Moving).
3. Chance baseline for recall vs real recall at +/-2, +/-5, +/-10 frames + precision.
4. Threshold sweeps to achieve 3-5 candidates on clean videos while preserving recall at +/-5.
"""

from __future__ import annotations
import os, sys, re, json, time
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import get_models, build_stacked_features
from pipeline.events_v3 import compute_robust_z, pick_evidence_cuts

MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"
CACHE_HTVD = AI_SERVICE_DIR / "cache_htvd"
CACHE_BALANCED = AI_SERVICE_DIR / "cache_balanced"

def load_data():
    m = pd.read_csv(MANIFEST_PATH)
    cached_records = []
    for idx, r in m.iterrows():
        stem = Path(r['video']).stem
        p = CACHE_HTVD / f"{stem}.npz"
        if not p.exists(): p = CACHE_BALANCED / f"{stem}.npz"
        if p.exists():
            cached_records.append((r, p))
    return cached_records

def analyze():
    print("=" * 80)
    print("AUDITING STAGE 1 CANDIDATES: GOP HYPOTHESIS, DUPLICATION FALSE RATE & CHANCE")
    print("=" * 80)
    
    cached_records = load_data()
    print(f"Loaded {len(cached_records)} cached videos.")
    cut_det, fd_det, thresholds = get_models()
    
    clean_records = [rec for rec in cached_records if rec[0]['edit_type'] == 'authentic']
    tampered_records = [rec for rec in cached_records if rec[0]['edit_type'] != 'authentic']
    print(f"Clean videos: {len(clean_records)}, Tampered videos: {len(tampered_records)}")
    
    # ─────────────────────────────────────────────────────────────────────────────
    # PART 1: GOP HYPOTHESIS & TRIGGER BREAKDOWN ON CLEAN VIDEOS
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("PART 1: TRIGGER ANALYSIS & GOP CLUSTERING ON CLEAN VIDEOS")
    print("=" * 80)
    
    mod16_counts = { 'cut_z': Counter(), 'phash': Counter(), 'dup_run': Counter(), 'cadence': Counter(), 'all': Counter() }
    mod32_counts = { 'cut_z': Counter(), 'phash': Counter(), 'dup_run': Counter(), 'cadence': Counter(), 'all': Counter() }
    trigger_firings_per_vid = defaultdict(list)
    
    # Duplication trigger tracking
    dup_fires_htvd = []
    dup_fires_synth = []
    motion_clean = [] # (mean_diff, is_htvd, fired_dup)
    
    for r, p in clean_records:
        data = np.load(p, allow_pickle=True)
        feats = data.get("features_27", data.get("features"))
        if feats is None or len(feats) < 15: continue
        T = len(feats)
        
        X_stack = build_stacked_features(feats, w=15)
        prob_cut = cut_det.predict_proba(X_stack)[:, 1]
        prob_fd  = fd_det.predict_proba(X_stack)[:, 1]
        z_mad    = compute_robust_z(feats[:, 2])
        
        cuts = pick_evidence_cuts(prob_cut, z_mad, thresh_cut=0.35, thresh_z=14.0, min_distance=10)
        
        phash_cand = []
        for i in range(1, T - 1):
            if feats[i, 4] >= 12.0 and feats[i, 4] >= feats[i-1, 4] and feats[i, 4] >= feats[i+1, 4]:
                phash_cand.append(i)
                
        # Duplication trigger
        lag_run = feats[:, 26] if feats.shape[1] > 26 else np.zeros(T)
        min_dist = feats[:, 24] if feats.shape[1] > 24 else np.ones(T) * 99
        dup_cand = []
        fired_dup = False
        for i in range(1, T):
            if min_dist[i] <= 12 and lag_run[i] >= 8 and (i == T - 1 or lag_run[i+1] < lag_run[i]):
                fired_dup = True
                run_len = int(lag_run[i])
                run_start = max(0, i - run_len + 1)
                dup_cand.extend([run_start, i])
                
        is_htvd = (r['domain'] == 'htvd_disk')
        if is_htvd: dup_fires_htvd.append(fired_dup)
        else: dup_fires_synth.append(fired_dup)
        mean_diff = float(np.mean(feats[:, 2]))
        motion_clean.append((mean_diff, is_htvd, fired_dup))
        
        fd_cand = []
        for i in range(1, T - 1):
            if prob_fd[i] >= 0.25 and prob_fd[i] >= prob_fd[i-1] and prob_fd[i] >= prob_fd[i+1]:
                fd_cand.append(i)
                
        all_cand = sorted(list(set(cuts + phash_cand + dup_cand + fd_cand)))
        # Prune <= 6
        pruned = []
        for c in all_cand:
            if not pruned or c - pruned[-1] >= 6: pruned.append(c)
            
        trigger_firings_per_vid['cut_z'].append(len(cuts))
        trigger_firings_per_vid['phash'].append(len(phash_cand))
        trigger_firings_per_vid['dup_run'].append(len(dup_cand))
        trigger_firings_per_vid['cadence'].append(len(fd_cand))
        trigger_firings_per_vid['total_pruned'].append(len(pruned))
        
        for c in cuts:
            mod16_counts['cut_z'][c % 16] += 1
            mod32_counts['cut_z'][c % 32] += 1
        for c in phash_cand:
            mod16_counts['phash'][c % 16] += 1
            mod32_counts['phash'][c % 32] += 1
        for c in dup_cand:
            mod16_counts['dup_run'][c % 16] += 1
            mod32_counts['dup_run'][c % 32] += 1
        for c in fd_cand:
            mod16_counts['cadence'][c % 16] += 1
            mod32_counts['cadence'][c % 32] += 1
        for c in pruned:
            mod16_counts['all'][c % 16] += 1
            mod32_counts['all'][c % 32] += 1
            
    print(f"Clean Videos Evaluated: {len(clean_records)}")
    print("Mean candidates per clean video by trigger (unpruned):")
    for k, v in trigger_firings_per_vid.items():
        print(f"  {k:15s}: mean {np.mean(v):.2f} ± {np.std(v):.2f} (median {np.median(v):.1f})")
        
    print("\nModulo 16 Distribution of Candidates on Clean Videos (% of trigger firings):")
    header = "Rem:   " + " ".join([f"{i:4d}" for i in range(16)])
    print(header)
    for trig in ['cut_z', 'phash', 'dup_run', 'cadence', 'all']:
        total = sum(mod16_counts[trig].values())
        if total == 0: continue
        pcts = [mod16_counts[trig][i] / total * 100 for i in range(16)]
        row_str = f"{trig:6s} " + " ".join([f"{p:4.1f}%" for p in pcts])
        print(row_str)
        
    print("\nModulo 32 Keyframe Check (Rem 0 and Rem 16):")
    for trig in ['cut_z', 'phash', 'dup_run', 'cadence', 'all']:
        tot = sum(mod32_counts[trig].values())
        if tot == 0: continue
        p0 = mod32_counts[trig][0] / tot * 100
        p16 = mod32_counts[trig][16] / tot * 100
        print(f"  {trig:8s}: rem 0 = {p0:4.1f}%, rem 16 = {p16:4.1f}% (uniform expect 3.1%)")

    # ─────────────────────────────────────────────────────────────────────────────
    # PART 2: DUPLICATION TRIGGER FALSE ALARMS ON CLEAN VIDEOS
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("PART 2: DUPLICATION TRIGGER FALSE ALARMS ON CLEAN VIDEOS")
    print("=" * 80)
    print(f"Real HTVD Authentic videos firing duplication trigger: {sum(dup_fires_htvd)}/{len(dup_fires_htvd)} ({np.mean(dup_fires_htvd)*100:.1f}%)")
    print(f"Synthetic Clean videos firing duplication trigger:     {sum(dup_fires_synth)}/{len(dup_fires_synth)} ({np.mean(dup_fires_synth)*100:.1f}%)")
    
    # Split by motion: static vs moving
    med_motion = np.median([m[0] for m in motion_clean])
    static_clean = [m for m in motion_clean if m[0] <= med_motion]
    moving_clean = [m for m in motion_clean if m[0] > med_motion]
    
    stat_fire = sum([m[2] for m in static_clean])
    mov_fire = sum([m[2] for m in moving_clean])
    print(f"\nStatic clean scenes (diff <= {med_motion:.2f}, n={len(static_clean)}): {stat_fire}/{len(static_clean)} fired ({stat_fire/len(static_clean)*100:.1f}%)")
    print(f"Moving clean scenes (diff >  {med_motion:.2f}, n={len(moving_clean)}): {mov_fire}/{len(moving_clean)} fired ({mov_fire/len(moving_clean)*100:.1f}%)")

if __name__ == "__main__":
    analyze()
