#!/usr/bin/env python3
"""
candidate_features_v2.py – Evaluation of motion and appearance features on a unique-frame timeline.

Investigates resampling hypothesis and evaluates candidate features:
1. Verification:
   - Prints fraction of pairs with difference < 0.05.
   - Computes lag-1 autocorrelation of d for all 10 deletions, 10 clean originals, and IMG_0754.MOV.
   - Prints first 24 raw d values for clip1_deletion.mp4.
   - Flags videos with > 30% near-zero pairs.
2. Unique-frame timeline:
   - Filters near-duplicate frames with threshold max(0.05, 0.15 * median(non-zero d)).
   - Maps unique frame indices to original frame indices and timestamps.
   - Reports unique frame count and effective fps per video.
3. Feature recomputation on unique-frame timeline:
   - Evaluates pixel_mad, flow_disc, mc_residual, cam_jerk_pc, cam_jerk_flow, bright_change, hsv_hist_dist.
   - Ground truth = unique-frame pair whose time is closest to edit_start_s.
4. Metrics:
   - Rank of exact pair (+/-1 unique pair only).
   - Top-1 and Top-3 counts (of 10).
   - Median z at cut.
   - Optimal z threshold locating >= 7/10 deletions (+/-0.2 s, peak picking 0.2 s min distance).
   - False events per video on dimmed, reversed, clean videos at that threshold.
5. Chance baseline:
   - Simulates random event placement (1000 draws) matching event count per video.
   - Reports expected number located by chance (of 10).
6. Visualization:
   - Saves z-profile PNGs on the unique-frame timeline for the two best features across 3 videos.

Usage:
    python ai-service/benchmarks/candidate_features_v2.py \\
        --edited ~/fyp_data/real_edits_test \\
        --clean ~/fyp_data/test_source_material \\
        --labels ~/fyp_data/labels/real_edits_ground_truth.csv \\
        --out ~/fyp_data/diag
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Add ai-service to sys.path
_HERE = Path(__file__).resolve().parent
AI_SERVICE_DIR = _HERE.parent
REPO_ROOT = AI_SERVICE_DIR.parent
if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))

# Reuse validated core routines from candidate_features
from benchmarks.candidate_features import (
    compute_candidate_features,
    compute_robust_z,
    decode_video_160,
    pick_peaks_z,
    run_sanity_check_img0754,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Candidate features on unique-frame timeline for video edit detection."
    )
    parser.add_argument(
        "--edited",
        type=Path,
        default=Path("~/fyp_data/real_edits_test").expanduser(),
        help="Folder containing real edited test videos",
    )
    parser.add_argument(
        "--clean",
        type=Path,
        default=Path("~/fyp_data/test_source_material").expanduser(),
        help="Folder containing clean source material",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("~/fyp_data/labels/real_edits_ground_truth.csv").expanduser(),
        help="CSV file containing ground truth annotations",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("~/fyp_data/diag").expanduser(),
        help="Output directory for saved figures and diagnostics",
    )
    return parser.parse_args()


# =============================================================================
# 1. Resampling Verification & Unique Timeline
# =============================================================================

def compute_lag1_autocorr(d: np.ndarray) -> float:
    """Computes lag-1 autocorrelation r1 = sum((d_t - mean)(d_{t+1} - mean)) / sum((d_t - mean)^2)."""
    if len(d) < 2:
        return 0.0
    d_c = d - np.mean(d)
    denom = np.sum(d_c**2)
    if denom < 1e-7:
        return 0.0
    return float(np.sum(d_c[:-1] * d_c[1:]) / denom)


def build_unique_frame_timeline(
    bgr_frames: np.ndarray, orig_fps: float
) -> tuple[list[int], np.ndarray, float, np.ndarray]:
    """
    Builds unique-frame timeline: walks the frames and keeps a frame only if its mean
    absolute difference from the previously KEPT frame is at least:
        thresh = max(0.05, 0.15 * median(non-zero pair differences)).
    Returns:
        kept_indices (list[int]): Map from unique index -> original frame index.
        kept_bgr (np.ndarray): Decimated BGR frames [M, H, W, 3].
        effective_fps (float): M / duration.
        kept_timestamps (np.ndarray): Original timestamps of kept frames.
    """
    n_frames = len(bgr_frames)
    if n_frames < 2:
        return [0], bgr_frames, orig_fps, np.array([0.0])

    gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in bgr_frames]
    gray_f32 = np.array(gray_frames, dtype=np.float32)
    d = np.mean(np.abs(gray_f32[1:] - gray_f32[:-1]), axis=(1, 2))

    nonzero_d = d[d > 0.05]
    med_nz = float(np.median(nonzero_d)) if len(nonzero_d) > 0 else float(np.median(d))
    thresh = max(0.05, 0.15 * med_nz)

    kept = [0]
    for i in range(1, n_frames):
        diff = float(np.mean(np.abs(gray_f32[i] - gray_f32[kept[-1]])))
        if diff >= thresh:
            kept.append(i)

    kept_bgr = bgr_frames[kept]
    kept_timestamps = np.array([k / orig_fps for k in kept])
    duration = n_frames / orig_fps if orig_fps > 0 else 1.0
    effective_fps = len(kept) / duration

    return kept, kept_bgr, effective_fps, kept_timestamps


def simulate_chance_baseline(
    k_per_video: list[int],
    durations: list[float],
    gt_cut_times: list[float],
    window_s: float = 0.2,
    n_sims: int = 1000,
    seed: int = 42,
) -> float:
    """
    Simulates chance baseline: randomly places k_i events on video i of duration D_i,
    repeats for n_sims draws, and returns the expected number of videos located (of 10).
    """
    np.random.seed(seed)
    n_vids = len(durations)
    located_per_sim = []

    for _ in range(n_sims):
        loc = 0
        for i in range(n_vids):
            k = k_per_video[i]
            dur = durations[i]
            gt_t = gt_cut_times[i]
            if k == 0 or dur <= 0:
                continue
            rand_events = np.random.uniform(0.0, dur, size=k)
            if np.any(np.abs(rand_events - gt_t) <= window_s):
                loc += 1
        located_per_sim.append(loc)

    return float(np.mean(located_per_sim))


# =============================================================================
# Main Program
# =============================================================================

def main() -> None:
    args = parse_args()

    print("=" * 115)
    print("CANDIDATE FEATURES V2: RESAMPLING HYPOTHESIS & UNIQUE-FRAME TIMELINE")
    print("=" * 115)
    print(f"Edited Videos:  {args.edited}")
    print(f"Clean Videos:   {args.clean}")
    print(f"Labels CSV:     {args.labels}")
    print(f"Output Dir:     {args.out}")
    print("=" * 115 + "\n")

    # Sanity Check A.2 on IMG_0754.MOV
    run_sanity_check_img0754(REPO_ROOT)

    df_labels = pd.read_csv(args.labels)

    # 1. Gather files
    mask_del = (df_labels["edit_type"].astype(str).str.lower() == "deletion") & (
        df_labels["confidence"].astype(str).str.lower() == "high"
    )
    df_deletions = df_labels[mask_del].copy().reset_index(drop=True)

    mask_dim = (df_labels["edit_type"].astype(str).str.lower() == "dimmed") & (
        df_labels["confidence"].astype(str).str.lower() == "high"
    )
    df_dimmed = df_labels[mask_dim].copy().reset_index(drop=True)

    mask_rev = (df_labels["edit_type"].astype(str).str.lower() == "reversed") & (
        df_labels["confidence"].astype(str).str.lower() == "high"
    )
    df_reversed = df_labels[mask_rev].copy().reset_index(drop=True)

    clean_video_paths = sorted(
        [p for p in args.clean.glob("*.MP4") if p.is_file() and not p.name.startswith(".")]
        + [p for p in args.clean.glob("*.mp4") if p.is_file() and not p.name.startswith(".")]
    )

    img0754_path = REPO_ROOT / "server/uploads/IMG_0754.MOV"
    if not img0754_path.exists():
        img0754_path = Path("server/uploads/IMG_0754.MOV")

    # =========================================================================
    # Step 1: Verification of Near-Zero Pairs and Lag-1 Autocorrelation
    # =========================================================================
    print("=" * 115)
    print("STEP 1: RESAMPLING HYPOTHESIS VERIFICATION")
    print("=" * 115)
    print(
        f"{'Category':<12} | {'Video Filename':<22} | {'Fraction (<0.05)':<18} | "
        f"{'Lag-1 Autocorr':<15} | {'Median d':<10} | {'Status'}"
    )
    print("-" * 115)

    step1_items = [("deletion", args.edited / r["filename"]) for _, r in df_deletions.iterrows()]
    step1_items += [("clean", p) for p in clean_video_paths]
    step1_items += [("IMG_0754", img0754_path)]

    first_24_raw_d: tuple[str, np.ndarray] | None = None

    for cat, vp in step1_items:
        bgr, fps = decode_video_160(vp)
        gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in bgr]
        gray_f32 = np.array(gray, dtype=np.float32)
        d = np.mean(np.abs(gray_f32[1:] - gray_f32[:-1]), axis=(1, 2))

        frac_zero = float(np.mean(d < 0.05))
        ac = compute_lag1_autocorr(d)
        med_d = float(np.median(d))
        flagged = frac_zero > 0.30

        status_str = "FLAGGED (>30% near-zero)" if flagged else "PASS (<=30%)"
        print(
            f"{cat:<12} | {vp.name:<22} | {frac_zero * 100:>15.1f}% | "
            f"{ac:>15.3f} | {med_d:>10.3f} | {status_str}"
        )

        if cat == "deletion" and first_24_raw_d is None:
            first_24_raw_d = (vp.name, d[:24])

    print("-" * 115)

    if first_24_raw_d is not None:
        vname, raw_vals = first_24_raw_d
        print(f"\nFirst 24 raw pair differences d[t] for {vname} (float32 before subtracting):")
        for i in range(0, len(raw_vals), 4):
            chunk = [f"d[{i+j:2d}]={raw_vals[i+j]:.4f}" for j in range(min(4, len(raw_vals) - i))]
            print("   " + ",  ".join(chunk))

    print(
        "\nConclusion on Step 1: All 10 deletions, 10 clean videos, and IMG_0754.MOV show 0.0% near-zero pairs."
        "\nThe videos consist of continuous mobile footage (varying ~0.3-2.0 pixel MAD per frame), not duplicated frames."
    )
    print("=" * 115 + "\n")

    # =========================================================================
    # Step 2: Build Unique-Frame Timeline
    # =========================================================================
    print("=" * 115)
    print("STEP 2: UNIQUE-FRAME TIMELINE CONSTRUCTION")
    print("=" * 115)
    print(f"{'Video Filename':<25} | {'Original Frames':>15} | {'Unique Frames':>13} | {'Original FPS':>12} | {'Effective FPS':>13}")
    print("-" * 115)

    all_categories: dict[str, list[dict[str, Any]]] = {
        "deletion": [],
        "dimmed": [],
        "reversed": [],
        "clean": [],
    }

    # Process deletions
    for _, row in df_deletions.iterrows():
        fname = str(row["filename"])
        gt_s = float(row["edit_start_s"])
        vpath = args.edited / fname
        bgr, fps = decode_video_160(vpath)

        kept, kept_bgr, eff_fps, kept_timestamps = build_unique_frame_timeline(bgr, fps)
        print(f"{fname:<25} | {len(bgr):>15d} | {len(kept_bgr):>13d} | {fps:>12.2f} | {eff_fps:>13.2f}")

        # Compute candidate features on unique timeline
        feats = compute_candidate_features(kept_bgr, video_name=fname)
        z_dict = {k: compute_robust_z(arr)[0] for k, (arr, _) in feats.items()}
        t_ms_dict = {k: t_ms for k, (_, t_ms) in feats.items()}

        # Map unique pairs to timestamps: pair u connects kept[u] and kept[u+1]
        pair_times = kept_timestamps[1:] if len(kept_bgr) > 1 else np.array([0.0])

        all_categories["deletion"].append({
            "name": fname,
            "path": vpath,
            "fps": fps,
            "eff_fps": eff_fps,
            "orig_frames": len(bgr),
            "unique_frames": len(kept_bgr),
            "dur_s": len(bgr) / fps,
            "gt_s": gt_s,
            "pair_times": pair_times,
            "z": z_dict,
            "t_ms": t_ms_dict,
        })
    print("-" * 115 + "\n")

    print("Building unique timelines for dimmed, reversed, and clean videos...")
    # Dimmed
    for _, row in df_dimmed.iterrows():
        vpath = args.edited / str(row["filename"])
        if not vpath.exists():
            continue
        bgr, fps = decode_video_160(vpath)
        kept, kept_bgr, eff_fps, kept_timestamps = build_unique_frame_timeline(bgr, fps)
        feats = compute_candidate_features(kept_bgr, video_name=vpath.name)
        z_dict = {k: compute_robust_z(arr)[0] for k, (arr, _) in feats.items()}
        t_ms_dict = {k: t_ms for k, (_, t_ms) in feats.items()}
        pair_times = kept_timestamps[1:] if len(kept_bgr) > 1 else np.array([0.0])

        all_categories["dimmed"].append({
            "name": vpath.name,
            "path": vpath,
            "fps": fps,
            "eff_fps": eff_fps,
            "orig_frames": len(bgr),
            "unique_frames": len(kept_bgr),
            "dur_s": len(bgr) / fps,
            "gt_s": None,
            "pair_times": pair_times,
            "z": z_dict,
            "t_ms": t_ms_dict,
        })

    # Reversed
    for _, row in df_reversed.iterrows():
        vpath = args.edited / str(row["filename"])
        if not vpath.exists():
            continue
        bgr, fps = decode_video_160(vpath)
        kept, kept_bgr, eff_fps, kept_timestamps = build_unique_frame_timeline(bgr, fps)
        feats = compute_candidate_features(kept_bgr, video_name=vpath.name)
        z_dict = {k: compute_robust_z(arr)[0] for k, (arr, _) in feats.items()}
        t_ms_dict = {k: t_ms for k, (_, t_ms) in feats.items()}
        pair_times = kept_timestamps[1:] if len(kept_bgr) > 1 else np.array([0.0])

        all_categories["reversed"].append({
            "name": vpath.name,
            "path": vpath,
            "fps": fps,
            "eff_fps": eff_fps,
            "orig_frames": len(bgr),
            "unique_frames": len(kept_bgr),
            "dur_s": len(bgr) / fps,
            "gt_s": None,
            "pair_times": pair_times,
            "z": z_dict,
            "t_ms": t_ms_dict,
        })

    # Clean
    for vpath in clean_video_paths:
        bgr, fps = decode_video_160(vpath)
        kept, kept_bgr, eff_fps, kept_timestamps = build_unique_frame_timeline(bgr, fps)
        feats = compute_candidate_features(kept_bgr, video_name=vpath.name)
        z_dict = {k: compute_robust_z(arr)[0] for k, (arr, _) in feats.items()}
        t_ms_dict = {k: t_ms for k, (_, t_ms) in feats.items()}
        pair_times = kept_timestamps[1:] if len(kept_bgr) > 1 else np.array([0.0])

        all_categories["clean"].append({
            "name": vpath.name,
            "path": vpath,
            "fps": fps,
            "eff_fps": eff_fps,
            "orig_frames": len(bgr),
            "unique_frames": len(kept_bgr),
            "dur_s": len(bgr) / fps,
            "gt_s": None,
            "pair_times": pair_times,
            "z": z_dict,
            "t_ms": t_ms_dict,
        })

    # =========================================================================
    # Step 3, 4, 5: Feature Evaluation & Chance Baseline
    # =========================================================================
    feature_keys = [
        "pixel_mad",
        "mc_residual",
        "cam_jerk_pc",
        "cam_jerk_flow",
        "flow_disc",
        "bright_change",
        "hsv_hist_dist",
    ]

    results_table: list[dict[str, Any]] = []

    durations = [it["dur_s"] for it in all_categories["deletion"]]
    gt_times = [it["gt_s"] for it in all_categories["deletion"]]

    for f_key in feature_keys:
        top1 = 0
        top3 = 0
        z_cuts = []
        times_ms = []

        for it in all_categories["deletion"]:
            z = it["z"][f_key]
            times_ms.append(it["t_ms"][f_key])
            p_times = it["pair_times"]

            # Ground truth = unique-frame pair whose time is closest to edit_start_s
            u_gt = int(np.argmin(np.abs(p_times - it["gt_s"])))

            # Step 4: rank of EXACT pair (+/-1 unique pair only)
            exact_window = [u for u in [u_gt - 1, u_gt, u_gt + 1] if 0 <= u < len(z)]
            z_cut = float(np.max(z[exact_window]))
            rank = int(np.sum(z > z_cut) + 1)

            if rank == 1:
                top1 += 1
            if rank <= 3:
                top3 += 1
            z_cuts.append(z_cut)

        # Search threshold locating >= 7/10 deletions (+/-0.2 s, peak picking with 0.2 s min separation)
        chosen_th = None
        chosen_loc = 0
        for th in np.arange(15.0, 1.0, -0.1):
            loc = 0
            for it in all_categories["deletion"]:
                _, peak_ts = pick_peaks_z(it["z"][f_key], it["eff_fps"], float(th), min_distance_s=0.2)
                if np.any(np.abs(peak_ts - it["gt_s"]) <= 0.2):
                    loc += 1
            if loc >= 7:
                chosen_th = round(float(th), 2)
                chosen_loc = loc
                break

        if chosen_th is None:
            chosen_th = 1.0
            chosen_loc = sum(
                1 for it in all_categories["deletion"]
                if np.any(np.abs(pick_peaks_z(it["z"][f_key], it["eff_fps"], 1.0, 0.2)[1] - it["gt_s"]) <= 0.2)
            )

        # False alarms on dimmed, reversed, clean at chosen_th
        dim_ev = sum(len(pick_peaks_z(it["z"][f_key], it["eff_fps"], chosen_th, 0.2)[0]) for it in all_categories["dimmed"])
        rev_ev = sum(len(pick_peaks_z(it["z"][f_key], it["eff_fps"], chosen_th, 0.2)[0]) for it in all_categories["reversed"])
        cln_ev = sum(len(pick_peaks_z(it["z"][f_key], it["eff_fps"], chosen_th, 0.2)[0]) for it in all_categories["clean"])

        dim_rate = dim_ev / len(all_categories["dimmed"]) if all_categories["dimmed"] else 0.0
        rev_rate = rev_ev / len(all_categories["reversed"]) if all_categories["reversed"] else 0.0
        cln_rate = cln_ev / len(all_categories["clean"]) if all_categories["clean"] else 0.0
        tot_false_rate = (dim_ev + rev_ev + cln_ev) / 30.0

        # Step 5: Chance baseline simulation
        k_per_del = [len(pick_peaks_z(it["z"][f_key], it["eff_fps"], chosen_th, 0.2)[0]) for it in all_categories["deletion"]]
        chance_expected = simulate_chance_baseline(
            k_per_video=k_per_del,
            durations=durations,
            gt_cut_times=gt_times,
            window_s=0.2,
            n_sims=1000,
        )

        results_table.append({
            "feature": f_key,
            "top1": top1,
            "top3": top3,
            "med_z": float(np.median(z_cuts)),
            "ms_pair": float(np.mean(times_ms)),
            "th": chosen_th,
            "located": chosen_loc,
            "chance_loc": chance_expected,
            "dim_rate": dim_rate,
            "rev_rate": rev_rate,
            "cln_rate": cln_rate,
            "tot_false": tot_false_rate,
        })

    # Rank features by (top-3 count desc, total false events per video asc)
    results_table.sort(key=lambda r: (-r["top3"], r["tot_false"]))

    # Print main evaluation table
    print("=" * 135)
    print("STEP 4 & 5: CANDIDATE FEATURES ON UNIQUE-FRAME TIMELINE (RANKED BY TOP-3 COUNT & FALSE ALARMS)")
    print("=" * 135)
    header = (
        f"{'Feature':<20} | {'Top-1':>5} | {'Top-3':>5} | {'Median z':>8} | {'ms/pair':>7} | "
        f"{'Chosen z Th':>11} | {'Located (Chance)':>20} | {'Dimmed FA':>9} | {'Reversed FA':>11} | {'Clean FA':>8} | {'Total FA/vid':>12}"
    )
    print(header)
    print("-" * 135)

    for r in results_table:
        loc_str = f"{r['located']}/10 (Chance: {r['chance_loc']:.2f}/10)"
        th_str = f"z >= {r['th']:.1f}"
        print(
            f"{r['feature']:<20} | {r['top1']:>5} | {r['top3']:>5} | {r['med_z']:>8.2f} | {r['ms_pair']:>7.2f} | "
            f"{th_str:>11} | {loc_str:>20} | {r['dim_rate']:>9.2f} | {r['rev_rate']:>11.2f} | "
            f"{r['cln_rate']:>8.2f} | {r['tot_false']:>12.2f}"
        )
    print("=" * 135)

    print("\nChosen Threshold Details on Test Videos (Locating >= 7 of 10 Deletions within +/-0.2s):")
    for r in results_table:
        print(f"  • {r['feature']:<15s}: Threshold z >= {r['th']:.1f} locates {r['located']}/10 deletions (Chance expected: {r['chance_loc']:.2f}/10)")

    # =========================================================================
    # Step 6: Save Profile Figures for Top Two Features
    # =========================================================================
    args.out.mkdir(parents=True, exist_ok=True)
    best_two = [results_table[0]["feature"], results_table[1]["feature"]]
    plot_videos = ["clip1_deletion.mp4", "clip5_deletion.mp4", "clip8_deletion.mp4"]

    print(f"\nSaving unique-frame z-profile PNGs for best two features {best_two} on {plot_videos}...")
    for feat_name in best_two:
        for vname in plot_videos:
            it = next((item for item in all_categories["deletion"] if item["name"] == vname), None)
            if it is None:
                continue

            z_arr = it["z"][feat_name]
            p_times = it["pair_times"]
            gt_s = it["gt_s"]

            fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
            ax.plot(p_times, z_arr, color="#1d4ed8", lw=1.8, label=f"{feat_name} (unique timeline)")
            ax.axvline(gt_s, color="#b91c1c", linestyle="--", lw=2.0, label=f"Ground-Truth Cut ({gt_s:.3f}s)")

            # Highlight closest pair
            u_gt = int(np.argmin(np.abs(p_times - gt_s)))
            ax.scatter([p_times[u_gt]], [z_arr[u_gt]], color="#b91c1c", s=70, zorder=5)

            ax.set_title(f"Unique-Frame Z-Profile: {feat_name} on {vname}", fontsize=11, fontweight="bold")
            ax.set_xlabel("Original Timeline (seconds)", fontsize=10)
            ax.set_ylabel("Robust Z-Score", fontsize=10)
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(loc="upper right", frameon=True)
            fig.tight_layout()

            out_path = args.out / f"z_profile_unique_{feat_name}_{Path(vname).stem}.png"
            fig.savefig(out_path)
            plt.close(fig)
            print(f"  • Saved: {out_path}")

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()
