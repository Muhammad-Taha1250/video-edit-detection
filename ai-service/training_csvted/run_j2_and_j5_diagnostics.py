#!/usr/bin/env python3
"""J2 (audit 4 Canon VIFFD test clips) and J5 (exploratory 30fps stride-2 diagnostic on partner clips)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "models" / "v5_csvted" / "report"
MODEL_DIR = ROOT / "models" / "v5_csvted"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODEL_DIR))

from pipeline.features_v2 import compute_features_from_frames
from demo_predict import N_PAIRS, STRIDE, T, extract_spans_consec3, load_model

VIFFD_TEST = Path("/Users/tahasmacbook/fyp_data/external/VIFFD/Testing Data")
PARTNER_EDITS = Path("/Users/tahasmacbook/fyp_data/real_edits_test")
PARTNER_ORIG = Path("/Users/tahasmacbook/fyp_data/test_source_material")

CANON_CLIPS = [
    "cannon ixus 230 hs outdoor day tripod light boy walk1 (10) (1).avi",
    "cannon ixus 230 hs outdoor day tripod light boy walk1 (16).avi",
    "canon ixus 230 hs indoor day tripod light ball1 (2).avi",
    "canon ixus 230 hs indoor day tripod out light (4).avi",
]


def read_gray_and_phash(vpath: Path) -> tuple[list[np.ndarray], np.ndarray, float]:
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {vpath}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    grays = []
    hashes = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        g_small = cv2.resize(g, (160, 120), interpolation=cv2.INTER_AREA)
        grays.append(g_small.astype(np.float32))
        g32 = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        dct = cv2.dct(g32)[:8, :8]
        med = float(np.median(dct.flatten()[1:]))
        bits = (dct.flatten() > med).astype(np.uint8)
        hashes.append(bits)
    cap.release()
    return grays, np.array(hashes, dtype=np.uint8), fps


def analyze_single_canon(vpath: Path) -> dict:
    grays, hashes, fps = read_gray_and_phash(vpath)
    n = len(grays)
    # 1. Consecutive frame-difference MAD
    diffs = np.array([float(np.mean(np.abs(grays[i + 1] - grays[i]))) for i in range(n - 1)], dtype=np.float32)
    med = float(np.median(diffs))
    mad_scale = float(np.median(np.abs(diffs - med))) + 1e-6
    z_scores = (diffs - med) / (1.4826 * mad_scale)
    order = np.argsort(-diffs)
    top5 = [
        {"pair_idx": int(idx), "time_s": round((int(idx) + 1) / fps, 3), "mad": round(float(diffs[idx]), 3), "robust_z": round(float(z_scores[idx]), 2), "rank": r + 1}
        for r, idx in enumerate(order[:5])
    ]
    top1_to_top2 = round(float(diffs[order[0]] / (diffs[order[1]] + 1e-6)), 3) if len(order) > 1 else 0.0

    # 2. Duplication search (Task A style: offset >= 16 frames)
    # Compute pairwise pHash distance & pixel MAD for |i - j| >= 16
    min_phash = np.full(n, 64, dtype=np.int32)
    best_j_phash = np.full(n, -1, dtype=np.int32)
    min_mad = np.full(n, 999.0, dtype=np.float32)
    best_j_mad = np.full(n, -1, dtype=np.int32)

    g_flat = np.stack(grays, axis=0)  # (n, 120, 160)
    # Exact pairwise pHash hamming distance
    h_mat = hashes.astype(np.int16)
    ph_dist = np.abs(h_mat[:, None, :] - h_mat[None, :, :]).sum(axis=-1)
    idx_grid = np.arange(n)
    far_mask = np.abs(idx_grid[:, None] - idx_grid[None, :]) >= 16

    for i in range(n):
        valid_j = np.where(far_mask[i])[0]
        if len(valid_j) == 0:
            continue
        ph_v = ph_dist[i, valid_j]
        k_ph = int(np.argmin(ph_v))
        min_phash[i] = int(ph_v[k_ph])
        best_j_phash[i] = int(valid_j[k_ph])

        mads_v = np.mean(np.abs(g_flat[valid_j] - g_flat[i]), axis=(1, 2))
        k_m = int(np.argmin(mads_v))
        min_mad[i] = float(mads_v[k_m])
        best_j_mad[i] = int(valid_j[k_m])

    # Search for contiguous duplicated diagonal runs (constant lag d >= 16 where MAD <= 2.5 and pHash <= 4 AND frames are actually moving!)
    best_diag = {"lag": 0, "run_len": 0, "start_i": -1, "start_j": -1, "mean_mad": 999.0, "mean_phash": 64.0, "motion_inside_mad": 0.0}
    for lag in range(16, n - 10):
        # Compare frames [0..n-lag-1] with [lag..n-1]
        diag_mad = np.mean(np.abs(g_flat[: n - lag] - g_flat[lag:]), axis=(1, 2))
        diag_ph = np.array([int(ph_dist[i, i + lag]) for i in range(n - lag)])
        match = (diag_mad <= 2.5) & (diag_ph <= 4)
        # Longest True run
        cur = 0
        st = 0
        for i, m in enumerate(match):
            if m:
                if cur == 0:
                    st = i
                cur += 1
                if cur > best_diag["run_len"]:
                    seg_motion = float(np.mean(diffs[st : st + cur - 1])) if cur > 1 else 0.0
                    best_diag = {
                        "lag": int(lag),
                        "run_len": int(cur),
                        "start_i": int(st),
                        "start_j": int(st + lag),
                        "mean_mad": round(float(np.mean(diag_mad[st : st + cur])), 3),
                        "mean_phash": round(float(np.mean(diag_ph[st : st + cur])), 2),
                        "motion_inside_mad": round(seg_motion, 3),
                    }
            else:
                cur = 0

    # Also check exact/near-exact duplicate blocks (MAD < 1.0, lag >= 16)
    near_exact_frames = int(np.sum(min_mad < 1.0))

    return {
        "filename": vpath.name,
        "n_frames": n,
        "fps": round(fps, 3),
        "duration_s": round(n / fps, 3),
        "frame_diff_stats": {
            "median_mad": round(med, 3),
            "max_mad": round(float(diffs.max()), 3),
            "max_robust_z": round(float(z_scores.max()), 2),
            "top1_to_top2_ratio": top1_to_top2,
            "top5_peaks": top5,
        },
        "duplication_search_lag_ge16": {
            "min_phash_p10_med_p90": [int(np.percentile(min_phash, 10)), int(np.median(min_phash)), int(np.percentile(min_phash, 90))],
            "min_mad_p10_med_p90": [round(float(np.percentile(min_mad, 10)), 3), round(float(np.median(min_mad)), 3), round(float(np.percentile(min_mad, 90)), 3)],
            "near_exact_frames_mad_lt1": near_exact_frames,
            "longest_matching_diagonal_mad_le2_5_phash_le4": best_diag,
        },
    }


def compare_boy_walk_pair(p10: Path, p16: Path) -> dict:
    g10, h10, fps10 = read_gray_and_phash(p10)
    g16, h16, fps16 = read_gray_and_phash(p16)
    n10, n16 = len(g10), len(g16)
    m_min = min(n10, n16)

    # Forward comparison (index i vs i)
    fwd_mad = [float(np.mean(np.abs(g10[i] - g16[i]))) for i in range(m_min)]
    first_div = next((i for i, v in enumerate(fwd_mad) if v > 2.0), None)

    # Backward comparison (from end: g10[-1-k] vs g16[-1-k])
    bwd_mad = [float(np.mean(np.abs(g10[n10 - 1 - k] - g16[n16 - 1 - k]))) for k in range(m_min)]
    bwd_match_len = next((k for k, v in enumerate(bwd_mad) if v > 2.0), m_min)

    # Cross-frame best match matrix (for each frame of (16), which frame of (10) matches best?)
    g10_arr = np.stack(g10, axis=0)
    g16_arr = np.stack(g16, axis=0)
    best_idx_in_10 = []
    best_mad_in_10 = []
    for i in range(n16):
        mads = np.mean(np.abs(g10_arr - g16_arr[i]), axis=(1, 2))
        j = int(np.argmin(mads))
        best_idx_in_10.append(j)
        best_mad_in_10.append(float(mads[j]))

    # Find jump(s) in best_idx_in_10 where consecutive frames of (16) map with low MAD (<2.0) but jump > 1 frame in (10)
    jumps = []
    for i in range(n16 - 1):
        if best_mad_in_10[i] < 2.5 and best_mad_in_10[i + 1] < 2.5:
            step = best_idx_in_10[i + 1] - best_idx_in_10[i]
            if step != 1:
                jumps.append({
                    "frame_in_16": i,
                    "next_frame_in_16": i + 1,
                    "maps_to_10": [best_idx_in_10[i], best_idx_in_10[i + 1]],
                    "jump_frames_in_10": int(step - 1),
                    "mads": [round(best_mad_in_10[i], 3), round(best_mad_in_10[i + 1], 3)],
                })

    return {
        "clip_10": {"name": p10.name, "n_frames": n10, "fps": round(fps10, 3)},
        "clip_16": {"name": p16.name, "n_frames": n16, "fps": round(fps16, 3)},
        "frame_diff": n10 - n16,
        "first_diverging_frame_0based_mad_gt2": first_div,
        "fwd_mad_around_first_div": {str(k): round(fwd_mad[k], 3) for k in range(max(0, (first_div or 0) - 2), min(m_min, (first_div or 0) + 4))} if first_div is not None else {},
        "matching_suffix_len_mad_le2": int(bwd_match_len),
        "last_diverging_frame_in_10": (n10 - 1 - bwd_match_len) if bwd_match_len < m_min else None,
        "last_diverging_frame_in_16": (n16 - 1 - bwd_match_len) if bwd_match_len < m_min else None,
        "alignment_16_to_10_median_mad": round(float(np.median(best_mad_in_10)), 3),
        "alignment_16_to_10_max_mad": round(float(np.max(best_mad_in_10)), 3),
        "alignment_16_to_10_frac_lt2": round(float(np.mean(np.array(best_mad_in_10) < 2.0)), 4),
        "alignment_jumps_step_ne_1": jumps[:10],
    }


def predict_clip_stride2(vpath: Path, model, mean: np.ndarray, std: np.ndarray, classes: list[str]) -> dict:
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {vpath}")
    fps_orig = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    raw_frames = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        scale = 320.0 / max(h, w)
        nw = max(2, int(round(w * scale / 2) * 2))
        nh = max(2, int(round(h * scale / 2) * 2))
        raw_frames.append(cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA))
    cap.release()

    sub_frames = raw_frames[::2]
    fps_new = fps_orig / 2.0
    n_frames = len(sub_frames)
    if n_frames < T:
        return {"filename": vpath.name, "fps_orig": round(fps_orig, 2), "fps_30": round(fps_new, 2), "n_frames_30": n_frames, "n_windows": 0, "raw_pred": "original", "consec3_pred": "original", "note": "too_short_lt32"}

    feats = compute_features_from_frames(sub_frames, n_workers=1).astype(np.float32)
    n_trans = len(feats)
    wins_seq = [feats[k * STRIDE : k * STRIDE + N_PAIRS] for k in range((n_trans - N_PAIRS) // STRIDE + 1)]
    Xw_seq = np.array(wins_seq, dtype=np.float32)
    X_norm = np.clip((np.transpose(Xw_seq, (0, 2, 1)) - mean) / std, -20.0, 20.0).astype(np.float32)
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(X_norm)), dim=-1).numpy()
    preds = np.argmax(probs, axis=1)

    orig_idx = classes.index("original")
    non_orig = [classes[c] for c in preds if c != orig_idx]
    raw_pred = Counter(non_orig).most_common(1)[0][0] if non_orig else "original"
    c3_pred, spans = extract_spans_consec3(preds, probs, fps_new, classes, min_consec=3)
    return {
        "filename": vpath.name,
        "fps_orig": round(fps_orig, 2),
        "fps_30": round(fps_new, 2),
        "n_frames_30": n_frames,
        "n_windows": int(len(preds)),
        "raw_pred": raw_pred,
        "consec3_pred": c3_pred,
        "n_spans_c3": len(spans),
    }


def main() -> None:
    torch.set_num_threads(4)

    # J2: Audit the 4 Canon clips
    pair_cmp = compare_boy_walk_pair(VIFFD_TEST / CANON_CLIPS[0], VIFFD_TEST / CANON_CLIPS[1])
    per_clip = [analyze_single_canon(VIFFD_TEST / fn) for fn in CANON_CLIPS]
    j2_out = {"boy_walk_comparison": pair_cmp, "per_clip_audit": per_clip}
    (REPORT_DIR / "j2_canon_audit.json").write_text(json.dumps(j2_out, indent=2), encoding="utf-8")

    # J5: Exploratory 30fps (frame stride 2) diagnostic on 11 partner deletions & 10 partner originals
    model, mean, std, classes = load_model(MODEL_DIR)
    del_files = sorted(PARTNER_EDITS.glob("*_deletion.mp4"), key=lambda p: int(p.stem.replace("clip", "").replace("_deletion", "")))
    orig_files = sorted(PARTNER_ORIG.glob("*.MP4")) + sorted(PARTNER_ORIG.glob("*.mp4"))
    del_res = [predict_clip_stride2(p, model, mean, std, classes) for p in del_files]
    orig_res = [predict_clip_stride2(p, model, mean, std, classes) for p in orig_files]

    j5_summary = {
        "label": "exploratory, not for headline numbers",
        "method": "Frame stride 2 resampling (~59 fps -> ~29.5 fps), identical max_dim=320 / 27-feature / T=32 / stride=8 preprocessing, cnn_variant_a_sqrt.pt",
        "partner_deletions_11": {
            "n": len(del_res),
            "raw_pred_counts": dict(Counter(r["raw_pred"] for r in del_res)),
            "consec3_pred_counts": dict(Counter(r["consec3_pred"] for r in del_res)),
            "raw_edit_detected": sum(1 for r in del_res if r["raw_pred"] != "original"),
            "raw_deletion_correct": sum(1 for r in del_res if r["raw_pred"] == "deletion"),
            "consec3_edit_detected": sum(1 for r in del_res if r["consec3_pred"] != "original"),
            "consec3_deletion_correct": sum(1 for r in del_res if r["consec3_pred"] == "deletion"),
            "per_video": del_res,
        },
        "partner_originals_10": {
            "n": len(orig_res),
            "raw_pred_counts": dict(Counter(r["raw_pred"] for r in orig_res)),
            "consec3_pred_counts": dict(Counter(r["consec3_pred"] for r in orig_res)),
            "raw_false_alarms": sum(1 for r in orig_res if r["raw_pred"] != "original"),
            "consec3_false_alarms": sum(1 for r in orig_res if r["consec3_pred"] != "original"),
            "per_video": orig_res,
        },
    }
    (REPORT_DIR / "j5_fps_diagnostic.json").write_text(json.dumps(j5_summary, indent=2), encoding="utf-8")

    print("=== J2: boy walk1 (10)(1) vs (16) ===")
    print(json.dumps(pair_cmp, indent=2))
    print("\n=== J2: Per-clip summary ===")
    for c in per_clip:
        fd = c["frame_diff_stats"]
        dp = c["duplication_search_lag_ge16"]
        print(f"  {c['filename']} ({c['n_frames']}f @ {c['fps']}fps): max_mad={fd['max_mad']} (z={fd['max_robust_z']}, top1/top2={fd['top1_to_top2_ratio']}, top1={fd['top5_peaks'][0]}) | diag={dp['longest_matching_diagonal_mad_le2_5_phash_le4']} | near_exact={dp['near_exact_frames_mad_lt1']}")
    print("\n=== J5: Exploratory 30fps (stride 2) ===")
    print("  Partner deletions (n=11): raw=", j5_summary["partner_deletions_11"]["raw_pred_counts"], "consec3=", j5_summary["partner_deletions_11"]["consec3_pred_counts"])
    print("  Partner originals (n=10): raw=", j5_summary["partner_originals_10"]["raw_pred_counts"], "consec3=", j5_summary["partner_originals_10"]["consec3_pred_counts"])


if __name__ == "__main__":
    main()
