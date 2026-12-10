"""
two_stage_v5.py - Torch-free Two-Stage Tamper Detection Core (v5).

Contains Stage 1 non-oracle candidate generation (with optional GOP-phase
suppression on Trigger 4 cadence peaks) and Stage 2 cross-junction, appearance,
and motion-continuity feature extraction.
"""

from __future__ import annotations

import numpy as np

from pipeline.events_v3 import compute_robust_z, pick_evidence_cuts

STAGE2_CLASSES = ["not_edit", "deletion", "duplication", "insertion", "scene_cut", "frame_drop"]
STAGE2_CLS2IDX = {c: i for i, c in enumerate(STAGE2_CLASSES)}

# Based on nested out-of-fold per-class precision at Balanced operating point:
# scene_cut 92.3%, insertion 75.6% (pair-assisted), duplication 88.5% -> medium,
# deletion 55.7%, frame_drop 36.0%, possible_edit (uncertain frame_drop) -> low.
RELIABILITY_MAP = {
    "scene_cut": "high",
    "insertion": "high",
    "duplication": "medium",
    "deletion": "low",
    "frame_drop": "low",
    "possible_edit": "low",
    "authentic": "high",
}


def compute_reliability(edit_type: str, confidence: float) -> str:
    """
    Computes output reliability label:
    - Always 'low' whenever confidence < 0.50.
    - Otherwise uses RELIABILITY_MAP (high for scene_cut/insertion/authentic,
      medium for duplication, low for deletion/frame_drop/possible_edit).
    """
    if float(confidence) < 0.5:
        return "low"
    return RELIABILITY_MAP.get(str(edit_type).strip().lower(), "low")


def estimate_gop_period(pixel_mad: np.ndarray) -> tuple[int, int]:
    """
    Estimates the GOP period and phase from pixel_mad across periods {8, 12, 15, 16, 24, 25, 30}.
    Returns (period, phase).
    """
    best_p = 16
    best_phase = 15
    best_power = 0.0
    n_len = len(pixel_mad)
    if n_len < 32:
        return 16, 15
    for p in [8, 12, 15, 16, 24, 25, 30]:
        means = [np.mean(pixel_mad[k::p]) for k in range(p)]
        v = float(np.var(means))
        if v > best_power:
            best_power = v
            best_p = p
            best_phase = int(np.argmax(means))
    return best_p, best_phase


def extract_candidate_features(
    feats: np.ndarray,
    t: int,
    T: int,
    prob_cut: np.ndarray,
    prob_fd: np.ndarray,
    z_mad: np.ndarray,
) -> np.ndarray:
    """
    Extracts 30 cross-junction, appearance, and motion-continuity features for candidate junction t.
    """
    t_clamped = max(0, min(T - 1, t))

    # 1. Temporal jumps at junction
    phash_jump = feats[t_clamped, 4]
    ssim_dist = feats[t_clamped, 1]
    pixel_mad = feats[t_clamped, 2]
    hsv_diff = feats[t_clamped, 0]
    edge_diff = feats[t_clamped, 3]
    flow_mag = feats[t_clamped, 5]

    # 2. Robust normalized features
    rob_phash = feats[t_clamped, 18] if feats.shape[1] > 18 else 0.0
    rob_mad = feats[t_clamped, 16] if feats.shape[1] > 16 else 0.0
    step_phash = feats[t_clamped, 23] if feats.shape[1] > 23 else 0.0
    step_mad = feats[t_clamped, 22] if feats.shape[1] > 22 else 0.0

    # 3. Lagged self-similarity & duplication signatures
    self_min_d = feats[t_clamped, 24] if feats.shape[1] > 24 else 99.0
    self_b_lag = feats[t_clamped, 25] if feats.shape[1] > 25 else 0.0
    self_l_run = feats[t_clamped, 26] if feats.shape[1] > 26 else 0.0

    lo_nbr = max(0, t - 5)
    hi_nbr = min(T, t + 35)
    nbr_runs = feats[lo_nbr:hi_nbr, 26] if feats.shape[1] > 26 else [0.0]
    max_lag_run = float(np.max(nbr_runs)) if len(nbr_runs) > 0 else 0.0

    # 4. Detector probabilities
    p_cut = prob_cut[t_clamped]
    p_fd = prob_fd[t_clamped]
    z_val = z_mad[t_clamped]

    # 5. Local ratios to baseline [t-8 .. t+8]
    lo_w = max(0, t - 8)
    hi_w = min(T, t + 9)
    loc_mad_med = np.median(feats[lo_w:hi_w, 2]) + 1e-4
    loc_phash_med = np.median(feats[lo_w:hi_w, 4]) + 1e-4
    mad_ratio = pixel_mad / loc_mad_med
    phash_ratio = phash_jump / loc_phash_med

    # 6. Motion-Continuity Features
    pre_lo = max(0, t - 5)
    pre_flow = np.mean(feats[pre_lo:t, 5]) if t > pre_lo else flow_mag
    pre_mad = np.mean(feats[pre_lo:t, 2]) if t > pre_lo else pixel_mad

    post_hi = min(T, t + 6)
    post_flow = np.mean(feats[t + 1 : post_hi, 5]) if post_hi > t + 1 else flow_mag
    post_mad = np.mean(feats[t + 1 : post_hi, 2]) if post_hi > t + 1 else pixel_mad

    exp_flow = 0.5 * (pre_flow + post_flow)
    exp_mad = 0.5 * (pre_mad + post_mad)
    flow_residual = abs(flow_mag - exp_flow) / (exp_flow + 1e-4)
    mad_residual = abs(pixel_mad - exp_mad) / (exp_mad + 1e-4)
    motion_divergence = abs(pre_flow - post_flow) / (exp_flow + 1e-4)

    # 7. Rhythm Autocorrelation Features (Cadence detection)
    w_lo = max(0, t - 12)
    w_hi = min(T, t + 13)
    s = feats[w_lo:w_hi, 2]
    s_dm = s - np.mean(s)
    var_s = np.var(s) + 1e-6
    ac_lags = []
    for lag in range(1, 6):
        if len(s) > lag + 3:
            ac = np.mean(s_dm[:-lag] * s_dm[lag:]) / var_s
            ac_lags.append(float(ac))
        else:
            ac_lags.append(0.0)
    max_cadence_ac = float(max(ac_lags[1:])) if len(ac_lags) > 1 else 0.0

    # 8. Normalized position & global video context
    pos_norm = t / max(1, T)
    bg_motion = float(np.median(feats[:, 2]))
    bg_phash = float(np.median(feats[:, 4]))

    vec = [
        phash_jump, ssim_dist, pixel_mad, hsv_diff, edge_diff, flow_mag,
        rob_phash, rob_mad, step_phash, step_mad,
        self_min_d, self_b_lag, self_l_run, max_lag_run,
        p_cut, p_fd, z_val,
        mad_ratio, phash_ratio,
        flow_residual, mad_residual, motion_divergence, max_cadence_ac,
        pre_flow, post_flow, pre_mad, post_mad,
        pos_norm, bg_motion, bg_phash,
    ]
    return np.array(vec, dtype=np.float32)


def extract_pair_features(
    feats: np.ndarray,
    e: int,
    x: int,
    T: int,
    prob_cut: np.ndarray,
    prob_fd: np.ndarray,
    z_mad: np.ndarray,
) -> np.ndarray:
    """Extracts features for proposed candidate pair (e, x) for insertion."""
    gap = x - e
    e_feat = extract_candidate_features(feats, e, T, prob_cut, prob_fd, z_mad)
    x_feat = extract_candidate_features(feats, x, T, prob_cut, prob_fd, z_mad)

    inside_mad = float(np.mean(feats[e : min(T, x + 1), 2]))
    out_lo = feats[max(0, e - 15) : e, 2]
    out_hi = feats[min(T, x + 1) : min(T, x + 16), 2]
    outside_mad = (
        float(np.mean(np.concatenate([out_lo, out_hi])))
        if (len(out_lo) + len(out_hi)) > 0
        else 1.0
    )
    mad_contrast = inside_mad / (outside_mad + 1e-4)

    entry_phash = feats[e, 4]
    exit_phash = feats[min(T - 1, x), 4]

    pair_vec = np.concatenate(
        [
            e_feat,
            x_feat,
            [float(gap), float(gap / max(1, T)), inside_mad, outside_mad, mad_contrast, entry_phash, exit_phash],
        ]
    )
    return np.array(pair_vec, dtype=np.float32)


def _build_stacked_windows(feats: np.ndarray, w: int = 15) -> np.ndarray:
    """Builds stacked +/-w frame-pair window features (27 -> 837 dims)."""
    from numpy.lib.stride_tricks import sliding_window_view

    n, d = feats.shape
    padded = np.pad(feats, ((w, w), (0, 0)), mode="edge")
    win = sliding_window_view(padded, 2 * w + 1, axis=0)
    win = np.transpose(win, (0, 2, 1))
    return win.reshape(n, (2 * w + 1) * d).astype(np.float32)


def generate_stage1_candidates(
    feats: np.ndarray,
    cut_det,
    fd_det,
    mask_fd_gop: bool = False,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """
    Proposes candidate junctions using non-oracle triggers.
    When mask_fd_gop=True, Trigger 4 (prob_fd >= 0.25) applies the same GOP-phase
    confirmation mask used in Trigger 1.
    """
    T = len(feats)
    X_stack = _build_stacked_windows(feats, w=15)
    prob_cut = cut_det.predict_proba(X_stack)[:, 1]
    prob_fd = fd_det.predict_proba(X_stack)[:, 1]
    z_mad = compute_robust_z(feats[:, 2])

    candidates = set()

    # 1. Physical Cuts with Dynamic GOP Phase Masking
    gop_p, gop_phase = estimate_gop_period(feats[:, 2])
    cuts = pick_evidence_cuts(prob_cut, z_mad, thresh_cut=0.35, thresh_z=14.0, min_distance=10)
    for c in cuts:
        if (c % gop_p) == gop_phase:
            if feats[c, 4] >= 10.0 or z_mad[c] >= 18.0:
                candidates.add(c)
        else:
            candidates.add(c)

    # 2. Perceptual Hash Peaks
    for i in range(1, T - 1):
        if feats[i, 4] >= 12.0 and feats[i, 4] >= feats[i - 1, 4] and feats[i, 4] >= feats[i + 1, 4]:
            candidates.add(i)

    # 3. Refined Duplication Trigger
    pixel_mad = feats[:, 2]
    bg_motion = np.median(pixel_mad)
    bg_phash = np.median(feats[:, 4])
    is_moving = bg_motion > 1.98
    min_dist = feats[:, 24] if feats.shape[1] > 24 else np.ones(T) * 99
    best_lag = feats[:, 25] if feats.shape[1] > 25 else np.zeros(T)
    lag_run = feats[:, 26] if feats.shape[1] > 26 else np.zeros(T)

    for i in range(20, T):
        run = int(lag_run[i])
        lag = int(best_lag[i])
        d = min_dist[i]
        if run >= 8 and lag >= 16:
            run_st = max(0, i - run + 1)
            contrast = d / (bg_phash + 1e-4)
            if is_moving:
                if contrast <= 0.40 and d <= 6.0 and (i - lag >= run):
                    p1 = pixel_mad[run_st : i + 1]
                    p0 = pixel_mad[run_st - lag : i - lag + 1]
                    if len(p1) >= 6 and len(p0) == len(p1) and np.mean(np.abs(p1 - p0)) < 1.5:
                        candidates.add(run_st)
                        candidates.add(i)
            else:
                if feats[run_st, 4] >= 12.0 or feats[run_st, 2] >= 14.0:
                    candidates.add(run_st)
                    candidates.add(i)

    # 4. Cadence Frame Drop Triggers
    for i in range(1, T - 1):
        if prob_fd[i] >= 0.25 and prob_fd[i] >= prob_fd[i - 1] and prob_fd[i] >= prob_fd[i + 1]:
            if mask_fd_gop and (i % gop_p) == gop_phase:
                if feats[i, 4] >= 10.0 or z_mad[i] >= 18.0:
                    candidates.add(i)
            else:
                candidates.add(i)

    # Prune candidates with minimum separation = 6 frames
    c_list = sorted(list(candidates))
    pruned = []
    for c in c_list:
        if not pruned or c - pruned[-1] >= 6:
            pruned.append(c)

    return pruned, prob_cut, prob_fd, z_mad
