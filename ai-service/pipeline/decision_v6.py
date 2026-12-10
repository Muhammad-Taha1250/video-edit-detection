"""Decision rules v6 (separate version; the v5 rules in pipeline/two_stage_v5.py + service/inference.py stay untouched).

R1  nms_strongest()      - 6-frame NMS keeps the strongest-evidence candidate instead of the earliest.
R2  insertion_by_return()- two hard cuts 5..150 frames apart whose outer frames match -> one 'insertion' event.
R3  dup_run()            - long lagged-similar run (adjacent copy) -> 'duplication' [paste start, paste end].
R4  NO_EDIT_*            - authentic output carries no confidence / reliability.
Only decision-layer code: no model weights, features or thresholds are changed.
"""
from __future__ import annotations
import numpy as np

NO_EDIT_TEXT = "No edit found at the current sensitivity"

HARD_CUT_PHASH = 16.0     # R2: a hard cut has a pHash jump >= 16 bits
# Adoption switches / OOF-derived parameters (all passed R5 acceptance test in training_decision_v6/r5_acceptance.json)
ENABLE_R3 = True
ENABLE_R2 = True
R2_MAX_DIST = 6           # pHash Hamming threshold chosen strictly from 5-fold nested OOF (all 5 folds selected t=6)
R3_MIN_RUN = 24           # R3: rows
R3_LAG_TOL = 2
R3_CONTRAST = 0.4


def evidence(c, ntrig, feats, z):
    """R1 evidence = #triggers + min(max(z,0),50)/14 + min(pHash,40)/12 (fixed before evaluation)."""
    return ntrig + min(max(float(z[c]), 0.0), 50.0) / 14.0 + min(float(feats[c, 4]), 40.0) / 12.0


def nms_strongest(tags: dict, feats: np.ndarray, z: np.ndarray, min_sep: int = 6) -> list[int]:
    """tags: {candidate_row: iterable_of_trigger_names}. Strongest evidence wins inside +/-(min_sep-1) frames."""
    order = sorted(tags, key=lambda c: (-evidence(c, len(tags[c]), feats, z), c))
    kept: list[int] = []
    for c in order:
        if all(abs(c - k) >= min_sep for k in kept):
            kept.append(c)
    return sorted(kept)


def generate_candidates_v6(feats, cut_det, fd_det):
    """Stage 1 with the same triggers as two_stage_v5.generate_stage1_candidates (mask_fd_gop=False) but R1 NMS.
    Returns (candidates, prob_cut, prob_fd, z_mad, tags)."""
    from pipeline import two_stage_v5 as ts
    from pipeline.events_v3 import compute_robust_z, pick_evidence_cuts

    T = len(feats)
    X = ts._build_stacked_windows(feats, w=15)
    pc = cut_det.predict_proba(X)[:, 1]
    pf = fd_det.predict_proba(X)[:, 1]
    z = compute_robust_z(feats[:, 2])
    tags: dict[int, set] = {}

    def add(i, t):
        tags.setdefault(int(i), set()).add(t)

    gp, gph = ts.estimate_gop_period(feats[:, 2])
    for c in pick_evidence_cuts(pc, z, thresh_cut=0.35, thresh_z=14.0, min_distance=10):
        if (c % gp) == gph:
            if feats[c, 4] >= 10.0 or z[c] >= 18.0:
                add(c, "cut")
        else:
            add(c, "cut")
    for i in range(1, T - 1):
        if feats[i, 4] >= 12.0 and feats[i, 4] >= feats[i - 1, 4] and feats[i, 4] >= feats[i + 1, 4]:
            add(i, "phash")
    pm = feats[:, 2]
    bgm, bgp = np.median(pm), np.median(feats[:, 4])
    moving = bgm > 1.98
    md, bl, lr = feats[:, 24], feats[:, 25], feats[:, 26]
    for i in range(20, T):
        run, lag, d = int(lr[i]), int(bl[i]), md[i]
        if run >= 8 and lag >= 16:
            rs = max(0, i - run + 1)
            if moving:
                if d / (bgp + 1e-4) <= 0.40 and d <= 6.0 and (i - lag >= run):
                    p1 = pm[rs:i + 1]; p0 = pm[rs - lag:i - lag + 1]
                    if len(p1) >= 6 and len(p0) == len(p1) and np.mean(np.abs(p1 - p0)) < 1.5:
                        add(rs, "duplag"); add(i, "duplag")
            else:
                if feats[rs, 4] >= 12.0 or feats[rs, 2] >= 14.0:
                    add(rs, "duplag"); add(i, "duplag")
    for i in range(1, T - 1):
        if pf[i] >= 0.25 and pf[i] >= pf[i - 1] and pf[i] >= pf[i + 1]:
            add(i, "cadence")
    return nms_strongest(tags, feats, z), pc, pf, z, tags


def hash_frames_at(video_path, indices, downscale_w=640, downscale_h=360, target_fps=30.0):
    """pHash of the analysis-timeline frames in `indices` (same decode geometry as the live pipeline)."""
    import subprocess
    import cv2
    from pipeline.features_v2 import _dct_phash_uint64, _resize_frame

    want = sorted({int(i) for i in indices if i >= 0})
    if not want:
        return {}
    cap = cv2.VideoCapture(str(video_path)); fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0); cap.release()
    stride = max(1, int(round(fps / target_fps)))
    vf = f"scale={downscale_w}:{downscale_h}:force_original_aspect_ratio=decrease" + (f",fps={target_fps}" if stride == 1 else "")
    pr = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video_path), "-vf", vf, "-frames:v", "1", "-f", "image2", "-vcodec", "png", "-"], capture_output=True)
    f0 = cv2.imdecode(np.frombuffer(pr.stdout, np.uint8), cv2.IMREAD_COLOR)
    if f0 is None:
        return {}
    h, w = f0.shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video_path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=h * w * 3 * 8)
    out, raw_i, kept, last, ws = {}, 0, 0, want[-1], set(want)
    while kept <= last:
        b = p.stdout.read(h * w * 3)
        if len(b) < h * w * 3:
            break
        if stride > 1 and raw_i % stride:
            raw_i += 1
            continue
        raw_i += 1
        if kept in ws:
            out[kept] = _dct_phash_uint64(_resize_frame(np.frombuffer(b, np.uint8).reshape(h, w, 3)))
        kept += 1
    p.kill(); p.wait()
    return out


def insertion_by_return(feats, cands, video_path, max_dist):
    """R2: among hard-cut candidates (pHash jump >= HARD_CUT_PHASH) 5..150 frames apart, find the pair whose frame
    before the entry matches the frame after the exit (pHash Hamming <= max_dist). Returns (entry, exit, dist) or None."""
    hc = [c for c in cands if feats[c, 4] >= HARD_CUT_PHASH]
    prs = [(e, x) for i, e in enumerate(hc) for x in hc[i + 1:] if 5 <= x - e <= 150]
    if not prs or max_dist is None or max_dist < 0:
        return None
    hs = hash_frames_at(video_path, [i for e, x in prs for i in (e, x + 1)])
    best = None
    for e, x in prs:
        if e in hs and (x + 1) in hs:
            d = int(hs[e] ^ hs[x + 1]).bit_count()
            if d <= max_dist and (best is None or d < best[2]):
                best = (e, x, d)
    return best


def dup_run(feats: np.ndarray):
    """R3: returns (start_row, end_row) of the longest lagged-similar run or None."""
    if feats.shape[1] < 27:
        return None
    bg = float(np.median(feats[:, 4]))
    thr = R3_CONTRAST * bg
    md, lag = feats[:, 24], feats[:, 25]
    best = None
    i, n = 0, len(feats)
    while i < n:
        if md[i] <= thr and 16 <= lag[i] <= 150:
            j, lags = i, [lag[i]]
            while j + 1 < n and md[j + 1] <= thr and 16 <= lag[j + 1] <= 150 and abs(lag[j + 1] - np.median(lags)) <= R3_LAG_TOL:
                j += 1
                lags.append(lag[j])
            if j - i + 1 >= R3_MIN_RUN and (best is None or (j - i) > (best[1] - best[0])):
                best = (i, j)
            i = j + 1
        else:
            i += 1
    return best
