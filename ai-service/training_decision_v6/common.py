"""Shared helpers for decision-rule evaluation (read-only w.r.t. model artifacts).

Mirrors pipeline.two_stage_v5.generate_stage1_candidates (mask_fd_gop=False) but keeps the raw
(pre-NMS) candidates with their trigger tags, so that different NMS rules can be compared on the
exact same raw proposals.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

AI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI))

from pipeline import two_stage_v5 as ts
from pipeline.events_v3 import compute_robust_z, pick_evidence_cuts

MANIFEST = AI / "dataset" / "full_dataset_manifest.csv"
CACHE_HTVD = AI / "cache_htvd"
CACHE_BALANCED = AI / "cache_balanced"
CLS = ts.STAGE2_CLS2IDX
EDIT_CLASSES = ["deletion", "duplication", "insertion", "scene_cut", "frame_drop"]
EVAL_CLASSES = ["scene_cut", "insertion", "deletion", "duplication", "frame_drop"]


def load_cached_videos():
    m = pd.read_csv(MANIFEST)
    m["stem"] = m["video"].apply(lambda v: Path(v).stem)
    mu = m.drop_duplicates(subset=["stem"]).copy()
    out = {}
    for _, r in mu.iterrows():
        p = CACHE_HTVD / f"{r['stem']}.npz"
        if not p.exists():
            p = CACHE_BALANCED / f"{r['stem']}.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            f = d["features_27"] if "features_27" in d else d.get("features")
            if f is not None and len(f) >= 15:
                out[r["video"]] = (r, f)
    return out


def raw_candidates(feats, cut_det, fd_det):
    """Return (raw_tags: dict[int,set[str]], prob_cut, prob_fd, z). Same triggers as Stage 1 (no GOP mask on cadence)."""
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
    return tags, pc, pf, z


def nms_old(tags):
    """Production rule: earliest candidate wins inside a 6-frame window."""
    out = []
    for c in sorted(tags):
        if not out or c - out[-1] >= 6:
            out.append(c)
    return out


def evidence(c, tags, feats, z):
    """R1 evidence score (formula fixed before any evaluation):
       #triggers + min(max(z,0),50)/14 + min(pHash,40)/12."""
    return len(tags[c]) + min(max(float(z[c]), 0.0), 50.0) / 14.0 + min(float(feats[c, 4]), 40.0) / 12.0


def nms_new(tags, feats, z):
    """R1: standard NMS, strongest evidence wins inside +/-5 frames (ties -> earlier)."""
    order = sorted(tags, key=lambda c: (-evidence(c, tags, feats, z), c))
    kept = []
    for c in order:
        if all(abs(c - k) >= 6 for k in kept):
            kept.append(c)
    return sorted(kept)


def label_candidates(cands, true_type, st, en):
    out = []
    for c in cands:
        lbl = "not_edit"
        if true_type == "deletion" and abs(c - st) <= 10:
            lbl = "deletion"
        elif true_type == "duplication" and (abs(c - st) <= 10 or (en >= 0 and abs(c - en) <= 10)):
            lbl = "duplication"
        elif true_type == "scene_cut" and abs(c - st) <= 10:
            lbl = "scene_cut"
        elif true_type == "frame_drop" and abs(c - st) <= 10:
            lbl = "frame_drop"
        elif true_type == "insertion" and (abs(c - st) <= 10 or (en >= 0 and abs(c - en) <= 10)):
            lbl = "insertion"
        out.append(lbl)
    return out


def baseline_decision(cand_list, probs, th):
    """Exact decision of eval_cadence_gop_mask.py (OOF protocol behind the model-card numbers)."""
    if len(cand_list) == 0:
        return "authentic", -1, 0.0
    mx = float(np.max(probs[:, 1:]))
    if mx < th:
        return "authentic", -1, mx
    best_cls, best_p, best_t = "authentic", 0.0, -1
    for i, c in enumerate(cand_list):
        for cn in EDIT_CLASSES:
            p = float(probs[i, CLS[cn]])
            if p >= th and p > best_p:
                best_p, best_cls, best_t = p, cn, c
    return best_cls, best_t, mx


def summarize(rows):
    """rows: list of dict(true_class, pred_class). Returns clean FA and per-class type-correct."""
    df = pd.DataFrame(rows)
    clean = df[df.true_class == "authentic"]
    fa = int((clean.pred_class != "authentic").sum())
    out = {"clean_fa": fa, "clean_n": int(len(clean)), "clean_fa_pct": round(100 * fa / max(1, len(clean)), 2)}
    for c in EVAL_CLASSES:
        s = df[df.true_class == c]
        k = int((s.pred_class == c).sum())
        out[c] = {"n": int(len(s)), "ok": k, "pct": round(100 * k / max(1, len(s)), 1)}
    tam = df[df.true_class != "authentic"]
    out["tampered_flagged_pct"] = round(100 * float((tam.pred_class != "authentic").mean()), 1)
    return out
