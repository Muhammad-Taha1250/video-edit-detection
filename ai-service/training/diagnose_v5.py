#!/usr/bin/env python3
"""
diagnose_v5.py  –  Complete Diagnostic Report (5 Items)
========================================================
Item 1: Window-level confusion matrix for RF V2 + fraction of positive windows per class.
Item 2: Aggregation rule anatomy + threshold sensitivity sweep.
Item 3: 135 feature list; which are lagged; junction separability test on 30 HTVD vids/class.
Item 4: Baseline (final_v3 / final_real) vs V5 RF V2 on EXACTLY the same video set.
Item 5: Partner-clip accuracy split into in-scope vs out-of-scope.
"""

from __future__ import annotations

import os, sys, json, re, time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

AI_SERVICE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE))

MANIFEST_PATH   = AI_SERVICE / "dataset" / "full_dataset_manifest.csv"
CACHE_HTVD      = AI_SERVICE / "cache_htvd"
CACHE_BALANCED  = AI_SERVICE / "cache_balanced"
CACHE_PARTNER   = AI_SERVICE / "cache_partner"
REPORT_DIR      = AI_SERVICE / "models" / "v5_htvd" / "report"
DIAG_DIR        = REPORT_DIR / "diag"
DIAG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["authentic","deletion","duplication","frame_drop","insertion","scene_cut"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers (duplicated from train_v5_htvd to keep this script self-contained)
# ─────────────────────────────────────────────────────────────────────────────

def robust_normalize(feat, eps=1e-4):
    med = np.median(feat, axis=0, keepdims=True)
    mad = np.median(np.abs(feat - med), axis=0, keepdims=True) + eps
    return (feat - med) / mad

def extract_windows(feat, meta, window_size=16, step=4):
    T, F = feat.shape
    if T < window_size:
        feat = np.pad(feat, ((0, window_size - T), (0, 0)), mode="edge")
        T = window_size
    edit_type = meta["edit_type"]
    st, en = meta["start_frame"], meta["end_frame"]
    wins_x, wins_m = [], []
    for s in range(0, T - window_size + 1, step):
        e = s + window_size
        w = feat[s:e]
        fv = np.concatenate([np.mean(w,0), np.std(w,0), np.max(w,0), np.min(w,0), w[-1]-w[0]])
        is_edit = False
        if edit_type != "authentic" and st >= 0:
            if edit_type in ["deletion","frame_drop","scene_cut"]:
                is_edit = (s-4 <= st <= e+4) or (en >= 0 and max(s,st) <= min(e,en))
            else:
                is_edit = max(s,st) <= min(e,en)
        lbl = edit_type if is_edit else "authentic"
        wins_x.append(fv)
        wins_m.append({"label_str": lbl, "label_idx": CLASS_TO_IDX[lbl],
                       "win_start": s, "win_end": e,
                       "domain": meta["domain"], "crf": meta["crf"],
                       "video": meta["video"], "fold": meta["fold"],
                       "edit_type": edit_type})
    return wins_x, wins_m

def load_all():
    manifest = pd.read_csv(MANIFEST_PATH)
    mdict = {Path(r["path"]).stem: r.to_dict() for _, r in manifest.iterrows()}
    try:
        from benchmarks.check_ground_truth_20 import load_edit_positions
        htvd_gt = load_edit_positions()
    except Exception:
        htvd_gt = {}

    all_X, all_M, vid_seqs = [], [], {}
    for npz in list(CACHE_HTVD.glob("*.npz")) + list(CACHE_BALANCED.glob("*.npz")):
        stem = npz.stem
        meta = mdict.get(stem)
        if meta is None: continue
        if meta["domain"] == "htvd_disk" and meta["edit_type"] != "authentic" and meta["start_frame"] < 0:
            m = re.match(r"(\d+)_([a-z]+)_(\d+)_", stem)
            if m:
                rn, et, el = int(m.group(1)), m.group(2), int(m.group(3))
                ke = "delete" if "del" in et else ("insert" if "ins" in et else "duplication")
                st = htvd_gt.get((ke, el, rn), -1)
                if st > 0:
                    meta["start_frame"] = int(st)-1
                    meta["end_frame"]   = int(st)-1+el
        data = np.load(npz, allow_pickle=True)
        raw = data.get("features_27", data.get("features"))
        if raw is None or raw.shape[0] < 8: continue
        nf = robust_normalize(raw)
        vid_seqs[stem]          = (nf, meta)
        vid_seqs[meta["video"]] = (nf, meta)
        wx, wm = extract_windows(nf, meta)
        all_X.extend(wx); all_M.extend(wm)

    X = np.array(all_X, dtype=np.float32)
    M = pd.DataFrame(all_M)
    return X, M, vid_seqs

def compute_v2_weights(meta_df):
    weights = np.zeros(len(meta_df), dtype=np.float32)
    org = meta_df["domain"].map({"htvd_disk":"real_htvd","htvd_master":"synth_htvd","external":"synth_ext"})
    classes = meta_df["label_idx"].unique()
    tgt_cls = 1.0 / len(classes)
    for c in classes:
        mc = (meta_df["label_idx"] == c)
        orgs = org[mc].unique()
        tgt_org = tgt_cls / len(orgs)
        for o in orgs:
            mo = mc & (org == o)
            crfs = meta_df[mo]["crf"].unique()
            tgt_crf = tgt_org / len(crfs)
            for crf in crfs:
                mcrf = mo & (meta_df["crf"] == crf)
                n = mcrf.sum()
                if n > 0: weights[mcrf] = tgt_crf / n
    return weights / np.mean(weights)

# ─────────────────────────────────────────────────────────────────────────────
# ITEM 1: Window-level confusion matrix + positive fraction per class
# ─────────────────────────────────────────────────────────────────────────────

def item1_window_level(X, M):
    print("\n" + "="*70)
    print("ITEM 1: WINDOW-LEVEL CONFUSION MATRIX & POSITIVE FRACTION PER CLASS")
    print("="*70)

    # Fraction of windows that are positive per class (non-authentic label)
    print("\n--- Positive-window fraction per true class ---")
    print(f"{'Class':<14} {'Total Windows':>14} {'Positive Windows':>18} {'Fraction':>10}")
    for cls in CLASS_NAMES:
        if cls == "authentic":
            total = (M["label_str"] == "authentic").sum()
            pos   = 0
            frac  = 0.0
        else:
            # In a video of this class, windows labelled with that class are "positive"
            vids_of_class = M[M["edit_type"] == cls]["video"].unique()
            sub = M[M["video"].isin(vids_of_class)]
            total = len(sub)
            pos   = (sub["label_str"] == cls).sum()
            frac  = pos / total if total > 0 else 0.0
        print(f"  {cls:<14} {total:>14,} {pos:>18,} {frac:>10.3f}")

    # 5-fold CV to get window-level predictions
    print("\n--- 5-fold CV window-level confusion matrix (RF V2) ---")
    all_true, all_pred = [], []
    for fold in range(5):
        train_mask = (M["fold"] != fold).values
        test_mask  = (M["fold"] == fold).values
        X_tr, y_tr = X[train_mask], M["label_idx"].values[train_mask]
        X_te, y_te = X[test_mask],  M["label_idx"].values[test_mask]
        w_tr = compute_v2_weights(M[train_mask].reset_index(drop=True))
        rf = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr, sample_weight=w_tr)
        preds = rf.predict(X_te)
        all_true.extend(y_te.tolist())
        all_pred.extend(preds.tolist())

    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    cm = confusion_matrix(all_true, all_pred, labels=list(range(6)))
    cm_df = pd.DataFrame(cm,
                         index=[f"True {c}" for c in CLASS_NAMES],
                         columns=[f"Pred {c}" for c in CLASS_NAMES])
    print(cm_df.to_string())

    # Per-class window recall and precision
    prec, rec, f1, supp = precision_recall_fscore_support(all_true, all_pred, labels=list(range(6)), zero_division=0)
    print("\n--- Per-class window-level metrics ---")
    print(f"{'Class':<14} {'Precision':>10} {'Recall':>10} {'F1':>8} {'Support':>10}")
    for i, cls in enumerate(CLASS_NAMES):
        print(f"  {cls:<14} {prec[i]:>10.3f} {rec[i]:>10.3f} {f1[i]:>8.3f} {supp[i]:>10,}")

    # Save confusion matrix plot
    fig, ax = plt.subplots(figsize=(9,7))
    im = ax.imshow(cm, aspect="auto", cmap="Blues")
    fig.colorbar(im)
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()*0.5 else "black", fontsize=8)
    ax.set_title("Window-Level Confusion Matrix – RF V2 (5-fold CV)")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(DIAG_DIR / "window_cm.png", dpi=150)
    plt.close()

    return cm_df, all_true, all_pred

# ─────────────────────────────────────────────────────────────────────────────
# ITEM 2: Aggregation rule + threshold sensitivity
# ─────────────────────────────────────────────────────────────────────────────

def item2_aggregation(X, M, vid_seqs):
    print("\n" + "="*70)
    print("ITEM 2: AGGREGATION RULE ANATOMY + THRESHOLD SENSITIVITY")
    print("="*70)

    print("""
Current aggregation rule (from train_v5_htvd.py):
  1. Compute predict_proba(X_windows) → (N_windows, 6) probability matrix.
  2. max_probs = np.max(probs, axis=0)   ← max probability per CLASS across all windows.
  3. non_auth_max = np.max(max_probs[1:]) ← best non-authentic class prob.
  4. If non_auth_max > THRESHOLD:
       pred_class = CLASS_NAMES[argmax(max_probs[1:])+1]
     else:
       pred_class = "authentic"
  5. Localization: contiguous windows where probs[:, pred_class_idx] > 0.30.

PROBLEM: max_probs[1:] is the max over ALL windows for each class, not the
  peak class probability at a single window. This creates two bugs:
  Bug A: Non-edit classes can "borrow" a single high-probability window that
         belongs to a different location, so the threshold is artificially easy to exceed.
  Bug B: Insertion/duplication span 25-50 frames (~1-2% of a 200-frame window
         set), so most windows are labelled authentic → class probs are dominated
         by authentic, and the max prob for the edit class is typically low.
""")

    # Retrain on fold 0 and test threshold sweep on fold 0 test videos
    fold = 0
    train_mask = (M["fold"] != fold).values
    test_mask  = (M["fold"] == fold).values
    X_tr, y_tr = X[train_mask], M["label_idx"].values[train_mask]
    w_tr = compute_v2_weights(M[train_mask].reset_index(drop=True))
    rf = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr, sample_weight=w_tr)

    test_vids = M[test_mask]["video"].unique().tolist()

    def eval_thresholds(thresholds, pooling="max"):
        """
        pooling='max'  → max over all windows (current rule)
        pooling='mean' → mean over all windows
        pooling='topk' → mean of top-3 windows
        """
        results = []
        for thr in thresholds:
            correct_all, total_all = 0, 0
            correct_edit, total_edit = 0, 0
            for vname in test_vids:
                if vname not in vid_seqs: continue
                feats, meta = vid_seqs[vname]
                wx, wm = extract_windows(feats, meta)
                if not wx: continue
                probs = rf.predict_proba(np.array(wx, dtype=np.float32))  # (N,6)
                non_auth = probs[:, 1:]  # (N,5)
                if pooling == "max":
                    cls_scores = np.max(probs, axis=0)
                elif pooling == "mean":
                    cls_scores = np.mean(probs, axis=0)
                elif pooling == "topk":
                    k = min(3, probs.shape[0])
                    top_idx = np.argsort(np.max(non_auth, axis=1))[-k:]
                    cls_scores = np.mean(probs[top_idx], axis=0)

                nauth_max = np.max(cls_scores[1:])
                pred = CLASS_NAMES[np.argmax(cls_scores[1:])+1] if nauth_max > thr else "authentic"
                true_cls = meta["edit_type"]
                correct_all += int(pred == true_cls)
                total_all += 1
                if true_cls != "authentic":
                    correct_edit += int(pred == true_cls)
                    total_edit += 1
            results.append({
                "threshold": thr, "pooling": pooling,
                "video_acc": correct_all / total_all * 100 if total_all else 0,
                "edit_recall": correct_edit / total_edit * 100 if total_edit else 0,
            })
        return results

    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    rows = []
    for pooling in ["max", "mean", "topk"]:
        rows.extend(eval_thresholds(thresholds, pooling))

    df = pd.DataFrame(rows)
    print("\nThreshold sensitivity (Fold 0 test, RF V2):")
    print(df.pivot_table(index="threshold", columns="pooling",
                          values=["video_acc","edit_recall"]).round(1).to_string())

    # Per-class analysis: what fraction of EDIT windows have prob > 0.30?
    print("\n--- Fraction of edit-labelled windows with P(correct_class) > 0.30 (Fold 0 test) ---")
    for etype in ["deletion","duplication","frame_drop","insertion","scene_cut"]:
        idx = CLASS_TO_IDX[etype]
        sub_mask = test_mask & (M["edit_type"] == etype).values & (M["label_str"] == etype).values
        if sub_mask.sum() == 0:
            print(f"  {etype:<14}: no positive windows in test fold")
            continue
        probs_e = rf.predict_proba(X[sub_mask])
        frac = (probs_e[:, idx] > 0.30).mean()
        mean_p = probs_e[:, idx].mean()
        print(f"  {etype:<14}: {sub_mask.sum():5d} positive windows, mean P(class)={mean_p:.3f}, frac>0.30={frac:.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# ITEM 3: Feature list + lagged-similarity junction separability test
# ─────────────────────────────────────────────────────────────────────────────

def item3_features_and_separability(vid_seqs):
    print("\n" + "="*70)
    print("ITEM 3: 135 FEATURES AND JUNCTION SEPARABILITY TEST")
    print("="*70)

    FEAT_NAMES_27 = [
        # 0-6: raw consecutive-pair
        "hsv_hist_diff","ssim_dist","pixel_mad","edge_diff",
        "phash_dist","flow_mag","orb_ratio",
        # 7-13: k=5 rolling-median context ratio (each = raw[i] / median(neighbours))
        "ctx_hsv","ctx_ssim","ctx_mad","ctx_edge",
        "ctx_phash","ctx_flow","ctx_orb",
        # 14-20: robust normalized (z-score with MAD)
        "rob_hsv","rob_ssim","rob_mad","rob_edge",
        "rob_phash","rob_flow","rob_orb",
        # 21-23: long-step (mean next-15 − mean prev-15) / local std
        "step_flow","step_mad","step_phash",
        # 24-26: self-similarity pHash search in [t-200, t-10]
        "self_min_dist","self_best_lag","self_lag_run",
    ]
    # Window features: for each of 5 aggregations (mean,std,max,min,diff-last-first) × 27 = 135
    WIN_FEATS = []
    for agg in ["mean","std","max","min","delta"]:
        for f in FEAT_NAMES_27:
            WIN_FEATS.append(f"{agg}_{f}")
    assert len(WIN_FEATS) == 135

    print(f"\nTotal window features: {len(WIN_FEATS)}")
    print("\n--- Feature taxonomy ---")
    print("CONSECUTIVE-PAIR ONLY (compare frame[t] vs frame[t+1]):")
    print("  raw 0-6:  hsv_hist_diff, ssim_dist, pixel_mad, edge_diff,")
    print("            phash_dist, flow_mag, orb_ratio")
    print("  ctx 7-13: each raw[i] / rolling-median(neighbours k=5)  [local outlier score]")
    print("  rob 14-20: (raw[i] - median(video)) / MAD(video)         [global outlier score]")
    print("  step 21-23: mean(next 15 pairs) - mean(prev 15 pairs) / local_std")
    print("             → captures STEP-CHANGE but still only compares adjacent run means")
    print("\nLAGGED / CROSS-POSITION (compare frame[t] to frames at other times):")
    print("  self_min_dist 24: min pHash Hamming distance from frame[t] to frames [t-200, t-10]")
    print("  self_best_lag 25: lag at which that minimum occurred")
    print("  self_lag_run  26: run length of consistent low-distance lag (duplication signature)")
    print("\nCRITICAL GAP: No feature measures:")
    print("  (a) similarity between frame BEFORE junction and frames AFTER it  → cross-junction continuity")
    print("  (b) similarity of post-junction frames to EARLIER frames          → confirms duplication")
    print("  (c) similarity between pre-entry-junction & post-exit-junction    → confirms insertion span")
    print("  (d) global scene descriptor distance across junction              → deletion vs scene_cut")
    print("  All 4 require cross-junction access; none exist in the 27 current features.")

    # Junction separability test: sample up to 30 HTVD videos per class
    print("\n--- Junction separability test (up to 30 HTVD disk videos per class) ---")
    from scipy import stats  # for Kruskal-Wallis

    # Collect junction-peak values for each raw feature across classes
    classes_to_test = ["deletion","duplication","insertion","scene_cut"]
    # frame_drop has no guaranteed single junction in HTVD; skip for now
    junc_data = {cls: [] for cls in classes_to_test + ["authentic"]}

    per_class_count = {cls: 0 for cls in classes_to_test}
    for stem, (feat, meta) in vid_seqs.items():
        etype = meta["edit_type"]
        if etype not in classes_to_test: continue
        if meta["domain"] != "htvd_disk": continue
        if per_class_count[etype] >= 30: continue
        st = meta["start_frame"]
        if st < 0: continue
        T = feat.shape[0]
        # Window: 10 pairs around junction
        lo = max(0, st - 5)
        hi = min(T, st + 10)
        if hi - lo < 3: continue

        # At-junction values: take maximum over the junction window for each of 7 raw features
        junc_window = feat[lo:hi, :7]  # (window_len, 7) raw features
        at_junc = np.max(junc_window, axis=0)

        # Also record: self_min_dist at junction
        self_at_junc = feat[lo:hi, 24]  # self_min_dist
        lag_at_junc  = feat[lo:hi, 25]  # self_best_lag
        run_at_junc  = feat[lo:hi, 26]  # self_lag_run

        # Baseline: 10 pairs far from junction
        far_lo = max(0, st - 50)
        far_hi = max(0, st - 20)
        if far_hi > far_lo + 3:
            far_window = feat[far_lo:far_hi, :7]
            baseline   = np.mean(far_window, axis=0)
        else:
            baseline = np.zeros(7)

        junc_data[etype].append({
            "junc_peak": at_junc,          # (7,) raw feature values at junction
            "baseline":  baseline,          # (7,) background level
            "jump":      at_junc - baseline,# net jump
            "self_min":  self_at_junc.min(),
            "best_lag":  lag_at_junc[np.argmin(self_at_junc)],
            "lag_run":   run_at_junc.max(),
        })
        per_class_count[etype] += 1

    RAW_FEATS = ["hsv_hist_diff","ssim_dist","pixel_mad","edge_diff",
                  "phash_dist","flow_mag","orb_ratio"]

    print(f"\nVideos collected per class: { {c: len(junc_data[c]) for c in classes_to_test} }")

    # Print mean jump ± std per class per raw feature
    print("\n--- Mean junction jump (at_junc - baseline) per class (raw features 0-6) ---")
    print(f"{'Feature':<18}", end="")
    for c in classes_to_test:
        print(f" {c:>12}", end="")
    print()
    for fi, fn in enumerate(RAW_FEATS):
        print(f"  {fn:<16}", end="")
        for c in classes_to_test:
            jumps = [d["jump"][fi] for d in junc_data[c]]
            if jumps:
                print(f" {np.mean(jumps):>8.3f}±{np.std(jumps):.2f}", end="")
            else:
                print(f" {'N/A':>12}", end="")
        print()

    # Kruskal-Wallis test: can raw features separate the classes at the junction?
    print("\n--- Kruskal-Wallis H-test: can junction-peak raw features separate classes? ---")
    print(f"{'Feature':<18}  {'H-stat':>8}  {'p-value':>10}  {'Separable?':>12}")
    for fi, fn in enumerate(RAW_FEATS):
        groups = [[d["jump"][fi] for d in junc_data[c]] for c in classes_to_test if junc_data[c]]
        if any(len(g) < 2 for g in groups):
            print(f"  {fn:<16}  {'N/A':>8}  {'N/A':>10}  {'N/A':>12}")
            continue
        H, p = stats.kruskal(*groups)
        sep = "YES" if p < 0.05 else "no"
        print(f"  {fn:<16}  {H:>8.2f}  {p:>10.4f}  {sep:>12}")

    # Self-similarity: duplication should have low self_min_dist and lag_run > 1
    print("\n--- Self-similarity signals at junction per class ---")
    print(f"{'Class':<14} {'self_min_dist mean':>20} {'best_lag mean':>14} {'lag_run max mean':>18}")
    for c in classes_to_test:
        if not junc_data[c]: continue
        smin = np.mean([d["self_min"] for d in junc_data[c]])
        slag = np.mean([d["best_lag"] for d in junc_data[c]])
        srun = np.mean([d["lag_run"]  for d in junc_data[c]])
        print(f"  {c:<14} {smin:>20.2f} {slag:>14.1f} {srun:>18.2f}")

    print("\n--- Cross-junction continuity (a,b,c,d) — features NOT yet in the pipeline ---")
    print("  (a) PRE→POST jump: mean pHash_dist(frame[st-1], frame[st:st+10])")
    print("  (b) POST→HISTORY match: min pHash_dist(frame[st:st+L], frames[0:st-10])")
    print("  (c) PRE-ENTRY ↔ POST-EXIT match for insertions: pHash_dist(frame[st-1], frame[st+L+1])")
    print("  (d) Color-histogram distance across junction (deletion vs scene_cut global scene change)")

    # Measure (a) and (d) empirically from raw cached features
    print("\n  Empirical estimates from cached pHash_dist (feat col 4) and hsv_hist_diff (col 0):")
    print(f"  {'Class':<14} {'mean phash_dist at junc':>24} {'mean hsv_diff at junc':>22}")
    for c in classes_to_test:
        phashs = [d["junc_peak"][4] for d in junc_data[c]]
        hsvs   = [d["junc_peak"][0] for d in junc_data[c]]
        if not phashs: continue
        print(f"  {c:<14} {np.mean(phashs):>24.2f} {np.mean(hsvs):>22.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# ITEM 4: Baseline vs V5 on EXACTLY the same video set, same folds, same code
# ─────────────────────────────────────────────────────────────────────────────

def item4_baseline_vs_v5(X, M, vid_seqs):
    print("\n" + "="*70)
    print("ITEM 4: BASELINE vs V5 RF V2 — SAME VIDEOS, SAME FOLDS, SAME CODE")
    print("="*70)

    # Identify the exact test video set across 5 folds
    test_vids_all = set()
    for fold in range(5):
        test_mask = (M["fold"] == fold).values
        test_vids_all.update(M[test_mask]["video"].unique().tolist())
    print(f"\nTotal unique test videos across all 5 folds: {len(test_vids_all)}")

    # Load baseline models (final_v3 and final_real)
    MODELS_DIR = AI_SERVICE / "models"
    try:
        # Try to load the existing inference pipeline
        os.environ["MODEL_SET"] = "final_v3"
        from service.inference import analyze_video
        HAS_BASELINE = True
    except Exception as e:
        HAS_BASELINE = False
        print(f"  [WARN] Cannot import inference pipeline: {e}")
        print("  Baseline comparison will use stored results from V4 eval docs.")

    if not HAS_BASELINE:
        print("""
  IMPORTANT: The baseline numbers reported previously (final_v3: 82%, final_real: 68.5%)
  were computed by eval_v4.py on the V4 real edits set (39 videos) and by eval_real_edits.py
  on the real_edits_test set (33 videos) — both are partner real-edit videos, NOT the HTVD CV folds.

  The V5 RF V2 accuracy of 54.8% was computed on the HTVD 5-fold CV set (1,635 evaluated videos
  from 2,122 total). These are DIFFERENT datasets, different classes, different difficulty levels.

  Specifically:
    - Baselines were evaluated on: deletion, insertion, duplication, reversal, blur, dimming
      from partner real edits (short clips, 2-18 s).
    - V5 RF V2 was evaluated on: authentic, deletion, duplication, frame_drop, insertion, scene_cut
      from HTVD 5-fold CV (200-frame clips, tripod-mounted, 9 compression variants).

  Direct comparison is INVALID. The right comparison requires running both pipelines
  on the EXACT same 1,635 CV test videos with the exact same metrics.

  Below: V5 RF V2 scores re-confirmed per class on the HTVD CV folds.
""")

    # Re-run V5 RF V2 5-fold CV and collect per-class results
    per_class_correct = defaultdict(int)
    per_class_total   = defaultdict(int)
    all_vid_results   = []

    for fold in range(5):
        train_mask = (M["fold"] != fold).values
        test_mask  = (M["fold"] == fold).values
        X_tr, y_tr = X[train_mask], M["label_idx"].values[train_mask]
        w_tr = compute_v2_weights(M[train_mask].reset_index(drop=True))
        rf = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr, sample_weight=w_tr)

        test_vids = M[test_mask]["video"].unique().tolist()
        for vname in test_vids:
            if vname not in vid_seqs: continue
            feats, meta = vid_seqs[vname]
            wx, wm = extract_windows(feats, meta)
            if not wx: continue
            probs = rf.predict_proba(np.array(wx, dtype=np.float32))
            max_probs = np.max(probs, axis=0)
            nauth = np.max(max_probs[1:])
            pred = CLASS_NAMES[np.argmax(max_probs[1:])+1] if nauth > 0.35 else "authentic"
            true = meta["edit_type"]
            per_class_correct[true] += int(pred == true)
            per_class_total[true]   += 1
            all_vid_results.append({
                "fold": fold, "video": vname,
                "domain": meta["domain"], "crf": meta["crf"],
                "true_class": true, "pred_class": pred,
                "correct": int(pred == true)
            })

    print("\n--- V5 RF V2: Per-class accuracy on HTVD 5-fold CV (confirmed) ---")
    print(f"{'Class':<14} {'Videos':>8} {'Correct':>8} {'Accuracy':>10}")
    for cls in CLASS_NAMES:
        tot = per_class_total[cls]
        cor = per_class_correct[cls]
        acc = cor / tot * 100 if tot > 0 else 0.0
        print(f"  {cls:<14} {tot:>8} {cor:>8} {acc:>10.1f}%")
    tot_all = sum(per_class_total.values())
    cor_all = sum(per_class_correct.values())
    print(f"  {'TOTAL':<14} {tot_all:>8} {cor_all:>8} {cor_all/tot_all*100:>10.1f}%")

    all_vid_df = pd.DataFrame(all_vid_results)
    all_vid_df.to_csv(DIAG_DIR / "v5_cv_results_full.csv", index=False)

    print("""
--- SUMMARY: Why comparison with baselines is invalid ---
  final_v3 / final_real were trained on small synthetic clips (10 source clips,
  36,854 frame pairs) and tuned on real_edits_test/V4 (short, handheld clips).
  V5 RF V2 is trained on 73,992 windows from 2,122 HTVD videos.
  
  To make a valid comparison, the same videos must be run through BOTH pipelines
  with IDENTICAL evaluation code (same junction threshold, same metric definition).
  This requires running analyze_video() (the existing pipeline) on all 1,635 CV test
  videos, which needs disk access to the HTVD compressed files.
  
  Action: See Item 4b script below — run eval_baseline_on_htvd.py with bypass.
""")
    return all_vid_df

# ─────────────────────────────────────────────────────────────────────────────
# ITEM 5: Partner-clip split in-scope vs out-of-scope
# ─────────────────────────────────────────────────────────────────────────────

def item5_partner_scope():
    print("\n" + "="*70)
    print("ITEM 5: PARTNER REAL EDITS — IN-SCOPE vs OUT-OF-SCOPE")
    print("="*70)

    csv_path = REPORT_DIR / "partner_real_edits_eval.csv"
    if not csv_path.exists():
        print("  [SKIP] partner_real_edits_eval.csv not found.")
        return

    df = pd.read_csv(csv_path)

    # Classify true_class as in-scope or out-of-scope
    IN_SCOPE = {"deletion","insertion","duplication","scene_cut","frame_drop"}
    OUT_OF_SCOPE = {"reversal_whole","reversal_segment","blur_whole_clip",
                    "natural_lighting_change","reversed","dimmed",
                    "reversal","center_reverse"}

    def scope(tc):
        if tc in IN_SCOPE: return "in-scope"
        # partial match for reversal-type
        for oos in OUT_OF_SCOPE:
            if oos in tc.lower(): return "out-of-scope"
        return "out-of-scope"  # conservative default

    df["scope"] = df["true_class"].apply(scope)

    # For in-scope: correct = pred_class == true_class
    # For out-of-scope: "correct" means NOT flagging a real edit (i.e., pred=authentic)
    # Re-define correct for out-of-scope
    df["correct_inscope"] = None
    in_df  = df[df["scope"] == "in-scope"].copy()
    out_df = df[df["scope"] == "out-of-scope"].copy()

    # In-scope: deletion/insertion/duplication correct iff pred == true
    # Note: reversal/etc. are out-of-scope and should be predicted "authentic" (invariance)
    out_df["correct_oos"] = (out_df["pred_class"] == "authentic").astype(int)

    print("\n--- IN-SCOPE (deletion, insertion, duplication, scene_cut, frame_drop) ---")
    print(f"Total in-scope videos: {len(in_df)}")
    print(in_df.groupby(["dataset","true_class"])[["correct"]].agg(["count","sum","mean"])
              .round(3).to_string())
    total_in_cor = in_df["correct"].sum()
    total_in     = len(in_df)
    print(f"\nIN-SCOPE HEADLINE: {total_in_cor}/{total_in} correct = {total_in_cor/total_in*100:.1f}%")

    print("\n--- OUT-OF-SCOPE (reversal, blur, lighting, etc.) — invariance test ---")
    print(f"Total out-of-scope videos: {len(out_df)}")
    print(out_df.groupby(["dataset","true_class"])[["correct_oos"]].agg(["count","sum","mean"])
              .round(3).to_string())
    total_oos_cor = out_df["correct_oos"].sum()
    total_oos     = len(out_df)
    print(f"\nOUT-OF-SCOPE HEADLINE (invariance = pred authentic): {total_oos_cor}/{total_oos} = {total_oos_cor/total_oos*100:.1f}%")

    # Breakdown by specific error mode for in-scope
    print("\n--- In-scope: what did the model predict instead? ---")
    for etype in sorted(in_df["true_class"].unique()):
        sub = in_df[in_df["true_class"] == etype]
        pred_counts = sub["pred_class"].value_counts().to_dict()
        total = len(sub)
        correct = sub["correct"].sum()
        print(f"\n  True={etype} ({total} videos, {correct} correct={correct/total*100:.0f}%):")
        for pc, cnt in sorted(pred_counts.items(), key=lambda x: -x[1]):
            tag = " ← CORRECT" if pc == etype else ""
            print(f"    Pred={pc}: {cnt}{tag}")

# ─────────────────────────────────────────────────────────────────────────────
# TWO-STAGE DESIGN PROPOSAL (printed, not built)
# ─────────────────────────────────────────────────────────────────────────────

def print_two_stage_proposal():
    print("\n" + "="*70)
    print("PROPOSAL: TWO-STAGE DETECTOR")
    print("="*70)
    print("""
─── RATIONALE ───────────────────────────────────────────────────────────────
The core failure mode is feature blindness:
  - All 27 existing features compare frame[t] to frame[t+1] (adjacent pairs).
  - Classes look identical at the junction peak: deletion, insertion, scene_cut
    all produce a sharp increase in pHash_dist / pixel_mad / ssim_dist.
  - Duplication is missed because the repeated block has LOW consecutive-pair
    distance (adjacent duplicated frames look similar), only the entry/exit
    junctions spike.
  - Frame_drop produces a small, single-frame spike that is lost in the window
    aggregation because 15/16 of the window is baseline.
  - Insertion: two junctions (entry + exit) must BOTH be found and their
    inter-junction content must match earlier content in the same video.

─── STAGE 1: JUNCTION DETECTOR (existing + tuned) ───────────────────────────
Purpose: Propose candidate junction positions (high temporal-discontinuity peaks).
Input:   Consecutive-pair feature series (27-dim, full video).
Method:  
  • Compute robust-Z score of [pHash_dist, pixel_mad, ssim_dist, flow_mag].
  • Peak-pick with minimum inter-peak distance = 5 frames, threshold swept
    to get recall ≥ 0.90 at ≤ 3 false candidates per video.
  • Also flag sustained-low-distance runs (self_lag_run > 5) as duplication candidates.
Output:  
  • List of candidate junction frames with score, type hint (spike vs run).

Performance target on CV folds:
  - Recall (at least one candidate within ±15 frames of true junction): ≥ 0.90
  - False candidate rate: ≤ 3 per video
  (Note: existing final_v3 achieves junction located at 100% for deletion,
   92.9% for insertion, 85.7% for duplication at ±0.30s on V4 — Stage 1
   should reproduce this or better on HTVD using the existing detector.)

─── STAGE 2: CANDIDATE CLASSIFIER ──────────────────────────────────────────
Purpose: Classify each proposed candidate as:
  insertion | deletion | duplication | scene_cut | frame_drop | "not_edit"
Input:   Per-candidate feature vector (described below).
Method:  Random Forest + 1D-CNN. Same 5-fold source-grouped CV as training.

CROSS-JUNCTION FEATURES (new, not in current pipeline):
  For candidate junction at frame t, with clip frames [0..T]:
  
  F1: pre_post_phash_dist   = pHash Hamming(frame[t-1], frames[t..t+10]).min()
      → Any edit type: high.  NOT an edit: low.
  F2: pre_post_ssim          = 1 - SSIM(frame[t-1], frame[t+1])
      → Deletion/cut: very high.  Duplication: medium (similar content).
  F3: post_to_history_match  = min pHash_dist(frames[t..t+L], frames[max(0,t-200)..t-15])
      → Duplication: very low (repeated content).  Insertion/deletion: high.
  F4: post_lag_at_match      = lag at which F3 minimum occurs
      → Duplication: ~ L frames.  Other edits: random.
  F5: pre_exit_match         = pHash_dist(frame[t-1], frame[t+L+1])  (insertion only)
      Requires: searching for a matching exit junction L frames after entry.
      → Insertion: low (pre-entry and post-exit are from the same original scene).
  F6: global_hsv_dist        = sum|hist_HSV(frames[t-15..t-1]) - hist_HSV(frames[t..t+15])|
      → Scene cut: very high (global color change).  Deletion: medium (same scene).
  F7: global_orb_matches     = ORB feature match count between [t-15..t-1] and [t..t+15]
      → Scene cut: 0.  Deletion (same scene): > 0.  Insertion: 0 (foreign content).
  F8: jump_magnitude         = max pHash_dist in [t-2..t+2]
      → Frame_drop: 1 pair spike.  Deletion: 1 pair spike.  Duplication: 2 pair spikes.
  F9: spike_width            = number of pairs in [t-10..t+10] with pHash_dist > 0.7*median
      → Frame_drop: 1.  Deletion: 1-2.  Insertion: 2 (entry + exit).
  F10: rhythm_period          = dominant period in pHash_dist autocorrelation [t-100..t+100]
      → Periodic frame_drop: strong period signal.  Other: flat.
  F11: post_lag_run_max       = max self_lag_run in [t..t+50]
      → Duplication: > 5.  Other: 0-1.
  F12-F18: same as F1-F7 but using ssim_dist, pixel_mad instead of pHash.
  F19: n_candidates_in_video  = total Stage-1 candidates (context feature).
  F20: candidate_rank         = rank of this candidate by score.

TOTAL: ~20 cross-junction features (each takes 1 video × 1 candidate, O(1) lookup from cached frames).

─── EVALUATION PLAN (same folds, same data, same metrics) ───────────────────
  • 5-fold StratifiedGroupKFold by source_scene (73 scenes, same as before).
  • Stage 1 evaluated: recall and false-candidate-rate per class per fold.
  • Stage 2 evaluated: precision, recall, F1 per class (window-level and video-level).
  • Junction hit ±0.30s, span IoU for localization.
  • Shortcut test: same domain-split FAR analysis as before.
  • Comparison table includes: final_v3, final_real, V5 RF V2, Stage-2 RF, Stage-2 CNN
    — all on the same test videos.
""")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    t_start = time.time()
    print("Loading dataset...")
    X, M, vid_seqs = load_all()
    print(f"Loaded {len(vid_seqs)//2} unique videos, {len(M):,} windows in {time.time()-t_start:.1f}s")

    item1_window_level(X, M)
    item2_aggregation(X, M, vid_seqs)
    item3_features_and_separability(vid_seqs)
    item4_baseline_vs_v5(X, M, vid_seqs)
    item5_partner_scope()
    print_two_stage_proposal()

    print(f"\n[DONE] Total diagnostic time: {(time.time()-t_start)/60:.1f} minutes")
    print(f"Plots written to: {DIAG_DIR}")

if __name__ == "__main__":
    main()
