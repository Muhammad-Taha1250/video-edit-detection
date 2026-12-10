"""R1 acceptance run: NMS earliest -> strongest evidence. Frozen protocol:
  * RF per fold: same hyper-parameters/seeds as eval_cadence_gop_mask.py, trained ONLY on old-NMS candidates of the
    training folds, kept in memory (nothing is written to models/).
  * Threshold per fold: the balanced (5% clean-FA) threshold derived exactly as in the baseline from old-NMS OOF.
  * New rules only change which candidates are produced / how the decision is made on held-out videos.
"""
import sys, json, pickle, time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from sklearn.ensemble import RandomForestClassifier
from service.inference import get_models

OUT = Path(__file__).resolve().parent
t0 = time.time()
cv = load_cached_videos()
cut_det, fd_det, _ = get_models()
print("videos", len(cv), flush=True)

V = {}
for k, (vname, (r, feats)) in enumerate(cv.items()):
    tags, pc, pf, z = raw_candidates(feats, cut_det, fd_det)
    old = nms_old(tags)
    new = nms_new(tags, feats, z)
    if k < 40:
        ref = ts.generate_stage1_candidates(feats, cut_det, fd_det, mask_fd_gop=False)[0]
        assert ref == old, (vname, ref, old)
    T = len(feats)
    Xo = [ts.extract_candidate_features(feats, c, T, pc, pf, z) for c in old]
    Xn = [ts.extract_candidate_features(feats, c, T, pc, pf, z) for c in new]
    V[vname] = dict(row=r.to_dict(), tags={c: sorted(t) for c, t in tags.items()}, old=old, new=new, Xo=np.vstack(Xo) if Xo else np.zeros((0, 30)), Xn=np.vstack(Xn) if Xn else np.zeros((0, 30)),
                    z=z, pc=pc, pf=pf)
    if k % 300 == 0:
        print(k, round(time.time() - t0), flush=True)
print("stage1 done", round(time.time() - t0), "s", flush=True)

# --- baseline reproduction (old NMS, refit RF per fold) ---
rows_old = []
for vname, d in V.items():
    r = d["row"]
    lbls = label_candidates(d["old"], r["edit_type"], int(r["start_frame"]), int(r["end_frame"]))
    d["lbl_old"] = [CLS[l] for l in lbls]
Xtr_all = np.vstack([d["Xo"] for d in V.values() if len(d["old"])])
ytr_all = np.concatenate([d["lbl_old"] for d in V.values() if len(d["old"])])
fold_of = np.concatenate([[int(d["row"]["fold"])] * len(d["old"]) for d in V.values() if len(d["old"])])
print("old candidates", len(ytr_all), "(baseline 8201)", flush=True)

rfs = {}
oof = np.zeros((len(ytr_all), 6), dtype=np.float32)
for f in range(5):
    rf = RandomForestClassifier(n_estimators=150, max_depth=16, class_weight="balanced", random_state=42 + f, n_jobs=-1)
    rf.fit(Xtr_all[fold_of != f], ytr_all[fold_of != f])
    rfs[f] = rf
    oof[fold_of == f] = rf.predict_proba(Xtr_all[fold_of == f])
ptr = 0
for vname, d in V.items():
    n = len(d["old"])
    d["P_old"] = oof[ptr:ptr + n]
    ptr += n
    d["maxp_old"] = float(np.max(d["P_old"][:, 1:])) if n else 0.0

def thresholds(target):
    th = {}
    for f in range(5):
        s = np.sort([d["maxp_old"] for d in V.values() if int(d["row"]["fold"]) != f and d["row"]["edit_type"] == "authentic"])
        th[f] = float(s[min(int(np.floor((1 - target) * len(s))), len(s) - 1)])
    return th

TH = {m: thresholds(t) for m, t in (("strict", .01), ("balanced", .05), ("sensitive", .10))}
print("thresholds balanced", {k: round(v, 4) for k, v in TH["balanced"].items()}, flush=True)

# new-candidate probabilities from the fold RF that never saw the video's fold
for vname, d in V.items():
    f = int(d["row"]["fold"])
    d["P_new"] = rfs[f].predict_proba(d["Xn"]) if len(d["new"]) else np.zeros((0, 6))

res = {}
for mode in ("balanced",):
    rb, rn = [], []
    for vname, d in V.items():
        f = int(d["row"]["fold"]); th = TH[mode][f]
        pc_, pt_, mx = baseline_decision(d["old"], d["P_old"], th)
        rb.append(dict(video=vname, true_class=d["row"]["edit_type"], pred_class=pc_, pred_t=pt_))
        pc2, pt2, mx2 = baseline_decision(d["new"], d["P_new"], th)
        rn.append(dict(video=vname, true_class=d["row"]["edit_type"], pred_class=pc2, pred_t=pt2))
    res[mode] = dict(baseline=summarize(rb), r1=summarize(rn))
    pd.DataFrame(rb).to_csv(OUT / "oof_baseline_balanced.csv", index=False)
    pd.DataFrame(rn).to_csv(OUT / "oof_r1_balanced.csv", index=False)
res["n_cands"] = dict(old=int(sum(len(d["old"]) for d in V.values())), new=int(sum(len(d["new"]) for d in V.values())))
json.dump(res, open(OUT / "r1_results.json", "w"), indent=1)
pickle.dump(dict(V=V, TH=TH), open(OUT / "cache_r1.pkl", "wb"))
print(json.dumps(res, indent=1))
print("total", round(time.time() - t0), "s")
