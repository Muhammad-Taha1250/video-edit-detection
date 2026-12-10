"""R2 + R5 combined OOF acceptance test (layered on R1 and R3).
Chooses the R2 pHash return-distance threshold STRICTLY from out-of-fold data (4 training folds per outer fold f):
  t_f = argmax_{t in 0..24} F1(video has hard-cut pair with d <= t  vs  true_class == 'insertion')
Never uses partner clips or fold f to select t_f.
Also computes the full R5 acceptance table across all 1,617 OOF videos at balanced mode:
  Baseline (v5) -> R1 -> R1+R2 -> R1+R3 -> R1+R2+R3.
"""
import sys, json, pickle
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from pipeline.decision_v6 import dup_run

OUT = Path(__file__).resolve().parent
D = pickle.load(open(OUT / "cache_r1.pkl", "rb"))
V, TH = D["V"], D["TH"]
F = pickle.load(open(OUT / "r2_frames.pkl", "rb"))
R = F["res"]
HARD = 16.0
r1_df = pd.read_csv(OUT / "oof_r1_balanced.csv").set_index("video")
base_df = pd.read_csv(OUT / "oof_baseline_balanced.csv").set_index("video")
cv = load_cached_videos()

def ham(a, b):
    return int(a ^ b).bit_count()

# Build pair table over R1 candidates
pairs = []
for v, d in V.items():
    if v not in R:
        continue
    fr = R[v]["frames"]
    feats = cv[v][1]
    row = d["row"]
    hc = [c for c in d["new"] if feats[c, 4] >= HARD]
    for i, e in enumerate(hc):
        for x in hc[i + 1:]:
            if 5 <= x - e <= 150 and e in fr and (x + 1) in fr:
                dh = ham(fr[e][0], fr[x + 1][0])
                hh = float(np.abs(fr[e][1].astype(np.float32) - fr[x + 1][1].astype(np.float32)).sum())
                true_pair = (
                    row["edit_type"] == "insertion"
                    and abs(e - int(row["start_frame"])) <= 10
                    and abs(x - int(row["end_frame"])) <= 10
                )
                pairs.append(dict(
                    video=v, fold=int(row["fold"]), cls=row["edit_type"],
                    e=e, x=x, d=dh, h=hh, true_pair=true_pair
                ))
P = pd.DataFrame(pairs)
P.to_csv(OUT / "r2_pairs.csv", index=False)

# Distributions: pair-level and video-level min distance
def pctls(series):
    if len(series) == 0:
        return {"n": 0}
    q = np.percentile(series, [0, 5, 25, 50, 75, 95, 100]).round(2).tolist()
    return {"n": int(len(series)), "pctl_0_5_25_50_75_95_100": q}

vmin = P.groupby(["video", "fold", "cls"]).agg(min_d=("d", "min"), min_h=("h", "min")).reset_index()
groups_pair = {
    "insertion_true_pair": P[P.true_pair],
    "insertion_other_pair": P[(P.cls == "insertion") & ~P.true_pair],
    "scene_cut": P[P.cls == "scene_cut"],
    "deletion": P[P.cls == "deletion"],
    "duplication": P[P.cls == "duplication"],
    "frame_drop": P[P.cls == "frame_drop"],
    "authentic": P[P.cls == "authentic"],
}
dists = {}
for g, s in groups_pair.items():
    dists[g] = {
        "videos": int(s.video.nunique()) if len(s) else 0,
        "pHash": pctls(s["d"]),
        "hsv_L1": pctls(s["h"]),
    }
vid_dists = {}
for c in ["insertion", "scene_cut", "deletion", "duplication", "frame_drop", "authentic"]:
    s = vmin[vmin.cls == c]
    vid_dists[c] = {"videos_with_pair": int(len(s)), "min_pHash": pctls(s["min_d"]), "min_hsv_L1": pctls(s["min_h"])}

# Nested OOF threshold selection: maximize F1 of (insertion vs all other classes) on the 4 training folds
ths_f1 = {}
all_vid_meta = pd.DataFrame([dict(video=v, fold=int(d["row"]["fold"]), cls=d["row"]["edit_type"]) for v, d in V.items()])
all_vid_meta = all_vid_meta.merge(vmin[["video", "min_d", "min_h"]], on="video", how="left")

for f in range(5):
    tr = all_vid_meta[all_vid_meta.fold != f]
    y_true = (tr.cls == "insertion").values
    best_t, best_f1 = 0, -1.0
    for t in range(0, 25):
        y_pred = (tr.min_d.fillna(999).values <= t)
        tp = int((y_pred & y_true).sum())
        fp = int((y_pred & ~y_true).sum())
        fn = int((~y_pred & y_true).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    ths_f1[f] = {"t": int(best_t), "train_f1": round(best_f1, 4)}

prod_t = int(np.median([x["t"] for x in ths_f1.values()]))

# Precompute dup_run per video
dup_runs = {v: dup_run(cv[v][1]) for v in V}

def eval_combo(use_r2=False, use_r3=False, r2_mode="standalone"):
    rows = []
    triggers = {"r2": {}, "r3": {}}
    for v, d in V.items():
        f = int(d["row"]["fold"])
        true = d["row"]["edit_type"]
        pred = r1_df.loc[v, "pred_class"]
        r3_hit = dup_runs[v] if use_r3 else None
        t_f = ths_f1[f]["t"]
        sub = P[(P.video == v) & (P.d <= t_f)] if (use_r2 and len(P)) else P.iloc[0:0]
        r2_hit = len(sub) > 0 and (r2_mode == "standalone" or pred != "authentic")
        if r3_hit is not None:
            pred = "duplication"
            triggers["r3"][true] = triggers["r3"].get(true, 0) + 1
        elif r2_hit:
            pred = "insertion"
            triggers["r2"][true] = triggers["r2"].get(true, 0) + 1
        rows.append(dict(video=v, true_class=true, pred_class=pred))
    return summarize(rows), triggers, rows

s_base = summarize(base_df.reset_index().to_dict("records"))
s_r1 = summarize(r1_df.reset_index().to_dict("records"))
s_r1_r2, tr_r2, rows_r1_r2 = eval_combo(use_r2=True, use_r3=False)
s_r1_r3, tr_r3, rows_r1_r3 = eval_combo(use_r2=False, use_r3=True)
s_all, tr_all, rows_all = eval_combo(use_r2=True, use_r3=True)
pd.DataFrame(rows_all).to_csv(OUT / "oof_v6_balanced.csv", index=False)

def check_r5(cand, base):
    fa_ok = cand["clean_fa_pct"] <= 6.5
    drops = {c: round(cand[c]["pct"] - base[c]["pct"], 1) for c in EVAL_CLASSES}
    min_drop = min(drops.values())
    passed = fa_ok and (min_drop >= -3.0)
    return {"passed": passed, "fa_ok": fa_ok, "min_class_delta": min_drop, "deltas_vs_baseline": drops}

out = {
    "pair_distributions": dists,
    "video_min_distributions": vid_dists,
    "nested_r2_thresholds": ths_f1,
    "production_r2_threshold": prod_t,
    "results": {
        "baseline": s_base,
        "r1": s_r1,
        "r1_r2": s_r1_r2,
        "r1_r3": s_r1_r3,
        "r1_r2_r3": s_all,
    },
    "acceptance_r5": {
        "r1": check_r5(s_r1, s_base),
        "r1_r2": check_r5(s_r1_r2, s_base),
        "r1_r3": check_r5(s_r1_r3, s_base),
        "r1_r2_r3": check_r5(s_all, s_base),
    },
    "triggers": {"r1_r2": tr_r2, "r1_r3": tr_r3, "r1_r2_r3": tr_all},
}
json.dump(out, open(OUT / "r5_acceptance.json", "w"), indent=1)

print("=== R2 NESTED OOF THRESHOLDS (max F1 insertion vs rest on 4 train folds) ===")
print(ths_f1, "-> median prod_t =", prod_t)
print("\n=== R2 DISTRIBUTIONS (pHash Hamming & HSV L1) ===")
for k in ["insertion_true_pair", "scene_cut", "deletion", "duplication", "frame_drop", "authentic"]:
    v = dists[k]
    print(f"  {k:20s} vids={v['videos']:3d} pHash={v['pHash']} | hsv={v['hsv_L1']}")
print("\n=== R5 ACCEPTANCE TABLE (1,617 OOF videos, balanced) ===")
hdr = f"{'Config':10s} | {'CleanFA':11s} | {'scene_cut':9s} | {'insertion':9s} | {'deletion':9s} | {'duplicat':9s} | {'frame_drp':9s} | {'Flagged':7s} | R5"
print(hdr)
print("-" * len(hdr))
for name in ["baseline", "r1", "r1_r2", "r1_r3", "r1_r2_r3"]:
    b = out["results"][name]
    acc = "BASE" if name == "baseline" else ("PASS" if out["acceptance_r5"][name]["passed"] else "FAIL")
    print(f"{name:10s} | {b['clean_fa']:2d}/{b['clean_n']} {b['clean_fa_pct']:5.2f}% | "
          f"{b['scene_cut']['pct']:5.1f}%    | {b['insertion']['pct']:5.1f}%    | "
          f"{b['deletion']['pct']:5.1f}%    | {b['duplication']['pct']:5.1f}%    | "
          f"{b['frame_drop']['pct']:5.1f}%    | {b['tampered_flagged_pct']:5.1f}%  | {acc}")
print("\nR5 deltas vs baseline:", json.dumps(out["acceptance_r5"], indent=1))
print("Triggers (r1_r2_r3):", tr_all)
