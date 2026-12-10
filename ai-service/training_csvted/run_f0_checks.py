import sys
import csv
import json
import ast
import re
from pathlib import Path
from collections import defaultdict
import numpy as np

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

from pipeline.features_v2 import FEATURE_NAMES_V2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

OUT_DIR = AI_SERVICE / "training_csvted"
CACHE_DIR = OUT_DIR / "features_cache"
SYNTH_CACHE = CACHE_DIR / "synthetic_v3"
REAL_CACHE = CACHE_DIR / "real_recompressed"

STRIDE = 8
MARGIN = 32

def normalize_csvted_scene(raw: str) -> str:
    norm = re.sub(r'\s+', ' ', raw.strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    return norm[:m.start()].strip() if m else norm

def run_f0_1():
    print("================ F0.1: CLEAN-REAL VS CLEAN-SYNTHETIC (WITH & WITHOUT self_*) ================")
    with open(OUT_DIR / "real_videos_recompression_manifest_v2.csv", "r", encoding="utf-8") as f:
        real_manifest = list(csv.DictReader(f))
    real_win_annot = defaultdict(list)
    with open(OUT_DIR / "real_windows_junction_only_unified.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            real_win_annot[r["path"]].append(r)

    clean_real_samples = []
    for item in real_manifest:
        feat_path = REAL_CACHE / f"{item['instance_id']}.npy"
        feats = np.load(str(feat_path))
        N_trans = len(feats)
        sc = item["scene_id"]
        if item["source_type"] == "viffd":
            norm_scene = f"viffd_{sc.lower().strip()}"
            w_start = 0
            while (w_start + 31) <= N_trans:
                feat_mean = np.mean(feats[w_start : w_start + 31], axis=0)
                clean_real_samples.append({
                    "features": feat_mean,
                    "scene": norm_scene,
                    "n_frames": N_trans + 1,
                    "win_center_t": w_start + 15.5,
                    "source": "VIFFD"
                })
                w_start += STRIDE
        else:
            norm_scene = normalize_csvted_scene(sc)
            for a in real_win_annot.get(item["path"], []):
                if a["window_type"] == "clean":
                    w_start = int(a["window_idx"]) * STRIDE
                    if (w_start + 31) <= N_trans:
                        feat_mean = np.mean(feats[w_start : w_start + 31], axis=0)
                        clean_real_samples.append({
                            "features": feat_mean,
                            "scene": norm_scene,
                            "n_frames": N_trans + 1,
                            "win_center_t": w_start + 15.5,
                            "source": "CSVTED"
                        })

    with open(OUT_DIR / "synthetic_v3_manifest.csv", "r", encoding="utf-8") as f:
        synth_manifest = list(csv.DictReader(f))

    clean_synth_samples = []
    for item in synth_manifest:
        feat_path = SYNTH_CACHE / f"{item['clip_id']}.npy"
        feats = np.load(str(feat_path))
        N_trans = len(feats)
        sc = item["source_scene"]
        norm_scene = sc.lower().strip() if item["source_dataset"] == "VIFFD" else normalize_csvted_scene(sc)
        c_cls = item["class"]
        raw_junc = item["junctions"]
        junctions = ast.literal_eval(raw_junc) if raw_junc else []
        w_start = 0
        while (w_start + 31) <= N_trans:
            w_end = w_start + 31
            if c_cls == "original" or not junctions:
                is_clean = True
            else:
                has_junc = any(w_start <= j <= w_end for j in junctions)
                near_junc = any(abs(w_start - j) < MARGIN or abs(w_end - j) < MARGIN for j in junctions)
                is_clean = (not has_junc) and (not near_junc)
            if is_clean:
                feat_mean = np.mean(feats[w_start : w_start + 31], axis=0)
                clean_synth_samples.append({
                    "features": feat_mean,
                    "scene": norm_scene,
                    "n_frames": N_trans + 1,
                    "win_center_t": w_start + 15.5,
                    "source": "SYNTH"
                })
            w_start += STRIDE

    # Exact same subsampling as D1 (seed 42, n=5000 each)
    rng = np.random.default_rng(42)
    n_sample = min(len(clean_real_samples), len(clean_synth_samples), 5000)
    idx_real = rng.choice(len(clean_real_samples), n_sample, replace=False)
    idx_synth = rng.choice(len(clean_synth_samples), n_sample, replace=False)
    sub_real = [clean_real_samples[i] for i in idx_real]
    sub_synth = [clean_synth_samples[i] for i in idx_synth]

    all_disc = sub_real + sub_synth
    X_all = np.array([s["features"] for s in all_disc])
    y = np.array([0]*len(sub_real) + [1]*len(sub_synth))
    groups = np.array([s["scene"] for s in all_disc])

    non_self_idx = [i for i, n in enumerate(FEATURE_NAMES_V2) if not n.startswith("self_")]
    non_self_names = [FEATURE_NAMES_V2[i] for i in non_self_idx]

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(X_all, y, groups))

    def eval_subset(X, names, label):
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced", random_state=42, n_jobs=4)
        baccs, imps = [], []
        for tr, va in splits:
            rf.fit(X[tr], y[tr])
            preds = rf.predict(X[va])
            baccs.append(balanced_accuracy_score(y[va], preds))
            imps.append(rf.feature_importances_)
        mean_b = float(np.mean(baccs)) * 100.0
        std_b = float(np.std(baccs)) * 100.0
        mean_i = np.mean(imps, axis=0)
        top_idx = np.argsort(mean_i)[::-1][:10]
        top_f = [(names[i], round(float(mean_i[i]), 4)) for i in top_idx]
        print(f"\n[{label}] Balanced Accuracy: {mean_b:.2f}% +/- {std_b:.2f}% | Per-fold: {[round(b*100, 2) for b in baccs]}")
        print(f"[{label}] Top features: {top_f}")
        return {"balanced_acc_pct": round(mean_b, 2), "std_pct": round(std_b, 2), "per_fold": [round(b*100, 2) for b in baccs], "top_features": top_f}

    res_all = eval_subset(X_all, FEATURE_NAMES_V2, "All 27 features")
    res_no_self = eval_subset(X_all[:, non_self_idx], non_self_names, "Without self_* (24 features)")

    # Evidence for clip length leaking through self_*
    idx_lag = FEATURE_NAMES_V2.index("self_best_lag")
    idx_dist = FEATURE_NAMES_V2.index("self_min_dist")
    idx_run = FEATURE_NAMES_V2.index("self_lag_run")

    real_lags = np.array([s["features"][idx_lag] for s in sub_real])
    synth_lags = np.array([s["features"][idx_lag] for s in sub_synth])
    real_dists = np.array([s["features"][idx_dist] for s in sub_real])
    synth_dists = np.array([s["features"][idx_dist] for s in sub_synth])
    real_lens = np.array([s["n_frames"] for s in sub_real])
    synth_lens = np.array([s["n_frames"] for s in sub_synth])
    real_ts = np.array([s["win_center_t"] for s in sub_real])
    synth_ts = np.array([s["win_center_t"] for s in sub_synth])

    all_lags = np.concatenate([real_lags, synth_lags])
    all_lens = np.concatenate([real_lens, synth_lens])
    all_ts = np.concatenate([real_ts, synth_ts])

    corr_lag_len = float(np.corrcoef(all_lags, all_lens)[0, 1])
    corr_lag_t = float(np.corrcoef(all_lags, all_ts)[0, 1])

    # Check truncation of lookback [t-200, t-10] when t < 200
    real_early = float(np.mean(real_ts < 200)) * 100.0
    synth_early = float(np.mean(synth_ts < 200)) * 100.0
    # Also check CSVTED real vs VIFFD real separately
    csvted_lags = np.array([s["features"][idx_lag] for s in sub_real if s["source"] == "CSVTED"])
    viffd_lags = np.array([s["features"][idx_lag] for s in sub_real if s["source"] == "VIFFD"])

    # Also test matched window positions (t < 180 only) with all 27 vs no self_*
    mask_t180 = all_ts < 180
    X_t180 = X_all[mask_t180]
    y_t180 = y[mask_t180]
    g_t180 = groups[mask_t180]
    n_r180 = int(np.sum(y_t180 == 0))
    n_s180 = int(np.sum(y_t180 == 1))
    rf_t = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced", random_state=42, n_jobs=4)
    b180_all, b180_noself = [], []
    for tr, va in sgkf.split(X_t180, y_t180, g_t180):
        rf_t.fit(X_t180[tr], y_t180[tr])
        b180_all.append(balanced_accuracy_score(y_t180[va], rf_t.predict(X_t180[va])))
        rf_t.fit(X_t180[tr][:, non_self_idx], y_t180[tr])
        b180_noself.append(balanced_accuracy_score(y_t180[va], rf_t.predict(X_t180[va][:, non_self_idx])))

    evidence = {
        "real_clip_frames_median": float(np.median(real_lens)),
        "real_clip_frames_p10_p90": [float(np.percentile(real_lens, 10)), float(np.percentile(real_lens, 90))],
        "synth_clip_frames_median": float(np.median(synth_lens)),
        "synth_clip_frames_p10_p90": [float(np.percentile(synth_lens, 10)), float(np.percentile(synth_lens, 90))],
        "pct_windows_with_t_lt_200": {"real_pct": round(real_early, 1), "synth_pct": round(synth_early, 1)},
        "self_best_lag_mean_median": {
            "real_all": [round(float(np.mean(real_lags)), 2), round(float(np.median(real_lags)), 2)],
            "real_csvted": [round(float(np.mean(csvted_lags)), 2), round(float(np.median(csvted_lags)), 2)],
            "real_viffd": [round(float(np.mean(viffd_lags)), 2), round(float(np.median(viffd_lags)), 2)],
            "synth": [round(float(np.mean(synth_lags)), 2), round(float(np.median(synth_lags)), 2)],
        },
        "self_min_dist_mean_median": {
            "real": [round(float(np.mean(real_dists)), 2), round(float(np.median(real_dists)), 2)],
            "synth": [round(float(np.mean(synth_dists)), 2), round(float(np.median(synth_dists)), 2)],
        },
        "pearson_corr_self_best_lag_vs_clip_len": round(corr_lag_len, 4),
        "pearson_corr_self_best_lag_vs_win_t": round(corr_lag_t, 4),
        "matched_position_t_lt_180": {
            "n_real": n_r180,
            "n_synth": n_s180,
            "all_27_bacc_pct": round(float(np.mean(b180_all)) * 100.0, 2),
            "no_self_24_bacc_pct": round(float(np.mean(b180_noself)) * 100.0, 2)
        }
    }
    print("\n[Evidence on clip length & self_* leakage]")
    print(json.dumps(evidence, indent=2))
    return {"all_27": res_all, "no_self_24": res_no_self, "evidence": evidence}

def run_f0_2():
    print("\n================ F0.2: DUPLICATION CONTROL HAS_CTRL == FALSE CHECK ================")
    inv = {r["path"]: r for r in csv.DictReader(open(OUT_DIR / "csvted_inventory.csv"))}
    prev = json.load(open(OUT_DIR / "dup_vs_ins_phash_results.json"))
    hits = []
    for item in prev["duplication_samples"]:
        vpath = item["path"]
        v = inv[vpath]
        s = int(v["start"]) - 1
        e = int(v["end"]) - 1
        L = e - s + 1
        N = int(v["frame_count"])
        b1 = (s - 33) >= L
        b2 = (e + 33 + L) <= N
        b3 = (N - (e + 33)) >= 20
        has_ctrl = b1 or b2 or b3
        if not has_ctrl or "Moving Fish" in vpath:
            row = {
                "path": vpath, "s_0based": s, "e_0based": e, "L": L, "N": N,
                "branch1_pre_(s-33>=L)": f"{s-33}>={L} -> {b1}",
                "branch2_post_(e+33+L<=N)": f"{e+33+L}<={N} -> {b2}",
                "branch3_tail_(N-(e+33)>=20)": f"{N-(e+33)}>=20 -> {b3}",
                "has_ctrl": has_ctrl
            }
            print(row)
            if not has_ctrl:
                hits.append(row)
    return hits

def run_f0_3():
    print("\n================ F0.3: REAL BUFFER_IGNORE COUNTS DIRECTLY FROM CSV ================")
    rows = list(csv.DictReader(open(OUT_DIR / "real_windows_junction_only_unified.csv")))
    by_zip = defaultdict(lambda: defaultdict(int))
    by_cls = defaultdict(lambda: defaultdict(int))
    for r in rows:
        z = "EOP" if r["is_eop"] == "True" else "Short"
        c = r["class"]
        wt = r["window_type"]
        by_zip[(z, c)][wt] += 1
        by_cls[c][wt] += 1
    print("Split by Zip of Origin x Class:")
    for z, c in sorted(by_zip.keys()):
        print(f"  {z:<5} {c:<12}: {dict(by_zip[(z, c)])}")
    print("Summed by Class:")
    for c in ["deletion", "duplication", "insertion"]:
        print(f"  {c:<12}: {dict(by_cls[c])}")

if __name__ == "__main__":
    r1 = run_f0_1()
    r2 = run_f0_2()
    run_f0_3()
    with open(OUT_DIR / "f0_checks_results.json", "w") as f:
        json.dump({"f0_1": r1, "f0_2": r2}, f, indent=2)
