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

def main():
    with open(OUT_DIR / "real_videos_recompression_manifest_v2.csv", "r", encoding="utf-8") as f:
        real_manifest = list(csv.DictReader(f))
    real_win_annot = defaultdict(list)
    with open(OUT_DIR / "real_windows_junction_only_unified.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            real_win_annot[r["path"]].append(r)

    real_by_src = {"CSVTED": [], "VIFFD": []}
    for item in real_manifest:
        feats = np.load(str(REAL_CACHE / f"{item['instance_id']}.npy"))
        N_trans = len(feats)
        sc = item["scene_id"]
        if item["source_type"] == "viffd":
            norm_scene = f"viffd_{sc.lower().strip()}"
            w_start = 0
            while (w_start + 31) <= N_trans:
                real_by_src["VIFFD"].append({"features": np.mean(feats[w_start : w_start + 31], axis=0), "scene": norm_scene})
                w_start += STRIDE
        else:
            norm_scene = normalize_csvted_scene(sc)
            for a in real_win_annot.get(item["path"], []):
                if a["window_type"] == "clean":
                    w_start = int(a["window_idx"]) * STRIDE
                    if (w_start + 31) <= N_trans:
                        real_by_src["CSVTED"].append({"features": np.mean(feats[w_start : w_start + 31], axis=0), "scene": norm_scene})

    with open(OUT_DIR / "synthetic_v3_manifest.csv", "r", encoding="utf-8") as f:
        synth_manifest = list(csv.DictReader(f))

    synth_by_src = {"CSVTED": [], "VIFFD": []}
    for item in synth_manifest:
        feats = np.load(str(SYNTH_CACHE / f"{item['clip_id']}.npy"))
        N_trans = len(feats)
        orig_ds = item["source_dataset"]
        sc = item["source_scene"]
        norm_scene = sc.lower().strip() if orig_ds == "VIFFD" else normalize_csvted_scene(sc)
        c_cls = item["class"]
        juncs = ast.literal_eval(item["junctions"]) if item["junctions"] else []
        w_start = 0
        while (w_start + 31) <= N_trans:
            w_end = w_start + 31
            if c_cls == "original" or not juncs:
                is_clean = True
            else:
                has_j = any(w_start <= j <= w_end for j in juncs)
                near_j = any(abs(w_start - j) < MARGIN or abs(w_end - j) < MARGIN for j in juncs)
                is_clean = (not has_j) and (not near_j)
            if is_clean:
                synth_by_src[orig_ds].append({"features": np.mean(feats[w_start : w_start + 31], axis=0), "scene": norm_scene})
            w_start += STRIDE

    non_self_idx = [i for i, n in enumerate(FEATURE_NAMES_V2) if not n.startswith("self_")]
    non_self_names = [FEATURE_NAMES_V2[i] for i in non_self_idx]

    results = {}
    rng = np.random.default_rng(42)

    for src in ["CSVTED", "VIFFD"]:
        r_pool = real_by_src[src]
        s_pool = synth_by_src[src]
        n_samp = min(len(r_pool), len(s_pool), 4000)
        idx_r = rng.choice(len(r_pool), n_samp, replace=False)
        idx_s = rng.choice(len(s_pool), n_samp, replace=False)
        sub_r = [r_pool[i] for i in idx_r]
        sub_s = [s_pool[i] for i in idx_s]
        all_d = sub_r + sub_s
        X_all = np.array([x["features"] for x in all_d], dtype=np.float32)
        y = np.array([0]*n_samp + [1]*n_samp)
        groups = np.array([x["scene"] for x in all_d])

        sgkf = StratifiedGroupKFold(n_splits=5)
        splits = list(sgkf.split(X_all, y, groups))

        def eval_sub(X, names):
            rf = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced", random_state=42, n_jobs=4)
            baccs, imps = [], []
            for tr, va in splits:
                rf.fit(X[tr], y[tr])
                baccs.append(balanced_accuracy_score(y[va], rf.predict(X[va])))
                imps.append(rf.feature_importances_)
            mean_i = np.mean(imps, axis=0)
            top_idx = np.argsort(mean_i)[::-1][:5]
            return {
                "balanced_acc_pct": round(float(np.mean(baccs))*100, 2),
                "std_pct": round(float(np.std(baccs))*100, 2),
                "per_fold_pct": [round(float(b)*100, 2) for b in baccs],
                "top_features": [(names[i], round(float(mean_i[i]), 4)) for i in top_idx]
            }

        results[src] = {
            "pool_counts": {"real_clean": len(r_pool), "synth_clean": len(s_pool)},
            "balanced_sample_each": n_samp,
            "n_scenes": int(len(set(groups))),
            "all_27_features": eval_sub(X_all, FEATURE_NAMES_V2),
            "no_self_24_features": eval_sub(X_all[:, non_self_idx], non_self_names)
        }

    with open(OUT_DIR / "f2_source_matched_shortcut.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
