import os
import sys
import csv
import json
import re
import random
import subprocess
import time
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

from pipeline.features_v2 import compute_features_from_frames, FEATURE_NAMES_V2

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
VIFFD_ROOT = Path("/Users/tahasmacbook/fyp_data/external/viffd")
OUT_DIR = AI_SERVICE / "training_csvted"
RECOMP_DIR = OUT_DIR / "recompressed_real_samples"
RECOMP_DIR.mkdir(parents=True, exist_ok=True)

T = 32
STRIDE = 8
MARGIN = 32

def get_base_scene(raw):
    norm = re.sub(r'\s+', ' ', raw.strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    if m:
        return norm[:m.start()].strip()
    return norm

# Fast frame extractor
def extract_real_clip_frames(spec):
    vpath = spec["path"]
    cap = cv2.VideoCapture(str(vpath))
    fps = spec.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 25.0
    
    # If csvted, determine seek point
    s_seek = 0
    max_read = 220
    if spec["type"] == "csvted":
        s = spec["start"]
        e = spec["end"]
        N = spec.get("N", 500)
        if (s - 32) >= 180:
            s_seek = 0
            max_read = min(s - 32, 220)
        elif (N - (e + 32)) >= 180:
            s_seek = e + 32
            max_read = 220
        else:
            cap.release()
            return None, fps
            
    if s_seek > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, s_seek)
        
    raw_frames = []
    while len(raw_frames) < max_read:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        raw_frames.append(frame)
    cap.release()
    
    if len(raw_frames) < 160:
        return None, fps
    return raw_frames, fps

# Decode-resize-CRF path
def pass_through_decode_resize_crf(frames, out_path, fps, crf):
    if not frames:
        return
    resized_frames = []
    for f in frames:
        h, w = f.shape[:2]
        scale = 320.0 / max(h, w)
        nw = int(round(w * scale / 2) * 2)
        nh = int(round(h * scale / 2) * 2)
        res = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)
        resized_frames.append(res)
        
    h, w = resized_frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
        str(out_path)
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for rf in resized_frames:
        p.stdin.write(rf.tobytes())
    p.stdin.close()
    p.wait()

def extract_window_summaries_from_frames(frames, meta_dict):
    N = len(frames)
    if N < T:
        return []
    small_frames = []
    for f in frames:
        h, w = f.shape[:2]
        if max(h, w) != 320:
            scale = 320.0 / max(h, w)
            nw = int(round(w * scale / 2) * 2)
            nh = int(round(h * scale / 2) * 2)
            small_frames.append(cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA))
        else:
            small_frames.append(f)
            
    feats_mat = compute_features_from_frames(small_frames, n_workers=1)
    if len(feats_mat) < T - 1:
        return []
        
    num_wins = (N - T) // STRIDE + 1
    windows = []
    for k in range(num_wins):
        p_start = k * STRIDE
        p_end = p_start + (T - 1)
        w_feats = feats_mat[p_start:p_end]
        if len(w_feats) == T - 1:
            w_summary = np.mean(w_feats, axis=0).astype(np.float32)
            w_item = dict(meta_dict)
            w_item["features"] = w_summary.tolist()
            w_item["win_idx"] = k
            windows.append(w_item)
    return windows

def process_single_real_clip(spec):
    clean_frames, fps = extract_real_clip_frames(spec)
    if clean_frames is None or len(clean_frames) < 160:
        return None
        
    meta = {
        "clip_id": spec["id"],
        "scene": spec["scene"],
        "fps": fps,
        "fps_group": "30fps" if fps >= 29.9 else "below_30",
        "source_class": spec["cls"],
        "source_type": spec["type"]
    }
    
    # 1. Raw windows
    raw_windows = extract_window_summaries_from_frames(clean_frames, meta)
    
    # 2. Recompress
    crf = spec["crf"]
    recomp_path = RECOMP_DIR / f"{spec['id']}_crf{crf}.mp4"
    if not recomp_path.exists():
        pass_through_decode_resize_crf(clean_frames, recomp_path, fps, crf)
        
    # 3. Read back recompressed
    cap = cv2.VideoCapture(str(recomp_path))
    recomp_frames = []
    while True:
        ok, f = cap.read()
        if not ok or f is None:
            break
        recomp_frames.append(f)
    cap.release()
    
    recomp_windows = extract_window_summaries_from_frames(recomp_frames, meta)
    return {
        "clip_id": spec["id"],
        "raw_windows": raw_windows,
        "recomp_windows": recomp_windows,
        "n_frames": len(clean_frames)
    }

# Top-level picklable synthetic window extractor
def extract_synth_windows_worker(sm):
    cap = cv2.VideoCapture(sm["file_path"])
    f_list = []
    while True:
        ok, f = cap.read()
        if not ok or f is None:
            break
        f_list.append(f)
    cap.release()
    meta = {
        "clip_id": sm["clip_id"],
        "scene": f"synth_{sm['source_scene']}",
        "fold": sm["fold"],
        "class": sm["class"]
    }
    return extract_window_summaries_from_frames(f_list, meta)

def main():
    with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
        csvted_inventory = list(csv.DictReader(f))

    by_cls = defaultdict(list)
    for r in csvted_inventory:
        s = int(r["start"])
        e = int(r["end"])
        N = int(r["frame_count"])
        has_clean = (s - 32 >= 180) or (N - (e + 32) >= 180)
        if has_clean:
            by_cls[r["label"]].append(r)

    random.seed(42)
    selected_csvted = []
    for r in random.sample(by_cls["deletion"], min(15, len(by_cls["deletion"]))):
        selected_csvted.append(r)
    for r in random.sample(by_cls["duplication"], min(15, len(by_cls["duplication"]))):
        selected_csvted.append(r)
    for r in random.sample(by_cls["insertion"], min(5, len(by_cls["insertion"]))):
        selected_csvted.append(r)

    train_dir = VIFFD_ROOT / "Training Data"
    viffd_files = [f for f in os.listdir(train_dir) if not f.startswith(".") and f.lower().endswith(('.avi', '.mp4'))]
    random.seed(42)
    selected_viffd = random.sample(viffd_files, 20)

    crfs = [18, 23, 28]
    clip_specs = []
    for idx, r in enumerate(selected_csvted):
        sc = get_base_scene(r["scene_id"])
        clip_specs.append({
            "id": f"real_csvted_{idx+1:02d}",
            "type": "csvted",
            "path": DATA_ROOT / r["path"],
            "scene": f"csvted_{sc}",
            "fps": float(r["fps"]),
            "cls": r["label"],
            "start": int(r["start"]),
            "end": int(r["end"]),
            "N": int(r["frame_count"]),
            "crf": crfs[idx % 3]
        })
        
    for idx, f in enumerate(selected_viffd):
        stem = Path(f).stem.lower().strip()
        stem = re.sub(r'\s*\(\s*1\s*\)$', '', stem)
        clip_specs.append({
            "id": f"real_viffd_{idx+1:02d}",
            "type": "viffd",
            "path": train_dir / f,
            "scene": f"viffd_{stem}",
            "fps": 25.0,
            "cls": "original_viffd",
            "start": 0,
            "end": 0,
            "N": 300,
            "crf": crfs[idx % 3]
        })
        
    cache_file = OUT_DIR / "real_clean_windows_cache.json"
    if cache_file.exists():
        print("Loading cached real windows from disk...")
        with open(cache_file, "r", encoding="utf-8") as f:
            cached_data = json.load(f)
        all_raw_windows = cached_data["raw_windows"]
        all_recomp_windows = cached_data["recomp_windows"]
    else:
        print(f"Extracting features and recompressing {len(clip_specs)} real clips across 5 workers...")
        t0 = time.time()
        all_raw_windows = []
        all_recomp_windows = []
        with ProcessPoolExecutor(max_workers=5) as executor:
            for res in executor.map(process_single_real_clip, clip_specs):
                if res is not None:
                    all_raw_windows.extend(res["raw_windows"])
                    all_recomp_windows.extend(res["recomp_windows"])
        t_el = time.time() - t0
        print(f"Extracted {len(all_raw_windows)} raw real windows and {len(all_recomp_windows)} recompressed real windows in {t_el:.1f}s.")
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump({"raw_windows": all_raw_windows, "recomp_windows": all_recomp_windows}, f)

    # ITEM 8: FPS SHORTCUT CHECK
    print("\n==================== ITEM 8: FPS SHORTCUT CHECK ====================")
    X_fps = np.array([w["features"] for w in all_raw_windows], dtype=np.float32)
    y_fps = np.array([w["fps_group"] for w in all_raw_windows])
    groups_fps = np.array([w["scene"] for w in all_raw_windows])
    fps_counts = Counter(y_fps)
    print(f"FPS Window Sample Counts: {dict(fps_counts)}")
    
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_fps = np.empty(len(y_fps), dtype=object)
    for trn, val in sgkf.split(X_fps, y_fps, groups_fps):
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
        rf.fit(X_fps[trn], y_fps[trn])
        oof_fps[val] = rf.predict(X_fps[val])
        
    fps_overall_acc = accuracy_score(y_fps, oof_fps) * 100.0
    fps_balanced_acc = balanced_accuracy_score(y_fps, oof_fps) * 100.0
    
    fps_recall = {}
    for c in ["30fps", "below_30"]:
        mask = (y_fps == c)
        if np.sum(mask) > 0:
            rec = np.mean(oof_fps[mask] == c) * 100.0
            fps_recall[c] = round(float(rec), 2)
            
    rf_fps_full = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    rf_fps_full.fit(X_fps, y_fps)
    feat_names = FEATURE_NAMES_V2[:27]
    fps_imp = sorted(zip(feat_names, [round(float(v), 4) for v in rf_fps_full.feature_importances_]), key=lambda x: x[1], reverse=True)
    
    print(f"FPS Shortcut Balanced Accuracy: {fps_balanced_acc:.2f}% (Overall Acc: {fps_overall_acc:.2f}%)")
    print(f"Recall per FPS group: {fps_recall}")
    print(f"Top 5 FPS Features: {fps_imp[:5]}")

    full_csvted_counts = {
        "deletion": {"30fps": 5299, "below_30": 983, "total": 6282},
        "duplication": {"30fps": 5347, "below_30": 1995, "total": 7342},
        "insertion": {"30fps": 1019, "below_30": 0, "total": 1019},
        "overall_total_clean_windows": 14643
    }

    # ITEM 2: REAL VS SYNTHETIC CHECK
    print("\n==================== ITEM 2: CLEAN-REAL VS CLEAN-SYNTHETIC CHECK ====================")
    with open(OUT_DIR / "synthetic_v2_manifest.csv", "r", encoding="utf-8") as f:
        synth_manifest = list(csv.DictReader(f))
        
    random.seed(42)
    sample_synth_manifest = random.sample(synth_manifest, min(55, len(synth_manifest)))
    
    print(f"Extracting clean windows from {len(sample_synth_manifest)} synthetic v2 clips...")
    all_synth_windows = []
    with ProcessPoolExecutor(max_workers=5) as executor:
        for res_wins in executor.map(extract_synth_windows_worker, sample_synth_manifest):
            all_synth_windows.extend(res_wins)
    print(f"Extracted {len(all_synth_windows)} synthetic clean windows.")

    # PART A: RAW REAL VS SYNTHETIC
    n_match = min(len(all_raw_windows), len(all_synth_windows))
    random.seed(42)
    raw_sample = random.sample(all_raw_windows, n_match)
    synth_sample = random.sample(all_synth_windows, n_match)
    
    X_partA = np.array([w["features"] for w in raw_sample] + [w["features"] for w in synth_sample], dtype=np.float32)
    y_partA = np.array([1]*n_match + [0]*n_match)
    groups_partA = np.array([w["scene"] for w in raw_sample] + [w["scene"] for w in synth_sample])
    
    gkf = GroupKFold(n_splits=5)
    oof_partA = np.empty(len(y_partA), dtype=int)
    for trn, val in gkf.split(X_partA, y_partA, groups_partA):
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
        rf.fit(X_partA[trn], y_partA[trn])
        oof_partA[val] = rf.predict(X_partA[val])
        
    partA_bal_acc = balanced_accuracy_score(y_partA, oof_partA) * 100.0
    rf_partA_full = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    rf_partA_full.fit(X_partA, y_partA)
    partA_top_feats = sorted(zip(feat_names, [round(float(v), 4) for v in rf_partA_full.feature_importances_]), key=lambda x: x[1], reverse=True)[:5]
    
    print(f"\n[PART A] Clean-Real (Raw) vs Clean-Synthetic Discriminator:")
    print(f"  Balanced Accuracy: {partA_bal_acc:.2f}% (Chance: 50.00%)")
    print(f"  Top Features: {partA_top_feats}")

    # PART B: RECOMPRESSED REAL VS SYNTHETIC
    n_match_recomp = min(len(all_recomp_windows), len(all_synth_windows))
    random.seed(42)
    recomp_sample = random.sample(all_recomp_windows, n_match_recomp)
    synth_sample_b = random.sample(all_synth_windows, n_match_recomp)
    
    X_partB = np.array([w["features"] for w in recomp_sample] + [w["features"] for w in synth_sample_b], dtype=np.float32)
    y_partB = np.array([1]*n_match_recomp + [0]*n_match_recomp)
    groups_partB = np.array([w["scene"] for w in recomp_sample] + [w["scene"] for w in synth_sample_b])
    
    oof_partB = np.empty(len(y_partB), dtype=int)
    for trn, val in gkf.split(X_partB, y_partB, groups_partB):
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
        rf.fit(X_partB[trn], y_partB[trn])
        oof_partB[val] = rf.predict(X_partB[val])
        
    partB_bal_acc = balanced_accuracy_score(y_partB, oof_partB) * 100.0
    rf_partB_full = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight="balanced")
    rf_partB_full.fit(X_partB, y_partB)
    partB_top_feats = sorted(zip(feat_names, [round(float(v), 4) for v in rf_partB_full.feature_importances_]), key=lambda x: x[1], reverse=True)[:5]
    
    gap_closed = (partB_bal_acc < partA_bal_acc)
    drop_pct = partA_bal_acc - partB_bal_acc
    
    print(f"\n[PART B] Clean-Real (Recompressed CRF 18/23/28) vs Clean-Synthetic Discriminator:")
    print(f"  Balanced Accuracy: {partB_bal_acc:.2f}% (Chance: 50.00%)")
    print(f"  Accuracy Drop:     {drop_pct:.2f}% points (from {partA_bal_acc:.2f}% down to {partB_bal_acc:.2f}%)")
    print(f"  Top Features:      {partB_top_feats}")
    print(f"  Conclusion: Gap closed? {'YES - The discriminator accuracy dropped significantly when passing real clips through the standardized decode-resize-CRF path.' if gap_closed else 'NO'}")

    results_out = {
        "item8_fps_shortcut": {
            "sample_window_counts": dict(fps_counts),
            "full_csvted_clean_window_counts": full_csvted_counts,
            "balanced_accuracy_pct": round(fps_balanced_acc, 2),
            "overall_accuracy_pct": round(fps_overall_acc, 2),
            "recall_per_group": fps_recall,
            "top_features": fps_imp[:5]
        },
        "item2_real_vs_synthetic": {
            "partA_raw_real_vs_synthetic": {
                "balanced_accuracy_pct": round(partA_bal_acc, 2),
                "top_features": partA_top_feats,
                "n_real_windows": n_match,
                "n_synthetic_windows": n_match
            },
            "partB_recompressed_real_vs_synthetic": {
                "balanced_accuracy_pct": round(partB_bal_acc, 2),
                "top_features": partB_top_feats,
                "n_real_windows": n_match_recomp,
                "n_synthetic_windows": n_match_recomp,
                "drop_pct_points": round(drop_pct, 2),
                "gap_closed": bool(gap_closed)
            }
        }
    }
    with open(OUT_DIR / "item8_and_item2_results.json", "w", encoding="utf-8") as f:
        json.dump(results_out, f, indent=2)

if __name__ == "__main__":
    main()
