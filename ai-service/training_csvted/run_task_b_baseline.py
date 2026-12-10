import sys
import os
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict, Counter
import numpy as np
import cv2
import joblib
from numpy.lib.stride_tricks import sliding_window_view

# Add ai-service to sys.path so we can import from pipeline
AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

from pipeline.features_v2 import compute_features_from_frames
from pipeline.events_v3 import extract_events_v3

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
OUT_DIR = AI_SERVICE / "training_csvted"
MODELS_DIR = AI_SERVICE / "models"

# 1. Load trained models
cut_real = joblib.load(MODELS_DIR / "final_real/cut_detector.joblib")
fd_real = joblib.load(MODELS_DIR / "final_real/framedrop_detector.joblib")
with open(MODELS_DIR / "final_real/thresholds.json") as f:
    thresh_real = json.load(f)

cut_v3 = joblib.load(MODELS_DIR / "final_v3/cut_detector.joblib")
fd_v3 = joblib.load(MODELS_DIR / "final_v3/framedrop_detector.joblib")
with open(MODELS_DIR / "final_v3/thresholds.json") as f:
    thresh_v3 = json.load(f)

def build_stacked_features(mat: np.ndarray, w: int = 15) -> np.ndarray:
    n, d = mat.shape
    padded = np.pad(mat, ((w, w), (0, 0)), mode="edge")
    windows = sliding_window_view(padded, (2 * w + 1, d))[:, 0, :, :]
    stacked = windows.reshape(n, (2 * w + 1) * d)
    return stacked.astype(np.float32)

def evaluate_single_video(vinfo: dict):
    rel_path = vinfo["path"]
    full_path = DATA_ROOT / rel_path
    gt_label = vinfo["label"]
    vset = vinfo["set"]
    is_eop = "EOP" in vset
    s_frame = int(vinfo["start"])
    e_frame = int(vinfo["end"])
    fps = float(vinfo["fps"])
    
    # Ground truth junction time in seconds
    if gt_label == "deletion":
        gt_junc_times = [s_frame / fps]
    else:
        gt_junc_times = [s_frame / fps, e_frame / fps]

    # Decode video frames scaled to max long side 320
    cap = cv2.VideoCapture(str(full_path))
    frames = []
    while True:
        ok, raw = cap.read()
        if not ok or raw is None:
            break
        h, w = raw.shape[:2]
        scale = 320 / max(h, w)
        nw = int(round(w * scale / 2) * 2)
        nh = int(round(h * scale / 2) * 2)
        frames.append(cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA))
    cap.release()

    n_frames = len(frames)
    if n_frames < 2:
        return {"path": rel_path, "error": "Insufficient frames"}

    # Extract 27 features per frame pair
    feats_mat = compute_features_from_frames(frames, n_workers=1)
    if len(feats_mat) == 0:
        return {"path": rel_path, "error": "0 features extracted"}

    # Build stacked features (837 dimensions)
    X = build_stacked_features(feats_mat, w=15)

    # 1. Model final_real
    prob_cut_real = cut_real.predict_proba(X)[:, 1]
    prob_fd_real = fd_real.predict_proba(X)[:, 1]
    events_real = extract_events_v3(
        prob_cut=prob_cut_real,
        prob_fd=prob_fd_real,
        features_mat=feats_mat,
        thresh_cut=thresh_real.get("thresh_cut", 0.35),
        thresh_fd=thresh_real.get("thresh_fd", 0.20),
        fps=fps,
        frames=frames
    )

    # 2. Model final_v3
    prob_cut_v3 = cut_v3.predict_proba(X)[:, 1]
    prob_fd_v3 = fd_v3.predict_proba(X)[:, 1]
    events_v3 = extract_events_v3(
        prob_cut=prob_cut_v3,
        prob_fd=prob_fd_v3,
        features_mat=feats_mat,
        thresh_cut=thresh_v3.get("thresh_cut", 0.35),
        thresh_fd=thresh_v3.get("thresh_fd", 0.20),
        fps=fps,
        frames=frames
    )

    def analyze_model_events(events):
        has_fd = any(e.get("type") == "frame_drop" or e.get("edit_type") == "frame_drop" for e in events)
        
        # Check junction alignment (+- 0.30 seconds)
        found_junc = False
        aligned_events = []
        for e in events:
            # event boundaries
            st = e.get("start_time", 0.0)
            et = e.get("end_time", 0.0)
            # check against all ground truth junctions
            for gt_t in gt_junc_times:
                if abs(st - gt_t) <= 0.30 or abs(et - gt_t) <= 0.30:
                    found_junc = True
                    aligned_events.append(e)
                    break

        # Predicted overall class:
        # If no events -> "none_detected"
        # If any edit event matches gt_label, prioritize it, else take top confidence event
        pred_label = "none_detected"
        if events:
            # sort by confidence
            sorted_ev = sorted(events, key=lambda x: x.get("confidence", 0.0), reverse=True)
            # if an event of gt_label exists, check if it's detected
            matching = [ev for ev in events if ev.get("edit_type") == gt_label]
            if matching:
                pred_label = gt_label
            else:
                pred_label = sorted_ev[0].get("edit_type", "unknown")

        correct = (pred_label == gt_label)
        return {
            "events_count": len(events),
            "events": events,
            "has_frame_drop": has_fd,
            "found_junction_0_30s": found_junc,
            "predicted_label": pred_label,
            "is_correct": correct
        }

    res_real = analyze_model_events(events_real)
    res_v3 = analyze_model_events(events_v3)

    return {
        "path": rel_path,
        "set": vset,
        "is_eop": is_eop,
        "scene_id": vinfo["scene_id"],
        "gt_label": gt_label,
        "gt_junc_times": gt_junc_times,
        "frames": n_frames,
        "fps": fps,
        "final_real": res_real,
        "final_v3": res_v3
    }

def main():
    # Load 157 balanced sample
    with open(OUT_DIR / "task_b_sample_balanced.json", "r", encoding="utf-8") as f:
        sample_videos = json.load(f)

    tot_vids = len(sample_videos)
    tot_frames = sum(int(v["frame_count"]) for v in sample_videos)
    print(f"Loaded {tot_vids} balanced sample videos ({tot_frames} frames).")

    # Time estimation
    fps_estimate_5w = 291.67
    est_sec = tot_frames / fps_estimate_5w
    print(f"ESTIMATED TIME: {est_sec:.1f}s ({est_sec/60:.2f} minutes) on 5 workers.")
    print("Starting Task B Baseline Inference across 5 workers...")

    t0 = time.time()
    results = []
    
    # Run with 5 workers
    with ProcessPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(evaluate_single_video, v): v for v in sample_videos}
        done_cnt = 0
        for fut in as_completed(futures):
            vinfo = futures[fut]
            try:
                res = fut.result()
                results.append(res)
            except Exception as exc:
                print(f"Error on {vinfo['path']}: {exc}")
                results.append({"path": vinfo["path"], "error": str(exc), "gt_label": vinfo["label"], "is_eop": "EOP" in vinfo["set"]})
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == tot_vids:
                el = time.time() - t0
                cur_fps = sum(r.get("frames", 0) for r in results) / el if el > 0 else 0
                print(f"  [{done_cnt:3d}/{tot_vids}] Completed {done_cnt} videos in {el:.1f}s ({cur_fps:.1f} FPS)...")

    total_time = time.time() - t0
    print(f"\nCompleted all {len(results)} videos in {total_time:.2f}s ({total_time/60:.2f} minutes)!")

    # Compile evaluation statistics
    def compile_stats(model_name):
        # Overall, by class, and Short vs EOP
        stats = {
            "overall": {"total": 0, "correct": 0, "accuracy": 0.0, "frame_drop_count": 0, "frame_drop_pct": 0.0, "junction_found_count": 0, "junction_found_pct": 0.0},
            "by_class": {},
            "short_edits": {"total": 0, "correct": 0, "accuracy": 0.0, "frame_drop_count": 0, "junction_found_count": 0},
            "eop_edits": {"total": 0, "correct": 0, "accuracy": 0.0, "frame_drop_count": 0, "junction_found_count": 0},
            "confusion_matrix": defaultdict(lambda: Counter())
        }
        
        for r in results:
            if "error" in r:
                continue
            m_res = r[model_name]
            gt = r["gt_label"]
            pred = m_res["predicted_label"]
            is_eop = r["is_eop"]
            correct = m_res["is_correct"]
            has_fd = m_res["has_frame_drop"]
            found_j = m_res["found_junction_0_30s"]
            
            stats["overall"]["total"] += 1
            if correct: stats["overall"]["correct"] += 1
            if has_fd: stats["overall"]["frame_drop_count"] += 1
            if found_j: stats["overall"]["junction_found_count"] += 1
            
            # by class
            if gt not in stats["by_class"]:
                stats["by_class"][gt] = {"total": 0, "correct": 0, "accuracy": 0.0, "frame_drop_count": 0, "junction_found_count": 0}
            c_st = stats["by_class"][gt]
            c_st["total"] += 1
            if correct: c_st["correct"] += 1
            if has_fd: c_st["frame_drop_count"] += 1
            if found_j: c_st["junction_found_count"] += 1
            
            # short vs eop
            target_split = stats["eop_edits"] if is_eop else stats["short_edits"]
            target_split["total"] += 1
            if correct: target_split["correct"] += 1
            if has_fd: target_split["frame_drop_count"] += 1
            if found_j: target_split["junction_found_count"] += 1
            
            # confusion matrix
            stats["confusion_matrix"][gt][pred] += 1
            
        # compute pcts
        tot = stats["overall"]["total"]
        if tot > 0:
            stats["overall"]["accuracy"] = round(stats["overall"]["correct"] / tot * 100, 2)
            stats["overall"]["frame_drop_pct"] = round(stats["overall"]["frame_drop_count"] / tot * 100, 2)
            stats["overall"]["junction_found_pct"] = round(stats["overall"]["junction_found_count"] / tot * 100, 2)
            
        for c, c_st in stats["by_class"].items():
            c_tot = c_st["total"]
            c_st["accuracy"] = round(c_st["correct"] / c_tot * 100, 2) if c_tot > 0 else 0.0
            c_st["frame_drop_pct"] = round(c_st["frame_drop_count"] / c_tot * 100, 2) if c_tot > 0 else 0.0
            c_st["junction_found_pct"] = round(c_st["junction_found_count"] / c_tot * 100, 2) if c_tot > 0 else 0.0
            
        for split_key in ["short_edits", "eop_edits"]:
            sp = stats[split_key]
            sp_tot = sp["total"]
            sp["accuracy"] = round(sp["correct"] / sp_tot * 100, 2) if sp_tot > 0 else 0.0
            sp["frame_drop_pct"] = round(sp["frame_drop_count"] / sp_tot * 100, 2) if sp_tot > 0 else 0.0
            sp["junction_found_pct"] = round(sp["junction_found_count"] / sp_tot * 100, 2) if sp_tot > 0 else 0.0
            
        return stats

    stats_real = compile_stats("final_real")
    stats_v3 = compile_stats("final_v3")

    print("\n==================== TASK B BASELINE RESULTS ====================")
    for m_name, m_stats in [("MODEL: final_real", stats_real), ("MODEL: final_v3", stats_v3)]:
        print(f"\n--- {m_name} ---")
        ov = m_stats["overall"]
        print(f"Overall Accuracy: {ov['accuracy']}% ({ov['correct']}/{ov['total']})")
        print(f"Frame Drop predicted: {ov['frame_drop_pct']}% ({ov['frame_drop_count']}/{ov['total']})")
        print(f"Junction found (±0.30s): {ov['junction_found_pct']}% ({ov['junction_found_count']}/{ov['total']})")
        
        print("\nAccuracy per Class:")
        for c in sorted(m_stats["by_class"].keys()):
            cs = m_stats["by_class"][c]
            print(f"  {c:<12}: Accuracy={cs['accuracy']:5.2f}% ({cs['correct']}/{cs['total']}), "
                  f"JunctionFound={cs['junction_found_pct']:5.2f}%, FrameDrop={cs['frame_drop_pct']:5.2f}%")
                  
        print("\nShort vs EOP Performance:")
        sh = m_stats["short_edits"]
        eop = m_stats["eop_edits"]
        print(f"  Short Edits (N={sh['total']}): Accuracy={sh['accuracy']:5.2f}%, JunctionFound={sh['junction_found_pct']:5.2f}%, FrameDrop={sh['frame_drop_pct']:5.2f}%")
        print(f"  EOP Edits   (N={eop['total']}): Accuracy={eop['accuracy']:5.2f}%, JunctionFound={eop['junction_found_pct']:5.2f}%, FrameDrop={eop['frame_drop_pct']:5.2f}%")
        
        print("\nConfusion Matrix (Rows=True, Cols=Predicted):")
        all_preds = sorted(list({p for c in m_stats["confusion_matrix"].values() for p in c.keys()}))
        header = f"{'':<12} | " + " | ".join([f"{p:<13}" for p in all_preds])
        print(header)
        print("-" * len(header))
        for gt in sorted(m_stats["confusion_matrix"].keys()):
            row_str = f"{gt:<12} | "
            for p in all_preds:
                cnt = m_stats["confusion_matrix"][gt][p]
                row_str += f"{cnt:<13d} | "
            print(row_str)

    # Save full predictions and summary
    final_output = {
        "execution_time_seconds": round(total_time, 2),
        "total_videos_evaluated": len(results),
        "final_real": stats_real,
        "final_v3": stats_v3,
        "sample_video_predictions": results
    }

    with open(OUT_DIR / "task_b_baseline_results.json", "w") as f:
        json.dump(final_output, f, indent=2)

    print(f"\nSaved full Task B results to {OUT_DIR / 'task_b_baseline_results.json'}")

if __name__ == "__main__":
    main()
