#!/usr/bin/env python3
"""
run_robustness_oof.py
Re-runs Item 3 Robustness Test using strict OUT-OF-FOLD models:
- For each of the 150 videos, extracts its source fold f in {0, 1, 2, 3, 4}.
- Evaluates using rf_fold_{f}.pkl (trained strictly without fold f).
- Evaluates Before vs After randomized re-export.
- Compares accuracy, recall per class, clean false alarm rate, with counts and deltas.
- Explains the previous 23.3% clean false alarm rate.
"""

import os, sys, time, json, random, pickle, subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import get_models, decode_video_ffmpeg, compute_features_from_frames
from training.train_two_stage_nested_cv import (
    generate_stage1_candidates,
    extract_candidate_features,
    STAGE2_CLASSES,
    STAGE2_CLS2IDX,
    REPORT_DIR
)

GOP_CHOICES = [8, 12, 30, 60, 250]
PRESET_CHOICES = ["ultrafast", "medium"]
RES_CHOICES = [(640, 360), (960, 540), (1280, 720)]

REEXPORT_DIR = AI_SERVICE_DIR / "dataset" / "reexported_robustness_test"
REEXPORT_DIR.mkdir(parents=True, exist_ok=True)
FOLD_MODELS_DIR = AI_SERVICE_DIR / "models" / "v5_two_stage" / "fold_models"

def reencode_video(src_path: Path, dst_path: Path, rng: random.Random) -> dict:
    gop = rng.choice(GOP_CHOICES)
    preset = rng.choice(PRESET_CHOICES)
    crf = rng.randint(23, 40)
    w, h = rng.choice(RES_CHOICES)
    second_pass = (rng.random() <= 0.30)
    
    tmp_dst = dst_path if not second_pass else dst_path.with_name(f"tmp_{dst_path.name}")
    
    cmd1 = [
        "ffmpeg", "-y", "-i", str(src_path),
        "-vf", f"scale={w}:{h}",
        "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
        "-g", str(gop), "-pix_fmt", "yuv420p", "-loglevel", "error",
        str(tmp_dst)
    ]
    subprocess.run(cmd1, check=True)
    
    if second_pass:
        gop2 = rng.choice(GOP_CHOICES)
        preset2 = rng.choice(PRESET_CHOICES)
        crf2 = rng.randint(23, 40)
        cmd2 = [
            "ffmpeg", "-y", "-i", str(tmp_dst),
            "-c:v", "libx264", "-crf", str(crf2), "-preset", preset2,
            "-g", str(gop2), "-pix_fmt", "yuv420p", "-loglevel", "error",
            str(dst_path)
        ]
        subprocess.run(cmd2, check=True)
        if tmp_dst.exists():
            tmp_dst.unlink()
            
    return {"gop": gop, "preset": preset, "crf": crf, "res": f"{w}x{h}", "second_pass": second_pass}

def predict_with_fold_model(vpath: Path, fold_model, cut_det, fd_det, threshold: float = 0.248) -> dict:
    frames, fps, total_frames, duration, _ = decode_video_ffmpeg(vpath, target_fps=30.0)
    if len(frames) < 15:
        return {"verdict": "authentic", "edit_type": "authentic", "confidence": 1.0}
        
    feats = compute_features_from_frames(frames, n_workers=1)
    T = len(feats)
    pruned_cands, prob_cut, prob_fd, z_mad = generate_stage1_candidates(feats, cut_det, fd_det)
    
    if not pruned_cands:
        return {"verdict": "authentic", "edit_type": "authentic", "confidence": 1.0}
        
    cand_feats = [extract_candidate_features(feats, c, T, prob_cut, prob_fd, z_mad) for c in pruned_cands]
    rf_p = fold_model.predict_proba(np.vstack(cand_feats))
    
    best_cls = "authentic"
    best_p = 0.0
    for i in range(len(pruned_cands)):
        for cls_name in ["deletion", "duplication", "insertion", "scene_cut", "frame_drop"]:
            cls_idx = STAGE2_CLS2IDX[cls_name]
            p_val = rf_p[i, cls_idx]
            if p_val >= threshold and p_val > best_p:
                best_p = p_val
                best_cls = cls_name
                
    if best_cls != "authentic":
        return {"verdict": "tampered", "edit_type": best_cls, "confidence": float(best_p)}
    else:
        return {"verdict": "authentic", "edit_type": "authentic", "confidence": float(1.0 - best_p)}

def main():
    print("=" * 80)
    print("ITEM 3: OUT-OF-FOLD ROBUSTNESS EVALUATION (150 VIDEOS)")
    print("=" * 80)
    
    cut_det, fd_det, _ = get_models()
    
    # Load 5 fold models
    fold_models = {}
    for f in range(5):
        with open(FOLD_MODELS_DIR / f"rf_fold_{f}.pkl", "rb") as fp:
            fold_models[f] = pickle.load(fp)
    print("Loaded 5 out-of-fold Random Forest models.")
    
    df_prev = pd.read_csv(REPORT_DIR / "robustness_before_eval.csv")
    video_base = AI_SERVICE_DIR / "dataset" / "generated_balanced"
    
    # Extract fold for each video
    def get_fold(vname):
        import re
        m = re.search(r"_f(\d)_", vname)
        if m: return int(m.group(1))
        return 0
        
    results_oof_before = []
    results_oof_after = []
    
    rng_export = random.Random(1337)
    
    print(f"Evaluating {len(df_prev)} videos with their respective out-of-fold models...")
    for idx, r in df_prev.iterrows():
        vname = r["video"]
        true_cls = r["edit_type"]
        src_p = video_base / vname
        f = get_fold(vname)
        rf_oof = fold_models[f]
        
        # 1. Before re-export: Load from cache if available for instant evaluation
        cache_p = AI_SERVICE_DIR / "cache_balanced" / f"{src_p.stem}.npz"
        if not cache_p.exists():
            cache_p = AI_SERVICE_DIR / "cache_htvd" / f"{src_p.stem}.npz"
            
        if cache_p.exists():
            data = np.load(cache_p, allow_pickle=True)
            feats = data["features_27"] if "features_27" in data else data.get("features")
            T = len(feats)
            pruned_cands, prob_cut, prob_fd, z_mad = generate_stage1_candidates(feats, cut_det, fd_det)
            if not pruned_cands:
                res_b = {"verdict": "authentic", "edit_type": "authentic", "confidence": 1.0}
            else:
                cand_feats = [extract_candidate_features(feats, c, T, prob_cut, prob_fd, z_mad) for c in pruned_cands]
                rf_p = rf_oof.predict_proba(np.vstack(cand_feats))
                best_cls = "authentic"
                best_p = 0.0
                for i in range(len(pruned_cands)):
                    for cls_name in ["deletion", "duplication", "insertion", "scene_cut", "frame_drop"]:
                        cls_idx = STAGE2_CLS2IDX[cls_name]
                        p_val = rf_p[i, cls_idx]
                        if p_val >= 0.248 and p_val > best_p:
                            best_p = p_val
                            best_cls = cls_name
                if best_cls != "authentic":
                    res_b = {"verdict": "tampered", "edit_type": best_cls, "confidence": float(best_p)}
                else:
                    res_b = {"verdict": "authentic", "edit_type": "authentic", "confidence": float(1.0 - best_p)}
        else:
            res_b = predict_with_fold_model(src_p, rf_oof, cut_det, fd_det, threshold=0.248)
        results_oof_before.append({
            "video": vname,
            "fold": f,
            "edit_type": true_cls,
            "pred_class": res_b["edit_type"],
            "verdict": res_b["verdict"],
            "confidence": res_b["confidence"],
            "correct_type": int(res_b["edit_type"] == true_cls),
            "flagged": int(res_b["verdict"] == "tampered")
        })
        
        # 2. Re-export and After evaluation
        dst_p = REEXPORT_DIR / f"robust_oof_{src_p.stem}.mp4"
        params = reencode_video(src_p, dst_p, rng_export)
        res_a = predict_with_fold_model(dst_p, rf_oof, cut_det, fd_det, threshold=0.248)
        results_oof_after.append({
            "video": vname,
            "fold": f,
            "edit_type": true_cls,
            "pred_class": res_a["edit_type"],
            "verdict": res_a["verdict"],
            "confidence": res_a["confidence"],
            "correct_type": int(res_a["edit_type"] == true_cls),
            "flagged": int(res_a["verdict"] == "tampered"),
            **params
        })
        if dst_p.exists():
            dst_p.unlink()
            
        if (idx + 1) % 25 == 0:
            print(f"  Processed {idx + 1}/{len(df_prev)} videos...")
            
    df_b = pd.DataFrame(results_oof_before)
    df_a = pd.DataFrame(results_oof_after)
    
    df_b.to_csv(REPORT_DIR / "robustness_oof_before_eval.csv", index=False)
    df_a.to_csv(REPORT_DIR / "robustness_oof_after_eval.csv", index=False)
    
    print("\n" + "=" * 80)
    print("OUT-OF-FOLD ROBUSTNESS RESULTS (BEFORE vs AFTER RE-EXPORT)")
    print("=" * 80)
    
    acc_b = df_b["correct_type"].mean() * 100
    acc_a = df_a["correct_type"].mean() * 100
    print(f"Exact Type Accuracy: Before = {acc_b:.1f}% ({df_b['correct_type'].sum()}/{len(df_b)}) | After = {acc_a:.1f}% ({df_a['correct_type'].sum()}/{len(df_a)}) [Delta: {acc_a - acc_b:+.1f}%]")
    
    print(f"\n{'Class':15s} | {'Total':5s} | {'Before Re-Export':18s} | {'After Re-Export':18s} | {'Delta':7s}")
    print("-" * 72)
    for c in ["authentic", "scene_cut", "insertion", "deletion", "duplication", "frame_drop"]:
        sub_b = df_b[df_b["edit_type"] == c]
        sub_a = df_a[df_a["edit_type"] == c]
        h_b = sub_b["correct_type"].sum()
        h_a = sub_a["correct_type"].sum()
        r_b = h_b / len(sub_b) * 100
        r_a = h_a / len(sub_a) * 100
        delta = r_a - r_b
        print(f"{c:15s} | {len(sub_b):5d} | {r_b:5.1f}% ({h_b:2d}/{len(sub_b):2d})     | {r_a:5.1f}% ({h_a:2d}/{len(sub_a):2d})     | {delta:+5.1f}%")
        
    fa_b = (df_b[df_b["edit_type"] == "authentic"]["verdict"] == "tampered").sum()
    fa_a = (df_a[df_a["edit_type"] == "authentic"]["verdict"] == "tampered").sum()
    tot_auth = len(df_b[df_b["edit_type"] == "authentic"])
    print(f"\nClean False Alarm Rate: Before = {fa_b/tot_auth*100:5.1f}% ({fa_b}/{tot_auth}) | After = {fa_a/tot_auth*100:5.1f}% ({fa_a}/{tot_auth})")
    
    # Tampered detection rate
    tamp_b = df_b[df_b["edit_type"] != "authentic"]
    tamp_a = df_a[df_a["edit_type"] != "authentic"]
    det_b = (tamp_b["verdict"] == "tampered").sum()
    det_a = (tamp_a["verdict"] == "tampered").sum()
    print(f"Tampered Binary Detection: Before = {det_b/len(tamp_b)*100:5.1f}% ({det_b}/{len(tamp_b)}) | After = {det_a/len(tamp_a)*100:5.1f}% ({det_a}/{len(tamp_a)})")

if __name__ == "__main__":
    main()
