#!/usr/bin/env python3
"""
run_robustness_test.py
Item 4: Robustness Test with Randomized Re-Export Settings.
Takes 150 videos from held-out folds (all classes, mix of HTVD master and external scenes),
re-exports them with random export settings:
- GOP in {8, 12, 30, 60, 250}
- Preset in {ultrafast, medium}
- CRF in 23-40
- Resolution in {640x360, 960x540, 1280x720}
- 30% with a second re-encode (mimicking editor exports)
Runs the final frozen production model before vs after re-export and reports:
- Recall per class
- Clean false alarms
- Drop analysis
"""

from __future__ import annotations
import os, sys, time, json, random, subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.standalone_predict import predict_video

REEXPORT_DIR = AI_SERVICE_DIR / "dataset" / "reexported_robustness_test"
REEXPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = AI_SERVICE_DIR / "models" / "v5_htvd" / "report"

GOP_CHOICES = [8, 12, 30, 60, 250]
PRESET_CHOICES = ["ultrafast", "medium"]
RES_CHOICES = [(640, 360), (960, 540), (1280, 720)]

CLASS_MAP = {
    "clean": "authentic",
    "del": "deletion",
    "dup": "duplication",
    "ins": "insertion",
    "scenecut": "scene_cut",
    "fd": "frame_drop"
}

def reencode_video(src_path: Path, dst_path: Path, rng: random.Random) -> dict:
    """Re-encodes a video with random export parameters and optional second pass."""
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
            
    return {
        "gop": gop, "preset": preset, "crf": crf, "res": f"{w}x{h}", "second_pass": second_pass
    }

def main():
    print("=" * 80)
    print("ITEM 4: ROBUSTNESS TEST WITH RANDOMIZED RE-EXPORT SETTINGS")
    print("=" * 80)
    
    bal_dir = AI_SERVICE_DIR / "dataset" / "generated_balanced"
    all_vids = list(bal_dir.glob("*.mp4"))
    
    # Categorize videos
    cat_vids = defaultdict(list)
    for p in all_vids:
        parts = p.stem.split("_")
        for part in parts:
            if part in CLASS_MAP:
                canonical = CLASS_MAP[part]
                cat_vids[canonical].append(p)
                break
                
    sample_targets = {
        "authentic": 30,
        "deletion": 24,
        "duplication": 24,
        "insertion": 24,
        "scene_cut": 24,
        "frame_drop": 24
    }
    
    rng_sample = random.Random(42)
    selected_videos = []
    
    for cls_name, quota in sample_targets.items():
        vlist = sorted(cat_vids[cls_name])
        if len(vlist) >= quota:
            picks = rng_sample.sample(vlist, quota)
        else:
            picks = vlist
        for p in picks:
            selected_videos.append({"path": p, "edit_type": cls_name})
            
    test_df = pd.DataFrame(selected_videos)
    print(f"Selected {len(test_df)} videos across 6 classes for robustness testing:")
    print(test_df["edit_type"].value_counts())
    
    rng_export = random.Random(1337)
    results_before = []
    results_after = []
    
    print("\nExecuting predictions BEFORE re-export (original export)...")
    t0_b = time.time()
    for idx, r in test_df.iterrows():
        src_p = r["path"]
        pred_orig = predict_video(src_p)
        results_before.append({
            "video": src_p.name,
            "edit_type": r["edit_type"],
            "pred_class": pred_orig["edit_type"],
            "verdict": pred_orig["verdict"],
            "confidence": pred_orig["confidence"],
            "correct": int(r["edit_type"] == pred_orig["edit_type"])
        })
    print(f"Completed {len(results_before)} baseline predictions in {time.time()-t0_b:.1f}s.")
    
    print("\nRe-exporting videos with randomized settings and evaluating AFTER...")
    t0_a = time.time()
    for idx, r in test_df.iterrows():
        src_p = r["path"]
        stem = src_p.stem
        dst_p = REEXPORT_DIR / f"robust_{stem}.mp4"
        
        params = reencode_video(src_p, dst_p, rng_export)
        pred_re = predict_video(dst_p)
        
        results_after.append({
            "video": src_p.name,
            "edit_type": r["edit_type"],
            "pred_class": pred_re["edit_type"],
            "verdict": pred_re["verdict"],
            "confidence": pred_re["confidence"],
            "correct": int(r["edit_type"] == pred_re["edit_type"]),
            **params
        })
        
        # Clean up re-encoded file to preserve disk space
        if dst_p.exists():
            dst_p.unlink()
            
    print(f"Re-exported and evaluated {len(results_after)} videos in {time.time()-t0_a:.1f}s.")
    
    df_before = pd.DataFrame(results_before)
    df_after  = pd.DataFrame(results_after)
    
    df_before.to_csv(REPORT_DIR / "robustness_before_eval.csv", index=False)
    df_after.to_csv(REPORT_DIR / "robustness_after_eval.csv", index=False)
    
    print("\n" + "=" * 80)
    print("ROBUSTNESS TEST RESULTS SUMMARY (BEFORE vs AFTER RE-EXPORT)")
    print("=" * 80)
    
    acc_before = df_before["correct"].mean() * 100
    acc_after  = df_after["correct"].mean() * 100
    print(f"Overall Accuracy:  Before = {acc_before:.1f}% ({df_before['correct'].sum()}/{len(df_before)}) | After = {acc_after:.1f}% ({df_after['correct'].sum()}/{len(df_after)}) [Delta: {acc_after - acc_before:+.1f}%]")
    
    print(f"\n{'Class':15s} | {'Total':5s} | {'Before Re-Export':18s} | {'After Re-Export':18s} | {'Delta':7s}")
    print("-" * 72)
    for c in ["authentic", "scene_cut", "insertion", "deletion", "duplication", "frame_drop"]:
        sub_b = df_before[df_before["edit_type"] == c]
        sub_a = df_after[df_after["edit_type"] == c]
        h_b = sub_b["correct"].sum()
        h_a = sub_a["correct"].sum()
        r_b = h_b / len(sub_b) * 100
        r_a = h_a / len(sub_a) * 100
        delta = r_a - r_b
        print(f"{c:15s} | {len(sub_b):5d} | {r_b:5.1f}% ({h_b:2d}/{len(sub_b):2d})     | {r_a:5.1f}% ({h_a:2d}/{len(sub_a):2d})     | {delta:+5.1f}%")
        
    fa_b = (df_before[df_before["edit_type"] == "authentic"]["pred_class"] != "authentic").sum()
    fa_a = (df_after[df_after["edit_type"] == "authentic"]["pred_class"] != "authentic").sum()
    tot_auth = len(df_before[df_before["edit_type"] == "authentic"])
    print(f"\nClean False Alarm Rate: Before = {fa_b/tot_auth*100:5.1f}% ({fa_b}/{tot_auth}) | After = {fa_a/tot_auth*100:5.1f}% ({fa_a}/{tot_auth})")

if __name__ == "__main__":
    main()
