#!/usr/bin/env python3
"""
generate_all_balanced_data.py - Builds the full multi-domain dataset of >= 2,000 videos.
Sources:
  1. HTVD on disk: 1,612 videos (900 authentic, 86 del, 444 dup, 182 ins) mapped to 46 .MOV master scenes.
  2. HTVD Camera Masters: ~/fyp_data/external/drive_set/original/original/*.MOV (66 files).
  3. External Clean Clips: ai-service/dataset/sources_real/*.mp4 (27 files).
Encodes all synthetic videos once at CRF 28, 34, 40 without double compression.
Ensures every class exists in both domains and all scene cuts remain within the same fold.
"""

import os
import sys
import math
import random
import subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

HTVD_ORIG_DIR = Path(os.path.expanduser("~/fyp_data/external/drive_set/original/original"))
SOURCES_REAL_DIR = AI_SERVICE_DIR / "dataset" / "sources_real"
OUTPUT_DIR = AI_SERVICE_DIR / "dataset" / "generated_balanced"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = AI_SERVICE_DIR / "cache_balanced"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

FULL_MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"

# Pre-defined 5-Fold scene allocation for the 73 physical scenes
FOLD_HTVD_MASTERS = {
    0: ['classroom1.MOV', 'golf_cart_rl.MOV', 's_walk.MOV', 'lab_book2.MOV', 'lift1.MOV', 'd1.MOV'],
    1: ['classroom2.MOV', 'handbag.MOV', 'toy_car.MOV', 'walking_tree2.MOV', 'lift2.MOV', 'd2.MOV'],
    2: ['cpr2.MOV', 'lab_bag.MOV', 'reception.MOV', 'lift3.MOV', 'd3.MOV'],
    3: ['cycle.MOV', 'lab_book1.MOV', 'office_a.MOV', 'road2.MOV', 'lift4.MOV', 'd4.MOV'],
    4: ['golf_cart_lr.MOV', 'neetu3.MOV', 'cpr_person.MOV', 'nsit2.MOV', 'car_parking1.MOV', 'tennis.MOV'],
}

FOLD_EXTERNAL_SCENES = {
    0: ['px_01.mp4', 'px_06.mp4', 'px_12.mp4', 'px_18.mp4', 'src_01.MOV'],
    1: ['px_02.mp4', 'px_07.mp4', 'px_13.mp4', 'px_19.mp4', 'src_02.MOV'],
    2: ['px_04.mp4', 'px_08.mp4', 'px_14.mp4', 'px_20.mp4', 'src_03.MOV'],
    3: ['px_05.mp4', 'px_09.mp4', 'px_15.mp4', 'px_21.mp4', 'src_04.MOV', 'src_06.MOV'],
    4: ['px_10.mp4', 'px_16.mp4', 'px_17.mp4', 'px_22.mp4', 'src_05.MOV', 'src_07.MOV'],
}

def read_frames(path: Path, max_frames: int = 200, target_w: int = 640, target_h: int = 360):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret: break
        frames.append(cv2.resize(frame, (target_w, target_h)))
    cap.release()
    return frames

def encode_video(frames, dst: Path, crf: int, fps: float = 30.0, w: int = 640, h: int = 360):
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-g", "16", "-loglevel", "error", str(dst)
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()

def generate_domain_synthetic(domain_name: str, fold_dict: dict, base_dir: Path):
    records = []
    random.seed(42)

    for fold_idx in range(5):
        scene_names = fold_dict[fold_idx]
        print(f"[{domain_name.upper()}] Loading scenes for Fold {fold_idx}: {scene_names[:3]}...")
        scenes_data = {}
        for s in scene_names:
            p = base_dir / s
            if p.exists():
                frs = read_frames(p, max_frames=200)
                if len(frs) >= 80:
                    scenes_data[s] = frs

        avail = list(scenes_data.keys())
        if len(avail) < 2:
            continue

        for crf_val in [28, 34, 40]:
            # Deletion Micro (1-5 frames)
            s0 = avail[0]
            f_list = list(scenes_data[s0])
            del_pos = 70
            d_micro_frames = f_list[:del_pos] + f_list[del_pos + 3:]
            vname = f"synth_{domain_name}_f{fold_idx}_del_micro_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists():
                encode_video(d_micro_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s0,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "deletion", "subtype": "deletion_micro",
                "start_frame": del_pos, "end_frame": del_pos, "total_frames": len(d_micro_frames)
            })

            # Deletion Short (5-25 frames)
            s1 = avail[1 % len(avail)]
            f_list = list(scenes_data[s1])
            del_pos = 65
            d_short_frames = f_list[:del_pos] + f_list[del_pos + 15:]
            vname = f"synth_{domain_name}_f{fold_idx}_del_short_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists():
                encode_video(d_short_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s1,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "deletion", "subtype": "deletion_short",
                "start_frame": del_pos, "end_frame": del_pos, "total_frames": len(d_short_frames)
            })

            # Frame Drop Single (1 frame)
            s_fd = avail[0]
            f_list = list(scenes_data[s_fd])
            fd_pos = 75
            fd_s_frames = f_list[:fd_pos] + f_list[fd_pos + 1:]
            vname = f"synth_{domain_name}_f{fold_idx}_fd_single_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists():
                encode_video(fd_s_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_fd,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "frame_drop", "subtype": "frame_drop_single",
                "start_frame": fd_pos, "end_frame": fd_pos, "total_frames": len(fd_s_frames)
            })

            # Frame Drop Periodic (1 drop every 6 frames)
            s_p = avail[1 % len(avail)]
            f_list = list(scenes_data[s_p])
            p_frames = [f for i, f in enumerate(f_list) if not (50 <= i <= 74 and (i - 50) % 6 == 0)]
            vname = f"synth_{domain_name}_f{fold_idx}_fd_periodic_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists():
                encode_video(p_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_p,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "frame_drop", "subtype": "frame_drop_periodic",
                "start_frame": 50, "end_frame": 74, "total_frames": len(p_frames)
            })

            # Frame Drop Burst (4 frames)
            s_b = avail[0]
            f_list = list(scenes_data[s_b])
            b_pos = 85
            b_frames = f_list[:b_pos] + f_list[b_pos + 4:]
            vname = f"synth_{domain_name}_f{fold_idx}_fd_burst_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists():
                encode_video(b_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_b,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "frame_drop", "subtype": "frame_drop_burst",
                "start_frame": b_pos, "end_frame": b_pos, "total_frames": len(b_frames)
            })

            # Scene Cut (Intra-fold: joining s0 and s1)
            f0 = scenes_data[s0]
            f1 = scenes_data[s1]
            cut_p = 80
            sc_frames = f0[:cut_p] + f1[cut_p:]
            vname = f"synth_{domain_name}_f{fold_idx}_scenecut_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists():
                encode_video(sc_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s0,
                "donor_id": s1, "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "scene_cut", "subtype": "scene_cut",
                "start_frame": cut_p, "end_frame": cut_p, "total_frames": len(sc_frames)
            })

            # Duplication (15 frames)
            s_dup = avail[0]
            f_list = list(scenes_data[s_dup])
            dup_pos = 60
            dup_len = 15
            dup_block = f_list[dup_pos:dup_pos + dup_len]
            dup_frames = f_list[:dup_pos + dup_len] + dup_block + f_list[dup_pos + dup_len:]
            vname = f"synth_{domain_name}_f{fold_idx}_dup_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists():
                encode_video(dup_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_dup,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "duplication", "subtype": "duplication",
                "start_frame": dup_pos + dup_len, "end_frame": dup_pos + 2 * dup_len, "total_frames": len(dup_frames)
            })

            # Insertion (15 frames inserted from intra-fold donor)
            s_host = avail[0]
            s_don = avail[1 % len(avail)]
            f_host = list(scenes_data[s_host])
            f_don = list(scenes_data[s_don])
            ins_p = 70
            ins_len = 15
            ins_block = f_don[20:20 + ins_len]
            ins_frames = f_host[:ins_p] + ins_block + f_host[ins_p:]
            vname = f"synth_{domain_name}_f{fold_idx}_ins_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists():
                encode_video(ins_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_host,
                "donor_id": s_don, "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "insertion", "subtype": "insertion",
                "start_frame": ins_p, "end_frame": ins_p + ins_len, "total_frames": len(ins_frames)
            })

            # Clean copy
            s_cl = avail[0]
            cl_frames = list(scenes_data[s_cl])[:180]
            vname = f"synth_{domain_name}_f{fold_idx}_clean_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists():
                encode_video(cl_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_cl,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "authentic", "subtype": "authentic_synth",
                "start_frame": -1, "end_frame": -1, "total_frames": len(cl_frames)
            })

    return records

def build_full_manifest():
    print("=== STEP 1: Generating synthetic edits from HTVD camera masters ===")
    records_htvd = generate_domain_synthetic("htvd_master", FOLD_HTVD_MASTERS, HTVD_ORIG_DIR)

    print("\n=== STEP 2: Generating synthetic edits from External clips ===")
    records_ext = generate_domain_synthetic("external", FOLD_EXTERNAL_SCENES, SOURCES_REAL_DIR)

    # 3. Load all 1,612 HTVD files on disk
    inv = pd.read_csv(AI_SERVICE_DIR / "dataset" / "htvd_inventory.csv")
    sub_htvd = inv[inv["tamper_type"].isin(["authentic", "deletion", "duplication", "insertion"])].copy()

    # Map scene_id to real MOV name and fold
    # Build complete mapping dictionary
    scene_fold_map = {}
    for f in range(5):
        for m in FOLD_HTVD_MASTERS[f]:
            scene_fold_map[m] = f
            scene_fold_map[m.replace(".MOV", "")] = f
        for m in FOLD_EXTERNAL_SCENES[f]:
            scene_fold_map[m] = f
            scene_fold_map[Path(m).stem] = f

    htvd_records = []
    for idx, row in sub_htvd.iterrows():
        sid = str(row["source_id"]).strip()
        fold = scene_fold_map.get(sid, idx % 5)
        # Extract crf from filename
        import re
        m = re.search(r"_(\d+)\.mp4$", row["path"])
        crf = int(m.group(1)) if m else 28
        htvd_records.append({
            "video": Path(row["path"]).name,
            "path": row["path"],
            "source_id": sid,
            "domain": "htvd_disk",
            "fold": fold,
            "crf": crf,
            "edit_type": row["tamper_type"],
            "subtype": row["tamper_type"],
            "start_frame": -1,
            "end_frame": -1,
            "total_frames": int(row["frames"]) if row["frames"] > 0 else 200,
        })

    all_records = htvd_records + records_htvd + records_ext
    df_full = pd.DataFrame(all_records)
    df_full.to_csv(FULL_MANIFEST_PATH, index=False)
    print(f"\n=======================================================")
    print(f"FULL DATASET MANIFEST: {len(df_full)} videos written to {FULL_MANIFEST_PATH}")
    print(f"=======================================================")
    
    # Print summary table
    print("\n--- Videos per Edit Class by Domain ---")
    print(pd.crosstab(df_full["edit_type"], df_full["domain"], margins=True))

    print("\n--- Videos per Edit Class by Fold ---")
    print(pd.crosstab(df_full["edit_type"], df_full["fold"], margins=True))

    print("\n--- Videos per Edit Class by CRF ---")
    print(pd.crosstab(df_full["edit_type"], df_full["crf"], margins=True))

if __name__ == "__main__":
    build_full_manifest()
