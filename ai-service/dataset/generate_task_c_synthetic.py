#!/usr/bin/env python3
"""
generate_task_c_synthetic.py - Generates targeted synthetic videos for TASK C & D
strictly respecting the 5-fold scene assignment, with uniform CRF 28, 34, 40 encoding.
"""

import os
import sys
import math
import random
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

OUTPUT_DIR = AI_SERVICE_DIR / "dataset" / "generated_htvd_synth"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = AI_SERVICE_DIR / "cache_htvd_synth"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
LABELS_CSV = AI_SERVICE_DIR / "dataset" / "labels_htvd_synth.csv"

SOURCES_REAL = AI_SERVICE_DIR / "dataset" / "sources_real"

# 5-Fold scene assignments for the external clean scenes:
FOLD_SOURCES = {
    0: ["px_01.mp4", "px_06.mp4", "px_12.mp4", "px_18.mp4", "src_01.MOV"],
    1: ["px_02.mp4", "px_07.mp4", "px_13.mp4", "px_19.mp4", "src_02.MOV"],
    2: ["px_04.mp4", "px_08.mp4", "px_14.mp4", "px_20.mp4", "src_03.MOV"],
    3: ["px_05.mp4", "px_09.mp4", "px_15.mp4", "px_21.mp4", "src_04.MOV"],
    4: ["px_10.mp4", "px_16.mp4", "px_17.mp4", "px_22.mp4", "src_05.MOV"],
}


def read_frames(path: Path, max_frames: int = 300, target_w: int = 640, target_h: int = 360):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_resized = cv2.resize(frame, (target_w, target_h))
        frames.append(frame_resized)
    cap.release()
    return frames


def encode_video(frames, dst: Path, crf: int, fps: float = 30.0, w: int = 640, h: int = 360):
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-loglevel", "error", str(dst)
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()


def main():
    random.seed(42)
    np.random.seed(42)

    records = []

    for fold_idx in range(5):
        scenes = FOLD_SOURCES[fold_idx]
        print(f"Generating synthetic clips for Fold {fold_idx} using scenes: {scenes}")

        # Load frames for scenes in this fold
        scene_frames = {}
        for s in scenes:
            p = SOURCES_REAL / s
            if p.exists():
                scene_frames[s] = read_frames(p, max_frames=200)

        avail_scenes = list(scene_frames.keys())
        if len(avail_scenes) < 2:
            continue

        for crf_val in [28, 34, 40]:
            # 1. Micro deletion (1-5 frames)
            s_base = avail_scenes[0]
            f_list = list(scene_frames[s_base])
            del_len = 3
            del_pos = 80
            m_del_frames = f_list[:del_pos] + f_list[del_pos + del_len:]
            out_name = f"synth_f{fold_idx}_del_micro_crf{crf_val}.mp4"
            encode_video(m_del_frames, OUTPUT_DIR / out_name, crf_val)
            records.append({
                "video": out_name,
                "path": str(OUTPUT_DIR / out_name),
                "source_id": s_base,
                "fold": fold_idx,
                "crf": crf_val,
                "edit_type": "deletion",
                "subtype": "deletion_micro",
                "start_frame": del_pos,
                "end_frame": del_pos,
                "total_frames": len(m_del_frames),
            })

            # 2. Short deletion (5-25 frames)
            s_base = avail_scenes[1 % len(avail_scenes)]
            f_list = list(scene_frames[s_base])
            del_len = 15
            del_pos = 60
            s_del_frames = f_list[:del_pos] + f_list[del_pos + del_len:]
            out_name = f"synth_f{fold_idx}_del_short_crf{crf_val}.mp4"
            encode_video(s_del_frames, OUTPUT_DIR / out_name, crf_val)
            records.append({
                "video": out_name,
                "path": str(OUTPUT_DIR / out_name),
                "source_id": s_base,
                "fold": fold_idx,
                "crf": crf_val,
                "edit_type": "deletion",
                "subtype": "deletion_short",
                "start_frame": del_pos,
                "end_frame": del_pos,
                "total_frames": len(s_del_frames),
            })

            # 3. Single frame drop
            s_base = avail_scenes[2 % len(avail_scenes)]
            f_list = list(scene_frames[s_base])
            drop_pos = 75
            fd_single_frames = f_list[:drop_pos] + f_list[drop_pos + 1:]
            out_name = f"synth_f{fold_idx}_fd_single_crf{crf_val}.mp4"
            encode_video(fd_single_frames, OUTPUT_DIR / out_name, crf_val)
            records.append({
                "video": out_name,
                "path": str(OUTPUT_DIR / out_name),
                "source_id": s_base,
                "fold": fold_idx,
                "crf": crf_val,
                "edit_type": "frame_drop",
                "subtype": "frame_drop_single",
                "start_frame": drop_pos,
                "end_frame": drop_pos,
                "total_frames": len(fd_single_frames),
            })

            # 4. Periodic frame drop (1 drop every 6 frames over 24 frames)
            s_base = avail_scenes[3 % len(avail_scenes)]
            f_list = list(scene_frames[s_base])
            drop_start = 50
            drop_end = 74
            p_frames = []
            for idx, fr in enumerate(f_list):
                if drop_start <= idx <= drop_end and (idx - drop_start) % 6 == 0:
                    continue
                p_frames.append(fr)
            out_name = f"synth_f{fold_idx}_fd_periodic_crf{crf_val}.mp4"
            encode_video(p_frames, OUTPUT_DIR / out_name, crf_val)
            records.append({
                "video": out_name,
                "path": str(OUTPUT_DIR / out_name),
                "source_id": s_base,
                "fold": fold_idx,
                "crf": crf_val,
                "edit_type": "frame_drop",
                "subtype": "frame_drop_periodic",
                "start_frame": drop_start,
                "end_frame": drop_end,
                "total_frames": len(p_frames),
            })

            # 5. Burst frame drop (4 consecutive frames dropped)
            s_base = avail_scenes[0]
            f_list = list(scene_frames[s_base])
            burst_start = 90
            burst_frames = f_list[:burst_start] + f_list[burst_start + 4:]
            out_name = f"synth_f{fold_idx}_fd_burst_crf{crf_val}.mp4"
            encode_video(burst_frames, OUTPUT_DIR / out_name, crf_val)
            records.append({
                "video": out_name,
                "path": str(OUTPUT_DIR / out_name),
                "source_id": s_base,
                "fold": fold_idx,
                "crf": crf_val,
                "edit_type": "frame_drop",
                "subtype": "frame_drop_burst",
                "start_frame": burst_start,
                "end_frame": burst_start,
                "total_frames": len(burst_frames),
            })

            # 6. Duplication (15 frames duplicated)
            s_base = avail_scenes[1 % len(avail_scenes)]
            f_list = list(scene_frames[s_base])
            dup_start = 70
            dup_len = 15
            dup_block = f_list[dup_start:dup_start + dup_len]
            dup_frames = f_list[:dup_start + dup_len] + dup_block + f_list[dup_start + dup_len:]
            out_name = f"synth_f{fold_idx}_dup_crf{crf_val}.mp4"
            encode_video(dup_frames, OUTPUT_DIR / out_name, crf_val)
            records.append({
                "video": out_name,
                "path": str(OUTPUT_DIR / out_name),
                "source_id": s_base,
                "fold": fold_idx,
                "crf": crf_val,
                "edit_type": "duplication",
                "subtype": "duplication",
                "start_frame": dup_start + dup_len,
                "end_frame": dup_start + 2 * dup_len,
                "total_frames": len(dup_frames),
            })

            # 7. Insertion (15 frames inserted from ANOTHER scene in the SAME fold)
            s_host = avail_scenes[2 % len(avail_scenes)]
            s_donor = avail_scenes[3 % len(avail_scenes)]
            f_host = list(scene_frames[s_host])
            f_donor = list(scene_frames[s_donor])
            ins_point = 80
            ins_len = 15
            ins_block = f_donor[20:20 + ins_len]
            ins_frames = f_host[:ins_point] + ins_block + f_host[ins_point:]
            out_name = f"synth_f{fold_idx}_ins_crf{crf_val}.mp4"
            encode_video(ins_frames, OUTPUT_DIR / out_name, crf_val)
            records.append({
                "video": out_name,
                "path": str(OUTPUT_DIR / out_name),
                "source_id": s_host,
                "donor_id": s_donor,
                "fold": fold_idx,
                "crf": crf_val,
                "edit_type": "insertion",
                "subtype": "insertion",
                "start_frame": ins_point,
                "end_frame": ins_point + ins_len,
                "total_frames": len(ins_frames),
            })

            # 8. Scene cut (joining first half of s_base with second half of s_donor, both in SAME fold)
            sc_host = avail_scenes[0]
            sc_donor = avail_scenes[1 % len(avail_scenes)]
            cut_point = 80
            cut_frames = scene_frames[sc_host][:cut_point] + scene_frames[sc_donor][cut_point:]
            out_name = f"synth_f{fold_idx}_scenecut_crf{crf_val}.mp4"
            encode_video(cut_frames, OUTPUT_DIR / out_name, crf_val)
            records.append({
                "video": out_name,
                "path": str(OUTPUT_DIR / out_name),
                "source_id": sc_host,
                "donor_id": sc_donor,
                "fold": fold_idx,
                "crf": crf_val,
                "edit_type": "scene_cut",
                "subtype": "scene_cut",
                "start_frame": cut_point,
                "end_frame": cut_point,
                "total_frames": len(cut_frames),
            })

            # 9. Clean unedited control
            s_clean = avail_scenes[4 % len(avail_scenes)]
            clean_frames = list(scene_frames[s_clean])[:180]
            out_name = f"synth_f{fold_idx}_clean_crf{crf_val}.mp4"
            encode_video(clean_frames, OUTPUT_DIR / out_name, crf_val)
            records.append({
                "video": out_name,
                "path": str(OUTPUT_DIR / out_name),
                "source_id": s_clean,
                "fold": fold_idx,
                "crf": crf_val,
                "edit_type": "authentic",
                "subtype": "authentic_synth",
                "start_frame": -1,
                "end_frame": -1,
                "total_frames": len(clean_frames),
            })

    df = pd.DataFrame(records)
    df.to_csv(LABELS_CSV, index=False)
    print(f"\nGenerated {len(df)} synthetic videos written to {LABELS_CSV}")


if __name__ == "__main__":
    main()
