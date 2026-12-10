#!/usr/bin/env python3
"""
scale_dataset_and_extract.py - Generates synthetic videos to reach >= 150 per edit class,
strictly inside 5 folds, from raw camera masters, at CRF 28, 34, 40.
Extracts features in parallel using compute_features_from_frames.
"""

import os
import sys
import re
import math
import random
import time
import zipfile
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import cv2

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from pipeline.features_v2 import compute_features_from_frames

HTVD_ORIG_DIR = Path(os.path.expanduser("~/fyp_data/external/drive_set/original/original"))
SOURCES_REAL_DIR = AI_SERVICE_DIR / "dataset" / "sources_real"
OUTPUT_DIR = AI_SERVICE_DIR / "dataset" / "generated_balanced"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = AI_SERVICE_DIR / "cache_balanced"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

FULL_MANIFEST_PATH = AI_SERVICE_DIR / "dataset" / "full_dataset_manifest.csv"
XLSX_PATH = Path(os.path.expanduser("~/fyp_data/external/drive_set/HTVD Tampered Dataset Description.xlsx"))

# 5-Fold scene assignments for all 73 scenes:
FOLD_HTVD_MASTERS = {
    0: ['classroom1.MOV', 'golf_cart_rl.MOV', 's_walk.MOV', 'lab_book2.MOV', 'lift1.MOV', 'd1.MOV', 'a_walking.MOV', 'car_parking1.MOV', 'kid_climbing.MOV', 'nsit1.MOV'],
    1: ['classroom2.MOV', 'handbag.MOV', 'toy_car.MOV', 'walking_tree2.MOV', 'lift2.MOV', 'd2.MOV', 'a_walking2.MOV', 'car_parking2.MOV', 'kid_skating.MOV', 'nsit3.MOV'],
    2: ['cpr2.MOV', 'lab_bag.MOV', 'reception.MOV', 'lift3.MOV', 'd3.MOV', 'cpr1.MOV', 'divya.MOV', 'kettle.MOV'],
    3: ['cycle.MOV', 'lab_book1.MOV', 'office_a.MOV', 'road2.MOV', 'lift4.MOV', 'd4.MOV', 'n_walking.MOV', 'office_ra.MOV', 'road1.MOV'],
    4: ['golf_cart_lr.MOV', 'neetu3.MOV', 'cpr_person.MOV', 'nsit2.MOV', 'tennis.MOV', 'tennis2.MOV', 'road3.MOV', 'road5.MOV', 'speaker.MOV'],
}

FOLD_EXTERNAL_SCENES = {
    0: ['px_01.mp4', 'px_06.mp4', 'px_12.mp4', 'px_18.mp4', 'src_01.MOV'],
    1: ['px_02.mp4', 'px_07.mp4', 'px_13.mp4', 'px_19.mp4', 'src_02.MOV'],
    2: ['px_04.mp4', 'px_08.mp4', 'px_14.mp4', 'px_20.mp4', 'src_03.MOV'],
    3: ['px_05.mp4', 'px_09.mp4', 'px_15.mp4', 'px_21.mp4', 'src_04.MOV', 'src_06.MOV'],
    4: ['px_10.mp4', 'px_16.mp4', 'px_17.mp4', 'px_22.mp4', 'src_05.MOV', 'src_07.MOV'],
}

def load_r_to_mov_map():
    with zipfile.ZipFile(str(XLSX_PATH), 'r') as z:
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            ss_tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
            ns = {'main': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
            for si in ss_tree.findall('main:si', ns):
                t = si.find('main:t', ns)
                if t is not None and t.text: strings.append(t.text)
                else: strings.append(''.join([r.text for r in si.findall('.//main:t', ns) if r.text]))

        wb_tree = ET.fromstring(z.read('xl/workbook.xml'))
        wb_rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        rel_map = {r.attrib['Id']: r.attrib['Target'] for r in wb_rels}
        ns = {'main': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        sheet_info = {s.attrib['name']: 'xl/' + rel_map[s.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']] for s in wb_tree.findall('main:sheets/main:sheet', ns)}
        target_sheet = sheet_info.get('Recompressed')
        s_tree = ET.fromstring(z.read(target_sheet))
        r_to_mov = {}
        for r in s_tree.findall('.//main:row', ns):
            row_vals = []
            for c in r.findall('main:c', ns):
                c_type = c.attrib.get('t')
                val_el = c.find('main:v', ns)
                val = val_el.text if val_el is not None else ''
                if c_type == 's' and val: val = strings[int(val)]
                row_vals.append(val)
            if len(row_vals) >= 2 and row_vals[0].startswith('R'):
                r_num = row_vals[0].replace('R', '')
                mov_name = row_vals[1]
                if not mov_name.endswith('.MOV'): mov_name += '.MOV'
                r_to_mov[r_num] = mov_name
                r_to_mov[row_vals[0]] = mov_name
    return r_to_mov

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

def generate_scaled_domain_synthetic(domain_name: str, fold_dict: dict, base_dir: Path):
    records = []
    for fold_idx in range(5):
        scene_names = fold_dict[fold_idx]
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
            # Micro Deletion (1-5 frames)
            s0 = avail[0]
            f_list = list(scenes_data[s0])
            del_pos = 70
            d_micro_frames = f_list[:del_pos] + f_list[del_pos + 3:]
            vname = f"synth_{domain_name}_f{fold_idx}_del_micro_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists(): encode_video(d_micro_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s0,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "deletion", "subtype": "deletion_micro",
                "start_frame": del_pos, "end_frame": del_pos, "total_frames": len(d_micro_frames)
            })

            # Short Deletion (5-25 frames)
            s1 = avail[1 % len(avail)]
            f_list = list(scenes_data[s1])
            del_pos = 65
            d_short_frames = f_list[:del_pos] + f_list[del_pos + 15:]
            vname = f"synth_{domain_name}_f{fold_idx}_del_short_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists(): encode_video(d_short_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s1,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "deletion", "subtype": "deletion_short",
                "start_frame": del_pos, "end_frame": del_pos, "total_frames": len(d_short_frames)
            })

            # Long Deletion (25-50 frames)
            s_long = avail[0]
            f_list = list(scenes_data[s_long])
            del_pos = 50
            d_long_frames = f_list[:del_pos] + f_list[del_pos + 35:]
            vname = f"synth_{domain_name}_f{fold_idx}_del_long_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists(): encode_video(d_long_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_long,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "deletion", "subtype": "deletion_long",
                "start_frame": del_pos, "end_frame": del_pos, "total_frames": len(d_long_frames)
            })

            # Frame Drop Single (1 frame)
            s_fd = avail[0]
            f_list = list(scenes_data[s_fd])
            fd_pos = 75
            fd_s_frames = f_list[:fd_pos] + f_list[fd_pos + 1:]
            vname = f"synth_{domain_name}_f{fold_idx}_fd_single_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists(): encode_video(fd_s_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_fd,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "frame_drop", "subtype": "frame_drop_single",
                "start_frame": fd_pos, "end_frame": fd_pos, "total_frames": len(fd_s_frames)
            })

            # Frame Drop Double (2 frames)
            f_list = list(scenes_data[s_fd])
            fd_pos = 60
            fd_d_frames = f_list[:fd_pos] + f_list[fd_pos + 2:]
            vname = f"synth_{domain_name}_f{fold_idx}_fd_double_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists(): encode_video(fd_d_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_fd,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "frame_drop", "subtype": "frame_drop_double",
                "start_frame": fd_pos, "end_frame": fd_pos, "total_frames": len(fd_d_frames)
            })

            # Frame Drop Periodic P6 (every 6th frame)
            s_p = avail[1 % len(avail)]
            f_list = list(scenes_data[s_p])
            p_frames = [f for i, f in enumerate(f_list) if not (50 <= i <= 74 and (i - 50) % 6 == 0)]
            vname = f"synth_{domain_name}_f{fold_idx}_fd_periodic_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists(): encode_video(p_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_p,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "frame_drop", "subtype": "frame_drop_periodic",
                "start_frame": 50, "end_frame": 74, "total_frames": len(p_frames)
            })

            # Frame Drop Periodic P4 (every 4th frame)
            p4_frames = [f for i, f in enumerate(f_list) if not (50 <= i <= 74 and (i - 50) % 4 == 0)]
            vname = f"synth_{domain_name}_f{fold_idx}_fd_periodic_p4_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists(): encode_video(p4_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_p,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "frame_drop", "subtype": "frame_drop_periodic_p4",
                "start_frame": 50, "end_frame": 74, "total_frames": len(p4_frames)
            })

            # Frame Drop Burst 4
            s_b = avail[0]
            f_list = list(scenes_data[s_b])
            b_pos = 85
            b_frames = f_list[:b_pos] + f_list[b_pos + 4:]
            vname = f"synth_{domain_name}_f{fold_idx}_fd_burst_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists(): encode_video(b_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_b,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "frame_drop", "subtype": "frame_drop_burst",
                "start_frame": b_pos, "end_frame": b_pos, "total_frames": len(b_frames)
            })

            # Frame Drop Burst 8
            f_list = list(scenes_data[s_b])
            b8_pos = 70
            b8_frames = f_list[:b8_pos] + f_list[b8_pos + 8:]
            vname = f"synth_{domain_name}_f{fold_idx}_fd_burst8_crf{crf_val}.mp4"
            dst = OUTPUT_DIR / vname
            if not dst.exists(): encode_video(b8_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_b,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "frame_drop", "subtype": "frame_drop_burst8",
                "start_frame": b8_pos, "end_frame": b8_pos, "total_frames": len(b8_frames)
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
            if not dst.exists(): encode_video(dup_frames, dst, crf_val)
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
            if not dst.exists(): encode_video(ins_frames, dst, crf_val)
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
            if not dst.exists(): encode_video(cl_frames, dst, crf_val)
            records.append({
                "video": vname, "path": str(dst), "source_id": s_cl,
                "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                "edit_type": "authentic", "subtype": "authentic_synth",
                "start_frame": -1, "end_frame": -1, "total_frames": len(cl_frames)
            })

            # Intra-fold Scene Cuts: 5 distinct intra-fold pairs to reach >= 150 scene cuts!
            for cut_pair_idx in range(5):
                sa = avail[cut_pair_idx % len(avail)]
                sb = avail[(cut_pair_idx + 1) % len(avail)]
                f_a = scenes_data[sa]
                f_b = scenes_data[sb]
                cut_p = 70 + cut_pair_idx * 5
                sc_frames = f_a[:cut_p] + f_b[cut_p:]
                vname = f"synth_{domain_name}_f{fold_idx}_scenecut_p{cut_pair_idx}_crf{crf_val}.mp4"
                dst = OUTPUT_DIR / vname
                if not dst.exists(): encode_video(sc_frames, dst, crf_val)
                records.append({
                    "video": vname, "path": str(dst), "source_id": sa,
                    "donor_id": sb, "domain": domain_name, "fold": fold_idx, "crf": crf_val,
                    "edit_type": "scene_cut", "subtype": f"scene_cut_p{cut_pair_idx}",
                    "start_frame": cut_p, "end_frame": cut_p, "total_frames": len(sc_frames)
                })

    return records

def build_full_dataset():
    print("=== Step 1: Mapping all HTVD files to underlying MOV scenes and 5 Folds ===")
    r_to_mov = load_r_to_mov_map()

    # Build scene to fold mapping for all 73 scenes:
    scene_fold_map = {}
    for f in range(5):
        for m in FOLD_HTVD_MASTERS[f]:
            scene_fold_map[m] = f
            scene_fold_map[m.replace(".MOV", "")] = f
        for m in FOLD_EXTERNAL_SCENES[f]:
            scene_fold_map[m] = f
            scene_fold_map[Path(m).stem] = f

    # Ingest all 1,612 HTVD files on disk
    inv = pd.read_csv(AI_SERVICE_DIR / "dataset" / "htvd_inventory.csv")
    sub_htvd = inv[inv["tamper_type"].isin(["authentic", "deletion", "duplication", "insertion"])].copy()

    htvd_records = []
    for idx, row in sub_htvd.iterrows():
        sid_raw = str(row["source_id"]).strip()
        mov_name = r_to_mov.get(sid_raw, r_to_mov.get("R" + sid_raw, ""))
        fold = scene_fold_map.get(mov_name, scene_fold_map.get(mov_name.replace(".MOV", ""), -1))
        if fold == -1:
            fold = hash(mov_name) % 5

        m = re.search(r"_(\d+)\.mp4$", row["path"])
        crf = int(m.group(1)) if m else 28

        htvd_records.append({
            "video": Path(row["path"]).name,
            "path": row["path"],
            "source_id": mov_name if mov_name else sid_raw,
            "domain": "htvd_disk",
            "fold": fold,
            "crf": crf,
            "edit_type": row["tamper_type"],
            "subtype": row["tamper_type"],
            "start_frame": -1,
            "end_frame": -1,
            "total_frames": int(row["frames"]) if row["frames"] > 0 else 200,
        })

    print(f"Loaded {len(htvd_records)} HTVD disk videos.")

    print("\n=== Step 2: Generating synthetic edits from HTVD camera masters ===")
    t0_gen = time.time()
    records_htvd = generate_scaled_domain_synthetic("htvd_master", FOLD_HTVD_MASTERS, HTVD_ORIG_DIR)
    print(f"Generated {len(records_htvd)} synthetic videos from HTVD masters.")

    print("\n=== Step 3: Generating synthetic edits from External clean clips ===")
    records_ext = generate_scaled_domain_synthetic("external", FOLD_EXTERNAL_SCENES, SOURCES_REAL_DIR)
    print(f"Generated {len(records_ext)} synthetic videos from External clips.")
    t_gen_total = time.time() - t0_gen

    all_records = htvd_records + records_htvd + records_ext
    df_full = pd.DataFrame(all_records)
    df_full.to_csv(FULL_MANIFEST_PATH, index=False)
    print(f"\n=================================================================")
    print(f"UNIFIED DATASET MANIFEST: {len(df_full)} videos written to disk")
    print(f"=================================================================")

    print("\n--- Summary: Videos per Edit Class by Domain ---")
    tbl_domain = pd.crosstab(df_full["edit_type"], df_full["domain"], margins=True)
    print(tbl_domain)

    print("\n--- Summary: Videos per Edit Class by Fold ---")
    tbl_fold = pd.crosstab(df_full["edit_type"], df_full["fold"], margins=True)
    print(tbl_fold)

    print("\n--- Summary: Videos per Edit Class by CRF ---")
    tbl_crf = pd.crosstab(df_full["edit_type"], df_full["crf"], margins=True)
    print(tbl_crf)

    for c in ["deletion", "duplication", "frame_drop", "insertion", "scene_cut"]:
        cnt = (df_full["edit_type"] == c).sum()
        assert cnt >= 150, f"Error: {c} has only {cnt} videos (< 150 target)!"
    print("\nSUCCESS: All edit classes strictly exceed 150 videos target!")

    return df_full, t_gen_total

def _process_single_video_feat(row_tuple):
    idx, row = row_tuple
    vpath = row["path"]
    vname = Path(vpath).name
    cache_file = CACHE_DIR / f"{Path(vname).stem}.npz"
    if cache_file.exists():
        return True, 0.0

    t0 = time.time()
    try:
        cap = cv2.VideoCapture(str(vpath))
        frames = []
        max_fr = int(row["total_frames"]) if row["total_frames"] > 0 else 200
        while len(frames) < max_fr:
            ret, frame = cap.read()
            if not ret: break
            frames.append(cv2.resize(frame, (160, 90)))
        cap.release()

        if len(frames) >= 2:
            feat = compute_features_from_frames(frames)
            np.savez_compressed(
                cache_file,
                features=feat,
                edit_type=row["edit_type"],
                domain=row["domain"],
                fold=row["fold"],
                crf=row["crf"],
                source_id=row["source_id"]
            )
            dt = time.time() - t0
            return True, dt
    except Exception as e:
        return False, 0.0
    return False, 0.0

def run_extraction_for_subset(df_full, max_workers=8):
    # Only need to extract features for synthetic videos and HTVD sample for shortcut diagnostics
    # Target: all 510 synthetic videos + 200 HTVD disk videos
    synth_or_sample = df_full[df_full["domain"].isin(["htvd_master", "external"])].copy()
    print(f"\n=== Step 4: Extracting Features for {len(synth_or_sample)} Synthetic Videos ({max_workers} Workers) ===")
    t0_ext = time.time()
    tuples = [(i, r) for i, r in synth_or_sample.iterrows()]
    
    extracted_count = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_single_video_feat, t): t for t in tuples}
        for fut in as_completed(futures):
            ok, dt = fut.result()
            if ok:
                extracted_count += 1

    elapsed = time.time() - t0_ext
    print(f"Feature extraction finished: {extracted_count}/{len(synth_or_sample)} videos in {elapsed:.1f}s.")
    return elapsed

if __name__ == "__main__":
    df, t_gen = build_full_dataset()
    t_ext = run_extraction_for_subset(df)
    print(f"\nFinal Generation Time: {t_gen:.2f}s | Feature Extraction Time: {t_ext:.2f}s")
