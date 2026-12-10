import csv
import json
import ast
import re
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
OUT_DIR = AI_SERVICE / "training_csvted"
CACHE_DIR = OUT_DIR / "features_cache"
REAL_CACHE = CACHE_DIR / "real_recompressed"
SYNTH_V3_CACHE = CACHE_DIR / "synthetic_v3"
SYNTH_V4_CACHE = CACHE_DIR / "synthetic_v4_dup"
TEST_CACHE = CACHE_DIR / "test_sets"

CLASSES = ["original", "deletion", "duplication", "insertion", "scene_cut", "frame_drop"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

T = 32
N_PAIRS = 31
STRIDE = 8
MARGIN = 32

def normalize_csvted_scene(raw: str) -> str:
    norm = re.sub(r'\s+', ' ', raw.strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    return norm[:m.start()].strip() if m else norm

def build_datasets():
    """
    Loads all cached .npy features and builds Variant A (real + synth_v3)
    and Variant B (A + synth_v4_dup) window tensors, metadata DataFrame,
    and full-video sliding windows for localisation.
    """
    with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
        inv_map = {r["path"]: r for r in csv.DictReader(f)}

    with open(OUT_DIR / "real_videos_recompression_manifest_v2.csv", "r", encoding="utf-8") as f:
        real_manifest = list(csv.DictReader(f))

    real_win_annot = defaultdict(dict)
    with open(OUT_DIR / "real_windows_junction_only_unified.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            real_win_annot[r["path"]][int(r["window_idx"])] = r

    # Assign 1 deterministic CRF copy per unique insertion video for deduplicated unique-video test reporting
    ins_paths = sorted(set(r["path"] for r in real_manifest if r["label"] == "insertion"))
    ins_rng = np.random.default_rng(42)
    perm = ins_rng.permutation(len(ins_paths))
    crf_choices = [18, 23, 28]
    unique_ins_crf = {ins_paths[idx]: crf_choices[rank % 3] for rank, idx in enumerate(perm)}

    X_windows = []  # each item shape (31, 27)
    meta_rows = []
    video_eval_records = []  # full non-ignored+ignored windows per video for localisation

    # 1. Real videos (CSVTED + VIFFD clean)
    for item in real_manifest:
        inst_id = item["instance_id"]
        fpath = REAL_CACHE / f"{inst_id}.npy"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing real cached features: {fpath}")
        feats = np.load(str(fpath)).astype(np.float32)
        N_trans = len(feats)
        N_frames = N_trans + 1
        fold = int(item["assigned_fold"])
        crf = int(item["assigned_crf"])
        src_type = item["source_type"]  # csvted or viffd

        if src_type == "viffd":
            sc = f"viffd_{item['scene_id'].lower().strip()}"
            vid_id = f"viffd_{item['scene_id'].lower().strip()}"
            fps = 25.0
            is_unique_eval = True
            true_cls = "original"
            gt_juncs_s = []
            gt_span_s = None
            vid_win_indices = []

            k = 0
            while (k * STRIDE + N_PAIRS) <= N_trans:
                w_start = k * STRIDE
                win_x = feats[w_start : w_start + N_PAIRS]
                idx = len(X_windows)
                X_windows.append(win_x)
                meta_rows.append({
                    "variant": "A",
                    "fold": fold,
                    "scene": sc,
                    "video_id": vid_id,
                    "instance_id": inst_id,
                    "is_unique_eval": is_unique_eval,
                    "is_real": True,
                    "source_domain": "real_viffd",
                    "orig_dataset": "VIFFD",
                    "clean_group": "viffd_clean",
                    "crf": crf,
                    "true_video_label": "original",
                    "label_str": "original",
                    "label_idx": CLASS_TO_IDX["original"],
                    "w_idx": k,
                    "w_start_frame": w_start + 1,
                    "w_end_frame": w_start + T,
                    "fps": fps,
                })
                vid_win_indices.append((idx, k, w_start + 1, w_start + T))
                k += 1

            video_eval_records.append({
                "variant": "A",
                "fold": fold,
                "scene": sc,
                "video_id": vid_id,
                "instance_id": inst_id,
                "is_unique_eval": is_unique_eval,
                "is_real": True,
                "source_domain": "real_viffd",
                "orig_dataset": "VIFFD",
                "crf": crf,
                "true_class": true_cls,
                "fps": fps,
                "n_frames": N_frames,
                "gt_juncs_s": gt_juncs_s,
                "gt_span_s": gt_span_s,
                "feats": feats,
            })
        else:
            orig_path = item["path"]
            inv = inv_map[orig_path]
            sc = normalize_csvted_scene(item["scene_id"])
            vid_id = orig_path
            fps = float(inv["fps"])
            true_cls = item["label"]
            s_frame = int(inv["start"])
            e_frame = int(inv["end"])
            if true_cls == "deletion":
                gt_juncs_s = [s_frame / fps]
                gt_span_s = None
            else:
                gt_juncs_s = [s_frame / fps, e_frame / fps]
                gt_span_s = (s_frame / fps, e_frame / fps)

            if true_cls == "insertion":
                is_unique_eval = (crf == unique_ins_crf[orig_path])
            else:
                is_unique_eval = True

            annots = real_win_annot[orig_path]
            k = 0
            while (k * STRIDE + N_PAIRS) <= N_trans:
                w_start = k * STRIDE
                a = annots.get(k)
                if a is not None and a["window_type"] in ("junction", "clean"):
                    lbl_str = a["label"]
                    win_x = feats[w_start : w_start + N_PAIRS]
                    X_windows.append(win_x)
                    meta_rows.append({
                        "variant": "A",
                        "fold": fold,
                        "scene": sc,
                        "video_id": vid_id,
                        "instance_id": inst_id,
                        "is_unique_eval": is_unique_eval,
                        "is_real": True,
                        "source_domain": "real_csvted",
                        "orig_dataset": "CSVTED",
                        "clean_group": "real_csvted_clean" if lbl_str == "original" else "edit",
                        "crf": crf,
                        "true_video_label": true_cls,
                        "label_str": lbl_str,
                        "label_idx": CLASS_TO_IDX[lbl_str],
                        "w_idx": k,
                        "w_start_frame": w_start + 1,
                        "w_end_frame": w_start + T,
                        "fps": fps,
                    })
                k += 1

            video_eval_records.append({
                "variant": "A",
                "fold": fold,
                "scene": sc,
                "video_id": vid_id,
                "instance_id": inst_id,
                "is_unique_eval": is_unique_eval,
                "is_real": True,
                "source_domain": "real_csvted",
                "orig_dataset": "CSVTED",
                "crf": crf,
                "true_class": true_cls,
                "fps": fps,
                "n_frames": N_frames,
                "gt_juncs_s": gt_juncs_s,
                "gt_span_s": gt_span_s,
                "feats": feats,
            })

    # 2. Synthetic v3 clips
    with open(OUT_DIR / "synthetic_v3_manifest.csv", "r", encoding="utf-8") as f:
        synth_v3 = list(csv.DictReader(f))

    for item in synth_v3:
        clip_id = item["clip_id"]
        fpath = SYNTH_V3_CACHE / f"{clip_id}.npy"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing synth_v3 cached features: {fpath}")
        feats = np.load(str(fpath)).astype(np.float32)
        N_trans = len(feats)
        N_frames = N_trans + 1
        fold = int(item["fold"])
        crf = int(item["crf"])
        fps = float(item["fps"])
        orig_ds = item["source_dataset"]  # VIFFD or CSVTED
        sc = item["source_scene"].lower().strip() if orig_ds == "VIFFD" else normalize_csvted_scene(item["source_scene"])
        true_cls = item["class"]
        juncs = ast.literal_eval(item["junctions"]) if item["junctions"] else []
        gt_juncs_s = [j / fps for j in juncs]
        gt_span_s = (juncs[0] / fps, juncs[1] / fps) if (true_cls == "insertion" and len(juncs) >= 2) else None

        k = 0
        while (k * STRIDE + N_PAIRS) <= N_trans:
            w_start = k * STRIDE
            w_end = w_start + N_PAIRS
            if true_cls == "original" or not juncs:
                lbl_str = "original"
                clean_grp = "synth_original"
            else:
                has_junc = any(w_start <= j <= w_end for j in juncs)
                if has_junc:
                    lbl_str = true_cls
                    clean_grp = "edit"
                else:
                    near_junc = any(abs(w_start - j) < MARGIN or abs(w_end - j) < MARGIN for j in juncs)
                    lbl_str = "buffer_ignore" if near_junc else "original"
                    clean_grp = "synth_edit_clean"

            if lbl_str != "buffer_ignore":
                X_windows.append(feats[w_start : w_start + N_PAIRS])
                meta_rows.append({
                    "variant": "A",
                    "fold": fold,
                    "scene": sc,
                    "video_id": clip_id,
                    "instance_id": clip_id,
                    "is_unique_eval": True,
                    "is_real": False,
                    "source_domain": "synth_v3",
                    "orig_dataset": orig_ds,
                    "clean_group": clean_grp,
                    "crf": crf,
                    "true_video_label": true_cls,
                    "label_str": lbl_str,
                    "label_idx": CLASS_TO_IDX[lbl_str],
                    "w_idx": k,
                    "w_start_frame": w_start + 1,
                    "w_end_frame": w_start + T,
                    "fps": fps,
                })
            k += 1

        video_eval_records.append({
            "variant": "A",
            "fold": fold,
            "scene": sc,
            "video_id": clip_id,
            "instance_id": clip_id,
            "is_unique_eval": True,
            "is_real": False,
            "source_domain": "synth_v3",
            "orig_dataset": orig_ds,
            "crf": crf,
            "true_class": true_cls,
            "fps": fps,
            "n_frames": N_frames,
            "gt_juncs_s": gt_juncs_s,
            "gt_span_s": gt_span_s,
            "feats": feats,
        })

    # 3. Synthetic v4_dup clips (Variant B addition)
    v4_manifest_path = OUT_DIR / "synthetic_v4_dup_manifest.csv"
    if v4_manifest_path.exists():
        with open(v4_manifest_path, "r", encoding="utf-8") as f:
            synth_v4 = list(csv.DictReader(f))
        for item in synth_v4:
            clip_id = item["clip_id"]
            fpath = SYNTH_V4_CACHE / f"{clip_id}.npy"
            if not fpath.exists():
                raise FileNotFoundError(f"Missing synth_v4 cached features: {fpath}")
            feats = np.load(str(fpath)).astype(np.float32)
            N_trans = len(feats)
            N_frames = N_trans + 1
            fold = int(item["fold"])
            crf = int(item["crf"])
            fps = float(item["fps"])
            orig_ds = item["source_dataset"]
            sc = item["source_scene"].lower().strip() if orig_ds == "VIFFD" else normalize_csvted_scene(item["source_scene"])
            s_1 = int(item["start_1based"])
            e_1 = int(item["end_1based"])
            gt_juncs_s = [s_1 / fps, e_1 / fps]
            gt_span_s = (s_1 / fps, e_1 / fps)

            clean_intervals = []
            if (s_1 - MARGIN - 1) >= 1:
                clean_intervals.append((1, s_1 - MARGIN - 1))
            if (e_1 + MARGIN + 1) <= N_frames:
                clean_intervals.append((e_1 + MARGIN + 1, N_frames))

            k = 0
            while (k * STRIDE + N_PAIRS) <= N_trans:
                w_start = k * STRIDE
                w_s = w_start + 1
                w_e = w_start + T
                is_clean = any(cs <= w_s and w_e <= ce for cs, ce in clean_intervals)
                is_edit = max(w_s, s_1) <= min(w_e, e_1)
                has_entry = (w_s <= s_1 - 1 and w_e >= s_1) if s_1 > 1 else (w_s <= 1 and w_e >= 1)
                has_exit = (w_s <= e_1 and w_e >= e_1 + 1) if e_1 < N_frames else (w_s <= N_frames and w_e >= N_frames)
                is_junc = has_entry or has_exit
                is_int = is_edit and not is_junc

                if is_clean:
                    lbl_str = "original"
                    clean_grp = "synth_edit_clean"
                elif is_junc:
                    lbl_str = "duplication"
                    clean_grp = "edit"
                else:
                    lbl_str = "ignore"
                    clean_grp = "ignore"

                if lbl_str in ("original", "duplication"):
                    X_windows.append(feats[w_start : w_start + N_PAIRS])
                    meta_rows.append({
                        "variant": "B_only",
                        "fold": fold,
                        "scene": sc,
                        "video_id": clip_id,
                        "instance_id": clip_id,
                        "is_unique_eval": True,
                        "is_real": False,
                        "source_domain": "synth_v4_dup",
                        "orig_dataset": orig_ds,
                        "clean_group": clean_grp,
                        "crf": crf,
                        "true_video_label": "duplication",
                        "label_str": lbl_str,
                        "label_idx": CLASS_TO_IDX[lbl_str],
                        "w_idx": k,
                        "w_start_frame": w_s,
                        "w_end_frame": w_e,
                        "fps": fps,
                    })
                k += 1

            video_eval_records.append({
                "variant": "B_only",
                "fold": fold,
                "scene": sc,
                "video_id": clip_id,
                "instance_id": clip_id,
                "is_unique_eval": True,
                "is_real": False,
                "source_domain": "synth_v4_dup",
                "orig_dataset": orig_ds,
                "crf": crf,
                "true_class": "duplication",
                "fps": fps,
                "n_frames": N_frames,
                "gt_juncs_s": gt_juncs_s,
                "gt_span_s": gt_span_s,
                "feats": feats,
            })

    X_arr = np.array(X_windows, dtype=np.float32)
    meta_df = pd.DataFrame(meta_rows)
    return X_arr, meta_df, video_eval_records
