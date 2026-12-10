#!/usr/bin/env python3
"""
eval_htvd_baseline.py - Evaluates existing models (final_real and final_v3)
on a stratified sample of 200 HTVD videos.

Features:
- Balanced sampling: 50 authentic, 50 deletion, 50 duplication, 50 insertion.
- Balanced by CRF: CRF 28, 34, 40.
- Sampled per source scene so no scene dominates.
- Resumable feature extraction cache in ai-service/cache_htvd/.
- Fast resized decoding (160x90) for high throughput.
- Per-class accuracy, confusion matrix, breakdown by CRF (28, 34, 40).
"""

import os
import sys
import time
import json
import re
import csv
import random
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

import cv2
import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))

from pipeline.features_v2 import extract_features_v2, compute_features_from_frames
from pipeline.events_v3 import extract_events_v3

DRIVE_DIR = Path(os.path.expanduser("~/fyp_data/external/drive_set"))
XLSX_PATH = DRIVE_DIR / "HTVD Tampered Dataset Description.xlsx"
INVENTORY_CSV = AI_SERVICE_DIR / "dataset" / "htvd_inventory.csv"
SAMPLE_CSV = AI_SERVICE_DIR / "dataset" / "htvd_sample_200.csv"
CACHE_DIR = AI_SERVICE_DIR / "cache_htvd"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def parse_ground_truth_positions():
    """Parses ground truth edit start frames from the Excel description."""
    with zipfile.ZipFile(XLSX_PATH, "r") as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss_tree = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in ss_tree.findall("main:si", ns):
                t = si.find("main:t", ns)
                if t is not None and t.text:
                    strings.append(t.text)
                else:
                    parts = [r.text for r in si.findall(".//main:t", ns) if r.text]
                    strings.append("".join(parts))

        wb_tree = ET.fromstring(z.read("xl/workbook.xml"))
        wb_rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in wb_rels}
        ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        sheet_info = {
            s.attrib["name"]: "xl/" + rel_map[s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]]
            for s in wb_tree.findall("main:sheets/main:sheet", ns)
        }

        edit_positions = {}
        for s_name in ["delete25", "delete50", "delete100", "duplication25", "duplication50", "duplication100", "insert25", "insert50", "insert100"]:
            m = re.match(r"([a-z]+)(\d+)", s_name)
            etype, elen = m.groups()
            s_tree = ET.fromstring(z.read(sheet_info[s_name]))
            for r in s_tree.findall(".//main:row", ns):
                cells = []
                for c in r.findall("main:c", ns):
                    c_type = c.attrib.get("t")
                    val_el = c.find("main:v", ns)
                    if val_el is not None and val_el.text:
                        val = val_el.text
                        if c_type == "s":
                            val = strings[int(val)] if int(val) < len(strings) else val
                        cells.append(val)
                if len(cells) >= 2:
                    id_m = re.search(r"(\d+)", cells[0])
                    if id_m:
                        vid_id = int(id_m.group(1))
                        try:
                            # 1-based to 0-based index: stated - 1
                            pos = float(cells[1]) - 1.0
                            edit_positions[(etype, int(elen), vid_id)] = pos
                        except ValueError:
                            pass
    return edit_positions


def build_stratified_sample(target_per_class=50):
    """Builds a balanced 200-video sample across 4 classes and 3 CRF levels."""
    df = pd.read_csv(INVENTORY_CSV)
    edit_positions = parse_ground_truth_positions()

    # Extract CRF and edit length
    def get_crf(path):
        m = re.search(r"_(\d+)\.mp4$", path)
        return int(m.group(1)) if m else 28

    def get_elen(folder):
        m = re.search(r"(\d+)", folder)
        return int(m.group(1)) if m else 0

    df["crf"] = df["path"].apply(get_crf)
    df["edit_len"] = df["folder"].apply(get_elen)
    df["scene_id"] = df["original_id"].astype(str).str.lower().str.strip()

    pat = re.compile(r"^([A-Za-z_]+?)(\d+)_(?:(h264)_)?(\d+)_([A-Za-z]+)_(\d+)\.mp4$")

    def get_vid_num(path):
        m = pat.match(os.path.basename(path))
        return int(m.group(2)) if m else 0

    df["vid_num"] = df["path"].apply(get_vid_num)

    random.seed(42)
    selected_rows = []

    for c in ["authentic", "deletion", "duplication", "insertion"]:
        sub = df[df["tamper_type"] == c].copy()
        # Group by CRF: 28, 34, 40
        crf_groups = {28: sub[sub["crf"] == 28], 34: sub[sub["crf"] == 34], 40: sub[sub["crf"] == 40]}
        # Target ~17, ~17, ~16
        targets = {28: 17, 34: 17, 40: 16}

        class_picks = []
        for crf_val, quota in targets.items():
            pool = crf_groups[crf_val].copy()
            # Shuffle scenes to ensure diversity
            unique_scenes = pool["scene_id"].unique()
            random.shuffle(unique_scenes)

            picked = []
            while len(picked) < quota and len(pool) > 0:
                for sc in unique_scenes:
                    sc_pool = pool[pool["scene_id"] == sc]
                    if not sc_pool.empty:
                        pick = sc_pool.sample(1, random_state=random.randint(0, 10000)).iloc[0]
                        picked.append(pick)
                        pool = pool.drop(pick.name)
                        if len(picked) == quota:
                            break
            class_picks.extend(picked)

        for p in class_picks:
            row = p.to_dict()
            # Assign ground truth start and end
            if c == "authentic":
                row["gt_start_frame"] = -1
                row["gt_end_frame"] = -1
                row["gt_start_time"] = -1.0
                row["gt_end_time"] = -1.0
            else:
                key_etype = "delete" if c == "deletion" else ("insert" if c == "insertion" else c)
                pos = edit_positions.get((key_etype, row["edit_len"], row["vid_num"]), -1)
                row["gt_start_frame"] = int(pos) if pos >= 0 else -1
                if c == "deletion":
                    row["gt_end_frame"] = int(pos) if pos >= 0 else -1
                else:
                    row["gt_end_frame"] = int(pos + row["edit_len"]) if pos >= 0 else -1
                fps = row["fps"] if row["fps"] > 0 else 30.0
                row["gt_start_time"] = round(row["gt_start_frame"] / fps, 3) if row["gt_start_frame"] >= 0 else -1.0
                row["gt_end_time"] = round(row["gt_end_frame"] / fps, 3) if row["gt_end_frame"] >= 0 else -1.0

            selected_rows.append(row)

    sample_df = pd.DataFrame(selected_rows)
    sample_df.to_csv(SAMPLE_CSV, index=False)
    print(f"Stratified sample of {len(sample_df)} videos written to {SAMPLE_CSV}")
    return sample_df


def extract_or_load_features(video_path: str):
    """Extracts 27 pairwise features using fast resized decode, with disk cache."""
    cache_file = CACHE_DIR / (Path(video_path).stem + ".npz")
    if cache_file.exists():
        data = np.load(cache_file)
        return data["features_27"], float(data["fps"]), int(data["total_frames"])

    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Fast resized decode (160x90) for high throughput
        small = cv2.resize(frame, (160, 90))
        frames.append(small)
    cap.release()

    if len(frames) < 2:
        raise ValueError(f"Too few frames in {video_path}")

    # Compute 27 pairwise features
    feat_27 = compute_features_from_frames(frames)
    np.savez_compressed(cache_file, features_27=feat_27, fps=fps, total_frames=len(frames))
    return feat_27, fps, len(frames)


def build_stacked_windows(features_27: np.ndarray, window_size: int = 15) -> np.ndarray:
    """Builds +/- window_size stacked features (31 * 27 = 837 dimensions)."""
    n_pairs = len(features_27)
    pad = np.pad(features_27, ((window_size, window_size), (0, 0)), mode="edge")
    windows = sliding_window_view(pad, window_shape=2 * window_size + 1, axis=0)
    windows = np.swapaxes(windows, 1, 2)
    return windows.reshape(n_pairs, -1)


def run_model_inference(model_set: str, feat_27: np.ndarray, fps: float, total_frames: int):
    """Runs cut detector, framedrop detector, and Stage-2 cascade."""
    model_dir = AI_SERVICE_DIR / "models" / model_set
    cut_clf = joblib.load(model_dir / "cut_detector.joblib")
    fd_clf = joblib.load(model_dir / "framedrop_detector.joblib")
    with open(model_dir / "thresholds.json") as f:
        thresh = json.load(f)

    thresh_cut = thresh.get("thresh_cut", 0.4)
    thresh_fd = thresh.get("thresh_fd", 0.3)

    X_stacked = build_stacked_windows(feat_27, window_size=15)
    prob_cut = cut_clf.predict_proba(X_stacked)[:, 1]
    prob_fd = fd_clf.predict_proba(X_stacked)[:, 1]

    # Run Stage-2 temporal cascade
    events = extract_events_v3(
        prob_cut=prob_cut,
        prob_fd=prob_fd,
        features_mat=feat_27,
        thresh_cut=thresh_cut,
        thresh_fd=thresh_fd,
        fps=fps,
    )
    return events, prob_cut, prob_fd


def evaluate_sample():
    print("=== TASK B: HTVD Baseline Evaluation ===")
    sample_df = build_stratified_sample(target_per_class=50)

    print("\n--- Sample Distribution ---")
    print("By Class:")
    print(sample_df["tamper_type"].value_counts())
    print("\nBy CRF:")
    print(sample_df.groupby(["tamper_type", "crf"]).size().unstack(fill_value=0))
    print(f"\nUnique source scenes represented: {sample_df['scene_id'].nunique()}")

    # Estimate time
    n_vids = len(sample_df)
    cached_count = sum(1 for p in sample_df["path"] if (CACHE_DIR / (Path(p).stem + ".npz")).exists())
    to_extract = n_vids - cached_count
    est_sec = to_extract * 1.2 + n_vids * 0.1 * 2
    print(f"\nTime Estimate:")
    print(f"  Total videos: {n_vids} ({cached_count} already cached, {to_extract} to extract)")
    print(f"  Feature extraction (@ 160x90): ~{to_extract * 1.2:.1f} s")
    print(f"  Model inference (final_real & final_v3): ~{n_vids * 0.2:.1f} s")
    print(f"  Total estimated execution time: ~{est_sec:.1f} s ({est_sec / 60:.1f} minutes)\n")

    # Step 1: Pre-extract and cache features
    print("Extracting features with fast resized decode...")
    t0 = time.time()
    for idx, row in sample_df.iterrows():
        extract_or_load_features(row["path"])
        if (idx + 1) % 50 == 0 or idx == n_vids - 1:
            print(f"  Cached {idx + 1}/{n_vids} videos ({time.time() - t0:.1f}s elapsed)")

    # Step 2: Evaluate both models
    models = ["final_real", "final_v3"]
    results_by_model = {}

    for m_name in models:
        print(f"\nEvaluating Model: {m_name}...")
        m_results = []
        for idx, row in sample_df.iterrows():
            feat_27, fps, total_frames = extract_or_load_features(row["path"])
            events, prob_cut, prob_fd = run_model_inference(m_name, feat_27, fps, total_frames)

            # Map predicted events to video-level class
            gt_class = row["tamper_type"]
            gt_start = row["gt_start_frame"]
            gt_end = row["gt_end_frame"]

            # Map output label: if events exist, take the most confident event or priority
            if not events:
                pred_class = "authentic"
                detected_any = False
                loc_correct = False
                type_correct = False
            else:
                detected_any = True
                # Prioritize high-confidence events or take max confidence
                sorted_events = sorted(events, key=lambda e: e.get("confidence", 0), reverse=True)
                top_event = sorted_events[0]
                pred_type = top_event["edit_type"]

                # Map scene_cut to deletion
                if pred_type in ["scene_cut", "deletion"]:
                    pred_class = "deletion"
                elif pred_type == "duplication":
                    pred_class = "duplication"
                elif pred_type == "insertion":
                    pred_class = "insertion"
                elif pred_type == "frame_drop":
                    pred_class = "frame_drop"
                else:
                    pred_class = pred_type

                # Check junction localization (within +/- 10 frames = 0.33s)
                loc_correct = False
                type_correct = False
                best_iou = 0.0
                if gt_class != "authentic" and gt_start >= 0:
                    for ev in events:
                        ev_start = ev.get("start_frame", 0)
                        ev_end = ev.get("end_frame", 0)
                        ev_type = ev.get("edit_type")
                        if ev_type in ["scene_cut", "deletion"]:
                            norm_type = "deletion"
                        else:
                            norm_type = ev_type

                        # Junction hit: within +/- 10 frames (0.33s) of either entry (gt_start) or exit (gt_end)
                        hit_entry = (abs(ev_start - gt_start) <= 10) or (abs(ev_end - gt_start) <= 10)
                        hit_exit = False
                        if gt_end > gt_start:
                            hit_exit = (abs(ev_start - gt_end) <= 10) or (abs(ev_end - gt_end) <= 10)
                        
                        if hit_entry or hit_exit:
                            loc_correct = True
                            if norm_type == gt_class:
                                type_correct = True

                        # Span IoU
                        if gt_end > gt_start:
                            inter = max(0, min(ev_end, gt_end) - max(ev_start, gt_start))
                            union = max(ev_end, gt_end) - min(ev_start, gt_start)
                            iou = inter / union if union > 0 else 0.0
                            best_iou = max(best_iou, iou)

            m_results.append({
                "path": row["path"],
                "tamper_type": gt_class,
                "crf": row["crf"],
                "scene_id": row["scene_id"],
                "gt_start_frame": gt_start,
                "gt_end_frame": gt_end,
                "detected_any": detected_any,
                "pred_class": pred_class,
                "loc_correct": loc_correct,
                "span_iou": best_iou,
                "type_correct": type_correct,
                "n_events": len(events),
            })

        results_by_model[m_name] = pd.DataFrame(m_results)

    # Save and print evaluation report
    report_dict = generate_baseline_report(results_by_model)
    return report_dict


def generate_baseline_report(results_by_model):
    classes = ["authentic", "deletion", "duplication", "insertion"]
    report_lines = []
    report_lines.append("# HTVD Baseline Evaluation: Existing Models (`final_real` vs `final_v3`)\n")
    report_lines.append(f"**Sample**: 200 HTVD videos (50 Authentic, 50 Deletion, 50 Duplication, 50 Insertion)\n")
    report_lines.append(f"**CRF Distribution**: Balanced across CRF 28, 34, 40\n\n")

    summary_tables = {}

    for m_name, df_res in results_by_model.items():
        print(f"\n=======================================================")
        print(f"Results for Model: {m_name}")
        print(f"=======================================================")

        # Video-level binary accuracy (Authentic vs Tampered)
        clean_mask = df_res["tamper_type"] == "authentic"
        tampered_mask = ~clean_mask

        clean_correct = (df_res[clean_mask]["pred_class"] == "authentic").sum()
        clean_total = clean_mask.sum()
        fa_rate = (df_res[clean_mask]["pred_class"] != "authentic").sum() / clean_total

        tampered_detected = (df_res[tampered_mask]["pred_class"] != "authentic").sum()
        tampered_total = tampered_mask.sum()
        recall_any = tampered_detected / tampered_total

        binary_acc = (clean_correct + tampered_detected) / len(df_res)

        print(f"Binary Detection Accuracy (Clean vs Tampered): {binary_acc * 100:.2f}%")
        print(f"  Clean Specificity (0 false alarms): {clean_correct}/{clean_total} ({clean_correct / clean_total * 100:.1f}%)")
        print(f"  False Alarm Rate on Clean: {fa_rate * 100:.1f}%")
        print(f"  Tampered Recall (detected any edit): {tampered_detected}/{tampered_total} ({recall_any * 100:.1f}%)")

        # Multiclass Confusion Matrix
        cm = pd.crosstab(
            df_res["tamper_type"],
            df_res["pred_class"],
            rownames=["Actual"],
            colnames=["Predicted"],
            dropna=False,
        )
        print("\nMulticlass Confusion Matrix:")
        print(cm)

        # Per-class metrics
        class_metrics = []
        for c in classes:
            c_mask = df_res["tamper_type"] == c
            tp = int(((df_res["tamper_type"] == c) & (df_res["pred_class"] == c)).sum())
            fp = int(((df_res["tamper_type"] != c) & (df_res["pred_class"] == c)).sum())
            fn = int(((df_res["tamper_type"] == c) & (df_res["pred_class"] != c)).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

            loc_rate = float(df_res[c_mask]["loc_correct"].mean()) if c != "authentic" else np.nan
            iou_mean = float(df_res[c_mask]["span_iou"].mean()) if c != "authentic" else np.nan

            class_metrics.append({
                "Class": c,
                "Support": int(c_mask.sum()),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "Precision": f"{prec * 100:.1f}%",
                "Recall": f"{rec * 100:.1f}%",
                "F1": round(f1, 4),
                "Junction Loc (±0.30s)": f"{loc_rate * 100:.1f}%" if not np.isnan(loc_rate) else "—",
                "Mean Span IoU": f"{iou_mean:.3f}" if not np.isnan(iou_mean) else "—",
            })

        cm_df = pd.DataFrame(class_metrics)
        print("\nPer-Class Metrics:")
        print(cm_df.to_string(index=False))

        # Breakdown by CRF Quality
        print("\nPerformance by Compression Quality (CRF 28 / 34 / 40):")
        crf_summary = []
        for crf_val in [28, 34, 40]:
            sub_crf = df_res[df_res["crf"] == crf_val]
            sub_clean = sub_crf[sub_crf["tamper_type"] == "authentic"]
            sub_tamp = sub_crf[sub_crf["tamper_type"] != "authentic"]

            fa = float((sub_clean["pred_class"] != "authentic").mean())
            rec = float((sub_tamp["pred_class"] != "authentic").mean())
            type_acc = float((sub_crf["tamper_type"] == sub_crf["pred_class"]).mean())

            crf_summary.append({
                "CRF": int(crf_val),
                "Videos": int(len(sub_crf)),
                "Clean False Alarm": f"{fa * 100:.1f}%",
                "Tamper Recall": f"{rec * 100:.1f}%",
                "Exact Type Acc": f"{type_acc * 100:.1f}%",
            })
        crf_df = pd.DataFrame(crf_summary)
        print(crf_df.to_string(index=False))

        # Convert cm to standard python int dict
        cm_serializable = {str(k1): {str(k2): int(v2) for k2, v2 in v1.items()} for k1, v1 in cm.to_dict().items()}

        summary_tables[m_name] = {
            "binary_acc": float(binary_acc),
            "cm": cm_serializable,
            "per_class": class_metrics,
            "by_crf": crf_summary,
        }

    # Save json summary
    out_json = AI_SERVICE_DIR / "benchmarks" / "htvd_baseline_results.json"
    with open(out_json, "w") as f:
        json.dump(summary_tables, f, indent=2)
    print(f"\nSaved full benchmark results to {out_json}")
    return summary_tables


if __name__ == "__main__":
    evaluate_sample()
