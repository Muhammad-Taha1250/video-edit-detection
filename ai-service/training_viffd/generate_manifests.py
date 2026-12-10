import os
import csv
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np

DATASET_ROOT = Path("/Users/tahasmacbook/fyp_data/external/viffd")
TRAIN_DIR = DATASET_ROOT / "Training Data"
TEST_DIR = DATASET_ROOT / "Testing Data"
OUTPUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_viffd")

def get_file_md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def derive_source_id(filename):
    p = Path(filename)
    stem = p.stem.lower().strip()
    if stem.endswith(" (1)"):
        stem = stem[:-4].strip()
    return stem

def get_video_stats(p):
    cap = cv2.VideoCapture(str(p))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rep_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
    
    act_count = 0
    while True:
        ret, _ = cap.read()
        if not ret: break
        act_count += 1
    cap.release()
    return {
        "width": w,
        "height": h,
        "fps": fps,
        "reported_count": rep_count,
        "actual_count": act_count,
        "fourcc": fourcc_str
    }

def main():
    print("Collecting manifest for all 100 files...")
    
    manifest_rows = []
    
    # 4 known test duplications info
    test_dups = {
        "copy 1 - 175 to 175 end salman run3_1.avi": {
            "unverified_label": "copy 1-175 to 175 end",
            "tamper_type": "duplication",
            "src_start": 1,
            "src_end": 123,
            "paste_start": 176,
            "paste_end": 298,
            "verif_status": "verified (peak at 175->176, diff=2.338; frame 1 == frame 176, diff=0.000)",
            "canonical_source": "salman run3_1 (tampered test only, clean source not in dataset)"
        },
        "copy 1-100 to 101 end haiyong walk2.avi": {
            "unverified_label": "copy 1-100 to 101 end",
            "tamper_type": "duplication",
            "src_start": 1,
            "src_end": 50,
            "paste_start": 101,
            "paste_end": 150,
            "verif_status": "verified (peak at 100->101, diff=2.136; frames 1..50 == frames 101..150, diff=0.000)",
            "canonical_source": "haiyong walk2 (tampered test only, clean source not in dataset)"
        },
        "copy 1-100-to 101 end nemo ball4_1.mp4": {
            "unverified_label": "copy 1-100 to 101 end",
            "tamper_type": "duplication",
            "src_start": 1,
            "src_end": 95,
            "paste_start": 101,
            "paste_end": 195,
            "verif_status": "verified (peak at 100->101, diff=2.750; frames 1..95 vs 101..195 mean diff=0.312)",
            "canonical_source": "nemo ball4_1 (tampered test only, clean source not in dataset)"
        },
        "copy 100-125 to 126-151 nemo ball4_1.mp4": {
            "unverified_label": "copy 100-125 to 126-151",
            "tamper_type": "duplication",
            "src_start": 100,
            "src_end": 125,
            "paste_start": 126,
            "paste_end": 151,
            "verif_status": "verified (peak at 125->126, diff=1.807; frames 100..125 vs 126..151 mean diff=0.670)",
            "canonical_source": "nemo ball4_1 (tampered test only, clean source not in dataset)"
        }
    }
    
    splits = [("train", TRAIN_DIR), ("test", TEST_DIR)]
    for split, sdir in splits:
        files = sorted([f for f in sdir.iterdir() if f.is_file() and not f.name.startswith('.')])
        for f in files:
            stats = get_video_stats(f)
            file_md5 = get_file_md5(f)
            derived_sid = derive_source_id(f.name)
            
            # Defaults
            tamper_type = "unknown"
            raw_label = "unknown"
            src_start = "unknown"
            src_end = "unknown"
            paste_start = "unknown"
            paste_end = "unknown"
            verif_status = "unknown"
            canonical_src = derived_sid
            leakage_status = "none"
            notes = ""
            
            if split == "test":
                if f.name in test_dups:
                    td = test_dups[f.name]
                    raw_label = td["unverified_label"]
                    tamper_type = td["tamper_type"]
                    src_start = td["src_start"]
                    src_end = td["src_end"]
                    paste_start = td["paste_start"]
                    paste_end = td["paste_end"]
                    verif_status = td["verif_status"]
                    canonical_src = td["canonical_source"]
                    notes = f"Duplication video. Paste point verified at frame {paste_start}."
                elif f.name == "anwar walk 2.avi":
                    tamper_type = "clean"
                    raw_label = "clean"
                    verif_status = "verified (identical to train anwar walk 2.avi)"
                    leakage_status = "source_leak_identical_frames"
                    notes = "EXACT LEAKAGE: 195 frames 100% pixel-identical to train/anwar walk 2.avi."
                elif f.name == "baby 3.avi":
                    tamper_type = "clean"
                    raw_label = "clean"
                    verif_status = "verified (identical to train baby 3.avi)"
                    leakage_status = "source_leak_identical_frames"
                    notes = "EXACT LEAKAGE: 126 frames 100% pixel-identical to train/baby 3.avi. Differs only in XMP metadata timestamp."
                else:
                    tamper_type = "unknown"
                    raw_label = "unknown"
                    verif_status = "unlabeled"
                    notes = "No label provided or derivable; camera clip."
            else: # train
                if f.name in ["anwar walk 2.avi", "anwar walk 2 (1).avi"]:
                    tamper_type = "clean"
                    raw_label = "unknown"
                    verif_status = "clean reference"
                    leakage_status = "leaked_to_test"
                    notes = "Source leaks into Testing Data."
                elif f.name == "baby 3.avi":
                    tamper_type = "clean"
                    raw_label = "unknown"
                    verif_status = "clean reference"
                    leakage_status = "leaked_to_test"
                    notes = "Source leaks into Testing Data."
                elif f.name.endswith(" (1).avi") or f.name.endswith(" (1).mp4"):
                    notes = "Bitwise or exact frame duplicate of sibling without (1)."
                else:
                    notes = "Training video."

            manifest_rows.append({
                "split": split,
                "filename": f.name,
                "filesize_bytes": f.stat().st_size,
                "md5": file_md5,
                "width": stats["width"],
                "height": stats["height"],
                "fps": stats["fps"],
                "actual_frames": stats["actual_count"],
                "reported_frames": stats["reported_count"],
                "codec_fourcc": stats["fourcc"],
                "derived_source_id": derived_sid,
                "canonical_source": canonical_src,
                "tamper_type": tamper_type,
                "label_raw": raw_label,
                "src_start_frame": src_start,
                "src_end_frame": src_end,
                "paste_start_frame": paste_start,
                "paste_end_frame": paste_end,
                "verification_status": verif_status,
                "leakage_status": leakage_status,
                "notes": notes
            })

    # Write manifest.csv
    manifest_csv = OUTPUT_DIR / "viffd_manifest.csv"
    with open(manifest_csv, "w", newline="") as f:
        fieldnames = list(manifest_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in manifest_rows:
            writer.writerow(r)
    print(f"Wrote {len(manifest_rows)} rows to {manifest_csv}")

    # Write leakage.csv
    leakage_rows = [
        {
            "pair_name": "anwar walk 2.avi",
            "train_file": "Training Data/anwar walk 2.avi",
            "test_file": "Testing Data/anwar walk 2.avi",
            "train_size_bytes": 569158,
            "test_size_bytes": 564588,
            "size_difference_bytes": 4570,
            "train_md5": "75b7e855a63ee5cb7fde526d6eda7f60",
            "test_md5": "7d01a831b7764e7f0a9e127171aa683c",
            "train_frames": 195,
            "test_frames": 195,
            "first_divergent_frame": "None (0 divergence)",
            "mean_pixel_difference": 0.0,
            "max_pixel_difference": 0.0,
            "binary_difference_cause": "Container metadata / padding chunks (Cr8r in train vs JUNK in test); video stream is identical",
            "content_relationship": "SAME CONTENT (100% pixel-identical video stream)",
            "is_source_leak": True,
            "verdict": "CRITICAL SOURCE LEAK / DUPLICATE LEAKAGE BETWEEN TRAIN AND TEST"
        },
        {
            "pair_name": "baby 3.avi",
            "train_file": "Training Data/baby 3.avi",
            "test_file": "Testing Data/baby 3.avi",
            "train_size_bytes": 371552,
            "test_size_bytes": 371552,
            "size_difference_bytes": 0,
            "train_md5": "d223bbf490ed1b1014f5d3acd1f75d00",
            "test_md5": "222b36c344bfff51e9162557fb214430",
            "train_frames": 126,
            "test_frames": 126,
            "first_divergent_frame": "None (0 divergence)",
            "mean_pixel_difference": 0.0,
            "max_pixel_difference": 0.0,
            "binary_difference_cause": "181 bytes of XMP metadata timestamp / GUID difference from Adobe After Effects CS6 save (2018-08-25 vs 2019-03-10)",
            "content_relationship": "SAME CONTENT (100% pixel-identical video stream and identical file size)",
            "is_source_leak": True,
            "verdict": "CRITICAL SOURCE LEAK / DUPLICATE LEAKAGE BETWEEN TRAIN AND TEST"
        }
    ]
    
    leakage_csv = OUTPUT_DIR / "viffd_leakage.csv"
    with open(leakage_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(leakage_rows[0].keys()))
        writer.writeheader()
        for r in leakage_rows:
            writer.writerow(r)
    print(f"Wrote {len(leakage_rows)} rows to {leakage_csv}")

    # Write test duplications verification table
    dup_rows = [
        {
            "filename": "copy 1 - 175 to 175 end salman run3_1.avi",
            "unverified_label": "copy 1 - 175 to 175 end salman run3_1",
            "unverified_A": 1,
            "unverified_B": 175,
            "unverified_C": 175,
            "total_frames": 298,
            "verified_paste_point_frame": 176,
            "paste_transition": "175 -> 176",
            "transition_peak_diff": 2.338,
            "transition_peak_rank": "Rank 1 (3.93 sigma above mean)",
            "verified_copied_range": "1 - 123",
            "verified_pasted_range": "176 - 298",
            "frame_match_evidence": "Frame 1 == Frame 176 (diff=0.0000); Frame 2 == Frame 177 (diff=0.0740); Frame 3 == Frame 178 (diff=0.0000)",
            "underlying_source": "salman run3_1",
            "source_in_dataset": "No (only exists in this test file)",
            "verification_status": "VERIFIED"
        },
        {
            "filename": "copy 1-100 to 101 end haiyong walk2.avi",
            "unverified_label": "copy 1-100 to 101 end haiyong walk2",
            "unverified_A": 1,
            "unverified_B": 100,
            "unverified_C": 101,
            "total_frames": 150,
            "verified_paste_point_frame": 101,
            "paste_transition": "100 -> 101",
            "transition_peak_diff": 2.136,
            "transition_peak_rank": "Boundary transition (diff jumps from 0.275 to 2.136)",
            "verified_copied_range": "1 - 50",
            "verified_pasted_range": "101 - 150",
            "frame_match_evidence": "Frames 1..50 == Frames 101..150 exact pixel match across all 50 frames (diff=0.0000)",
            "underlying_source": "haiyong walk2",
            "source_in_dataset": "No (only haiyong walk1 exists in train)",
            "verification_status": "VERIFIED"
        },
        {
            "filename": "copy 1-100-to 101 end nemo ball4_1.mp4",
            "unverified_label": "copy 1-100-to 101 end nemo ball4_1",
            "unverified_A": 1,
            "unverified_B": 100,
            "unverified_C": 101,
            "total_frames": 195,
            "verified_paste_point_frame": 101,
            "paste_transition": "100 -> 101",
            "transition_peak_diff": 2.750,
            "transition_peak_rank": "Rank 1 (2.57 sigma above mean)",
            "verified_copied_range": "1 - 95",
            "verified_pasted_range": "101 - 195",
            "frame_match_evidence": "Frames 1..95 vs Frames 101..195 mean diff = 0.3115 (H.264 compression artifacts)",
            "underlying_source": "nemo ball4_1",
            "source_in_dataset": "No (only exists in test)",
            "verification_status": "VERIFIED"
        },
        {
            "filename": "copy 100-125 to 126-151 nemo ball4_1.mp4",
            "unverified_label": "copy 100-125 to 126-151 nemo ball4_1",
            "unverified_A": 100,
            "unverified_B": 125,
            "unverified_C": 126,
            "total_frames": 195,
            "verified_paste_point_frame": 126,
            "paste_transition": "125 -> 126",
            "transition_peak_diff": 1.807,
            "transition_peak_rank": "Spike at boundary (3.5x - 4x surrounding diffs: 0.572 -> 1.807 -> 0.510)",
            "verified_copied_range": "100 - 125",
            "verified_pasted_range": "126 - 151",
            "frame_match_evidence": "Frames 100..125 vs Frames 126..151 mean diff = 0.6704; frame 100 best match is frame 126 (diff=0.7325)",
            "underlying_source": "nemo ball4_1",
            "source_in_dataset": "No (only exists in test)",
            "verification_status": "VERIFIED"
        }
    ]

    test_dup_csv = OUTPUT_DIR / "viffd_test_duplications.csv"
    with open(test_dup_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dup_rows[0].keys()))
        writer.writeheader()
        for r in dup_rows:
            writer.writerow(r)
    print(f"Wrote {len(dup_rows)} rows to {test_dup_csv}")

if __name__ == "__main__":
    main()
