import os
import hashlib
from pathlib import Path
import cv2
import numpy as np
import json
import csv

DATASET_ROOT = Path("/Users/tahasmacbook/fyp_data/external/viffd")
TRAIN_DIR = DATASET_ROOT / "Training Data"
TEST_DIR = DATASET_ROOT / "Testing Data"

def md5(p):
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

def load_video(p):
    cap = cv2.VideoCapture(str(p))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rep_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    frames_100_gray = []
    actual_count = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        actual_count += 1
        if len(frames_100_gray) < 100:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            frames_100_gray.append(resized)
    cap.release()
    return {
        "path": str(p),
        "filename": p.name,
        "filesize": p.stat().st_size,
        "md5": md5(p),
        "width": w,
        "height": h,
        "fps": fps,
        "reported_count": rep_count,
        "actual_count": actual_count,
        "frames_100": frames_100_gray
    }

print("Loading all files...")
all_files = []
for split, sdir in [("train", TRAIN_DIR), ("test", TEST_DIR)]:
    for p in sorted(sdir.iterdir()):
        if p.is_file() and not p.name.startswith('.'):
            info = load_video(p)
            info["split"] = split
            info["source_id"] = derive_source_id(p.name)
            all_files.append(info)

print(f"Loaded {len(all_files)} files total.")

# Group by derived source_id
groups = {}
for f in all_files:
    groups.setdefault(f["source_id"], []).append(f)

# Save full results
report_lines = []
report_lines.append("# VIFFD Dataset Verification & Duplicate Analysis\n")
report_lines.append(f"Total files: {len(all_files)} (Training: {len([f for f in all_files if f['split'] == 'train'])}, Testing: {len([f for f in all_files if f['split'] == 'test'])})\n")

print("\n--- GROUPS WITH MULTIPLE FILES ---")
multi_groups = {k: v for k, v in groups.items() if len(v) > 1}
print(f"Number of multi-file groups: {len(multi_groups)}")

pair_results = []

for sid, items in sorted(multi_groups.items()):
    print(f"\nGroup: '{sid}' ({len(items)} files):")
    for it in items:
        print(f"  [{it['split']}] {it['filename']} | {it['actual_count']} frames | {it['width']}x{it['height']} | {it['fps']} fps | {it['filesize']} bytes | {it['md5']}")
        
    # Compare all pairs in group
    for i in range(len(items)):
        for j in range(i+1, len(items)):
            f1 = items[i]
            f2 = items[j]
            fc_match = (f1['actual_count'] == f2['actual_count'])
            fps_match = np.isclose(f1['fps'], f2['fps'], atol=0.05)
            res_match = (f1['width'] == f2['width'] and f1['height'] == f2['height'])
            
            n_cmp = min(len(f1['frames_100']), len(f2['frames_100']))
            diffs = [np.mean(np.abs(f1['frames_100'][k].astype(float) - f2['frames_100'][k].astype(float))) for k in range(n_cmp)]
            mean_diff = np.mean(diffs) if diffs else 0.0
            
            # Same video verdict:
            # If mean_diff is very small (< 2.0 or 0.0) and resolution/fps match
            is_same_content = mean_diff < 15.0 and res_match and fps_match
            is_identical_binary = (f1['md5'] == f2['md5'])
            is_pixel_identical = (mean_diff == 0.0 and fc_match)
            
            res_dict = {
                "source_id": sid,
                "file1": f1['filename'],
                "split1": f1['split'],
                "file2": f2['filename'],
                "split2": f2['split'],
                "file1_frames": int(f1['actual_count']),
                "file2_frames": int(f2['actual_count']),
                "frame_count_match": bool(fc_match),
                "fps_match": bool(fps_match),
                "fps1": float(f1['fps']),
                "fps2": float(f2['fps']),
                "res_match": bool(res_match),
                "res1": f"{f1['width']}x{f1['height']}",
                "res2": f"{f2['width']}x{f2['height']}",
                "mean_diff_100": float(mean_diff),
                "is_identical_binary": bool(is_identical_binary),
                "is_pixel_identical": bool(is_pixel_identical),
                "is_same_video": bool(is_same_content)
            }
            pair_results.append(res_dict)
            print(f"  Comparison '{f1['filename']}' vs '{f2['filename']}':")
            print(f"    Frames match: {fc_match} ({f1['actual_count']} vs {f2['actual_count']})")
            print(f"    FPS match: {fps_match} ({f1['fps']} vs {f2['fps']})")
            print(f"    Res match: {res_match} ({f1['width']}x{f1['height']} vs {f2['width']}x{f2['height']})")
            print(f"    Mean diff (first {n_cmp} frames @ 160x90): {mean_diff:.4f}")
            print(f"    Binary match (MD5): {is_identical_binary}")
            print(f"    Verdict: {'SAME VIDEO (IDENTICAL RAW FRAMES)' if is_pixel_identical else ('SAME VIDEO (RE-ENCODED / DIFFERENT CONTAINER)' if is_same_content else 'DIFFERENT')}")

with open("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_viffd/duplicate_pairs.json", "w") as f:
    json.dump(pair_results, f, indent=2)

with open("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_viffd/duplicate_pairs.csv", "w", newline="") as f:
    fieldnames = [
        "source_id", "split1", "file1", "split2", "file2",
        "file1_frames", "file2_frames", "frame_count_match",
        "fps_match", "fps1", "fps2", "res_match", "res1", "res2",
        "mean_diff_100", "is_identical_binary", "is_pixel_identical", "is_same_video"
    ]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in pair_results:
        writer.writerow(row)

print(f"\nWrote {len(pair_results)} pair comparisons to duplicate_pairs.json and duplicate_pairs.csv successfully.")
