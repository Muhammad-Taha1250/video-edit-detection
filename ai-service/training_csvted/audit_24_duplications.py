import csv
import json
from pathlib import Path
import cv2
import numpy as np

CSV_INV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")
DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")

# 1. Identify the 24 mismatched rows
with open(OUT_DIR / "mismatches.csv", "r", encoding="utf-8") as f:
    mismatched_rows = [r for r in csv.DictReader(f) if r.get("set") == "Frame-Duplication"]

print(f"Auditing {len(mismatched_rows)} Duplication videos with range mismatches...")

audit_results = []

for idx, r in enumerate(mismatched_rows):
    vname = r["video_name"]
    # find file on disk
    cands = list((DATA_ROOT / "Frame-Duplication").glob(f"{vname}.*"))
    if not cands:
        # try without spaces or with extensions
        cands = list((DATA_ROOT / "Frame-Duplication").glob(f"{vname}*"))
    vpath = cands[0]
    
    s_stated = int(r["start"])
    e_stated = int(r["end"])
    count_stated = int(r["stated_frames_in_csv"])
    len_from_range = e_stated - s_stated + 1
    
    cap = cv2.VideoCapture(str(vpath))
    frames = []
    while True:
        ret, f = cap.read()
        if not ret: break
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90))
        frames.append(small.astype(np.float32))
    cap.release()
    frames = np.array(frames)
    N = len(frames)
    
    # Check pairwise frame difference between candidate duplicated frames and earlier frames
    # Let's test two main hypotheses for the paste block:
    # Hypothesis 1: block is [s_stated, e_stated], length = len_from_range
    # Hypothesis 2: block starts at s_stated, length = count_stated => [s_stated, s_stated + count_stated - 1]
    # Hypothesis 3: block ends at e_stated, length = count_stated => [e_stated - count_stated + 1, e_stated]
    
    def test_block_match(b_start, b_end):
        # 1-based start and end
        if b_start < 1 or b_end > N or b_end <= b_start:
            return 999.0, None, None
        b_len = b_end - b_start + 1
        block = frames[b_start-1 : b_end]
        
        best_diff = 999.0
        best_src = None
        for src_i in range(0, N - b_len + 1):
            if abs(src_i - (b_start - 1)) < b_len // 2:
                continue
            cand_b = frames[src_i : src_i + b_len]
            d = float(np.mean(np.abs(block - cand_b)))
            if d < best_diff:
                best_diff = d
                best_src = src_i + 1 # 1-based
        return best_diff, best_src, b_len

    diff1, src1, len1 = test_block_match(s_stated, e_stated)
    diff2, src2, len2 = test_block_match(s_stated, s_stated + count_stated - 1)
    diff3, src3, len3 = test_block_match(e_stated - count_stated + 1, e_stated)
    
    # Also check fine-grained per-frame match:
    # For each frame t around s_stated..e_stated, find min diff to other frames
    # to see exact boundaries where diff is ~1.0 vs jumps up
    frame_matches = []
    for t in range(max(1, s_stated - 5), min(N, max(e_stated, s_stated + count_stated) + 5)):
        cur_f = frames[t - 1]
        best_f_diff = 999.0
        best_match_t = None
        for other_t in range(1, N + 1):
            if abs(other_t - t) < min(len_from_range, count_stated) // 2:
                continue
            d = float(np.mean(np.abs(cur_f - frames[other_t - 1])))
            if d < best_f_diff:
                best_f_diff = d
                best_match_t = other_t
        frame_matches.append((t, best_f_diff, best_match_t))
        
    # Frames that are duplicates will have best_f_diff < 3.0 (usually ~1.0)
    dup_frames = [t for t, d, mt in frame_matches if d < 3.0]
    if dup_frames:
        detected_start = min(dup_frames)
        detected_end = max(dup_frames)
        detected_len = detected_end - detected_start + 1
    else:
        detected_start = None
        detected_end = None
        detected_len = None
        
    # Determine which is right:
    # If diff1 is very low and detected_len == len_from_range:
    # "start_and_end_correct_count_wrong"
    # If detected_len == count_stated:
    # "start_and_count_correct_end_wrong"
    verdict = ""
    if detected_len == len_from_range:
        verdict = "start_and_end_correct_count_wrong"
        which_is_right = f"Range [{s_stated}..{e_stated}] is right (length={len_from_range}); stated count {count_stated} is wrong."
    elif detected_len == count_stated:
        verdict = "start_and_count_correct_end_wrong"
        which_is_right = f"Start {s_stated} and count {count_stated} are right; stated end {e_stated} is wrong (should be {s_stated+count_stated-1})."
    elif diff1 <= diff2 and diff1 <= diff3:
        verdict = "start_and_end_correct_count_wrong"
        which_is_right = f"Range [{s_stated}..{e_stated}] is right (length={len_from_range}, mean diff={diff1:.2f}); count {count_stated} is wrong."
    elif diff2 < diff1:
        verdict = "start_and_count_correct_end_wrong"
        which_is_right = f"Start {s_stated} and count {count_stated} are right (mean diff={diff2:.2f}); end {e_stated} is wrong."
    else:
        verdict = "range_approximate"
        which_is_right = f"Approximate match; detected [{detected_start}..{detected_end}]."
        
    audit_results.append({
        "video_name": vname,
        "path": vpath.name,
        "start_stated": s_stated,
        "end_stated": e_stated,
        "count_stated": count_stated,
        "calc_len_from_range": len_from_range,
        "detected_start": detected_start,
        "detected_end": detected_end,
        "detected_len": detected_len,
        "hyp1_range_diff": round(diff1, 4),
        "hyp2_count_diff": round(diff2, 4),
        "verdict": verdict,
        "explanation": which_is_right
    })
    
    print(f"[{idx+1:02d}/24] {vname[:35]}: Stated=[{s_stated}..{e_stated}] (len={len_from_range}), Count={count_stated} => {verdict}")

with open(OUT_DIR / "duplication_24_audit_results.json", "w") as f:
    json.dump(audit_results, f, indent=2)

print(f"\nSaved 24 duplication audit results to {OUT_DIR / 'duplication_24_audit_results.json'}")
