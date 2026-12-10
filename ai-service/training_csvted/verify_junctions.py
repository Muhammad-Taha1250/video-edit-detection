import csv
import json
from pathlib import Path
import cv2
import numpy as np

INVENTORY_CSV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")
DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")

with open(INVENTORY_CSV, "r", encoding="utf-8") as f:
    inventory = list(csv.DictReader(f))

# Group by set
by_set = {}
for r in inventory:
    by_set.setdefault(r["set"], []).append(r)

# Select 25 representative videos across all 5 sets
sample_videos = []
# 7 from Frame-Deletion
sample_videos.extend(by_set["Frame-Deletion"][:7])
# 3 from EOP-Frame-Deletion
sample_videos.extend(by_set["EOP-Frame-Deletion"][:3])
# 7 from Frame-Duplication
sample_videos.extend(by_set["Frame-Duplication"][:7])
# 3 from EOP-Frame-Duplication
sample_videos.extend(by_set["EOP-Frame-Duplication"][:3])
# 5 from EOP-Frame-Insertion
sample_videos.extend(by_set["EOP-Frame-Insertion"][:5])

print(f"Selected {len(sample_videos)} videos for junction and boundary verification.")

results = []

for idx, v in enumerate(sample_videos):
    rel_path = v["path"]
    full_path = DATA_ROOT / rel_path
    vset = v["set"]
    label = v["label"]
    s = int(v["start"])
    e = int(v["end"])
    
    cap = cv2.VideoCapture(str(full_path))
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
    
    # Consecutive frame differences: d[k] is diff between index k and k+1 (1-based k+1 -> k+2)
    # So d[k] corresponds to junction between frame (k+1) and (k+2).
    # If junction is between frame s-1 and s:
    # (k+1) = s-1 => k = s-2.
    diffs = [float(np.mean(np.abs(frames[k+1] - frames[k]))) for k in range(N - 1)]
    mean_d = float(np.mean(diffs)) if diffs else 0.0
    std_d = float(np.std(diffs)) if diffs else 1.0
    
    def get_rank_and_stats(junction_k):
        # junction_k is index in diffs array (between frame index junction_k and junction_k+1)
        if junction_k < 0 or junction_k >= len(diffs):
            return None, None, None
        val = diffs[junction_k]
        # rank 1 = largest difference
        rank = sum(1 for d in diffs if d > val) + 1
        z = (val - mean_d) / (std_d + 1e-6)
        return rank, val, z
    
    res_entry = {
        "path": rel_path,
        "set": vset,
        "label": label,
        "start": s,
        "end": e,
        "total_frames": N,
        "mean_diff": round(mean_d, 4),
        "std_diff": round(std_d, 4)
    }
    
    if label == "deletion":
        # Junction is expected between frame (s-1) and frame s (1-based) => diffs[s-2]
        # Let's test 1-based hypothesis: junction at s-2 (between s-1 and s)
        # Also test 0-based hypothesis: junction at s-1 (between s and s+1)
        # Also test s-3 (between s-2 and s-1)
        rank_1based, val_1based, z_1based = get_rank_and_stats(s - 2)
        rank_0based, val_0based, z_0based = get_rank_and_stats(s - 1)
        rank_prior, val_prior, z_prior = get_rank_and_stats(s - 3)
        
        # Check peak within window [s-4 .. s]
        local_diffs = []
        for offset in range(-3, 3):
            k = s - 2 + offset
            if 0 <= k < len(diffs):
                local_diffs.append((diffs[k], k - (s - 2), k + 1, k + 2)) # val, offset, frame A, frame B
        local_diffs.sort(reverse=True)
        best_local = local_diffs[0] if local_diffs else (0, 0, 0, 0)
        
        peak_detected = (rank_1based is not None and rank_1based <= 5)
        
        res_entry.update({
            "junction_expected": f"frame {s-1} -> {s} (1-based)",
            "diff_at_junction_1based": round(val_1based, 4) if val_1based is not None else None,
            "rank_at_junction_1based": rank_1based,
            "z_at_junction_1based": round(z_1based, 2) if z_1based is not None else None,
            "diff_at_junction_0based": round(val_0based, 4) if val_0based is not None else None,
            "rank_at_junction_0based": rank_0based,
            "z_at_junction_0based": round(z_0based, 2) if z_0based is not None else None,
            "highest_diff_in_window": {
                "diff": round(best_local[0], 4),
                "offset_from_1based": best_local[1],
                "between_frames": f"{best_local[2]} -> {best_local[3]}"
            },
            "peak_visible": peak_detected,
            "verified": (rank_1based is not None and rank_1based <= 10)
        })
        
    elif label == "duplication":
        # Two junctions:
        # Junction 1: paste start at s (between s-1 and s => diffs[s-2])
        # Junction 2: paste end at e (between e and e+1 => diffs[e-1])
        r1, v1, z1 = get_rank_and_stats(s - 2)
        r2, v2, z2 = get_rank_and_stats(e - 1)
        
        # Search for repeated block:
        # compare frames[s-1 .. e-1] with all possible start positions i
        dup_block = frames[s-1:e] # 0-indexed frames s-1 to e-1 (length = e - s + 1)
        block_len = len(dup_block)
        
        best_match_src = None
        best_match_diff = 1e9
        # search over all valid src positions outside the pasted block
        for src_i in range(0, N - block_len + 1):
            # src_i should not overlap completely with paste block [s-1 .. e-1]
            if abs(src_i - (s - 1)) < block_len // 2:
                continue
            cand_block = frames[src_i:src_i + block_len]
            dist = float(np.mean(np.abs(dup_block - cand_block)))
            if dist < best_match_diff:
                best_match_diff = dist
                best_match_src = src_i
                
        # src_i is 0-indexed, so 1-based frames are src_i+1 to src_i+block_len
        src_1based_start = best_match_src + 1 if best_match_src is not None else None
        src_1based_end = best_match_src + block_len if best_match_src is not None else None
        
        peak_visible = (r1 is not None and r1 <= 10) or (r2 is not None and r2 <= 10)
        
        res_entry.update({
            "junction1_expected": f"frame {s-1} -> {s} (1-based)",
            "rank_j1": r1,
            "diff_j1": round(v1, 4) if v1 is not None else None,
            "z_j1": round(z1, 2) if z1 is not None else None,
            "junction2_expected": f"frame {e} -> {e+1} (1-based)",
            "rank_j2": r2,
            "diff_j2": round(v2, 4) if v2 is not None else None,
            "z_j2": round(z2, 2) if z2 is not None else None,
            "detected_source_frames": f"{src_1based_start} .. {src_1based_end}" if src_1based_start else "not found",
            "source_match_mean_diff": round(best_match_diff, 4) if best_match_src is not None else None,
            "peak_visible": peak_visible,
            "verified": (best_match_diff is not None and best_match_diff < 5.0)
        })
        
    elif label == "insertion":
        # Junction 1: between s-1 and s (diffs[s-2])
        # Junction 2: between e and e+1 (diffs[e-1])
        r1, v1, z1 = get_rank_and_stats(s - 2)
        r2, v2, z2 = get_rank_and_stats(e - 1)
        peak_visible = (r1 is not None and r1 <= 10) or (r2 is not None and r2 <= 10)
        res_entry.update({
            "junction1_expected": f"frame {s-1} -> {s} (1-based)",
            "rank_j1": r1,
            "diff_j1": round(v1, 4) if v1 is not None else None,
            "z_j1": round(z1, 2) if z1 is not None else None,
            "junction2_expected": f"frame {e} -> {e+1} (1-based)",
            "rank_j2": r2,
            "diff_j2": round(v2, 4) if v2 is not None else None,
            "z_j2": round(z2, 2) if z2 is not None else None,
            "peak_visible": peak_visible,
            "verified": peak_visible
        })
        
    results.append(res_entry)
    print(f"[{idx+1:02d}/{len(sample_videos)}] {vset}/{Path(rel_path).name[:30]}: "
          f"Label={label}, s={s}, e={e}, PeakVisible={res_entry['peak_visible']}")

# Save detailed results
with open(OUT_DIR / "junction_verification_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nVerification completed. Saved to junction_verification_results.json")
