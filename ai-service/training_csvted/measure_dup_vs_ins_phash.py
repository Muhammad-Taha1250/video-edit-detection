import csv
import json
import random
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
INVENTORY_CSV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")

def compute_phash_64(gray: np.ndarray) -> int:
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    top = dct[:8, :8].flatten()
    mean = (top.sum() - top[0]) / 63.0
    bits = (top[1:] > mean)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val

def decode_video_phashes(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    phashes = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        phashes.append(compute_phash_64(gray))
    cap.release()
    return np.array(phashes, dtype=np.uint64)

# 1. Load inventory
with open(INVENTORY_CSV, "r", encoding="utf-8") as f:
    inventory = list(csv.DictReader(f))

# Group videos by class and scene
dup_by_scene = defaultdict(list)
ins_by_scene = defaultdict(list)

for r in inventory:
    sc = r["scene_id"]
    if r["label"] == "duplication":
        dup_by_scene[sc].append(r)
    elif r["label"] == "insertion":
        ins_by_scene[sc].append(r)

# Select 40 duplication videos across 40 scenes (20 EOP + 20 short)
random.seed(42)
selected_dups = []
# First pick all 20 EOP duplications (they are across 20 scenes)
eop_dups = [r for r in inventory if r["set"] == "EOP-Frame-Duplication"]
selected_dups.extend(eop_dups[:20])
used_scenes = {r["scene_id"] for r in selected_dups}

# Now pick 20 short duplications from different scenes
short_dups = [r for r in inventory if r["set"] == "Frame-Duplication" and r["scene_id"] not in used_scenes]
# Sample 20 from distinct scenes
scenes_seen = set()
for r in short_dups:
    if r["scene_id"] not in scenes_seen and len(scenes_seen) < 20:
        scenes_seen.add(r["scene_id"])
        selected_dups.append(r)

# Select all 20 EOP insertion videos (they are across 20 scenes)
selected_ins = [r for r in inventory if r["label"] == "insertion"]

print(f"Selected {len(selected_dups)} duplication videos across {len({r['scene_id'] for r in selected_dups})} scenes.")
print(f"Selected {len(selected_ins)} insertion videos across {len({r['scene_id'] for r in selected_ins})} scenes.")

def evaluate_video_blocks(vinfo: dict):
    rel_path = vinfo["path"]
    full_path = DATA_ROOT / rel_path
    s = int(vinfo["start"]) # 1-based
    e = int(vinfo["end"])   # 1-based
    L = e - s + 1
    
    phashes = decode_video_phashes(full_path)
    N = len(phashes)
    if N == 0:
        return None
    
    # 0-based indices for edit block: [s-1, e-1]
    b_start = s - 1
    b_end = e - 1
    
    # Outside mask for edit block: at least 16 frames outside the block
    # i.e. idx < b_start - 16 or idx > b_end + 16
    outside_indices = [i for i in range(N) if i < (b_start - 16) or i > (b_end + 16)]
    
    if not outside_indices:
        return None
        
    outside_phashes = phashes[outside_indices]
    
    # Compute min pHash distance for each block frame
    block_min_dists = []
    for f_idx in range(b_start, min(b_end + 1, N)):
        h = phashes[f_idx]
        # XOR with all outside phashes and count bits
        diffs = np.bitwise_xor(outside_phashes, h)
        # vectorize bit count using unpackbits or popcount
        dists = [int(v).bit_count() for v in diffs]
        block_min_dists.append(min(dists))
        
    block_match_ratio = np.mean([1 if d < 8 else 0 for d in block_min_dists]) if block_min_dists else 0.0

    # CONTROL BLOCK: unedited block of same length from clean frames (margin 32 from junctions)
    # Clean regions: [0, max(0, s - 33)] and [min(N, e + 33), N]
    clean_ranges = []
    if (s - 33) >= 0:
        clean_ranges.append((0, s - 33))
    if (e + 33) < N:
        clean_ranges.append((e + 33, N - 1))
        
    ctrl_min_dists = []
    ctrl_match_ratio = 0.0
    has_ctrl = False
    
    # Pick the largest clean range
    if clean_ranges:
        best_range = max(clean_ranges, key=lambda r: r[1] - r[0] + 1)
        c_len = best_range[1] - best_range[0] + 1
        ctrl_L = min(L, c_len)
        if ctrl_L >= 10:
            has_ctrl = True
            c_start = best_range[0]
            c_end = c_start + ctrl_L - 1
            
            # Outside of ctrl block: at least 16 frames outside [c_start, c_end]
            ctrl_outside = [i for i in range(N) if i < (c_start - 16) or i > (c_end + 16)]
            if ctrl_outside:
                ctrl_outside_phashes = phashes[ctrl_outside]
                for f_idx in range(c_start, c_end + 1):
                    h = phashes[f_idx]
                    diffs = np.bitwise_xor(ctrl_outside_phashes, h)
                    dists = [int(v).bit_count() for v in diffs]
                    ctrl_min_dists.append(min(dists))
                ctrl_match_ratio = np.mean([1 if d < 8 else 0 for d in ctrl_min_dists]) if ctrl_min_dists else 0.0

    return {
        "path": rel_path,
        "class": vinfo["label"],
        "set": vinfo["set"],
        "scene_id": vinfo["scene_id"],
        "block_len": L,
        "block_min_dists": block_min_dists,
        "block_median_dist": float(np.median(block_min_dists)) if block_min_dists else None,
        "block_match_ratio_lt8": float(block_match_ratio),
        "block_matched_ge80": bool(block_match_ratio >= 0.80),
        "has_ctrl": has_ctrl,
        "ctrl_len": len(ctrl_min_dists),
        "ctrl_min_dists": ctrl_min_dists,
        "ctrl_median_dist": float(np.median(ctrl_min_dists)) if ctrl_min_dists else None,
        "ctrl_match_ratio_lt8": float(ctrl_match_ratio),
        "ctrl_matched_ge80": bool(ctrl_match_ratio >= 0.80) if has_ctrl else False
    }

results_dup = []
for v in selected_dups:
    res = evaluate_video_blocks(v)
    if res:
        results_dup.append(res)

results_ins = []
for v in selected_ins:
    res = evaluate_video_blocks(v)
    if res:
        results_ins.append(res)

def compile_group_stats(results, label_name):
    all_dists = [d for r in results for d in r["block_min_dists"]]
    all_ctrl_dists = [d for r in results if r["has_ctrl"] for d in r["ctrl_min_dists"]]
    
    n_blocks = len(results)
    ge80_blocks = sum(1 for r in results if r["block_matched_ge80"])
    
    n_ctrl = sum(1 for r in results if r["has_ctrl"])
    ge80_ctrl = sum(1 for r in results if r["has_ctrl"] and r["ctrl_matched_ge80"])
    
    return {
        "name": label_name,
        "n_blocks": n_blocks,
        "dist_median": float(np.median(all_dists)),
        "dist_p10": float(np.percentile(all_dists, 10)),
        "dist_p90": float(np.percentile(all_dists, 90)),
        "fraction_blocks_ge80_pct_below_8bits": round(ge80_blocks / n_blocks, 4),
        "fraction_blocks_ge80_count": f"{ge80_blocks}/{n_blocks}",
        "control_stats": {
            "n_ctrl_blocks": n_ctrl,
            "ctrl_dist_median": float(np.median(all_ctrl_dists)) if all_ctrl_dists else None,
            "ctrl_dist_p10": float(np.percentile(all_ctrl_dists, 10)) if all_ctrl_dists else None,
            "ctrl_dist_p90": float(np.percentile(all_ctrl_dists, 90)) if all_ctrl_dists else None,
            "control_fp_rate_ge80": round(ge80_ctrl / n_ctrl, 4) if n_ctrl > 0 else 0.0,
            "control_fp_count": f"{ge80_ctrl}/{n_ctrl}"
        }
    }

dup_stats = compile_group_stats(results_dup, "Duplication")
ins_stats = compile_group_stats(results_ins, "EOP Insertion")

# Also break down duplication into Short vs EOP
dup_short = [r for r in results_dup if "EOP" not in r["set"]]
dup_eop = [r for r in results_dup if "EOP" in r["set"]]
dup_short_stats = compile_group_stats(dup_short, "Short Duplication")
dup_eop_stats = compile_group_stats(dup_eop, "EOP Duplication")

summary = {
    "duplication": dup_stats,
    "insertion": ins_stats,
    "duplication_short": dup_short_stats,
    "duplication_eop": dup_eop_stats
}

with open(OUT_DIR / "dup_vs_ins_phash_results.json", "w", encoding="utf-8") as f:
    json.dump({
        "summary": summary,
        "duplication_samples": results_dup,
        "insertion_samples": results_ins
    }, f, indent=2)

print("\n==================== DUPLICATION VS INSERTION PHASH MATCHING ====================")
print(f"{'Class / Group':<22} | {'Blocks':<7} | {'Median':<7} | {'10th Pct':<8} | {'90th Pct':<8} | {'Frac >=80% (<8b)':<18} | {'Control FP Rate':<16}")
print("-" * 105)
for s in [dup_stats, dup_short_stats, dup_eop_stats, ins_stats]:
    print(f"{s['name']:<22} | {s['n_blocks']:<7} | {s['dist_median']:<7.1f} | {s['dist_p10']:<8.1f} | {s['dist_p90']:<8.1f} | "
          f"{s['fraction_blocks_ge80_pct_below_8bits']*100:5.2f}% ({s['fraction_blocks_ge80_count']:<5}) | "
          f"{s['control_stats']['control_fp_rate_ge80']*100:5.2f}% ({s['control_stats']['control_fp_count']:<5})")
