import csv
import json
from pathlib import Path
from collections import defaultdict

INVENTORY_CSV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")

with open(INVENTORY_CSV, "r", encoding="utf-8") as f:
    inventory = list(csv.DictReader(f))

T = 32
STRIDE = 8
MARGIN = 32

results_per_video = []

# Aggregators by (set, class) and by class
by_set = defaultdict(lambda: {
    "videos": 0,
    "total_frames": 0,
    "clean_frames": 0,
    "clean_windows": 0,
    "edit_windows": 0,
    "total_possible_windows": 0
})

by_class = defaultdict(lambda: {
    "videos": 0,
    "total_frames": 0,
    "clean_frames": 0,
    "clean_windows": 0,
    "edit_windows": 0,
    "total_possible_windows": 0
})

for r in inventory:
    N = int(r["frame_count"])
    s = int(r["start"])
    e = int(r["end"])
    cls = r["label"]
    vset = r["set"]
    
    # 1. Total possible windows of length T=32, stride 8 in this video
    # Window k spans 1-based frames [k*8 + 1, k*8 + 32]
    # k goes from 0 up to floor((N - T) / STRIDE)
    num_total_windows = max(0, (N - T) // STRIDE + 1)
    
    # 2. Edit windows
    edit_win_count = 0
    for k in range(num_total_windows):
        w_start = k * STRIDE + 1
        w_end = k * STRIDE + T
        
        if cls == "deletion":
            # Overlaps if window contains the junction pair (between s-1 and s)
            # i.e. w_start <= s-1 and w_end >= s
            if w_start <= s - 1 and w_end >= s:
                edit_win_count += 1
        elif cls in ["duplication", "insertion"]:
            # Overlaps if window overlaps [s, e]
            if max(w_start, s) <= min(w_end, e):
                edit_win_count += 1
                
    # 3. Clean windows (outside edit with margin 32 on each side of every junction)
    clean_segments = []
    if cls == "deletion":
        len_seg1 = max(0, s - MARGIN - 1)
        len_seg2 = max(0, N - (s + MARGIN) + 1)
        clean_segments = [len_seg1, len_seg2]
    elif cls in ["duplication", "insertion"]:
        len_seg1 = max(0, s - MARGIN - 1)
        len_seg2 = max(0, N - (e + MARGIN + 1) + 1)
        clean_segments = [len_seg1, len_seg2]
        
    clean_frames = sum(clean_segments)
    clean_win_count = sum([((L - T) // STRIDE + 1) if L >= T else 0 for L in clean_segments])
    
    results_per_video.append({
        "path": r["path"],
        "set": vset,
        "class": cls,
        "frame_count": N,
        "start": s,
        "end": e,
        "total_windows": num_total_windows,
        "edit_windows": edit_win_count,
        "clean_windows": clean_win_count,
        "clean_frames": clean_frames
    })
    
    for agg in [by_set[vset], by_class[cls]]:
        agg["videos"] += 1
        agg["total_frames"] += N
        agg["clean_frames"] += clean_frames
        agg["clean_windows"] += clean_win_count
        agg["edit_windows"] += edit_win_count
        agg["total_possible_windows"] += num_total_windows

print("==================== EDIT & CLEAN WINDOWS PER SET ====================")
header = f"{'Set':<24} | {'Class':<12} | {'Vids':<5} | {'Edit Windows':<13} | {'Clean Windows (Mined)':<22} | {'Total Windows':<13}"
print(header)
print("-" * len(header))
for s_name in sorted(by_set.keys()):
    st = by_set[s_name]
    # find class
    s_cls = [r["class"] for r in results_per_video if r["set"] == s_name][0]
    print(f"{s_name:<24} | {s_cls:<12} | {st['videos']:<5d} | {st['edit_windows']:<13d} | {st['clean_windows']:<22d} | {st['total_possible_windows']:<13d}")

print("\n==================== EDIT & CLEAN WINDOWS PER CLASS ====================")
header2 = f"{'Class':<14} | {'Vids':<5} | {'Edit Windows':<13} | {'Clean Windows (Mined)':<22} | {'Total Windows':<13}"
print(header2)
print("-" * len(header2))
for cls in sorted(by_class.keys()):
    ct = by_class[cls]
    print(f"{cls:<14} | {ct['videos']:<5d} | {ct['edit_windows']:<13d} | {ct['clean_windows']:<22d} | {ct['total_possible_windows']:<13d}")

# Overall total
tot_vids = sum(ct["videos"] for ct in by_class.values())
tot_edit_w = sum(ct["edit_windows"] for ct in by_class.values())
tot_clean_w = sum(ct["clean_windows"] for ct in by_class.values())
tot_all_w = sum(ct["total_possible_windows"] for ct in by_class.values())
print("-" * len(header2))
print(f"{'OVERALL':<14} | {tot_vids:<5d} | {tot_edit_w:<13d} | {tot_clean_w:<22d} | {tot_all_w:<13d}")

# Save detailed json
summary_data = {
    "by_set": {k: dict(v) for k, v in by_set.items()},
    "by_class": {k: dict(v) for k, v in by_class.items()},
    "overall": {
        "videos": tot_vids,
        "edit_windows": tot_edit_w,
        "clean_windows_mined": tot_clean_w,
        "total_possible_windows": tot_all_w
    }
}

with open(OUT_DIR / "edit_and_clean_windows_summary.json", "w") as f:
    json.dump(summary_data, f, indent=2)

print(f"\nSaved summary to {OUT_DIR / 'edit_and_clean_windows_summary.json'}")
