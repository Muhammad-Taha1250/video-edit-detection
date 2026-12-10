import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

INVENTORY_CSV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")
DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")

with open(INVENTORY_CSV, "r", encoding="utf-8") as f:
    inventory = list(csv.DictReader(f))

print(f"Loaded {len(inventory)} videos from inventory.")

# 1. MD5 and Corrupted Files Check
print("\n--- Computing MD5 Hashes and Checking File Quality ---")
md5_to_files = defaultdict(list)
corrupted_files = []

for r in inventory:
    fpath = DATA_ROOT / r["path"]
    if not fpath.exists():
        corrupted_files.append((r["path"], "file not found"))
        continue
    if int(r["frame_count"]) <= 0:
        corrupted_files.append((r["path"], "0 frame count"))
        continue
        
    hasher = hashlib.md5()
    with open(fpath, "rb") as f:
        # read in 1MB chunks
        while chunk := f.read(1024 * 1024):
            hasher.update(chunk)
    file_md5 = hasher.hexdigest()
    md5_to_files[file_md5].append(r)

print(f"Total files checked: {len(inventory)}")
print(f"Corrupted / 0-frame files: {len(corrupted_files)}")
exact_duplicates = {h: flist for h, flist in md5_to_files.items() if len(flist) > 1}
print(f"Exact duplicate files (identical MD5): {len(exact_duplicates)} sets")
for h, flist in exact_duplicates.items():
    print(f"  MD5 {h}: {[f['path'] for f in flist]}")

# 2. Length and Duration Extremes
print("\n--- Length and Duration Distributions Per Class ---")
length_stats = {}
for cls in sorted({r["label"] for r in inventory}):
    cls_rows = [r for r in inventory if r["label"] == cls]
    frames = np.array([int(r["frame_count"]) for r in cls_rows])
    durs = np.array([float(r["duration"]) for r in cls_rows])
    
    length_stats[cls] = {
        "count": len(cls_rows),
        "frame_min": int(np.min(frames)),
        "frame_max": int(np.max(frames)),
        "frame_median": float(np.median(frames)),
        "frame_p1": float(np.percentile(frames, 1)),
        "frame_p99": float(np.percentile(frames, 99)),
        "duration_min": float(np.min(durs)),
        "duration_max": float(np.max(durs)),
        "duration_median": float(np.median(durs)),
        "duration_p1": float(np.percentile(durs, 1)),
        "duration_p99": float(np.percentile(durs, 99))
    }
    print(f"Class '{cls}' (N={len(cls_rows)}):")
    print(f"  Frames:   min={length_stats[cls]['frame_min']}, median={length_stats[cls]['frame_median']:.1f}, "
          f"max={length_stats[cls]['frame_max']} (p1={length_stats[cls]['frame_p1']:.1f}, p99={length_stats[cls]['frame_p99']:.1f})")
    print(f"  Duration: min={length_stats[cls]['duration_min']:.2f}s, median={length_stats[cls]['duration_median']:.2f}s, "
          f"max={length_stats[cls]['duration_max']:.2f}s")

# 3. Clean-Window Availability Analysis
print("\n--- Clean-Window Availability (Margin=32 frames, T=32, Stride=8) ---")
T = 32
STRIDE = 8
MARGIN = 32

clean_window_results = []
summary_by_class = defaultdict(lambda: {
    "total_videos": 0,
    "videos_with_at_least_1_window": 0,
    "total_clean_frames": 0,
    "total_video_frames": 0,
    "total_clean_windows": 0
})

for r in inventory:
    N = int(r["frame_count"])
    s = int(r["start"])
    e = int(r["end"])
    cls = r["label"]
    
    segments = []
    if cls == "deletion":
        # Junction is at frame s (between s-1 and s)
        # Margin: s - MARGIN .. s + MARGIN - 1
        # Seg 1: 1 .. s - MARGIN - 1
        # Seg 2: s + MARGIN .. N
        len_seg1 = max(0, s - MARGIN - 1)
        len_seg2 = max(0, N - (s + MARGIN) + 1)
        segments = [len_seg1, len_seg2]
    elif cls in ["duplication", "insertion"]:
        # Junction 1: s (between s-1 and s), Junction 2: e (between e and e+1)
        # Seg 1: 1 .. s - MARGIN - 1
        # Seg 2: e + MARGIN + 1 .. N
        len_seg1 = max(0, s - MARGIN - 1)
        len_seg2 = max(0, N - (e + MARGIN + 1) + 1)
        segments = [len_seg1, len_seg2]
        
    total_clean_frames = sum(segments)
    
    # Calculate windows per segment: floor((L - T) / STRIDE) + 1 if L >= T else 0
    windows_per_seg = [((L - T) // STRIDE + 1) if L >= T else 0 for L in segments]
    total_windows = sum(windows_per_seg)
    
    clean_window_results.append({
        "path": r["path"],
        "class": cls,
        "set": r["set"],
        "frame_count": N,
        "start": s,
        "end": e,
        "clean_segments_lengths": segments,
        "total_clean_frames": total_clean_frames,
        "clean_frame_pct": round(total_clean_frames / N * 100, 2) if N > 0 else 0.0,
        "windows_per_segment": windows_per_seg,
        "total_clean_windows": total_windows
    })
    
    summary_by_class[cls]["total_videos"] += 1
    if total_windows > 0:
        summary_by_class[cls]["videos_with_at_least_1_window"] += 1
    summary_by_class[cls]["total_clean_frames"] += total_clean_frames
    summary_by_class[cls]["total_video_frames"] += N
    summary_by_class[cls]["total_clean_windows"] += total_windows

print(f"{'Class':<15} | {'Videos':<7} | {'Vids w/ Win':<11} | {'Clean Frames':<12} | {'Total Frames':<12} | {'Clean %':<8} | {'Total Windows':<13}")
print("-" * 90)
for cls in sorted(summary_by_class.keys()):
    stats = summary_by_class[cls]
    clean_pct = stats["total_clean_frames"] / stats["total_video_frames"] * 100
    print(f"{cls:<15} | {stats['total_videos']:<7d} | {stats['videos_with_at_least_1_window']:<11d} | "
          f"{stats['total_clean_frames']:<12d} | {stats['total_video_frames']:<12d} | {clean_pct:<7.2f}% | "
          f"{stats['total_clean_windows']:<13d}")

# Overall total
tot_vids = sum(s["total_videos"] for s in summary_by_class.values())
tot_vids_win = sum(s["videos_with_at_least_1_window"] for s in summary_by_class.values())
tot_clean_f = sum(s["total_clean_frames"] for s in summary_by_class.values())
tot_f = sum(s["total_video_frames"] for s in summary_by_class.values())
tot_win = sum(s["total_clean_windows"] for s in summary_by_class.values())
print("-" * 90)
print(f"{'OVERALL':<15} | {tot_vids:<7d} | {tot_vids_win:<11d} | {tot_clean_f:<12d} | {tot_f:<12d} | {tot_clean_f/tot_f*100:<7.2f}% | {tot_win:<13d}")

# Save detailed per-video clean window inventory
with open(OUT_DIR / "clean_windows_inventory.csv", "w", newline="", encoding="utf-8") as f:
    fields = ["path", "class", "set", "frame_count", "start", "end", "total_clean_frames", "clean_frame_pct", "total_clean_windows"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for row in clean_window_results:
        writer.writerow({k: row[k] for k in fields})

# Save quality summary to json
quality_summary = {
    "corrupted_files_count": len(corrupted_files),
    "exact_duplicates_count": len(exact_duplicates),
    "exact_duplicates": {h: [f["path"] for f in flist] for h, flist in exact_duplicates.items()},
    "length_stats_by_class": length_stats,
    "clean_windows_summary_by_class": {
        cls: {
            "total_videos": s["total_videos"],
            "videos_with_at_least_1_window": s["videos_with_at_least_1_window"],
            "total_clean_frames": s["total_clean_frames"],
            "total_video_frames": s["total_video_frames"],
            "clean_frames_pct": round(s["total_clean_frames"] / s["total_video_frames"] * 100, 2),
            "total_clean_windows_T32_S8": s["total_clean_windows"]
        }
        for cls, s in summary_by_class.items()
    },
    "clean_windows_overall": {
        "total_videos": tot_vids,
        "videos_with_at_least_1_window": tot_vids_win,
        "total_clean_frames": tot_clean_f,
        "total_video_frames": tot_f,
        "clean_frames_pct": round(tot_clean_f / tot_f * 100, 2),
        "total_clean_windows_T32_S8": tot_win
    }
}

with open(OUT_DIR / "data_quality_and_clean_windows_summary.json", "w") as f:
    json.dump(quality_summary, f, indent=2)

print(f"\nSaved quality and clean windows summary to {OUT_DIR / 'data_quality_and_clean_windows_summary.json'}")
