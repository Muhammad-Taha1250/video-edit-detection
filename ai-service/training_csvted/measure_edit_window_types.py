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

# Window classification for edit windows:
# - junction_window: contains entry junction (s-1, s) or exit junction (e, e+1)
# - interior_window: lies fully inside the edited block [s, e] (w_start >= s and w_end <= e)

stats = {
    "by_set": defaultdict(lambda: {
        "videos": 0,
        "total_edit_windows": 0,
        "junction_windows": 0,
        "entry_only": 0,
        "exit_only": 0,
        "both_junctions": 0,
        "interior_windows": 0
    }),
    "by_class": defaultdict(lambda: {
        "videos": 0,
        "total_edit_windows": 0,
        "junction_windows": 0,
        "entry_only": 0,
        "exit_only": 0,
        "both_junctions": 0,
        "interior_windows": 0
    }),
    "short_vs_eop": defaultdict(lambda: {
        "videos": 0,
        "total_edit_windows": 0,
        "junction_windows": 0,
        "entry_only": 0,
        "exit_only": 0,
        "both_junctions": 0,
        "interior_windows": 0
    }),
    "per_video": []
}

for r in inventory:
    N = int(r["frame_count"])
    s = int(r["start"])
    e = int(r["end"])
    cls = r["label"]
    vset = r["set"]
    is_eop = "EOP" in vset
    split_key = f"{cls}_eop" if is_eop else f"{cls}_short"

    num_windows = max(0, (N - T) // STRIDE + 1)
    
    vid_edit_wins = 0
    vid_junc_wins = 0
    vid_int_wins = 0
    vid_entry_only = 0
    vid_exit_only = 0
    vid_both_junc = 0

    for k in range(num_windows):
        w_start = k * STRIDE + 1
        w_end = k * STRIDE + T

        if cls == "deletion":
            # Deletion: deleted frames are missing from video.
            # Edit window overlaps if it contains the junction pair (between s-1 and s)
            # There are NO interior frames on disk for deletion.
            has_junction = (w_start <= s - 1 and w_end >= s)
            if has_junction:
                vid_edit_wins += 1
                vid_junc_wins += 1
                vid_both_junc += 1 # single lone junction
        elif cls in ["duplication", "insertion"]:
            # Edit window overlaps if max(w_start, s) <= min(w_end, e)
            overlaps = max(w_start, s) <= min(w_end, e)
            if overlaps:
                vid_edit_wins += 1
                
                # Check entry junction: pair between s-1 and s (if s > 1), or w_start <= s <= w_end if s=1
                has_entry = (w_start <= s - 1 and w_end >= s) if s > 1 else (w_start <= 1 and w_end >= 1)
                
                # Check exit junction: pair between e and e+1 (if e < N), or w_start <= e <= w_end if e=N
                has_exit = (w_start <= e and w_end >= e + 1) if e < N else (w_start <= N and w_end >= N)
                
                if has_entry and has_exit:
                    vid_junc_wins += 1
                    vid_both_junc += 1
                elif has_entry:
                    vid_junc_wins += 1
                    vid_entry_only += 1
                elif has_exit:
                    vid_junc_wins += 1
                    vid_exit_only += 1
                else:
                    # Fully inside the edited block [s, e]
                    assert w_start >= s and w_end <= e, f"Logic check: {w_start}, {w_end}, s={s}, e={e}"
                    vid_int_wins += 1

    # Record aggregations
    for group_dict in [stats["by_set"][vset], stats["by_class"][cls], stats["short_vs_eop"][split_key]]:
        group_dict["videos"] += 1
        group_dict["total_edit_windows"] += vid_edit_wins
        group_dict["junction_windows"] += vid_junc_wins
        group_dict["entry_only"] += vid_entry_only
        group_dict["exit_only"] += vid_exit_only
        group_dict["both_junctions"] += vid_both_junc
        group_dict["interior_windows"] += vid_int_wins

    stats["per_video"].append({
        "path": r["path"],
        "set": vset,
        "class": cls,
        "is_eop": is_eop,
        "edit_windows": vid_edit_wins,
        "junction_windows": vid_junc_wins,
        "interior_windows": vid_int_wins,
        "entry_only": vid_entry_only,
        "exit_only": vid_exit_only,
        "both_junctions": vid_both_junc
    })

with open(OUT_DIR / "edit_window_types_summary.json", "w", encoding="utf-8") as f:
    json.dump({
        "by_set": {k: dict(v) for k, v in stats["by_set"].items()},
        "by_class": {k: dict(v) for k, v in stats["by_class"].items()},
        "short_vs_eop": {k: dict(v) for k, v in stats["short_vs_eop"].items()}
    }, f, indent=2)

print("\n==================== EDIT WINDOW LABELS: SHORT VS EOP ====================")
print(f"{'Split / Class':<28} | {'Videos':<6} | {'Total Edit':<10} | {'Junction Wins':<13} | {'Entry Only':<10} | {'Exit Only':<10} | {'Both Junc':<10} | {'Interior Wins':<13}")
print("-" * 115)
for k in sorted(stats["short_vs_eop"].keys()):
    d = stats["short_vs_eop"][k]
    print(f"{k:<28} | {d['videos']:<6} | {d['total_edit_windows']:<10} | {d['junction_windows']:<13} | {d['entry_only']:<10} | {d['exit_only']:<10} | {d['both_junctions']:<10} | {d['interior_windows']:<13}")

print("\n==================== BY CLASS TOTALS ====================")
print(f"{'Class':<15} | {'Videos':<6} | {'Total Edit':<10} | {'Junction Wins':<13} | {'Interior Wins':<13}")
print("-" * 65)
for k in sorted(stats["by_class"].keys()):
    d = stats["by_class"][k]
    print(f"{k:<15} | {d['videos']:<6} | {d['total_edit_windows']:<10} | {d['junction_windows']:<13} | {d['interior_windows']:<13}")
