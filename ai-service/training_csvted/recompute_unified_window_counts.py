import csv
import json
from pathlib import Path
from collections import defaultdict, Counter

OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")

with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
    inventory = list(csv.DictReader(f))

with open(OUT_DIR / "scene_fold_assignments.json", "r", encoding="utf-8") as f:
    fold_assignments = json.load(f)
scene_to_fold = fold_assignments["scene_to_fold_csvted"]

T = 32
STRIDE = 8
MARGIN = 32

def get_base_scene(raw):
    import re
    norm = re.sub(r'\s+', ' ', raw.strip())
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    if m:
        return norm[:m.start()].strip()
    return norm

# Unified Rule: For ALL edits (short & EOP), ONLY junction windows receive the edit label.
# Interior windows are marked 'ignore'.

unified_manifest = []
plain_manifest = []

unified_stats_by_fold = defaultdict(lambda: Counter())
plain_stats_by_fold = defaultdict(lambda: Counter())

# Sub-type junction stats
junction_detail = defaultdict(lambda: {
    "videos": 0,
    "total_edit_windows": 0,
    "single_or_lone_junction": 0,
    "entry_only": 0,
    "exit_only": 0,
    "both_entry_exit": 0,
    "interior_windows": 0
})

for r in inventory:
    rel_path = r["path"]
    cls = r["label"]
    vset = r["set"]
    is_eop = "EOP" in vset
    split_key = f"{cls}_eop" if is_eop else f"{cls}_short"
    sc = get_base_scene(r["scene_id"])
    fold = scene_to_fold[sc]
    N = int(r["frame_count"])
    s = int(r["start"])
    e = int(r["end"])
    
    num_windows = max(0, (N - T) // STRIDE + 1)
    
    # Clean intervals (margin 32)
    clean_intervals = []
    if cls == "deletion":
        if (s - MARGIN - 1) >= 1: clean_intervals.append((1, s - MARGIN - 1))
        if (s + MARGIN) <= N: clean_intervals.append((s + MARGIN, N))
    else:
        if (s - MARGIN - 1) >= 1: clean_intervals.append((1, s - MARGIN - 1))
        if (e + MARGIN + 1) <= N: clean_intervals.append((e + MARGIN + 1, N))

    junction_detail[split_key]["videos"] += 1
    
    for k in range(num_windows):
        w_s = k * STRIDE + 1
        w_e = k * STRIDE + T
        
        is_clean = any(c_start <= w_s and w_e <= c_end for (c_start, c_end) in clean_intervals)
        
        if cls == "deletion":
            is_edit = (w_s <= s - 1 and w_e >= s)
            is_junc = is_edit
            is_int = False
            has_entry = False
            has_exit = False
            has_both = False
            is_lone = is_edit
        else:
            is_edit = max(w_s, s) <= min(w_e, e)
            has_entry = (w_s <= s - 1 and w_e >= s) if s > 1 else (w_s <= 1 and w_e >= 1)
            has_exit = (w_s <= e and w_e >= e + 1) if e < N else (w_s <= N and w_e >= N)
            has_both = has_entry and has_exit
            is_lone = False
            is_junc = has_entry or has_exit
            is_int = is_edit and not is_junc
            
        if is_edit:
            junction_detail[split_key]["total_edit_windows"] += 1
            if is_lone: junction_detail[split_key]["single_or_lone_junction"] += 1
            elif has_both: junction_detail[split_key]["both_entry_exit"] += 1
            elif has_entry: junction_detail[split_key]["entry_only"] += 1
            elif has_exit: junction_detail[split_key]["exit_only"] += 1
            elif is_int: junction_detail[split_key]["interior_windows"] += 1
            
        win_info = {
            "path": rel_path,
            "scene": sc,
            "fold": fold,
            "class": cls,
            "window_idx": k,
            "start_frame": w_s,
            "end_frame": w_e,
            "is_eop": is_eop
        }
        
        # 1. Unified Junction-Only Scheme (applied uniformly to short and EOP)
        if is_clean:
            u_label = "original"
            u_ignore = 0
            u_type = "clean"
        elif is_edit:
            if is_junc:
                u_label = cls
                u_ignore = 0
                u_type = "junction"
            else:
                u_label = "ignore"
                u_ignore = 1
                u_type = "interior_ignored"
        else:
            u_label = "buffer_ignore"
            u_ignore = 1
            u_type = "margin_buffer"
            
        w_u = dict(win_info)
        w_u["label"] = u_label
        w_u["is_ignore"] = u_ignore
        w_u["window_type"] = u_type
        unified_manifest.append(w_u)
        unified_stats_by_fold[fold][u_label] += 1
        
        # 2. Plain Overlap Scheme
        if is_clean:
            p_label = "original"
            p_ignore = 0
            p_type = "clean"
        elif is_edit:
            p_label = cls
            p_ignore = 0
            p_type = "edit_overlap"
        else:
            p_label = "buffer_ignore"
            p_ignore = 1
            p_type = "margin_buffer"
            
        w_p = dict(win_info)
        w_p["label"] = p_label
        w_p["is_ignore"] = p_ignore
        w_p["window_type"] = p_type
        plain_manifest.append(w_p)
        plain_stats_by_fold[fold][p_label] += 1

with open(OUT_DIR / "real_windows_junction_only_unified.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["path", "scene", "fold", "class", "window_idx", "start_frame", "end_frame", "is_eop", "label", "is_ignore", "window_type"])
    writer.writeheader()
    writer.writerows(unified_manifest)

with open(OUT_DIR / "real_windows_plain_overlap.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["path", "scene", "fold", "class", "window_idx", "start_frame", "end_frame", "is_eop", "label", "is_ignore", "window_type"])
    writer.writeheader()
    writer.writerows(plain_manifest)

print("\n==================== CORRECTED JUNCTION & INTERIOR BREAKDOWN ====================")
print(f"{'Split / Class':<24} | {'Videos':<6} | {'Total Edit':<10} | {'Single Junc':<11} | {'Entry Only':<10} | {'Exit Only':<10} | {'Both Junc':<10} | {'Interior (Ignore)':<17}")
print("-" * 115)
for k in sorted(junction_detail.keys()):
    d = junction_detail[k]
    print(f"{k:<24} | {d['videos']:<6} | {d['total_edit_windows']:<10} | {d['single_or_lone_junction']:<11} | {d['entry_only']:<10} | {d['exit_only']:<10} | {d['both_entry_exit']:<10} | {d['interior_windows']:<17}")

print("\n==================== UNIFIED JUNCTION-ONLY RULE PER FOLD ====================")
print("Rule: Only junction windows labeled edit class; ALL interior windows (short & EOP) marked 'ignore'")
print(f"{'Fold':<8} | {'Original':<10} | {'Deletion':<10} | {'Duplication':<12} | {'Insertion':<10} | {'Interior Ignore':<17} | {'Buffer Ignore':<14}")
print("-" * 95)
tot_u = Counter()
for f_num in range(1, 6):
    st = unified_stats_by_fold[f_num]
    tot_u.update(st)
    print(f"Fold {f_num:<3} | {st['original']:<10} | {st['deletion']:<10} | {st['duplication']:<12} | {st['insertion']:<10} | {st['ignore']:<17} | {st['buffer_ignore']:<14}")
print("-" * 95)
print(f"{'Total':<8} | {tot_u['original']:<10} | {tot_u['deletion']:<10} | {tot_u['duplication']:<12} | {tot_u['insertion']:<10} | {tot_u['ignore']:<17} | {tot_u['buffer_ignore']:<14}")

out_summary = {
    "junction_detail": {k: dict(v) for k, v in junction_detail.items()},
    "unified_stats_by_fold": {f_num: dict(st) for f_num, st in unified_stats_by_fold.items()},
    "plain_stats_by_fold": {f_num: dict(st) for f_num, st in plain_stats_by_fold.items()},
    "unified_total": dict(tot_u)
}
with open(OUT_DIR / "unified_window_counts_summary.json", "w", encoding="utf-8") as f:
    json.dump(out_summary, f, indent=2)
