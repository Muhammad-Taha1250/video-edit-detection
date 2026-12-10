import os
import csv
import json
import re
from pathlib import Path
import cv2

CSV_DIR = Path("/Users/tahasmacbook/fyp_data/external/CSVTED")
EXTR_DIR = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")
OUT_DIR.mkdir(parents=True, exist_ok=True)

csv_configs = [
    ("Frame-Deletion", "deletion", CSV_DIR / "Deletion.csv"),
    ("Frame-Duplication", "duplication", CSV_DIR / "Duplication.csv"),
    ("Frame-Insertion", "insertion", CSV_DIR / "Insertion.csv"),
    ("EOP-Frame-Deletion", "deletion", CSV_DIR / "EOP_Deletion.csv"),
    ("EOP-Frame-Duplication", "duplication", CSV_DIR / "EOP_Duplication.csv"),
    ("EOP-Frame-Insertion", "insertion", CSV_DIR / "EOP_Insertion.csv")
]

# 1. Load all CSV rows
all_csv_rows = []
for set_name, label, cpath in csv_configs:
    if not cpath.exists():
        print(f"Warning: {cpath} does not exist!")
        continue
    with open(cpath, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for idx, r in enumerate(reader):
            vname = r["Video_Name"].strip()
            all_csv_rows.append({
                "set": set_name,
                "label": label,
                "csv_file": cpath.name,
                "video_name": vname,
                "start": r.get("Start of Tamper", "").strip(),
                "end": r.get("End of Tamper", "").strip(),
                "stated_frames": r.get("Number of Tampered Frames", "").strip(),
                "row_index": idx + 1
            })

print(f"Loaded {len(all_csv_rows)} CSV rows across all CSV files.")

# Helper to normalize stem for matching
def normalize_name(s):
    # remove all spaces, normalize underscores, lowercase
    return re.sub(r'\s+', '', s).lower()

# Map normalized CSV names
csv_by_norm = {}
for r in all_csv_rows:
    norm = normalize_name(r["video_name"])
    # If duplicate norm, list them
    csv_by_norm.setdefault(norm, []).append(r)

# Map special known typos:
special_map = {
    normalize_name("020_Dup_045_064106_126_CCTV Bikes in Fog"): normalize_name("020_Dup_045_064_126_CCTV Bikes in Fog")
}

# 2. Scan all extracted video files
video_files = sorted([f for f in EXTR_DIR.rglob("*.*") if f.is_file() and not f.name.startswith(".")])
print(f"Found {len(video_files)} extracted video files.")

# Function to parse scene_id from video name
def parse_scene_id(stem):
    # Pattern: [count_]tag_start_end_scene
    # or EOP_tag_start_end_scene
    # or 020_Dup_045_064_126_CCTV Bikes in Fog
    # Scene ID is the text after the last edit tag and numbers
    # Let's split by underscore
    parts = stem.split("_")
    # find where the scene starts: after the numeric/tag prefix
    # EOP prefix
    if parts[0].upper() == "EOP":
        # parts: EOP, tag, start, end, scene...
        # sometimes scene has underscores like Laces_knot, CCTV_...
        # let's look at parts[1]: Del, Dup, Ins
        # parts[2], parts[3]: numbers
        # If there are additional numbers like in EOP_Dup_077_138_010_071_original:
        # scene starts after the last number before scene name
        idx = 4
        while idx < len(parts) and parts[idx].isdigit():
            idx += 1
        return "_".join(parts[idx:]) if idx < len(parts) else parts[-1]
    else:
        # parts[0]: count
        # parts[1]: tag (Del, Dup, Ins)
        # parts[2], parts[3]: start, end
        idx = 4
        while idx < len(parts) and parts[idx].isdigit():
            idx += 1
        return "_".join(parts[idx:]) if idx < len(parts) else parts[-1]

# 3. Match video files to CSV rows and extract metadata
inventory_rows = []
matched_csv_rows = set()
video_without_csv = []

print("Extracting metadata from video files...")
for f in video_files:
    set_name = f.parent.name
    stem = f.stem.strip()
    norm_stem = normalize_name(stem)
    if norm_stem in special_map:
        norm_stem = special_map[norm_stem]
        
    matched_r = None
    if norm_stem in csv_by_norm:
        candidates = [c for c in csv_by_norm[norm_stem] if c["set"] == set_name]
        if candidates:
            matched_r = candidates[0]
        else:
            matched_r = csv_by_norm[norm_stem][0]
            
    if matched_r:
        matched_csv_rows.add((matched_r["csv_file"], matched_r["row_index"]))
        label = matched_r["label"]
        start_val = matched_r["start"]
        end_val = matched_r["end"]
        label_origin = "csv"
    else:
        # Fallback to parse filename
        video_without_csv.append(str(f))
        label_origin = "filename"
        parts = stem.split("_")
        tag = parts[1].lower() if len(parts) > 1 else ""
        if "del" in tag: label = "deletion"
        elif "dup" in tag: label = "duplication"
        elif "ins" in tag: label = "insertion"
        else: label = "unknown"
        start_val = parts[2] if len(parts) > 2 and parts[2].isdigit() else "unknown"
        end_val = parts[3] if len(parts) > 3 and parts[3].isdigit() else "unknown"
        
    scene_id = parse_scene_id(stem)
    container = f.suffix.lstrip(".").lower()
    
    cap = cv2.VideoCapture(str(f))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rep_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)]).strip()
    
    act_count = 0
    while True:
        ret, _ = cap.read()
        if not ret: break
        act_count += 1
    cap.release()
    
    duration = act_count / fps if fps > 0 else 0.0
    
    inventory_rows.append({
        "path": str(f.relative_to(EXTR_DIR)),
        "set": set_name,
        "label": label,
        "duration": round(duration, 3),
        "fps": round(fps, 3),
        "resolution": f"{w}x{h}",
        "codec": fourcc_str if fourcc_str else "unknown",
        "container": container,
        "frame_count": act_count,
        "reported_frame_count": rep_count,
        "scene_id": scene_id,
        "start": start_val,
        "end": end_val,
        "label_origin": label_origin
    })

# Write csvted_inventory.csv
inv_path = OUT_DIR / "csvted_inventory.csv"
with open(inv_path, "w", newline="", encoding="utf-8") as f:
    fields = [
        "path", "set", "label", "duration", "fps", "resolution",
        "codec", "container", "frame_count", "scene_id", "start", "end", "label_origin"
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for r in inventory_rows:
        writer.writerow({k: r[k] for k in fields})
print(f"Wrote {len(inventory_rows)} rows to {inv_path}")

# 4. CSV rows without video
csv_without_video = []
for r in all_csv_rows:
    if (r["csv_file"], r["row_index"]) not in matched_csv_rows:
        csv_without_video.append(r)

print(f"Total CSV rows without a corresponding video: {len(csv_without_video)}")
csv_without_video_by_set = {}
for r in csv_without_video:
    csv_without_video_by_set[r["set"]] = csv_without_video_by_set.get(r["set"], 0) + 1
print(f"Breakdown of CSV rows without video by set: {csv_without_video_by_set}")

# 5. Check all start/end vs stated number of frames & filename vs CSV mismatches
mismatches = []
for r in all_csv_rows:
    vname = r["video_name"]
    s_str = r["start"]
    e_str = r["end"]
    n_str = r["stated_frames"]
    try:
        s = int(s_str)
        e = int(e_str)
        n = int(n_str)
        calc_len = e - s + 1
        has_video = (r["csv_file"], r["row_index"]) in matched_csv_rows
        
        # Check if length matches
        len_mismatch = (calc_len != n)
        
        # Also check if filename has count and if it matches
        fn_count_mismatch = False
        parts = vname.split("_")
        if parts[0].isdigit():
            fn_count = int(parts[0])
            if fn_count != calc_len or fn_count != n:
                fn_count_mismatch = True
                
        if len_mismatch or fn_count_mismatch:
            mismatches.append({
                "set": r["set"],
                "csv_file": r["csv_file"],
                "video_name": vname,
                "has_video_file": has_video,
                "start": s,
                "end": e,
                "calc_len_end_minus_start_plus_1": calc_len,
                "stated_frames_in_csv": n,
                "filename_prefix_count": int(parts[0]) if parts[0].isdigit() else "N/A",
                "len_mismatch": len_mismatch,
                "fn_count_mismatch": fn_count_mismatch
            })
    except Exception as ex:
        mismatches.append({
            "set": r["set"],
            "csv_file": r["csv_file"],
            "video_name": vname,
            "error": str(ex)
        })

print(f"Total count/range mismatches found: {len(mismatches)}")

# Write audit and mismatches
with open(OUT_DIR / "mismatches.csv", "w", newline="", encoding="utf-8") as f:
    if mismatches:
        writer = csv.DictWriter(f, fieldnames=list(mismatches[0].keys()))
        writer.writeheader()
        for m in mismatches:
            writer.writerow(m)

with open(OUT_DIR / "csv_rows_without_video.csv", "w", newline="", encoding="utf-8") as f:
    if csv_without_video:
        writer = csv.DictWriter(f, fieldnames=list(csv_without_video[0].keys()))
        writer.writeheader()
        for r in csv_without_video:
            writer.writerow(r)

summary = {
    "total_csv_rows": len(all_csv_rows),
    "total_extracted_videos": len(video_files),
    "videos_matched_to_csv": len(inventory_rows) - len(video_without_csv),
    "videos_without_csv": len(video_without_csv),
    "csv_rows_without_video": len(csv_without_video),
    "csv_without_video_breakdown": csv_without_video_by_set,
    "total_mismatches": len(mismatches)
}

with open(OUT_DIR / "audit_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("Done generating inventory and audit!")
