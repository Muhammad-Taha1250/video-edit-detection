import csv
import json
import re
from pathlib import Path
from collections import defaultdict, Counter

INVENTORY_CSV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")

# Load inventory
with open(INVENTORY_CSV, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    inventory = list(reader)

# 1. Counts per class and per set
counts_by_set = Counter()
counts_by_class = Counter()
for r in inventory:
    counts_by_set[r["set"]] += 1
    counts_by_class[r["label"]] += 1

print("--- Video Counts on Disk ---")
print("By Set:")
for s, c in sorted(counts_by_set.items()):
    print(f"  {s}: {c}")
print("By Class:")
for l, c in sorted(counts_by_class.items()):
    print(f"  {l}: {c}")

# 2. Scene ID analysis
# Suffix normalization rule:
# (N), (E), (M), (D), with or without spaces, or trailing digits/variants
def normalize_scene_name(s):
    raw = s.strip()
    # Normalize internal spaces
    norm = re.sub(r'\s+', ' ', raw)
    # Check lighting / camera suffixes: (N), (E), (M), (D), (1), (2), (Fog), etc.
    # Also handle things like "Customer Dealing(E)" -> base "Customer Dealing", suffix "(E)"
    m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
    suffix = None
    base = norm
    if m:
        suffix = f"({m.group(1).upper()})"
        base = norm[:m.start()].strip()
    return raw, norm, base, suffix

# Analyze raw scenes and base scenes
class_to_raw_scenes = defaultdict(set)
class_to_base_scenes = defaultdict(set)
scene_to_videos = defaultdict(list)
base_scene_to_videos = defaultdict(list)
raw_to_base = {}

for r in inventory:
    raw_scene = r["scene_id"]
    raw, norm, base, suffix = normalize_scene_name(raw_scene)
    raw_to_base[raw] = base
    label = r["label"]
    
    class_to_raw_scenes[label].add(raw)
    class_to_base_scenes[label].add(base)
    
    scene_to_videos[raw].append(r)
    base_scene_to_videos[base].append(r)

print("\n--- Scene Counts Per Class ---")
for l in sorted(class_to_raw_scenes.keys()):
    print(f"Class '{l}':")
    print(f"  Raw unique scenes: {len(class_to_raw_scenes[l])}")
    print(f"  Normalized base scenes (merging (N)/(E)/(M)): {len(class_to_base_scenes[l])}")

# Total unique scenes overall
all_raw_scenes = set(scene_to_videos.keys())
all_base_scenes = set(base_scene_to_videos.keys())
print(f"\nOverall unique scenes across all 611 videos:")
print(f"  Raw unique scenes: {len(all_raw_scenes)}")
print(f"  Normalized base scenes: {len(all_base_scenes)}")

# 3. Suffix variations found
suffix_variants = defaultdict(list)
for raw in sorted(all_raw_scenes):
    _, _, base, suffix = normalize_scene_name(raw)
    if suffix:
        suffix_variants[base].append(raw)

print(f"\nScenes with lighting/time suffixes (e.g. (N), (E), (M)): {len(suffix_variants)}")
for base, raws in sorted(suffix_variants.items()):
    print(f"  Base '{base}': {raws}")

# 4. Videos per scene distribution
print("\n--- Videos per Scene (Raw Scene) ---")
raw_scene_counts = {s: len(v) for s, v in scene_to_videos.items()}
counts_dist = Counter(raw_scene_counts.values())
for count, num_scenes in sorted(counts_dist.items()):
    print(f"  {num_scenes} scenes have exactly {count} edited video(s)")

# 5. Cross-class scene overlap
scene_to_classes = defaultdict(set)
base_to_classes = defaultdict(set)
for r in inventory:
    _, _, base, _ = normalize_scene_name(r["scene_id"])
    scene_to_classes[r["scene_id"]].add(r["label"])
    base_to_classes[base].add(r["label"])

multi_class_raw = {s: cls for s, cls in scene_to_classes.items() if len(cls) > 1}
multi_class_base = {b: cls for b, cls in base_to_classes.items() if len(cls) > 1}

print(f"\n--- Cross-Class Scene Overlap ---")
print(f"Raw scenes appearing in more than 1 class: {len(multi_class_raw)} / {len(all_raw_scenes)}")
for s, cls in sorted(multi_class_raw.items()):
    v_by_cls = defaultdict(int)
    for v in scene_to_videos[s]:
        v_by_cls[v["label"]] += 1
    counts_str = ", ".join([f"{c}: {cnt}" for c, cnt in sorted(v_by_cls.items())])
    print(f"  '{s}': classes {sorted(list(cls))} ({counts_str})")

print(f"\nBase scenes appearing in more than 1 class: {len(multi_class_base)} / {len(all_base_scenes)}")

# Save scene audit summary to json
scene_summary = {
    "counts_by_set": dict(counts_by_set),
    "counts_by_class": dict(counts_by_class),
    "raw_scenes_per_class": {l: len(scenes) for l, scenes in class_to_raw_scenes.items()},
    "base_scenes_per_class": {l: len(scenes) for l, scenes in class_to_base_scenes.items()},
    "total_raw_scenes": len(all_raw_scenes),
    "total_base_scenes": len(all_base_scenes),
    "suffix_variants": dict(suffix_variants),
    "raw_scene_video_counts_distribution": dict(counts_dist),
    "cross_class_raw_scenes": {s: list(cls) for s, cls in multi_class_raw.items()},
    "cross_class_base_scenes": {b: list(cls) for b, cls in multi_class_base.items()}
}

with open(OUT_DIR / "scene_analysis_summary.json", "w") as f:
    json.dump(scene_summary, f, indent=2)

print(f"\nSaved scene analysis summary to {OUT_DIR / 'scene_analysis_summary.json'}")
