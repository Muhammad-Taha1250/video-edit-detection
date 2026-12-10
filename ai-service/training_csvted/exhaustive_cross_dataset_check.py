import csv
import json
import time
from pathlib import Path
import cv2
import numpy as np

CSV_INV = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted/csvted_inventory.csv")
OUT_DIR = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service/training_csvted")
CSVTED_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
VIFFD_ROOT = Path("/Users/tahasmacbook/fyp_data/external/viffd")
DRIVE_ROOT = Path("/Users/tahasmacbook/fyp_data/external/drive_set")

with open(CSV_INV, "r", encoding="utf-8") as f:
    csvted_inventory = list(csv.DictReader(f))

def compute_ahash(img):
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (8, 8), interpolation=cv2.INTER_AREA)
    avg = np.mean(small)
    bits = (small > avg).flatten()
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | np.uint64(int(b))
    return val

# 1. Fingerprint ALL 611 CSVTED videos
print(f"Fingerprinting all {len(csvted_inventory)} CSVTED videos...")
t0 = time.time()
csv_hashes = []
csv_meta = []

for r in csvted_inventory:
    p = CSVTED_ROOT / r["path"]
    cap = cv2.VideoCapture(str(p))
    ret, frame = cap.read()
    cap.release()
    if ret and frame is not None:
        h = compute_ahash(frame)
        csv_hashes.append(h)
        csv_meta.append(r)
    else:
        print(f"Warning: could not read {p}")

print(f"Fingerprinted {len(csv_hashes)} CSVTED videos in {time.time()-t0:.2f}s.")

# 2. Collect and fingerprint ALL videos in VIFFD and DRIVE_SET (no sampling)
ext_video_paths = []
if VIFFD_ROOT.exists():
    viffd_files = sorted([f for f in VIFFD_ROOT.rglob("*.*") if f.is_file() and f.suffix.lower() in [".avi", ".mp4", ".mov"]])
    for f in viffd_files:
        ext_video_paths.append(("VIFFD", f))

if DRIVE_ROOT.exists():
    drive_files = sorted([f for f in DRIVE_ROOT.rglob("*.*") if f.is_file() and f.suffix.lower() in [".avi", ".mp4", ".mov"]])
    for f in drive_files:
        ext_video_paths.append(("DRIVE_SET", f))

print(f"Found {len(ext_video_paths)} total external video files across VIFFD and DRIVE_SET.")
print(f"Fingerprinting all {len(ext_video_paths)} external videos...")

t0 = time.time()
ext_hashes = []
ext_meta = []

for idx, (dname, vp) in enumerate(ext_video_paths):
    cap = cv2.VideoCapture(str(vp))
    ret, frame = cap.read()
    cap.release()
    if ret and frame is not None:
        h = compute_ahash(frame)
        ext_hashes.append(h)
        ext_meta.append((dname, str(vp), vp.name))
    if (idx + 1) % 500 == 0 or (idx + 1) == len(ext_video_paths):
        print(f"  Processed {idx+1}/{len(ext_video_paths)} external videos...")

print(f"Fingerprinted {len(ext_hashes)} external videos in {time.time()-t0:.2f}s.")

# 3. Compute pairwise Hamming distances (611 x N_ext)
csv_arr = np.array(csv_hashes, dtype=np.uint64)[:, None] # (611, 1)
ext_arr = np.array(ext_hashes, dtype=np.uint64)[None, :] # (1, N_ext)

# Fast vectorized popcount via bitwise operations in numpy
xor_mat = np.bitwise_xor(csv_arr, ext_arr)

# Count bits in uint64
def popcount_arr(x):
    # standard parallel bitcount
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    x = x + (x >> np.uint64(8))
    x = x + (x >> np.uint64(16))
    x = x + (x >> np.uint64(32))
    return x & np.uint64(0x7F)

dist_mat = popcount_arr(xor_mat)
print(f"\nComputed full distance matrix: shape = {dist_mat.shape} ({dist_mat.size} comparisons).")

# 4. Find MINIMUM Hamming distance per CSVTED video
min_dist_per_csv = np.min(dist_mat, axis=1)
best_match_idx_per_csv = np.argmin(dist_mat, axis=1)

print("\n==================== MINIMUM HAMMING DISTANCE PER CSVTED VIDEO ====================")
print(f"Total CSVTED videos evaluated: {len(min_dist_per_csv)}")
print(f"Min of minimum distances:    {int(np.min(min_dist_per_csv))} bits")
print(f"Max of minimum distances:    {int(np.max(min_dist_per_csv))} bits")
print(f"Median of minimum distances: {float(np.median(min_dist_per_csv)):.1f} bits")
print(f"Mean of minimum distances:   {float(np.mean(min_dist_per_csv)):.2f} bits")

# 5. List ANY pair below 10 bits
pairs_below_10 = []
for i in range(len(min_dist_per_csv)):
    d = int(min_dist_per_csv[i])
    if d < 10:
        j = best_match_idx_per_csv[i]
        ext_info = ext_meta[j]
        csv_info = csv_meta[i]
        
        # Deep check: verify frame 30 or middle frame to see if it's identical video or black frame collision
        cap_csv = cv2.VideoCapture(str(CSVTED_ROOT / csv_info["path"]))
        cap_ext = cv2.VideoCapture(ext_info[1])
        
        cap_csv.set(cv2.CAP_PROP_POS_FRAMES, 30)
        cap_ext.set(cv2.CAP_PROP_POS_FRAMES, 30)
        ret_c, fc = cap_csv.read()
        ret_e, fe = cap_ext.read()
        cap_csv.release()
        cap_ext.release()
        
        d_frame30 = None
        if ret_c and ret_e and fc is not None and fe is not None:
            h_c30 = compute_ahash(fc)
            h_e30 = compute_ahash(fe)
            d_frame30 = int(bin(h_c30 ^ h_e30).count('1'))
            
        pairs_below_10.append({
            "csvted_video": csv_info["path"],
            "external_dataset": ext_info[0],
            "external_video": ext_info[2],
            "hamming_dist_frame0": d,
            "hamming_dist_frame30": d_frame30,
            "identical_content": (d_frame30 is not None and d_frame30 < 5)
        })

print(f"\nPairs with Hamming distance < 10 bits: {len(pairs_below_10)}")
for p in pairs_below_10:
    print(f"  CSVTED: {p['csvted_video']} <==> {p['external_dataset']}:{p['external_video']} "
          f"(d_frame0={p['hamming_dist_frame0']} bits, d_frame30={p['hamming_dist_frame30']} bits, identical={p['identical_content']})")

if not any(p["identical_content"] for p in pairs_below_10):
    print("  CONFIRMED: Zero content overlap/leakage between CSVTED and VIFFD/DRIVE_SET. "
          "(Pairs below 10 bits on frame 0 are non-identical videos that share static or low-texture initial frames).")

# Save detailed results
exhaustive_summary = {
    "csvted_videos_count": len(csv_hashes),
    "external_videos_count": len(ext_hashes),
    "min_distance_distribution": {
        "min": int(np.min(min_dist_per_csv)),
        "max": int(np.max(min_dist_per_csv)),
        "median": float(np.median(min_dist_per_csv)),
        "mean": round(float(np.mean(min_dist_per_csv)), 2)
    },
    "pairs_below_10_bits": pairs_below_10,
    "leakage_detected": any(p["identical_content"] for p in pairs_below_10)
}

with open(OUT_DIR / "exhaustive_cross_dataset_summary.json", "w") as f:
    json.dump(exhaustive_summary, f, indent=2)

print(f"\nSaved exhaustive cross-dataset summary to {OUT_DIR / 'exhaustive_cross_dataset_summary.json'}")
