import cv2
import numpy as np
from pathlib import Path

# 1. Test Deletion video: 100_Del_271_370_Laces_knot.mp4
del_path = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted/Frame-Deletion/100_Del_271_370_Laces_knot.mp4")
if del_path.exists():
    cap = cv2.VideoCapture(str(del_path))
    frames = []
    while True:
        ret, f = cap.read()
        if not ret: break
        # resize for fast diff
        small = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90))
        frames.append(small.astype(np.float32))
    cap.release()
    frames = np.array(frames)
    
    # consecutive frame differences: d[t] = mean(|frames[t] - frames[t-1]|)
    # t is 0-indexed, so d[t] is diff between t-1 and t.
    diffs = [np.mean(np.abs(frames[t] - frames[t-1])) for t in range(1, len(frames))]
    # diffs[0] is diff between index 0 and 1 (frames 1 and 2 in 1-based)
    # In general diffs[k] is diff between k and k+1.
    print(f"Deletion video total frames: {len(frames)}")
    # start = 271, end = 370.
    # Check around 265 to 275:
    for idx in range(265, 275):
        if idx < len(diffs):
            rank = sum(1 for d in diffs if d > diffs[idx]) + 1
            print(f"diff between frame index {idx} and {idx+1} (1-based {idx+1} & {idx+2}): val={diffs[idx]:.4f}, rank={rank}/{len(diffs)}")

# 2. Test Duplication video: 010_Dup_061_070_...
dup_files = list(Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted/Frame-Duplication").glob("010_Dup_061_070*.mp4"))
if dup_files:
    dup_path = dup_files[0]
    cap = cv2.VideoCapture(str(dup_path))
    dframes = []
    while True:
        ret, f = cap.read()
        if not ret: break
        small = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90))
        dframes.append(small.astype(np.float32))
    cap.release()
    dframes = np.array(dframes)
    print(f"\nDuplication video: {dup_path.name}, total frames: {len(dframes)}")
    
    # Pairwise distance matrix between frame i and frame j
    # For speed, check pairwise distance between frames 40..90
    print("Checking pairwise distances in window [50..80]:")
    min_pairs = []
    for i in range(len(dframes)):
        for j in range(i+5, len(dframes)):
            dist = np.mean(np.abs(dframes[i] - dframes[j]))
            min_pairs.append((dist, i, j))
    min_pairs.sort()
    for dist, i, j in min_pairs[:10]:
        print(f"Exact match / minimal diff: frame {i} (1-based {i+1}) and frame {j} (1-based {j+1}), diff={dist:.4f}")
