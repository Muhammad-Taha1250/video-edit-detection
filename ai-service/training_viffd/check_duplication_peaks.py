import cv2
import numpy as np
from pathlib import Path

TEST_DIR = Path("/Users/tahasmacbook/fyp_data/external/viffd/Testing Data")

dup_files = [
    ("copy 1 - 175 to 175 end salman run3_1.avi", 1, 175, 175, None),
    ("copy 1-100 to 101 end haiyong walk2.avi", 1, 100, 101, None),
    ("copy 1-100-to 101 end nemo ball4_1.mp4", 1, 100, 101, None),
    ("copy 100-125 to 126-151 nemo ball4_1.mp4", 100, 125, 126, 151)
]

def analyze_video(filename, a, b, c, d):
    filepath = TEST_DIR / filename
    cap = cv2.VideoCapture(str(filepath))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(gray)
    cap.release()
    
    n_frames = len(frames)
    print(f"\n=======================================================")
    print(f"File: {filename}")
    print(f"Total decoded frames: {n_frames}")
    print(f"Filename label: copy A={a}..B={b} to C={c}..(D={d})")
    
    # 1. Consecutive frame differences (inter-frame difference)
    # d[i] = mean(|frames[i] - frames[i-1]|) for i from 1 to n_frames - 1
    # Note: 1-indexed frame number corresponds to index i + 1.
    diffs = []
    for i in range(1, n_frames):
        diff = np.mean(np.abs(frames[i].astype(float) - frames[i-1].astype(float)))
        diffs.append((i, diff)) # i is 0-based index of the second frame, 1-based frame number is i+1
        
    diff_values = np.array([d[1] for d in diffs])
    mean_val = np.mean(diff_values)
    std_val = np.std(diff_values)
    print(f"Consecutive frame diff: mean={mean_val:.3f}, std={std_val:.3f}, max={np.max(diff_values):.3f}")
    
    # Sort by diff descending
    sorted_diffs = sorted(diffs, key=lambda x: x[1], reverse=True)
    print("Top 10 consecutive frame difference peaks:")
    for idx, (i, dval) in enumerate(sorted_diffs[:10]):
        # frame i (0-based) is transition between frame i (1-based) and frame i+1 (1-based)
        print(f"  Rank {idx+1}: transition into 1-based frame {i+1} (between {i} and {i+1}): diff={dval:.3f} ({(dval-mean_val)/std_val:.2f} sigma)")
        
    # Check around paste point C:
    # If paste point is C (1-based), the transition from C-1 to C is at 0-based index C-1 (between index C-2 and C-1).
    if c is not None and 1 < c <= n_frames:
        c_idx = c - 1
        c_diff = diff_values[c_idx - 1] # diffs index is 0 for transition into frame 2 (index 1)
        rank = [x[0] for x in sorted_diffs].index(c_idx) + 1
        print(f"\nAt paste point C={c} (transition {c-1}->{c}): diff={c_diff:.3f}, rank={rank}/{len(diffs)} ({(c_diff-mean_val)/std_val:.2f} sigma)")
        
    # Also check if paste point is C+1 or C:
    for check_c in [c-1, c, c+1]:
        if check_c is not None and 1 < check_c <= n_frames:
            c_idx = check_c - 1
            c_diff = diff_values[c_idx - 1]
            print(f"  Check transition {check_c-1}->{check_c}: diff={c_diff:.3f}")

    # 2. Frame matching / correlation between source range and target range
    # Let's check similarity between frame (A + k) and frame (C + k)
    # A, B, C are 1-based.
    # What is the length of copied segment?
    if d is not None:
        copy_len = d - c + 1
    elif b is not None and a is not None:
        copy_len = min(b - a + 1, n_frames - c + 1)
    else:
        copy_len = 0
        
    print(f"\nChecking segment similarity: A={a}..B={b} vs C={c}.. (length={copy_len})")
    seg_diffs = []
    for k in range(copy_len):
        src_idx = (a - 1) + k
        dst_idx = (c - 1) + k
        if src_idx < n_frames and dst_idx < n_frames:
            sdiff = np.mean(np.abs(frames[src_idx].astype(float) - frames[dst_idx].astype(float)))
            seg_diffs.append((k, src_idx + 1, dst_idx + 1, sdiff))
            
    if seg_diffs:
        sd_vals = [x[3] for x in seg_diffs]
        print(f"Difference between source frame and pasted frame: mean={np.mean(sd_vals):.4f}, min={np.min(sd_vals):.4f}, max={np.max(sd_vals):.4f}")
        print(f"First 5 frame-pair differences:")
        for k, s_f, d_f, sd in seg_diffs[:5]:
            print(f"  Frame {s_f} vs Frame {d_f}: diff = {sd:.4f}")
        print(f"Last 5 frame-pair differences:")
        for k, s_f, d_f, sd in seg_diffs[-5:]:
            print(f"  Frame {s_f} vs Frame {d_f}: diff = {sd:.4f}")

    # 3. Check where copied segment actually matches best across the video:
    # If we take frame a (index a-1), where is it duplicated in the video?
    test_src_frame = frames[a - 1].astype(float)
    match_diffs = [np.mean(np.abs(test_src_frame - frames[j].astype(float))) for j in range(n_frames)]
    # Exclude near neighborhood of a-1
    print(f"\nBest matches for frame {a} (outside near neighborhood of {a}):")
    matches = []
    for j in range(n_frames):
        if abs(j - (a - 1)) > 5:
            matches.append((j + 1, match_diffs[j]))
    matches.sort(key=lambda x: x[1])
    for j_f, mdiff in matches[:5]:
        print(f"  Frame {j_f}: diff={mdiff:.4f}")

for fn, a, b, c, d in dup_files:
    analyze_video(fn, a, b, c, d)
