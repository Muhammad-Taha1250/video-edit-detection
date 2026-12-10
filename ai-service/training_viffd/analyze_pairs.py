import cv2
import numpy as np
import hashlib
from pathlib import Path

TRAIN_DIR = Path("/Users/tahasmacbook/fyp_data/external/viffd/Training Data")
TEST_DIR = Path("/Users/tahasmacbook/fyp_data/external/viffd/Testing Data")

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def analyze_pair(name):
    print("\n" + "="*80)
    print(f"ANALYZING PAIR: '{name}'")
    print("="*80)
    
    p_train = TRAIN_DIR / name
    p_test = TEST_DIR / name
    
    size_train = p_train.stat().st_size
    size_test = p_test.stat().st_size
    md5_train = md5(p_train)
    md5_test = md5(p_test)
    
    print(f"Train file: size={size_train} bytes, MD5={md5_train}")
    print(f"Test file:  size={size_test} bytes, MD5={md5_test}")
    print(f"MD5 match: {md5_train == md5_test}")
    
    # Read binary differences
    with open(p_train, "rb") as f1, open(p_test, "rb") as f2:
        b1 = f1.read()
        b2 = f2.read()
        
    print(f"Byte length: train={len(b1)}, test={len(b2)}, diff={len(b1) - len(b2)}")
    first_byte_diff = -1
    for i in range(min(len(b1), len(b2))):
        if b1[i] != b2[i]:
            first_byte_diff = i
            break
    print(f"First differing byte offset: {first_byte_diff} (0x{first_byte_diff:X})")
    if first_byte_diff != -1:
        print(f"  Train bytes around diff: {b1[max(0, first_byte_diff-8):first_byte_diff+8].hex()}")
        print(f"  Test bytes around diff:  {b2[max(0, first_byte_diff-8):first_byte_diff+8].hex()}")
    
    cap_train = cv2.VideoCapture(str(p_train))
    cap_test = cv2.VideoCapture(str(p_test))
    
    fps_train = cap_train.get(cv2.CAP_PROP_FPS)
    fps_test = cap_test.get(cv2.CAP_PROP_FPS)
    fourcc_train = int(cap_train.get(cv2.CAP_PROP_FOURCC))
    fourcc_test = int(cap_test.get(cv2.CAP_PROP_FOURCC))
    fourcc_train_str = "".join([chr((fourcc_train >> 8 * i) & 0xFF) for i in range(4)])
    fourcc_test_str = "".join([chr((fourcc_test >> 8 * i) & 0xFF) for i in range(4)])
    
    frames_train = []
    while True:
        ret, frame = cap_train.read()
        if not ret: break
        frames_train.append(frame)
    cap_train.release()
    
    frames_test = []
    while True:
        ret, frame = cap_test.read()
        if not ret: break
        frames_test.append(frame)
    cap_test.release()
    
    print(f"FPS: train={fps_train}, test={fps_test}")
    print(f"FourCC: train={fourcc_train_str}, test={fourcc_test_str}")
    print(f"Decoded frame count: train={len(frames_train)}, test={len(frames_test)}")
    
    # Compare frames
    n_min = min(len(frames_train), len(frames_test))
    first_diverge_exact = None
    first_diverge_perceptual = None # diff > 0.5
    
    diff_stats = []
    for i in range(n_min):
        f_tr = frames_train[i].astype(float)
        f_te = frames_test[i].astype(float)
        abs_diff = np.abs(f_tr - f_te)
        max_d = np.max(abs_diff)
        mean_d = np.mean(abs_diff)
        diff_stats.append((i, mean_d, max_d))
        
        if max_d > 0 and first_diverge_exact is None:
            first_diverge_exact = i
        if mean_d > 1.0 and first_diverge_perceptual is None:
            first_diverge_perceptual = i
            
    means = [x[1] for x in diff_stats]
    maxs = [x[2] for x in diff_stats]
    print(f"Frame comparison over {n_min} overlapping frames:")
    print(f"  First frame with any pixel difference (>0): {first_diverge_exact} (0-indexed) -> Frame {first_diverge_exact+1 if first_diverge_exact is not None else 'None'} (1-indexed)")
    print(f"  First frame with mean difference > 1.0: {first_diverge_perceptual} (0-indexed) -> Frame {first_diverge_perceptual+1 if first_diverge_perceptual is not None else 'None'} (1-indexed)")
    print(f"  Overall mean pixel difference: {np.mean(means):.4f}")
    print(f"  Overall max pixel difference: {np.max(maxs):.4f}")
    
    identical_count = sum(1 for x in diff_stats if x[2] == 0)
    print(f"  Exactly identical frames: {identical_count} / {n_min}")
    
    # If not identical, show stats for first 10 frames and frames around divergence
    print("\nSample frame differences:")
    for i in range(min(15, n_min)):
        print(f"  Frame {i+1} (idx {i}): mean_diff={diff_stats[i][1]:.4f}, max_diff={diff_stats[i][2]:.4f}")
        
    if first_diverge_exact is not None and first_diverge_exact >= 15:
        start_show = max(0, first_diverge_exact - 2)
        end_show = min(n_min, first_diverge_exact + 8)
        print(f"\nAround divergence point (Frame {first_diverge_exact+1}):")
        for i in range(start_show, end_show):
            print(f"  Frame {i+1} (idx {i}): mean_diff={diff_stats[i][1]:.4f}, max_diff={diff_stats[i][2]:.4f}")

    if len(frames_train) != len(frames_test):
        print(f"\nFrame count mismatch: train has {len(frames_train)} frames, test has {len(frames_test)} frames (difference of {len(frames_train) - len(frames_test)} frames)")
    else:
        print(f"\nFrame counts are identical ({len(frames_train)} frames).")

for name in ["anwar walk 2.avi", "baby 3.avi"]:
    analyze_pair(name)
