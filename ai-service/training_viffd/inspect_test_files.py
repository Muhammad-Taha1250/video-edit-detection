import os
import hashlib
from pathlib import Path
import cv2
import numpy as np
import json

DATASET_ROOT = Path("/Users/tahasmacbook/fyp_data/external/viffd")
TEST_DIR = DATASET_ROOT / "Testing Data"
TRAIN_DIR = DATASET_ROOT / "Training Data"

def get_file_md5(filepath):
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def derive_source_id(filename):
    # Rule: lowercase the base name, drop the extension and any " (1)" suffix.
    # Note: If a label or a source cannot be derived, write "unknown". Do not guess.
    p = Path(filename)
    stem = p.stem.lower().strip()
    if stem.endswith(" (1)"):
        stem = stem[:-4].strip()
    return stem

test_files = sorted([f for f in TEST_DIR.iterdir() if f.is_file() and not f.name.startswith('.')])
print(f"Total test files: {len(test_files)}")

for f in test_files:
    cap = cv2.VideoCapture(str(f))
    rep_fps = cap.get(cv2.CAP_PROP_FPS)
    rep_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    act_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        act_count += 1
    cap.release()
    
    md5 = get_file_md5(f)
    sid = derive_source_id(f.name)
    print(f"File: {f.name}")
    print(f"  Derived source_id: '{sid}'")
    print(f"  Size: {f.stat().st_size} bytes, MD5: {md5}")
    print(f"  Dims: {w}x{h}, FPS: {rep_fps}, Frames: actual={act_count}, reported={rep_count}")
