import os
import sys
import hashlib
from pathlib import Path
import cv2
import numpy as np

DATASET_ROOT = Path("/Users/tahasmacbook/fyp_data/external/viffd")
TRAIN_DIR = DATASET_ROOT / "Training Data"
TEST_DIR = DATASET_ROOT / "Testing Data"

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

def get_video_info(filepath):
    cap = cv2.VideoCapture(str(filepath))
    if not cap.isOpened():
        return None
    
    reported_fps = cap.get(cv2.CAP_PROP_FPS)
    reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Read actual frames to get exact frame count and first 100 frames
    actual_frames = 0
    first_100_frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        actual_frames += 1
        if len(first_100_frames) < 100:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            first_100_frames.append(resized)
            
    cap.release()
    
    return {
        "width": width,
        "height": height,
        "fps": reported_fps,
        "reported_count": reported_count,
        "actual_count": actual_frames,
        "first_100": first_100_frames
    }

def main():
    splits = [("train", TRAIN_DIR), ("test", TEST_DIR)]
    all_videos = []
    
    for split_name, sdir in splits:
        files = sorted([f for f in sdir.iterdir() if f.is_file() and not f.name.startswith('.')])
        for f in files:
            source_id = derive_source_id(f.name)
            md5 = get_file_md5(f)
            size = f.stat().st_size
            info = get_video_info(f)
            
            all_videos.append({
                "split": split_name,
                "path": str(f),
                "filename": f.name,
                "filesize": size,
                "md5": md5,
                "source_id": source_id,
                "info": info
            })
            print(f"[{split_name}] {f.name} | size={size} | frames={info['actual_count']} (rep={info['reported_count']}) | {info['width']}x{info['height']}@{info['fps']:.2f}")

    print("\n" + "="*80)
    print("GROUPING BY SOURCE_ID TO VERIFY CANDIDATE DUPLICATE GROUPS")
    print("="*80)
    
    groups = {}
    for v in all_videos:
        sid = v["source_id"]
        groups.setdefault(sid, []).append(v)
        
    for sid, items in sorted(groups.items()):
        if len(items) > 1:
            print(f"\nSource ID: '{sid}' ({len(items)} files):")
            for item in items:
                info = item['info']
                print(f"  [{item['split']}] {item['filename']} | md5={item['md5']} | frames={info['actual_count']} | {info['width']}x{info['height']}@{info['fps']:.2f}")
            
            # Compare pairs in group
            base = items[0]
            for other in items[1:]:
                frames_match = (base['info']['actual_count'] == other['info']['actual_count'])
                fps_match = np.isclose(base['info']['fps'], other['info']['fps'], atol=0.05)
                res_match = (base['info']['width'] == other['info']['width'] and base['info']['height'] == other['info']['height'])
                
                n_frames = min(len(base['info']['first_100']), len(other['info']['first_100']))
                diffs = []
                for i in range(n_frames):
                    f1 = base['info']['first_100'][i].astype(float)
                    f2 = other['info']['first_100'][i].astype(float)
                    diffs.append(np.mean(np.abs(f1 - f2)))
                mean_diff = np.mean(diffs) if diffs else 0.0
                
                print(f"    Comparing '{base['filename']}' vs '{other['filename']}':")
                print(f"      Frame count match: {frames_match} ({base['info']['actual_count']} vs {other['info']['actual_count']})")
                print(f"      FPS match: {fps_match} ({base['info']['fps']} vs {other['info']['fps']})")
                print(f"      Resolution match: {res_match} ({base['info']['width']}x{base['info']['height']} vs {other['info']['width']}x{other['info']['height']})")
                print(f"      Mean frame diff (first {n_frames} frames @ 160x90 gray): {mean_diff:.4f}")

if __name__ == "__main__":
    main()
