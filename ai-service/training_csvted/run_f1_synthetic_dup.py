import sys
import os
import csv
import json
import time
import random
import re
import datetime
import subprocess
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import cv2

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

from pipeline.features_v2 import compute_features_from_frames

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
VIFFD_ROOT = Path("/Users/tahasmacbook/fyp_data/external/VIFFD")
OUT_DIR = AI_SERVICE / "training_csvted"
SYNTH_DIR = OUT_DIR / "synthetic_dataset_v4_dup"
CACHE_DIR = OUT_DIR / "features_cache" / "synthetic_v4_dup"
RUNLOG_PATH = OUT_DIR / "RUNLOG.md"

SYNTH_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

cv2.setNumThreads(1)

def log_msg(msg: str):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}\n"
    print(line, end="", flush=True)
    with open(RUNLOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)

def get_top5_cpu():
    try:
        res = subprocess.run(["ps", "-A", "-o", "pid,%cpu,comm", "-r"], capture_output=True, text=True, check=True)
        lines = res.stdout.strip().split("\n")
        top_all = []
        for l in lines[1:12]:
            parts = l.split(None, 2)
            if len(parts) >= 3:
                top_all.append({"pid": parts[0], "cpu_pct": float(parts[1]), "comm": parts[2]})
        return top_all[:5], top_all
    except Exception:
        return [], []

def read_frames_exact(vpath, s_idx, e_idx, max_len=260):
    cap = cv2.VideoCapture(vpath)
    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if s_idx <= idx and (e_idx < 0 or idx < e_idx):
            h, w = frame.shape[:2]
            scale = 320.0 / max(h, w)
            nw = int(round(w * scale / 2) * 2)
            nh = int(round(h * scale / 2) * 2)
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
            frames.append(resized)
            if len(frames) >= max_len:
                break
        idx += 1
    cap.release()
    return frames

def encode_and_extract_worker(item):
    cv2.setNumThreads(1)
    frames, out_path, feat_path, fps, crf, meta = item
    h, w = frames[0].shape[:2]
    for i in range(len(frames)):
        if frames[i].shape[:2] != (h, w):
            frames[i] = cv2.resize(frames[i], (w, h), interpolation=cv2.INTER_AREA)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
        str(out_path)
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    ret = p.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed on {meta['clip_id']}")

    # Decode recompressed frames & extract features
    cap = cv2.VideoCapture(str(out_path))
    recomp_frames = []
    while True:
        ok, rf = cap.read()
        if not ok or rf is None:
            break
        recomp_frames.append(rf)
    cap.release()

    feats = compute_features_from_frames(recomp_frames, n_workers=1)
    np.save(str(feat_path), feats)
    meta["final_frames_recomp"] = len(recomp_frames)
    meta["feat_rows"] = len(feats)
    return meta

def main():
    t_start = time.time()
    log_msg("=== F1: GENERATING & CACHING synthetic_dataset_v4_dup (200 clips) ===")

    with open(OUT_DIR / "scene_fold_assignments.json", "r", encoding="utf-8") as f:
        fold_data = json.load(f)
    csvted_scene_to_fold = fold_data["scene_to_fold_csvted"]
    viffd_scene_to_fold = fold_data["scene_to_fold_viffd_train"]
    leaked_scenes = set(fold_data.get("leaked_scenes_excluded", ["baby 3", "anwar walk 2"]))

    with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
        csvted_inv = list(csv.DictReader(f))

    csvted_clean_scenes = defaultdict(lambda: defaultdict(list))
    for r in csvted_inv:
        norm = re.sub(r'\s+', ' ', r["scene_id"].strip())
        m = re.search(r'[\s_]*\(([NEMDnemd0-9]+)\)$', norm)
        sc = norm[:m.start()].strip() if m else norm
        fold = csvted_scene_to_fold.get(sc)
        if not fold:
            continue
        s, e, N = int(r["start"]), int(r["end"]), int(r["frame_count"])
        fps = float(r["fps"])
        if (s - 32) >= 140:
            csvted_clean_scenes[fold][sc].append({"source_type": "csvted", "path": str(DATA_ROOT / r["path"]), "scene": sc, "s": 0, "e": s - 32, "fps": fps})
        if (N - (e + 32)) >= 140:
            csvted_clean_scenes[fold][sc].append({"source_type": "csvted", "path": str(DATA_ROOT / r["path"]), "scene": sc, "s": e + 32, "e": N, "fps": fps})

    train_dir = VIFFD_ROOT / "Training Data"
    viffd_clean_scenes = defaultdict(lambda: defaultdict(list))
    for f in sorted(os.listdir(train_dir)):
        if f.startswith("."):
            continue
        stem = Path(f).stem.lower().strip()
        stem = re.sub(r'\s*\(\s*1\s*\)$', '', stem)
        if stem in leaked_scenes:
            continue
        if stem in viffd_scene_to_fold:
            fold = viffd_scene_to_fold[stem]
            viffd_clean_scenes[fold][stem].append(str(train_dir / f))

    viffd_canonical = defaultdict(dict)
    for fold in range(1, 6):
        for sc, files in viffd_clean_scenes[fold].items():
            files.sort(key=lambda x: (1 if "(1)" in x else 0, 0 if x.endswith(".avi") else 1, x))
            cap = cv2.VideoCapture(files[0])
            cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if cnt >= 140:
                viffd_canonical[fold][sc] = {"source_type": "viffd", "path": files[0], "scene": f"viffd_{sc}", "s": 0, "e": -1, "fps": 25.0}

    rng = random.Random(42)
    crf_pattern = [18]*14 + [23]*13 + [28]*13
    all_tasks = []

    for fold in range(1, 6):
        avail_csvted = sorted(list(csvted_clean_scenes[fold].keys()))
        avail_viffd = sorted(list(viffd_canonical[fold].keys()))
        rng.shuffle(avail_csvted)
        rng.shuffle(avail_viffd)
        n_per_src = min(7, len(avail_csvted), len(avail_viffd))
        sel_csvted = avail_csvted[:n_per_src]
        sel_viffd = avail_viffd[:n_per_src]

        fold_scenes = []
        for sc in sel_csvted:
            c = csvted_clean_scenes[fold][sc][0]
            f_list = read_frames_exact(c["path"], c["s"], c["e"], max_len=260)
            if len(f_list) >= 140:
                fold_scenes.append({"source_type": "csvted", "scene": sc, "fps": c["fps"], "frames": f_list})
        for sc in sel_viffd:
            c = viffd_canonical[fold][sc]
            f_list = read_frames_exact(c["path"], c["s"], c["e"], max_len=260)
            if len(f_list) >= 140:
                fold_scenes.append({"source_type": "viffd", "scene": f"viffd_{sc}", "fps": 25.0, "frames": f_list})

        csvted_scenes = [s for s in fold_scenes if s["source_type"] == "csvted"]
        viffd_scenes = [s for s in fold_scenes if s["source_type"] == "viffd"]

        for c_idx in range(40):
            crf = crf_pattern[c_idx]
            if c_idx < 20:
                s_item = csvted_scenes[c_idx % len(csvted_scenes)]
            else:
                s_item = viffd_scenes[(c_idx - 20) % len(viffd_scenes)]

            raw = list(s_item["frames"])
            fps = s_item["fps"]
            src_type = s_item["source_type"]
            max_L = min(220, len(raw) - 20)
            min_L = min(120, max_L)
            # Pick dup_len in 10..60 ensuring room for source block + lag >= 10 + margins
            target_N = rng.randint(max(min_L, min(155, max_L)), max_L)
            max_dup = min(60, max(10, target_N - 70))
            dup_len = rng.randint(10, max_dup)
            base_len = target_N - dup_len

            start_pos = rng.randint(0, max(0, len(raw) - base_len))
            base_raw = raw[start_pos : start_pos + base_len]

            # Choose src_start and paste_pos such that:
            # src_start >= 5, paste_pos >= src_start + dup_len (non-overlapping -> lag >= dup_len >= 10),
            # paste_pos <= base_len - 15
            max_src = max(5, base_len - dup_len - 20)
            src_start = rng.randint(5, max_src)
            min_paste = src_start + dup_len
            max_paste = max(min_paste, base_len - 15)
            paste_pos = rng.randint(min_paste, max_paste)
            lag = paste_pos - src_start

            frames = base_raw[:paste_pos] + base_raw[src_start : src_start + dup_len] + base_raw[paste_pos:]
            frames = frames[:target_N]

            # 1-based inclusive bounds of pasted block [s, e]:
            # 0-based indices of pasted block are paste_pos .. paste_pos + dup_len - 1
            s_1based = paste_pos + 1
            e_1based = paste_pos + dup_len

            clip_id = f"synth_v4_dup_fold{fold}_{c_idx:02d}_crf{crf}"
            out_path = SYNTH_DIR / f"{clip_id}.mp4"
            feat_path = CACHE_DIR / f"{clip_id}.npy"
            meta = {
                "clip_id": clip_id,
                "fold": fold,
                "class": "duplication",
                "edit_type": f"duplication_{dup_len}_lag{lag}",
                "crf": crf,
                "final_frames": len(frames),
                "fps": fps,
                "fps_group": "25fps" if abs(fps - 25.0) < 0.1 else ("30fps" if abs(fps - 30.0) < 0.1 else "other"),
                "source_dataset": src_type.upper(),
                "source_scene": s_item["scene"],
                "src_start_1based": src_start + 1,
                "start_1based": s_1based,
                "end_1based": e_1based,
                "dup_len": dup_len,
                "lag": lag,
                "file_path": str(out_path)
            }
            all_tasks.append((frames, out_path, feat_path, fps, crf, meta))

    log_msg(f"Prepared {len(all_tasks)} synthetic duplication clips across 5 folds.")

    # Benchmark first 20 clips & record CPU processes during active work
    t_b0 = time.time()
    all_results = []
    top_cpu_snapshot = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        # Submit first 20 to verify speed & 30-min cap
        first_20_futs = [ex.submit(encode_and_extract_worker, t) for t in all_tasks[:20]]
        time.sleep(2.0)
        top_cpu_snapshot, top_cpu_10 = get_top5_cpu()
        for fut in as_completed(first_20_futs):
            all_results.append(fut.result())

        t_20 = time.time() - t_b0
        frames_20 = sum(r["final_frames_recomp"] for r in all_results)
        fps_20 = frames_20 / t_20 if t_20 > 0 else 0
        est_total_min = (t_20 * (len(all_tasks) / 20.0)) / 60.0
        log_msg(f"F1 first 20 clips: {t_20:.2f}s ({fps_20:.2f} FPS) -> Projected total F1 time: {est_total_min:.2f} min [ESTIMATE]")
        log_msg(f"F0.5 Top 5 CPU processes during F1 extraction: {top_cpu_snapshot}")
        log_msg(f"F0.5 Top 11 CPU processes during F1 extraction: {top_cpu_10}")

        if est_total_min > 30.0:
            log_msg(f"[ABORT F1: >30 MIN CAP] Projected F1 runtime {est_total_min:.2f} min exceeds 30 min cap!")
            sys.exit(2)

        rem_futs = [ex.submit(encode_and_extract_worker, t) for t in all_tasks[20:]]
        for fut in as_completed(rem_futs):
            all_results.append(fut.result())

    total_sec = time.time() - t_start
    all_results.sort(key=lambda r: r["clip_id"])

    # Save manifest
    manifest_path = OUT_DIR / "synthetic_v4_dup_manifest.csv"
    keys = ["clip_id", "fold", "class", "edit_type", "crf", "final_frames_recomp", "fps", "fps_group", "source_dataset", "source_scene", "src_start_1based", "start_1based", "end_1based", "dup_len", "lag", "file_path"]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in all_results:
            w.writerow(r)

    # Compute measured unified window counts per fold
    T = 32
    STRIDE = 8
    MARGIN = 32
    win_counts = defaultdict(Counter)
    fps_mix = Counter()
    src_mix = Counter()

    for r in all_results:
        fold = r["fold"]
        N = r["final_frames_recomp"]
        s = r["start_1based"]
        e = r["end_1based"]
        fps_mix[r["fps_group"]] += 1
        src_mix[r["source_dataset"]] += 1

        clean_intervals = []
        if (s - MARGIN - 1) >= 1: clean_intervals.append((1, s - MARGIN - 1))
        if (e + MARGIN + 1) <= N: clean_intervals.append((e + MARGIN + 1, N))

        num_windows = max(0, (N - T) // STRIDE + 1)
        for k in range(num_windows):
            w_s = k * STRIDE + 1
            w_e = k * STRIDE + T
            is_clean = any(cs <= w_s and w_e <= ce for cs, ce in clean_intervals)
            is_edit = max(w_s, s) <= min(w_e, e)
            has_entry = (w_s <= s - 1 and w_e >= s) if s > 1 else (w_s <= 1 and w_e >= 1)
            has_exit = (w_s <= e and w_e >= e + 1) if e < N else (w_s <= N and w_e >= N)
            is_junc = has_entry or has_exit
            is_int = is_edit and not is_junc

            if is_clean:
                win_counts[fold]["clean"] += 1
            elif is_junc:
                win_counts[fold]["duplication"] += 1
            elif is_int:
                win_counts[fold]["interior_ignore"] += 1
            else:
                win_counts[fold]["buffer_ignore"] += 1

    summary = {
        "total_clips": len(all_results),
        "elapsed_minutes": round(total_sec / 60.0, 2),
        "est_total_minutes": round(est_total_min, 2),
        "top5_cpu_snapshot": top_cpu_snapshot,
        "fps_mix": dict(fps_mix),
        "source_mix": dict(src_mix),
        "window_counts_by_fold": {f"fold_{fold}": dict(win_counts[fold]) for fold in range(1, 6)},
        "window_counts_total": {k: sum(win_counts[f][k] for f in range(1, 6)) for k in ["duplication", "interior_ignore", "buffer_ignore", "clean"]}
    }
    with open(OUT_DIR / "synthetic_v4_dup_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log_msg(f"F1 COMPLETE in {total_sec/60.0:.2f} min! Summary: {json.dumps(summary['window_counts_total'])}")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
