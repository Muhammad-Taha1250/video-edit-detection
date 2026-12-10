import sys
import os
import csv
import json
import time
import datetime
import subprocess
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

AI_SERVICE = Path("/Users/tahasmacbook/Downloads/frontend 4/ai-service")
sys.path.insert(0, str(AI_SERVICE))

from pipeline.features_v2 import compute_features_from_frames
import cv2

DATA_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")
VIFFD_ROOT = Path("/Users/tahasmacbook/fyp_data/external/VIFFD")
PARTNER_EDITS = Path("/Users/tahasmacbook/fyp_data/real_edits_test")
PARTNER_ORIG = Path("/Users/tahasmacbook/fyp_data/test_source_material")
OUT_DIR = AI_SERVICE / "training_csvted"

CACHE_DIR = OUT_DIR / "features_cache"
SYNTH_CACHE = CACHE_DIR / "synthetic_v3"
REAL_CACHE = CACHE_DIR / "real_recompressed"
TEST_CACHE = CACHE_DIR / "test_sets"

for d in [SYNTH_CACHE, REAL_CACHE, TEST_CACHE]:
    d.mkdir(parents=True, exist_ok=True)

RUNLOG_PATH = OUT_DIR / "RUNLOG.md"

def log_msg(msg: str):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}\n"
    print(line, end="", flush=True)
    with open(RUNLOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)

def process_synthetic_clip(item: dict):
    cv2.setNumThreads(1)
    clip_id = item["clip_id"]
    out_feat = SYNTH_CACHE / f"{clip_id}.npy"
    if out_feat.exists() and out_feat.stat().st_size > 0:
        return {"clip_id": clip_id, "frames": int(item["final_frames"]), "cached": True}

    vpath = item["file_path"]
    cap = cv2.VideoCapture(vpath)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames.append(frame)
    cap.release()

    if len(frames) < 2:
        return {"clip_id": clip_id, "frames": len(frames), "cached": False, "error": "too_short"}

    feats = compute_features_from_frames(frames, n_workers=1)
    np.save(str(out_feat), feats)
    return {"clip_id": clip_id, "frames": len(frames), "cached": False, "rows": len(feats)}

def process_real_video(item: dict):
    cv2.setNumThreads(1)
    inst_id = item["instance_id"]
    out_feat = REAL_CACHE / f"{inst_id}.npy"
    if out_feat.exists() and out_feat.stat().st_size > 0:
        return {"instance_id": inst_id, "frames": 0, "cached": True}

    if item["source_type"] == "csvted":
        in_path = DATA_ROOT / item["path"]
    else:
        in_path = VIFFD_ROOT / "Training Data" / Path(item["path"]).name

    if not in_path.exists():
        raise FileNotFoundError(f"Missing real video input: {in_path}")

    crf = int(item["assigned_crf"])
    tmp_mp4 = REAL_CACHE / f"tmp_{inst_id}.mp4"

    cap = cv2.VideoCapture(str(in_path))
    raw_frames = []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        scale = 320.0 / max(h, w)
        nw = int(round(w * scale / 2) * 2)
        nh = int(round(h * scale / 2) * 2)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        raw_frames.append(resized)
    cap.release()

    if len(raw_frames) < 2:
        return {"instance_id": inst_id, "frames": len(raw_frames), "cached": False, "error": "too_short"}

    h, w = raw_frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
        str(tmp_mp4)
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for rf in raw_frames:
        p.stdin.write(rf.tobytes())
    p.stdin.close()
    ret = p.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with code {ret} on {inst_id}")

    rcap = cv2.VideoCapture(str(tmp_mp4))
    recomp_frames = []
    while True:
        ok, rf = rcap.read()
        if not ok or rf is None:
            break
        recomp_frames.append(rf)
    rcap.release()

    if tmp_mp4.exists():
        tmp_mp4.unlink()

    if len(recomp_frames) < 2:
        return {"instance_id": inst_id, "frames": len(recomp_frames), "cached": False, "error": "too_short"}

    feats = compute_features_from_frames(recomp_frames, n_workers=1)
    np.save(str(out_feat), feats)
    return {"instance_id": inst_id, "frames": len(recomp_frames), "cached": False, "rows": len(feats)}

def process_test_clip(item: dict):
    cv2.setNumThreads(1)
    cname = item["name"]
    mode = item["mode"]
    in_path = item["path"]
    out_feat = TEST_CACHE / f"{cname}_{mode}.npy"
    if out_feat.exists() and out_feat.stat().st_size > 0:
        return {"name": cname, "mode": mode, "frames": 0, "cached": True}

    cap = cv2.VideoCapture(str(in_path))
    raw_frames = []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        scale = 320.0 / max(h, w)
        nw = int(round(w * scale / 2) * 2)
        nh = int(round(h * scale / 2) * 2)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        raw_frames.append(resized)
    cap.release()

    if len(raw_frames) < 2:
        return {"name": cname, "mode": mode, "frames": len(raw_frames), "cached": False, "error": "too_short"}

    if mode == "raw":
        feats = compute_features_from_frames(raw_frames, n_workers=1)
    else:
        h, w = raw_frames[0].shape[:2]
        tmp_mp4 = TEST_CACHE / f"tmp_{cname}_crf23.mp4"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
            str(tmp_mp4)
        ]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for rf in raw_frames:
            p.stdin.write(rf.tobytes())
        p.stdin.close()
        ret = p.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with code {ret} on {cname}")

        rcap = cv2.VideoCapture(str(tmp_mp4))
        recomp_frames = []
        while True:
            ok, rf = rcap.read()
            if not ok or rf is None:
                break
            recomp_frames.append(rf)
        rcap.release()
        if tmp_mp4.exists():
            tmp_mp4.unlink()
        feats = compute_features_from_frames(recomp_frames, n_workers=1)

    np.save(str(out_feat), feats)
    return {"name": cname, "mode": mode, "frames": len(raw_frames), "cached": False, "rows": len(feats)}

def main():
    t_pipeline_start = time.time()
    log_msg("=== RESUMING D1 FEATURE EXTRACTION PIPELINE UNDER CAFFEINATE ===")

    # Clean up any stale tmp files from interrupted runs
    for cache_d in [SYNTH_CACHE, REAL_CACHE, TEST_CACHE]:
        for tmp_f in cache_d.glob("tmp_*.mp4"):
            tmp_f.unlink()

    # ----------------------------------------------------
    # STAGE 1: Synthetic Dataset v3 Extraction (1,000 clips)
    # ----------------------------------------------------
    with open(OUT_DIR / "synthetic_v3_manifest.csv", "r", encoding="utf-8") as f:
        synth_items = list(csv.DictReader(f))

    t0 = time.time()
    synth_done = 0
    synth_new = 0
    synth_cached = 0
    synth_new_frames = 0
    last_log_time = time.time()

    with ProcessPoolExecutor(max_workers=5) as ex:
        futures = {ex.submit(process_synthetic_clip, item): item for item in synth_items}
        for fut in as_completed(futures):
            res = fut.result()
            synth_done += 1
            if res.get("cached"):
                synth_cached += 1
            else:
                synth_new += 1
                synth_new_frames += res.get("frames", 0)
            now = time.time()
            if now - last_log_time >= 600:
                last_log_time = now
                elapsed = now - t0
                fps = synth_new_frames / elapsed if elapsed > 0 else 0
                log_msg(f"Progress Stage 1: {synth_done}/{len(synth_items)} clips (new={synth_new}, cached={synth_cached}, {fps:.1f} FPS, elapsed={elapsed/60:.1f}m)")

    synth_elapsed = time.time() - t0
    log_msg(f"STAGE 1 VERIFIED COMPLETE: {synth_done}/{len(synth_items)} clips (cached_skipped={synth_cached}, new={synth_new}) in {synth_elapsed:.1f}s.")

    # ----------------------------------------------------
    # STAGE 2: Real Videos Recompression & Extraction (706 instances)
    # ----------------------------------------------------
    log_msg("STAGE 2: Recompressing & extracting real videos interleaved by class (706 instances)...")
    with open(OUT_DIR / "real_videos_recompression_manifest_v2.csv", "r", encoding="utf-8") as f:
        real_items = list(csv.DictReader(f))

    by_cls = defaultdict(list)
    for r in real_items:
        by_cls[r["label"]].append(r)

    interleaved_real = []
    classes_order = ["deletion", "duplication", "insertion", "original"]
    max_len = max(len(by_cls[c]) for c in classes_order)
    for i in range(max_len):
        for c in classes_order:
            if i < len(by_cls[c]):
                interleaved_real.append(by_cls[c][i])

    # Load inventory frame counts for accurate runtime estimation check
    inv_frames = {}
    with open(OUT_DIR / "csvted_inventory.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            inv_frames[r["path"]] = int(r["frame_count"])

    pending_real = [
        r for r in interleaved_real
        if not ((REAL_CACHE / f"{r['instance_id']}.npy").exists() and (REAL_CACHE / f"{r['instance_id']}.npy").stat().st_size > 0)
    ]
    already_cached_real = len(interleaved_real) - len(pending_real)
    log_msg(f"Stage 2 resume state: {already_cached_real} already cached, {len(pending_real)} pending.")

    t1 = time.time()
    real_done = already_cached_real
    real_new = 0
    real_new_frames = 0
    last_log_time = time.time()
    checked_3h_limit = False

    est_pending_frames = sum(inv_frames.get(r["path"], 240) for r in pending_real)

    with ProcessPoolExecutor(max_workers=5) as ex:
        futures = {ex.submit(process_real_video, item): item for item in pending_real}
        for fut in as_completed(futures):
            res = fut.result()
            real_done += 1
            real_new += 1
            real_new_frames += res.get("frames", 0)
            now = time.time()

            # Check 3-hour limit after first 25 new videos
            if not checked_3h_limit and real_new >= 25 and len(pending_real) > 40:
                checked_3h_limit = True
                elapsed = now - t1
                fps = real_new_frames / elapsed if elapsed > 0 else 0.0
                if fps > 0:
                    est_total_real_min = (est_pending_frames / fps) / 60.0
                    # Add Stage 1 actual (27.16m) + est stage 3 (~4m)
                    projected_total_min = 27.16 + est_total_real_min + 4.0
                    log_msg(f"Measured Stage 2 speed on first {real_new} videos: {fps:.2f} FPS -> Stage 2 remaining est: {est_total_real_min:.1f} min (Total D1 est: {projected_total_min:.1f} min).")
                    if est_total_real_min > 180.0 or projected_total_min > 180.0:
                        log_msg(f"[ABORT: >3 HOURS] Projected runtime ({projected_total_min:.1f} min) exceeds 180 minutes! Stopping per user rule.")
                        ex.shutdown(wait=False, cancel_futures=True)
                        sys.exit(2)

            if now - last_log_time >= 600:
                last_log_time = now
                elapsed = now - t1
                fps = real_new_frames / elapsed if elapsed > 0 else 0
                log_msg(f"Progress Stage 2: {real_done}/{len(interleaved_real)} videos done (new={real_new}, {real_new_frames} frames, {fps:.1f} FPS, elapsed={elapsed/60:.1f}m)")

    real_elapsed = time.time() - t1
    real_fps = real_new_frames / real_elapsed if real_elapsed > 0 else 0.0
    log_msg(f"STAGE 2 COMPLETE: {real_done}/{len(interleaved_real)} real instances cached ({real_new} new, {real_new_frames} frames) in {real_elapsed/60:.2f} minutes ({real_fps:.2f} FPS).")

    # ----------------------------------------------------
    # STAGE 3: Test-Only Sets (RAW and CRF 23)
    # ----------------------------------------------------
    log_msg("STAGE 3: Extracting test-only sets (both RAW and CRF 23)...")
    test_items = []

    if PARTNER_EDITS.exists():
        for f in sorted(os.listdir(PARTNER_EDITS)):
            if f.lower().endswith(".mp4"):
                for m in ["raw", "crf23"]:
                    test_items.append({"name": f"partner_edit_{Path(f).stem}", "mode": m, "path": str(PARTNER_EDITS / f)})

    if PARTNER_ORIG.exists():
        for f in sorted(os.listdir(PARTNER_ORIG)):
            if f.lower().endswith(".mp4"):
                for m in ["raw", "crf23"]:
                    test_items.append({"name": f"partner_orig_{Path(f).stem}", "mode": m, "path": str(PARTNER_ORIG / f)})

    viffd_test_dir = VIFFD_ROOT / "Testing Data"
    if viffd_test_dir.exists():
        for f in sorted(os.listdir(viffd_test_dir)):
            if f.startswith("."):
                continue
            fl = f.lower()
            if fl.startswith("copy"):
                prefix = "viffd_test_dup"
            elif fl.startswith("canon") or fl.startswith("cannon"):
                prefix = "viffd_test_clean"
            else:
                prefix = "viffd_test_leaked"
            for m in ["raw", "crf23"]:
                test_items.append({"name": f"{prefix}_{Path(f).stem}", "mode": m, "path": str(viffd_test_dir / f)})

    log_msg(f"Total test-only items to process: {len(test_items)}")
    t2 = time.time()
    test_done = 0
    test_frames = 0
    with ProcessPoolExecutor(max_workers=5) as ex:
        futures = {ex.submit(process_test_clip, item): item for item in test_items}
        for fut in as_completed(futures):
            res = fut.result()
            test_done += 1
            test_frames += res.get("frames", 0)

    test_elapsed = time.time() - t2
    log_msg(f"STAGE 3 COMPLETE: {test_done} test items cached ({test_frames} frames) in {test_elapsed/60:.2f} minutes.")

    timing_info = {
        "stage1_previous_minutes": 27.16,
        "stage2_resume_minutes": round(real_elapsed / 60.0, 2),
        "stage2_new_videos": real_new,
        "stage2_new_frames": real_new_frames,
        "stage2_throughput_fps": round(real_fps, 2),
        "stage3_minutes": round(test_elapsed / 60.0, 2),
        "stage3_items": test_done,
        "stage3_frames": test_frames,
        "total_resume_minutes": round((time.time() - t_pipeline_start) / 60.0, 2),
        "total_combined_minutes": round(27.16 + (time.time() - t_pipeline_start) / 60.0, 2)
    }
    with open(OUT_DIR / "d1_timing_summary.json", "w", encoding="utf-8") as f:
        json.dump(timing_info, f, indent=2)

    # ----------------------------------------------------
    # STAGE 4: Discriminators & Final Summary
    # ----------------------------------------------------
    log_msg("STAGE 4: Running discriminators and final window counts...")
    cmd_eval = [
        sys.executable,
        str(OUT_DIR / "evaluate_discriminators_and_counts.py")
    ]
    subprocess.run(cmd_eval, check=True)

    total_resume_sec = time.time() - t_pipeline_start
    log_msg(f"=== ALL D1 PIPELINE STAGES FINISHED (Resume time: {total_resume_sec/60.0:.2f}m, Combined incl Stage 1: {27.16 + total_resume_sec/60.0:.2f}m) ===")

if __name__ == "__main__":
    main()
