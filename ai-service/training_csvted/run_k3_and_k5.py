#!/usr/bin/env python3
"""K3 (3 partner demo pairs, raw & CRF 23, raw & consec3 spans) + K5 (10s & 60s demo_predict.py timing & peak RAM)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "v5_csvted"
REPORT_DIR = MODEL_DIR / "report"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODEL_DIR))

from demo_predict import N_PAIRS, STRIDE, T, decode_and_resize, extract_spans_consec3, load_model
from pipeline.features_v2 import compute_features_from_frames

PARTNER_ORIG = Path("/Users/tahasmacbook/fyp_data/test_source_material")
PARTNER_EDITS = Path("/Users/tahasmacbook/fyp_data/real_edits_test")
CSVTED_ROOT = Path("/Users/tahasmacbook/fyp_data/external/csvted_extracted")

PAIRS = [
    ("Pair 1", PARTNER_ORIG / "src_08.MP4", PARTNER_EDITS / "clip6_deletion.mp4", "1.400s (36 frames removed, 0.600s)"),
    ("Pair 2", PARTNER_ORIG / "src_09.MP4", PARTNER_EDITS / "clip3_deletion.mp4", "1.333s (27 frames removed, 0.467s)"),
    ("Pair 3", PARTNER_ORIG / "src_12.MP4", PARTNER_EDITS / "clip1_deletion.mp4", "0.800s (24 frames removed, 0.400s)"),
]

CLIP_10S = CSVTED_ROOT / "Frame-Deletion/070_Del_036_105_Signal 01.mp4"
CLIP_75S = CSVTED_ROOT / "EOP-Frame-Duplication/EOP_Dup_1144_1999_Waterfall 02.mp4"


def recompress_frames_crf23(frames: list[np.ndarray], fps: float, tmp_dir: Path, tag: str) -> list[np.ndarray]:
    h, w = frames[0].shape[:2]
    tmp_mp4 = tmp_dir / f"tmp_{tag}_crf23.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
        str(tmp_mp4),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    ret = p.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}) on {tag}")
    cap = cv2.VideoCapture(str(tmp_mp4))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        out.append(fr)
    cap.release()
    tmp_mp4.unlink(missing_ok=True)
    return out


def run_cnn_both_rules(frames: list[np.ndarray], fps: float, model, mean: np.ndarray, std: np.ndarray, classes: list[str]) -> dict:
    feats = compute_features_from_frames(frames, n_workers=1).astype(np.float32)
    n_trans = len(feats)
    wins_seq = [feats[k * STRIDE : k * STRIDE + N_PAIRS] for k in range((n_trans - N_PAIRS) // STRIDE + 1)]
    Xw_seq = np.array(wins_seq, dtype=np.float32)
    X_norm = np.clip((np.transpose(Xw_seq, (0, 2, 1)) - mean) / std, -20.0, 20.0).astype(np.float32)
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(X_norm)), dim=-1).numpy()
    preds = np.argmax(probs, axis=1)

    raw_lbl, raw_spans = extract_spans_consec3(preds, probs, fps, classes, min_consec=1)
    c3_lbl, c3_spans = extract_spans_consec3(preds, probs, fps, classes, min_consec=3)
    return {
        "n_frames": len(frames),
        "fps": round(fps, 3),
        "duration_s": round(len(frames) / fps, 3),
        "n_windows": int(len(preds)),
        "cnn_raw_pred": raw_lbl,
        "cnn_raw_spans": raw_spans,
        "cnn_consec3_pred": c3_lbl,
        "cnn_consec3_spans": c3_spans,
    }


def fmt_spans(spans: list[dict]) -> str:
    if not spans:
        return "none"
    return "; ".join(f"{s['edit_type']} {s['start_s']:.2f}–{s['end_s']:.2f}s (p={s['confidence']:.2f})" for s in spans)


def time_demo_predict(video_path: Path) -> dict:
    cmd = [
        "/usr/bin/time", "-l",
        str(ROOT / "venv" / "bin" / "python"),
        str(MODEL_DIR / "demo_predict.py"),
        str(video_path),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall_s = time.perf_counter() - t0
    stderr = proc.stderr
    m_rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
    m_foot = re.search(r"(\d+)\s+peak memory footprint", stderr)
    rss_bytes = int(m_rss.group(1)) if m_rss else 0
    foot_bytes = int(m_foot.group(1)) if m_foot else 0
    return {
        "video": str(video_path),
        "wall_seconds": round(wall_s, 2),
        "max_rss_mb": round(rss_bytes / (1024 * 1024), 1),
        "peak_footprint_mb": round(foot_bytes / (1024 * 1024), 1) if foot_bytes else None,
        "stdout": proc.stdout.strip(),
    }


def main() -> None:
    torch.set_num_threads(4)
    model, mean, std, classes = load_model(MODEL_DIR)
    df_test = pd.read_csv(REPORT_DIR / "test_only_per_video_predictions_g0.csv")

    # --- K3: 3 partner pairs, raw & CRF 23 ---
    k3_rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        for pair_name, orig_p, del_p, gt_cut in PAIRS:
            for role, vpath, cut_str in [("clean original", orig_p, "none"), ("deletion", del_p, gt_cut)]:
                raw_frames, fps = decode_and_resize(vpath, max_dim=320)
                crf_frames = recompress_frames_crf23(raw_frames, fps, tmp_dir, vpath.stem)
                for mode, frs in [("raw", raw_frames), ("crf23", crf_frames)]:
                    res = run_cnn_both_rules(frs, fps, model, mean, std, classes)
                    sub = df_test[(df_test["filename"] == vpath.name) & (df_test["mode"] == mode)]
                    r0 = sub.iloc[0] if len(sub) else {}
                    row = {
                        "pair": pair_name,
                        "role": role,
                        "filename": vpath.name,
                        "mode": mode,
                        "gt_cut": cut_str,
                        **res,
                        "rf_B_raw": str(r0.get("rf_B_pred", "N/A")),
                        "rf_B_consec3": str(r0.get("rf_B_consec3_pred", "N/A")),
                        "final_real": str(r0.get("final_real_pred", "N/A")),
                        "final_v3": str(r0.get("final_v3_pred", "N/A")),
                    }
                    k3_rows.append(row)

    # Write demo_pairs.md
    md = [
        "# Partner Demo Pairs (`demo_predict.py` — RAW & CRF 23)",
        "",
        "Three held-out partner pairs (`src_08.MP4`/`clip6_deletion.mp4`, `src_09.MP4`/`clip3_deletion.mp4`, `src_12.MP4`/`clip1_deletion.mp4`) run through `demo_predict.py` (`cnn_variant_a_sqrt.pt`, max 320px, 27 features, `T=32`, stride 8) in both **RAW** and **CRF 23** modes. True cut times come from `/Users/tahasmacbook/fyp_data/labels/real_edits_ground_truth.csv`; `RF B`, `final_real`, and `final_v3` labels come from `test_only_per_video_predictions_g0.csv`.",
        "",
        "| Pair | File (Role) | Mode | True Cut | `CNN A (sqrt)` Raw (Spans) | `CNN A (sqrt)` `consec3` (Spans) | `RF B` (raw / c3) | `final_real` | `final_v3` |",
        "| :--- | :--- | :---: | :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for r in k3_rows:
        md.append(
            f"| {r['pair']} | `{r['filename']}` ({r['role']}, {r['n_frames']}f @ {r['fps']:.1f}fps) | `{r['mode']}` | {r['gt_cut']} "
            f"| **{r['cnn_raw_pred']}** ({fmt_spans(r['cnn_raw_spans'])}) "
            f"| **{r['cnn_consec3_pred']}** ({fmt_spans(r['cnn_consec3_spans'])}) "
            f"| {r['rf_B_raw']} / {r['rf_B_consec3']} | {r['final_real']} | {r['final_v3']} |"
        )
    (REPORT_DIR / "demo_pairs.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (REPORT_DIR / "k3_demo_pairs.json").write_text(json.dumps(k3_rows, indent=2), encoding="utf-8")

    # --- K5: Time demo_predict.py on 10s clip and 60s clip ---
    with tempfile.TemporaryDirectory() as td:
        clip_60s = Path(td) / "bench_60s_waterfall02.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(CLIP_75S), "-t", "60", "-c", "copy", str(clip_60s)],
            check=True,
        )
        t10 = time_demo_predict(CLIP_10S)
        t60 = time_demo_predict(clip_60s)
        t60["source_clip"] = str(CLIP_75S) + " (first 60.0s stream-copy)"

    k5_out = {"clip_10s": t10, "clip_60s": t60}
    (REPORT_DIR / "k5_timing.json").write_text(json.dumps(k5_out, indent=2), encoding="utf-8")

    print("=== K3 Summary ===")
    for r in k3_rows:
        print(f"  {r['pair']} {r['filename']:19s} [{r['mode']:5s}] cut={r['gt_cut']:34s} | CNN raw={r['cnn_raw_pred']} ({fmt_spans(r['cnn_raw_spans'])}) | c3={r['cnn_consec3_pred']} ({fmt_spans(r['cnn_consec3_spans'])}) | RFB={r['rf_B_raw']}/{r['rf_B_consec3']} | fr={r['final_real']} | fv3={r['final_v3']}")
    print("\n=== K5 Timing & Peak Memory ===")
    print(f"  10s clip: {t10['wall_seconds']}s, max_rss={t10['max_rss_mb']} MB, peak_footprint={t10['peak_footprint_mb']} MB")
    print(f"  60s clip: {t60['wall_seconds']}s, max_rss={t60['max_rss_mb']} MB, peak_footprint={t60['peak_footprint_mb']} MB")


if __name__ == "__main__":
    main()
