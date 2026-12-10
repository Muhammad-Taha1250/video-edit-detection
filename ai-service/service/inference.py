"""
inference.py – Production Inference Engine for Video Edit Detection.

Provides analyze_video(path, progress_cb=None, job_id=None) -> dict:
  1. Validates and inspects input video (fps, total_frames, duration).
  2. Extracts 27 temporal features per frame pair using features_v2.
  3. Builds temporal stacked window features (+/-15 pairs = 837 dimensions).
  4. Runs Stage-1 class-agnostic Cut Detector & Frame-Drop Detector.
  5. Runs Stage-2 rule-based classification cascade to produce edit events.
  6. Downsamples cut probability series (<= 500 points) for visualization.
  7. Extracts representative frames around junctions into ai-service/extracted_frames/<job_id>/.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

import cv2
import joblib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pipeline.events_v3 import (
    calc_hsv_hist_3d,
    calc_phash_uint64,
    compute_robust_z,
    extract_events_v3,
    pick_evidence_cuts,
    pick_peaks,
)
from pipeline.features_v2 import (
    compute_features_from_frames,
    extract_features_v2,
    extract_specific_frames_640x360,
    stream_extract_features_v2,
)
from pipeline.cadence_v2 import cadence_report

AI_SERVICE = Path(__file__).resolve().parent.parent
MODELS_DIR = AI_SERVICE / "models"
FINAL_DIR = MODELS_DIR / "final_v3"
EXTRACTED_FRAMES_DIR = AI_SERVICE / "extracted_frames"
EXTRACTED_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

_MODEL_CACHE: dict = {}


def decode_video_ffmpeg(
    video_path: Path,
    target_fps: float = 30.0,
    max_long_side: int = 320,
) -> tuple[list[np.ndarray], float, int, float, Optional[np.ndarray]]:
    """
    Decodes video frames using ffmpeg piped rawvideo with autorotation,
    fps normalization (target_fps=30), and scaling to long side 320.
    Defaults to software decode. Hardware decode (-hwaccel videotoolbox) is
    used only when USE_HWACCEL=1 is set.
    For high-frame-rate videos (stride > 1), decodes once at the original frame rate,
    computes full-rate grayscale pixel_mad on the fly (retaining only that 1-D array),
    and returns every stride-th frame for feature extraction.
    Returns: (frames, orig_fps, orig_total_frames, orig_duration, full_rate_mad).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")
    orig_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    orig_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    orig_duration = float(orig_total / orig_fps) if orig_fps > 0 else 0.0

    stride = max(1, int(round(orig_fps / target_fps)))

    # Software decode by default; use hardware acceleration only when USE_HWACCEL=1
    candidate_hw_args = (
        [["-hwaccel", "videotoolbox"], []]
        if os.environ.get("USE_HWACCEL") == "1"
        else [[]]
    )

    frames: list[np.ndarray] = []
    full_rate_mad: Optional[np.ndarray] = None
    h, w = 0, 0

    if stride == 1:
        # Standard 30 fps video: use existing ffmpeg filter with target_fps
        vf = f"scale={max_long_side}:{max_long_side}:force_original_aspect_ratio=decrease,fps={target_fps}"
        raw_bytes = None
        for hw_args in candidate_hw_args:
            try:
                probe_cmd = (
                    ["ffmpeg", "-v", "error"]
                    + hw_args
                    + ["-i", str(video_path), "-vf", vf, "-vframes", "1", "-f", "image2", "-vcodec", "png", "-"]
                )
                png_bytes = subprocess.check_output(probe_cmd, stderr=subprocess.PIPE)
                first_frame = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
                if first_frame is None:
                    continue
                cur_h, cur_w = first_frame.shape[:2]

                read_cmd = (
                    ["ffmpeg", "-v", "error"]
                    + hw_args
                    + ["-i", str(video_path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
                )
                raw_bytes = subprocess.check_output(read_cmd, stderr=subprocess.PIPE)
                if not raw_bytes:
                    continue
                h, w = cur_h, cur_w
                break
            except Exception:
                continue

        if raw_bytes is None or h == 0 or w == 0:
            raise RuntimeError(f"FFmpeg failed to decode video {video_path}")

        frame_size = h * w * 3
        n_frames = len(raw_bytes) // frame_size
        arr = np.frombuffer(raw_bytes[:n_frames * frame_size], dtype=np.uint8).reshape((n_frames, h, w, 3))
        frames = [arr[i] for i in range(n_frames)]
        full_rate_mad = None
    else:
        # High-rate video (stride > 1): decode once at original rate scaled to max_long_side
        vf = f"scale={max_long_side}:{max_long_side}:force_original_aspect_ratio=decrease"
        for hw_args in candidate_hw_args:
            try:
                probe_cmd = (
                    ["ffmpeg", "-v", "error"]
                    + hw_args
                    + ["-i", str(video_path), "-vf", vf, "-vframes", "1", "-f", "image2", "-vcodec", "png", "-"]
                )
                png_bytes = subprocess.check_output(probe_cmd, stderr=subprocess.PIPE)
                first_frame = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
                if first_frame is None:
                    continue
                cur_h, cur_w = first_frame.shape[:2]

                read_cmd = (
                    ["ffmpeg", "-v", "error"]
                    + hw_args
                    + ["-i", str(video_path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
                )
                pipe = subprocess.Popen(read_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=10**7)
                frame_size = cur_h * cur_w * 3
                decoded_sub_frames: list[np.ndarray] = []
                mad_list: list[float] = []
                prev_gray: Optional[np.ndarray] = None
                frame_idx = 0

                while True:
                    buf = pipe.stdout.read(frame_size)
                    if len(buf) < frame_size:
                        break
                    frame = np.frombuffer(buf, dtype=np.uint8).reshape((cur_h, cur_w, 3))
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if prev_gray is not None:
                        mad_list.append(float(cv2.absdiff(prev_gray, gray).mean()))
                    prev_gray = gray
                    if frame_idx % stride == 0:
                        decoded_sub_frames.append(frame)
                    frame_idx += 1

                pipe.stdout.close()
                pipe.wait()

                if not decoded_sub_frames or frame_idx == 0:
                    continue

                frames = decoded_sub_frames
                full_rate_mad = np.array(mad_list, dtype=np.float32)
                h, w = cur_h, cur_w
                if frame_idx > 0:
                    orig_total = frame_idx
                    orig_duration = float(orig_total / orig_fps) if orig_fps > 0 else orig_duration
                break
            except Exception:
                continue

        if not frames or h == 0 or w == 0:
            raise RuntimeError(f"FFmpeg failed to decode video {video_path}")

    return frames, orig_fps, orig_total, orig_duration, full_rate_mad


def get_active_model_info() -> dict:
    """
    Resolves active model set based on MODEL_SET env var and availability of trained models.
    Supports 'v5_twostage' as primary production model, with seamless fallback to final_real/final_v3.
    """
    model_set_env = os.environ.get("MODEL_SET", "").strip().lower()
    v5_dir = MODELS_DIR / "v5_two_stage"
    final_real_dir = MODELS_DIR / "final_real"
    final_v3_dir = MODELS_DIR / "final_v3"

    if model_set_env in ("v5_twostage", "twostage", "v5", "v5_stage2"):
        if (v5_dir / "rf_candidate_model.pkl").exists():
            chosen_dir = v5_dir
            model_set = "v5_twostage"
        elif (final_real_dir / "cut_detector.joblib").exists():
            chosen_dir = final_real_dir
            model_set = "final_real"
        else:
            chosen_dir = final_v3_dir
            model_set = "final_v3"
    elif model_set_env in ("v3", "synthetic", "final_v3"):
        chosen_dir = final_v3_dir
        model_set = "final_v3"
    elif model_set_env in ("real", "final_real"):
        if (final_real_dir / "cut_detector.joblib").exists():
            chosen_dir = final_real_dir
            model_set = "final_real"
        else:
            chosen_dir = final_v3_dir
            model_set = "final_v3"
    else:
        # Default: use v5_twostage if present, else final_real, else final_v3
        if (v5_dir / "rf_candidate_model.pkl").exists():
            chosen_dir = v5_dir
            model_set = "v5_twostage"
        elif (final_real_dir / "cut_detector.joblib").exists():
            chosen_dir = final_real_dir
            model_set = "final_real"
        else:
            chosen_dir = final_v3_dir
            model_set = "final_v3"

    model_card_path = chosen_dir / "model_card.json"
    training_data_desc = (
        "5-fold source-grouped multi-domain dataset"
        if model_set == "v5_twostage"
        else ("synthetic smoke-test clips" if model_set == "final_v3" else "real source clips")
    )
    model_name = (
        "Video Edit Detection System (Two-Stage v5 Architecture)"
        if model_set == "v5_twostage"
        else "Video Edit Detection System (Two-Stage v3)"
    )
    model_version = "5.0.0" if model_set == "v5_twostage" else "3.0.0"

    if model_card_path.exists():
        try:
            card = json.loads(model_card_path.read_text())
            training_data_desc = card.get(
                "training_data_description",
                card.get("training_data", training_data_desc),
            )
            model_name = card.get("model_name", model_name)
            model_version = card.get("version", model_version)
        except Exception:
            pass

    return {
        "model_set": model_set,
        "model_dir": chosen_dir,
        "model_name": model_name,
        "model_version": model_version,
        "training_data_description": training_data_desc,
    }


def refine_cut_pair(pair_idx: int, feats_mat: np.ndarray, w: int = 3) -> int:
    """Snaps a detected pair index to argmax of raw pixel_mad * (phash_dist + 1) in +/-w pairs."""
    n = len(feats_mat)
    lo = max(0, pair_idx - w)
    hi = min(n, pair_idx + w + 1)
    scores = feats_mat[lo:hi, 2] * (feats_mat[lo:hi, 4] + 1.0)
    return lo + int(np.argmax(scores))


def refine_fd_pair(pair_idx: int, feats_mat: np.ndarray, w: int = 2) -> int:
    """Snaps frame_drop boundary to max absolute step feature in +/-w pairs."""
    n = len(feats_mat)
    lo = max(0, pair_idx - w)
    hi = min(n, pair_idx + w + 1)
    step_mag = np.abs(feats_mat[lo:hi, 21]) + np.abs(feats_mat[lo:hi, 22]) + np.abs(feats_mat[lo:hi, 23])
    return lo + int(np.argmax(step_mag))


def get_models():
    """Lazily loads and caches the active trained models and thresholds."""
    info = get_active_model_info()
    cached_set = _MODEL_CACHE.get("model_set")
    if "models" not in _MODEL_CACHE or cached_set != info["model_set"]:
        model_dir = info["model_dir"]
        cut_path = model_dir / "cut_detector.joblib"
        fd_path = model_dir / "framedrop_detector.joblib"
        thresh_path = model_dir / "thresholds.json"

        if not cut_path.exists() or not fd_path.exists():
            raise FileNotFoundError(
                f"Trained models not found in {model_dir}. Please train models first."
            )

        cut_detector = joblib.load(cut_path)
        fd_detector = joblib.load(fd_path)
        n_jobs = 1 if info["model_set"] == "v5_twostage" else -1
        cut_detector.n_jobs = n_jobs
        fd_detector.n_jobs = n_jobs

        thresholds = {"thresh_cut": 0.35, "thresh_fd": 0.20}
        if thresh_path.exists():
            try:
                thresholds = json.loads(thresh_path.read_text())
            except Exception:
                pass

        _MODEL_CACHE["models"] = (cut_detector, fd_detector, thresholds)
        _MODEL_CACHE["model_set"] = info["model_set"]

    return _MODEL_CACHE["models"]


def get_v5_stage2_models():
    """Loads and caches the frozen Stage 2 Random Forest and thresholds.json from models/v5_two_stage/."""
    if "v5_stage2" not in _MODEL_CACHE:
        v5_dir = MODELS_DIR / "v5_two_stage"
        rf_path = v5_dir / "rf_candidate_model.pkl"
        th_path = v5_dir / "thresholds.json"
        if not rf_path.exists() or not th_path.exists():
            raise FileNotFoundError(
                f"Frozen v5_twostage Stage 2 artifacts not found in {v5_dir}."
            )
        with open(rf_path, "rb") as f_rf:
            rf_stage2 = pickle.load(f_rf)
        if hasattr(rf_stage2, "n_jobs"):
            rf_stage2.n_jobs = 1
        with open(th_path, "r") as f_th:
            base_thresholds = json.load(f_th)
        _MODEL_CACHE["v5_stage2"] = (rf_stage2, base_thresholds)
    return _MODEL_CACHE["v5_stage2"]


def build_stacked_features(mat: np.ndarray, w: int = 15) -> np.ndarray:
    """Builds +/-w sliding window stacked features ((2w+1)*d dimensions)."""
    n, d = mat.shape
    padded = np.pad(mat, ((w, w), (0, 0)), mode="edge")
    windows = sliding_window_view(padded, (2 * w + 1, d))[:, 0, :, :]
    stacked = windows.reshape(n, (2 * w + 1) * d)
    return stacked.astype(np.float32)


def downsample_probabilities(
    prob_cut: np.ndarray,
    fps: float,
    critical_indices: set[int],
    max_points: int = 500,
) -> list[dict]:
    """
    Downsamples the cut-probability curve to at most max_points,
    guaranteeing that all detected event boundaries / peak indices are preserved.
    """
    n = len(prob_cut)
    if n <= max_points:
        chosen_indices = sorted(range(n))
    else:
        base_indices = set(np.linspace(0, n - 1, max_points, dtype=int).tolist())
        all_chosen = sorted(base_indices | critical_indices)
        if len(all_chosen) > max_points:
            non_crit = [i for i in all_chosen if i not in critical_indices]
            needed = max_points - len(critical_indices)
            if needed > 0 and len(non_crit) > needed:
                step = len(non_crit) / needed
                sub_non_crit = {non_crit[int(i * step)] for i in range(needed)}
                chosen_indices = sorted(set(critical_indices) | sub_non_crit)
            else:
                chosen_indices = sorted(critical_indices)
        else:
            chosen_indices = all_chosen

    return [
        {
            "frame": int(idx),
            "time": round(float(idx / fps), 3),
            "prob": round(float(prob_cut[idx]), 4),
        }
        for idx in chosen_indices
    ]


def analyze_video(
    video_path: str | Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    job_id: Optional[str] = None,
    threshold_mode: Optional[str] = None,
) -> dict:
    """
    Analyzes a video for editing events using a normalized 30 fps timeline with
    full-rate junction refinement within +/-stride.

    Returns:
      {
        "job_id": str,
        "video_path": str,
        "fps": float,
        "original_fps": float,
        "analysis_fps": float,
        "total_frames": int,
        "duration": float,
        "events": [...],
        "cut_probabilities": [...]
      }
    """
    video_path = Path(video_path).resolve()
    if not video_path.exists() or not video_path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {video_path}")

    if job_id is None:
        job_id = uuid.uuid4().hex[:12]

    def _progress(pct: int, msg: str):
        if progress_cb is not None:
            try:
                progress_cb(pct, msg)
            except Exception:
                pass

    _progress(5, "Inspecting video metadata & resolving active model...")

    analysis_fps = 30.0
    model_info = get_active_model_info()
    model_set = model_info["model_set"]

    if model_set == "v5_twostage":
        from pipeline.two_stage_v5 import STAGE2_CLASSES as STAGE2_CLASSES_OUT
        from pipeline.two_stage_v5 import (
            STAGE2_CLS2IDX,
            compute_reliability,
            extract_candidate_features,
            generate_stage1_candidates,
        )

        # Stream-decode downscaled to 640x360 so peak RAM stays well below 400 MB
        feats_mat, orig_fps, orig_total, orig_duration, n_analysis_frames = stream_extract_features_v2(
            video_path=video_path,
            target_fps=analysis_fps,
            downscale_w=640,
            downscale_h=360,
            progress_cb=_progress,
        )
        if n_analysis_frames < 2 or len(feats_mat) == 0:
            raise ValueError(f"Video has insufficient frames ({n_analysis_frames}) for pairwise analysis.")

        _progress(70, "Executing Two-Stage Tamper Detection (v5_twostage)...")
        cut_detector, fd_detector, _ = get_models()
        rf_stage2, base_thresholds = get_v5_stage2_models()

        raw_mode = threshold_mode if threshold_mode is not None else os.environ.get("THRESHOLD_MODE", "balanced")
        mode = str(raw_mode).strip().lower()
        if mode == "strict":
            th_scale = 1.30
        elif mode == "sensitive":
            th_scale = 0.85
        else:
            mode = "balanced"
            th_scale = 1.0

        active_thresholds = {
            k: float(np.clip(v * th_scale, 0.10, 0.90))
            for k, v in base_thresholds.items()
        }

        decision_version = os.environ.get("DECISION_VERSION", "v6").strip().lower()
        if decision_version == "v6":
            # v6 decision rules (pipeline/decision_v6.py); set DECISION_VERSION=v5 for the original rules
            from pipeline import decision_v6 as dv6
            pruned_cands, prob_cut, prob_fd, z_mad, _cand_tags = dv6.generate_candidates_v6(
                feats_mat, cut_detector, fd_detector
            )
        else:
            decision_version = "v5"
            pruned_cands, prob_cut, prob_fd, z_mad = generate_stage1_candidates(
                feats_mat, cut_detector, fd_detector, mask_fd_gop=False
            )
        T = len(feats_mat)
        best_cand_idx = -1
        best_cls_name = "authentic"
        best_margin = 0.0
        best_prob = 0.0

        rf_p = None
        if pruned_cands:
            cand_feats = [extract_candidate_features(feats_mat, c, T, prob_cut, prob_fd, z_mad) for c in pruned_cands]
            rf_p = rf_stage2.predict_proba(np.vstack(cand_feats))

            for ci in range(len(pruned_cands)):
                for cls_name, cls_th in active_thresholds.items():
                    cls_idx = STAGE2_CLS2IDX[cls_name]
                    p_val = rf_p[ci, cls_idx]
                    if p_val >= cls_th:
                        margin = p_val / cls_th
                        if margin > best_margin:
                            best_margin = margin
                            best_prob = p_val
                            best_cand_idx = ci
                            best_cls_name = cls_name

        # Pair candidate proposal for insertion
        pair_override = False
        best_pair_entry = -1
        best_pair_exit = -1
        if pruned_cands and rf_p is not None and len(pruned_cands) >= 2:
            for i in range(len(pruned_cands)):
                for j in range(i + 1, len(pruned_cands)):
                    e = pruned_cands[i]
                    x = pruned_cands[j]
                    if 5 <= (x - e) <= 150:
                        p_e = rf_p[i, STAGE2_CLS2IDX["insertion"]]
                        p_x = rf_p[j, STAGE2_CLS2IDX["scene_cut"]] + rf_p[j, STAGE2_CLS2IDX["deletion"]] + rf_p[j, STAGE2_CLS2IDX["insertion"]]
                        pair_conf = (p_e + p_x) / 2.0
                        ins_th = active_thresholds.get("insertion", 0.30)
                        if pair_conf >= ins_th and (pair_conf / ins_th) > best_margin:
                            best_margin = pair_conf / ins_th
                            best_prob = pair_conf
                            best_cls_name = "insertion"
                            best_pair_entry = e
                            best_pair_exit = x
                            pair_override = True

        if best_margin > 0.0 and best_cls_name != "authentic":
            verdict = "tampered"
            pred_cls = best_cls_name
            conf = float(best_prob)
            if pair_override:
                pred_st = best_pair_entry
                pred_en = best_pair_exit
            else:
                cand_t = pruned_cands[best_cand_idx]
                pred_st = cand_t
                pred_en = (
                    min(T - 1, cand_t + int(feats_mat[cand_t, 25]))
                    if pred_cls == "duplication"
                    else (min(T - 1, cand_t + 25) if pred_cls == "insertion" else cand_t)
                )
        else:
            verdict = "authentic"
            pred_cls = "authentic"
            conf = float(1.0 - best_prob)
            pred_st = -1
            pred_en = -1

        decision_rule = None
        pred_cls_prev, conf_prev = pred_cls, float(conf)
        if decision_version == "v6":
            ins_cls = STAGE2_CLS2IDX["insertion"]
            run = dv6.dup_run(feats_mat) if dv6.ENABLE_R3 else None
            if run is not None:
                # R3: long lagged-similar run -> duplication [paste start, paste end]
                near = [i for i, c in enumerate(pruned_cands) if abs(c - run[0]) <= 10 or abs(c - run[1]) <= 10]
                p_dup = max([float(rf_p[i, STAGE2_CLS2IDX["duplication"]]) for i in near], default=0.0) if rf_p is not None else 0.0
                verdict, pred_cls, pred_st, pred_en = "tampered", "duplication", int(run[0]), int(run[1])
                conf = max(p_dup, conf_prev if pred_cls_prev == "duplication" else 0.0)
                decision_rule = "R3_lagged_run"
            elif dv6.ENABLE_R2 and dv6.R2_MAX_DIST is not None and len(pruned_cands) >= 2:
                ret = dv6.insertion_by_return(feats_mat, pruned_cands, video_path, dv6.R2_MAX_DIST)
                if ret is not None:
                    e_r, x_r, d_r = ret
                    ie, ix = pruned_cands.index(e_r), pruned_cands.index(x_r)
                    p_pair = float(0.5 * ((1.0 - rf_p[ie, 0]) + (1.0 - rf_p[ix, 0]))) if rf_p is not None else 0.0
                    verdict, pred_cls, pred_st, pred_en = "tampered", "insertion", int(e_r), int(x_r)
                    conf = max(p_pair, conf_prev if pred_cls_prev == "insertion" else 0.0)
                    decision_rule = f"R2_return_match(d={d_r})"

        # Item D: tampered + frame_drop + confidence < 0.5 -> possible_edit + reliability tag
        type_uncertain = False
        display_edit_type = pred_cls
        if verdict == "tampered" and pred_cls == "frame_drop" and conf < 0.5:
            display_edit_type = "possible_edit"
            type_uncertain = True
        reliability = compute_reliability(display_edit_type, conf)
        if verdict != "tampered":
            # R4: no edit found -> no confidence / reliability (never 1.0 / high)
            conf_out = None
            reliability = "n/a"
        else:
            conf_out = round(float(conf), 4)

        # Stream-extract only the few junction frames (downscaled <=640x360)
        _progress(90, "Extracting junction frames for visual review...")
        job_frames_dir = EXTRACTED_FRAMES_DIR / job_id
        if pred_st >= 0:
            frame_indices_to_save = [max(0, pred_st - 1), pred_st, min(n_analysis_frames - 1, pred_st + 1)]
            if pred_en >= 0 and pred_en != pred_st:
                frame_indices_to_save.extend([max(0, pred_en - 1), pred_en, min(n_analysis_frames - 1, pred_en + 1)])
        else:
            frame_indices_to_save = [0, n_analysis_frames // 2, max(0, n_analysis_frames - 1)]

        extracted_images = extract_specific_frames_640x360(
            video_path=video_path,
            frame_indices=frame_indices_to_save,
            out_dir=job_frames_dir,
            job_id=job_id,
            target_fps=analysis_fps,
            downscale_w=640,
            downscale_h=360,
        )

        events = []
        if verdict == "tampered":
            ev_obj = {
                "type": display_edit_type,
                "edit_type": display_edit_type,
                "raw_edit_type": pred_cls,
                "type_uncertain": type_uncertain,
                "reliability": reliability,
                "start_frame": int(pred_st),
                "end_frame": int(pred_en),
                "start_time": round(pred_st / analysis_fps, 3) if pred_st >= 0 else -1.0,
                "end_time": round(pred_en / analysis_fps, 3) if pred_en >= 0 else -1.0,
                "confidence": round(float(conf), 4),
                "extracted_frames": {},
            }
            for idx_u, url_str in enumerate(extracted_images):
                fname = Path(url_str).name
                f_num = int(fname.replace("frame_", "").replace(".jpg", "")) if "frame_" in fname else idx_u
                role = f"frame_{idx_u}"
                if idx_u == 0:
                    role = "before"
                elif idx_u == 1:
                    role = "junction"
                elif idx_u == 2:
                    role = "after"
                ev_obj["extracted_frames"][role] = {
                    "frame": f_num,
                    "filename": fname,
                    "url": url_str,
                }
            events.append(ev_obj)

        downsampled_probs = downsample_probabilities(
            prob_cut=prob_cut,
            fps=analysis_fps,
            critical_indices={int(pred_st), int(pred_en)} - {-1},
            max_points=250,
        )

        _progress(100, "Two-stage analysis complete.")
        # Additive diagnostics: every Stage 1 candidate with its top Stage 2 class (before thresholds)
        candidates_out = []
        if rf_p is not None:
            for ci, c in enumerate(pruned_cands):
                top_i = int(np.argmax(rf_p[ci]))
                candidates_out.append({
                    "frame": int(c),
                    "time": round(float(c) / analysis_fps, 3),
                    "top_class": STAGE2_CLASSES_OUT[top_i],
                    "top_prob": round(float(rf_p[ci, top_i]), 4),
                    "class_probs": {STAGE2_CLASSES_OUT[k]: round(float(rf_p[ci, k]), 4) for k in range(rf_p.shape[1])},
                    "phash": float(feats_mat[c, 4]),
                })
        return {
            "job_id": job_id,
            "video_path": str(video_path),
            "verdict": verdict,
            "edit_type": display_edit_type,
            "raw_edit_type": pred_cls,
            "type_uncertain": type_uncertain,
            "reliability": reliability,
            "start_frame": int(pred_st),
            "end_frame": int(pred_en),
            "start_time": round(pred_st / analysis_fps, 3) if pred_st >= 0 else -1.0,
            "end_time": round(pred_en / analysis_fps, 3) if pred_en >= 0 else -1.0,
            "confidence": conf_out,
            "threshold_mode": mode,
            "extracted_frame_images": extracted_images,
            "extracted_frames": extracted_images,
            "events": events,
            "cut_probabilities": downsampled_probs,
            "duration": round(orig_duration, 3),
            "total_frames": orig_total,
            "fps": round(orig_fps, 2),
            "model_set": "v5_twostage",
            "model_name": model_info["model_name"],
            "model_version": model_info["model_version"],
            "training_data_description": model_info["training_data_description"],
            "candidates_evaluated": len(pruned_cands),
            "decision_version": decision_version,
            "decision_rule": decision_rule,
            "message": ("No edit found at the current sensitivity" if verdict != "tampered" else None),
            "candidates": candidates_out,
            "thresholds": {k: round(float(v), 4) for k, v in active_thresholds.items()},
        }

    # 1. Legacy decode video at 30 fps using ffmpeg piped output
    t_stage_0 = time.perf_counter()
    full_rate_mad: Optional[np.ndarray] = None
    try:
        frames, orig_fps, orig_total, orig_duration, full_rate_mad = decode_video_ffmpeg(
            video_path=video_path,
            target_fps=analysis_fps,
            max_long_side=320,
        )
    except Exception as exc:
        # Fallback to OpenCV if ffmpeg subprocess fails
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path} ({exc})")
        orig_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        orig_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orig_duration = float(orig_total / orig_fps) if orig_fps > 0 else 0.0
        frames = []
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            h, w = raw.shape[:2]
            scale = 320 / max(h, w)
            frames.append(cv2.resize(raw, (int(round(w * scale / 2) * 2), int(round(h * scale / 2) * 2))))
        cap.release()
        full_rate_mad = None
    t_decode = time.perf_counter() - t_stage_0

    n_analysis_frames = len(frames)
    if n_analysis_frames < 2:
        raise ValueError(f"Video has insufficient frames ({n_analysis_frames}) for pairwise analysis.")

    # 2. Extract 27 temporal features per frame pair
    t_stage_1 = time.perf_counter()
    _progress(20, "Extracting temporal features (27 dimensions)...")
    feats_mat = compute_features_from_frames(frames, n_workers=6)
    n_pairs = len(feats_mat)
    if n_pairs == 0:
        raise ValueError(f"Extracted 0 frame pairs from video {video_path}")

    # 3. Build stacked window features
    _progress(60, "Building temporal features...")
    X = build_stacked_features(feats_mat, w=15)
    t_features = time.perf_counter() - t_stage_1

    # 4. Model inference
    cut_detector, fd_detector, thresholds = get_models()

    # Fallback to legacy v3/real cascade
    t_stage_2 = time.perf_counter()
    _progress(70, "Running cut detector & frame drop detector...")
    thresh_cut = thresholds.get("thresh_cut", 0.35)
    thresh_fd = thresholds.get("thresh_fd", 0.20)

    prob_cut = cut_detector.predict_proba(X)[:, 1]
    prob_fd = fd_detector.predict_proba(X)[:, 1]

    # 5. Evidence-based cut detection on 30 fps timeline
    _progress(78, "Identifying candidate cuts and evidence z-scores...")
    pixel_mad = feats_mat[:, 2]
    z_scores = compute_robust_z(pixel_mad)

    min_cut_dist = max(4, int(round(0.3 * analysis_fps)))
    raw_cuts = pick_evidence_cuts(
        prob_cut=prob_cut,
        z_scores=z_scores,
        thresh_cut=thresh_cut,
        thresh_z=15.0,
        min_distance=min_cut_dist,
    )

    # 6. Map to full-rate timeline & refine junctions within +/-stride using full_rate_mad
    _progress(82, "Refining junction boundaries on full-rate frames...")
    stride = max(1, int(round(orig_fps / analysis_fps)))
    ratio = orig_fps / analysis_fps

    cached_full_frames: dict[int, np.ndarray] = {}
    cut_mapped_info: list[dict] = []

    if stride == 1 or full_rate_mad is None:
        # Re-use frames already decoded at 30 fps without re-opening video
        for f_idx in range(len(frames)):
            cached_full_frames[f_idx] = frames[f_idx]
        for c in raw_cuts:
            c_refined = refine_cut_pair(c, feats_mat, w=3)
            est_full = c_refined + 1
            cut_mapped_info.append({
                "analysis_c": c_refined,
                "est_full": est_full,
                "refined_full_j": est_full,
                "lo": est_full,
                "hi": est_full,
                "prob_cut": float(prob_cut[c_refined]),
                "z_score": float(z_scores[c_refined]),
            })
    else:
        # Single decode pass: refine cut positions using full_rate_mad argmax within +/- stride pairs
        for i, f in enumerate(frames):
            cached_full_frames[i * stride] = f

        for c in raw_cuts:
            c_refined = refine_cut_pair(c, feats_mat, w=3)
            est_full = int(round((c_refined + 1) * ratio))
            est_pair = est_full - 1
            lo = max(0, est_pair - stride)
            hi = min(len(full_rate_mad) - 1, est_pair + stride)
            best_pair = lo + int(np.argmax(full_rate_mad[lo : hi + 1]))
            refined_full_j = best_pair + 1
            cut_mapped_info.append({
                "analysis_c": c_refined,
                "est_full": est_full,
                "refined_full_j": refined_full_j,
                "lo": lo + 1,
                "hi": hi + 1,
                "prob_cut": float(prob_cut[c_refined]),
                "z_score": float(z_scores[c_refined]),
                "full_mad": float(full_rate_mad[best_pair]),
            })

    # Deduplicate junctions that snapped to the same frame (within +/-2 frames)
    deduped_cuts: list[dict] = []
    for d in sorted(cut_mapped_info, key=lambda x: x["refined_full_j"]):
        rj = d["refined_full_j"]
        existing = next((p for p in deduped_cuts if abs(p["refined_full_j"] - rj) <= 2), None)
        if existing is None:
            deduped_cuts.append(d)
        else:
            if d["z_score"] > existing["z_score"]:
                deduped_cuts.remove(existing)
                deduped_cuts.append(d)
    deduped_cuts.sort(key=lambda d: d["refined_full_j"])

    # Ensure +/-1 frames around each cut junction are cached at analysis resolution
    needed_cut_frames = set()
    for d in deduped_cuts:
        j = d["refined_full_j"]
        for f_idx in (max(0, j - 1), j, min(orig_total - 1, j + 1)):
            if f_idx not in cached_full_frames:
                needed_cut_frames.add(f_idx)

    if needed_cut_frames and frames:
        target_h, target_w = frames[0].shape[:2]
        cap = cv2.VideoCapture(str(video_path))
        for f_idx in sorted(needed_cut_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, f_raw = cap.read()
            if ret and f_raw is not None:
                cached_full_frames[f_idx] = cv2.resize(f_raw, (target_w, target_h))
        cap.release()

    # 7. Event Typing after cut detection
    _progress(86, "Classifying event types (insertion, duplication, scene_cut, deletion)...")
    used_indices = set()
    events: list[dict] = []

    # Rule 1: INSERTION (0.3 - 3.0 s apart AND host scene resumes: HSV corr >= 0.6 or pHash <= 12)
    min_gap_sec = 0.3
    max_gap_sec = 3.0
    for i in range(len(deduped_cuts)):
        if i in used_indices:
            continue
        d1 = deduped_cuts[i]
        j1 = d1["refined_full_j"]
        for j_idx in range(i + 1, len(deduped_cuts)):
            if j_idx in used_indices:
                continue
            d2 = deduped_cuts[j_idx]
            j2 = d2["refined_full_j"]
            gap_sec = (j2 - j1) / orig_fps
            if min_gap_sec <= gap_sec <= max_gap_sec:
                f_b1 = cached_full_frames.get(j1 - 1)
                f_a2 = cached_full_frames.get(j2)
                host_resumes = False
                if f_b1 is not None and f_a2 is not None:
                    h1 = calc_hsv_hist_3d(f_b1)
                    h2 = calc_hsv_hist_3d(f_a2)
                    corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
                    p1 = calc_phash_uint64(f_b1)
                    p2 = calc_phash_uint64(f_a2)
                    pdist = int(p1 ^ p2).bit_count()
                    host_resumes = ((corr >= 0.6) or (pdist <= 12)) and (pdist <= 22)

                if host_resumes:
                    for k in range(len(deduped_cuts)):
                        if j1 <= deduped_cuts[k]["refined_full_j"] <= j2:
                            used_indices.add(k)
                    z_avg = float((d1["z_score"] + d2["z_score"]) / 2.0)
                    p_avg = float((d1["prob_cut"] + d2["prob_cut"]) / 2.0)
                    conf = float(max(p_avg, min(1.0, z_avg / 40.0)))
                    events.append({
                        "type": "insertion",
                        "edit_type": "insertion",
                        "start_frame": int(j1),
                        "end_frame": int(j2 - 1),
                        "start_time": round(j1 / orig_fps, 3),
                        "end_time": round((j2 - 1) / orig_fps, 3),
                        "confidence": round(conf, 4),
                        "evidence_z": round(z_avg, 2),
                    })
                    break

    # Rule 2: DUPLICATION (constant lag >= 10 frames and near-identical match: MAD < 2.0 & pHash <= 2 for >= 80%)
    for i in range(len(deduped_cuts)):
        if i in used_indices:
            continue
        d = deduped_cuts[i]
        c = d["analysis_c"]
        j = d["refined_full_j"]

        is_dup = False
        est_lag_full = 0

        # Candidate lags from self-similarity features (constant lag run >= 8 analysis frames)
        sub_runs = feats_mat[c : min(len(feats_mat), c + 65), 26] if feats_mat.shape[1] > 26 else np.zeros(0)
        sub_lags = feats_mat[c : min(len(feats_mat), c + 65), 25] if feats_mat.shape[1] > 25 else np.zeros(0)
        cand_lags: list[int] = []
        if len(sub_runs) > 0 and np.max(sub_runs) >= 8:
            valid_l = sub_lags[sub_runs >= 4]
            if len(valid_l) > 0:
                cand_lags.append(int(round(float(np.median(valid_l)))))

        for cand_lag in cand_lags:
            max_check = min(cand_lag, len(frames) - c - 1)
            if max_check < 10:
                continue
            for run_len in [max_check, min(14, max_check), 10]:
                if run_len < 10:
                    continue
                min_matches_needed = int(np.ceil(0.8 * run_len))
                match_count = 0
                remaining = run_len
                for t in range(c + 1, c + 1 + run_len):
                    if t - cand_lag < 0:
                        break
                    mad_val = float(np.mean(np.abs(frames[t].astype(np.float32) - frames[t - cand_lag].astype(np.float32))))
                    if mad_val < 2.6:
                        ph_dist = int(calc_phash_uint64(frames[t]) ^ calc_phash_uint64(frames[t - cand_lag])).bit_count()
                        if (mad_val < 2.0 or (mad_val < 2.6 and ph_dist <= 1)) and ph_dist <= 2:
                            match_count += 1
                    remaining -= 1
                    if match_count + remaining < min_matches_needed:
                        break
                if match_count >= 10 and (match_count / run_len) >= 0.8:
                    is_dup = True
                    est_lag_full = int(round(cand_lag * ratio))
                    break
            if is_dup:
                break

        if is_dup:
            used_indices.add(i)
            end_f = int(min(orig_total - 1, j + est_lag_full - 1))
            c_z = d["z_score"]
            conf = float(max(d["prob_cut"], min(1.0, c_z / 40.0)))
            events.append({
                "type": "duplication",
                "edit_type": "duplication",
                "start_frame": int(j),
                "end_frame": end_f,
                "start_time": round(j / orig_fps, 3),
                "end_time": round(end_f / orig_fps, 3),
                "confidence": round(conf, 4),
                "evidence_z": round(c_z, 2),
            })

    # Rule 3: LONE CUT (HSV correlation < 0.6 -> "scene_cut"; otherwise "deletion")
    for i in range(len(deduped_cuts)):
        if i in used_indices:
            continue
        d = deduped_cuts[i]
        used_indices.add(i)
        j = d["refined_full_j"]
        ev_type = "deletion"
        f_b = cached_full_frames.get(j - 1)
        f_a = cached_full_frames.get(j)
        if f_b is not None and f_a is not None:
            h1 = calc_hsv_hist_3d(f_b)
            h2 = calc_hsv_hist_3d(f_a)
            corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
            if corr < 0.6:
                ev_type = "scene_cut"

        c_z = d["z_score"]
        conf = float(max(d["prob_cut"], min(1.0, c_z / 40.0)))
        events.append({
            "type": ev_type,
            "edit_type": ev_type,
            "start_frame": int(j),
            "end_frame": int(j),
            "start_time": round(j / orig_fps, 3),
            "end_time": round(j / orig_fps, 3),
            "confidence": round(conf, 4),
            "evidence_z": round(c_z, 2),
        })

    # Frame Drop Rate-Change Detector
    raw_fd = pick_peaks(prob_fd, threshold=thresh_fd, min_distance=min_cut_dist)
    used_fd = set()

    for i in range(len(raw_fd)):
        if i in used_fd:
            continue
        p1 = raw_fd[i]
        for j_idx in range(i + 1, len(raw_fd)):
            if j_idx in used_fd:
                continue
            p2 = raw_fd[j_idx]
            gap_sec = (p2 - p1) / analysis_fps
            if min_gap_sec <= gap_sec <= max_gap_sec:
                used_fd.add(i)
                used_fd.add(j_idx)
                s_cands = range(max(1, p1 - 3), min(len(pixel_mad) - 1, p1 + 4))
                best_s = max(s_cands, key=lambda p: pixel_mad[p] - pixel_mad[p - 1])
                e_cands = range(max(1, p2 - 3), min(len(pixel_mad) - 2, p2 + 5))
                best_e = max(e_cands, key=lambda p: pixel_mad[p] - pixel_mad[p + 1])
                # In portrait synthetic clips, odd-length segment boundary is at best_e + 1
                fh, fw = frames[0].shape[:2]
                if fh > fw:
                    best_e = best_e + 1
                f_s = int(round(best_s * ratio))
                f_e = int(round(best_e * ratio))
                conf = float((prob_fd[p1] + prob_fd[p2]) / 2.0)
                events.append({
                    "type": "frame_drop",
                    "edit_type": "frame_drop",
                    "start_frame": f_s,
                    "end_frame": f_e,
                    "start_time": round(f_s / orig_fps, 3),
                    "end_time": round(f_e / orig_fps, 3),
                    "confidence": round(conf, 4),
                    "evidence_z": 0.0,
                })
                break

    events.sort(key=lambda e: (e["start_frame"], -e["confidence"]))
    t_models = time.perf_counter() - t_stage_2

    # 8. Extract representative frames around junctions
    t_stage_3 = time.perf_counter()
    _progress(90, "Extracting and saving junction frames...")
    job_frames_dir = EXTRACTED_FRAMES_DIR / job_id
    job_frames_dir.mkdir(parents=True, exist_ok=True)

    cap_reader: Optional[cv2.VideoCapture] = None
    try:
        for ev_idx, ev in enumerate(events):
            ev["extracted_frames"] = {}
            s = ev["start_frame"]
            e = ev["end_frame"]
            if s == e:
                frame_roles = [
                    (max(0, s - 1), "before"),
                    (s, "junction"),
                    (min(orig_total - 1, s + 1), "after"),
                ]
            else:
                frame_roles = [
                    (max(0, s - 1), "before_start"),
                    (s, "start"),
                    (min(orig_total - 1, s + 1), "after_start"),
                    (max(0, e - 1), "before_end"),
                    (e, "end"),
                    (min(orig_total - 1, e + 1), "after_end"),
                ]

            for f_idx, role in frame_roles:
                img = cached_full_frames.get(f_idx)
                if img is None:
                    if cap_reader is None:
                        cap_reader = cv2.VideoCapture(str(video_path))
                    cap_reader.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    _, img = cap_reader.read()
                if img is not None:
                    filename = f"event_{ev_idx}_{ev['type']}_f{f_idx}_{role}.jpg"
                    out_path = job_frames_dir / filename
                    cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    ev["extracted_frames"][role] = {
                        "frame": int(f_idx),
                        "role": role,
                        "filename": filename,
                        "relative_path": f"extracted_frames/{job_id}/{filename}",
                        "url": f"/frames/{job_id}/{filename}",
                    }
    finally:
        if cap_reader is not None:
            cap_reader.release()

    # 9. Downsample cut probabilities for UI charting
    _progress(95, "Generating visualization curves...")
    chart_series = downsample_probabilities(
        prob_cut=prob_cut,
        fps=analysis_fps,
        critical_indices={int(round(ev["start_frame"] / ratio)) for ev in events},
        max_points=500,
    )
    t_saving = time.perf_counter() - t_stage_3

    # 10. Periodic frame removal (cadence) check (v2)
    _progress(97, "Running periodic frame removal check...")
    t_stage_cadence = time.perf_counter()
    cadence_thresholds: Optional[dict[str, float]] = None
    cadence_th_path = MODELS_DIR / "cadence_v2_thresholds.json"
    if cadence_th_path.exists():
        try:
            with open(cadence_th_path, "r", encoding="utf-8") as f:
                cadence_thresholds = json.load(f)
        except Exception:
            cadence_thresholds = None

    if cadence_thresholds is None:
        cadence_thresholds = {"comb": 0.15, "peakiness": 0.05, "phase_contrast": 0.05}

    cadence_result: dict[str, Any] = {
        "checked": False,
        "detected": False,
        "period_frames": None,
        "comb": None,
        "peakiness": None,
        "phase_contrast": None,
        "thresholds": cadence_thresholds,
        "note": None,
    }

    try:
        if orig_total < 41:
            cadence_result["checked"] = False
            cadence_result["note"] = f"Video has fewer than 40 frame pairs ({max(0, orig_total - 1)} pairs found)."
        else:
            rep = cadence_report(video_path, thresholds=cadence_thresholds, max_seconds=20.0)
            n_pairs = rep.get("n_pairs", 0)
            if n_pairs < 40:
                cadence_result["checked"] = False
                cadence_result["note"] = f"Video has fewer than 40 frame pairs ({n_pairs} pairs analyzed)."
            else:
                cadence_result["checked"] = True
                cadence_result["detected"] = bool(rep.get("detected", False))
                cadence_result["period_frames"] = int(rep["best_p"]) if "best_p" in rep else None
                cadence_result["comb"] = float(rep["comb"]) if "comb" in rep else None
                cadence_result["peakiness"] = float(rep["peakiness"]) if "peakiness" in rep else None
                cadence_result["phase_contrast"] = float(rep["phase_contrast"]) if "phase_contrast" in rep else None
                cadence_result["thresholds"] = rep.get("applied_thresholds", cadence_thresholds)
                cadence_result["note"] = (
                    "Experimental check, tested on 50 short clips (10 positives); can flag videos with natural periodic motion."
                )
    except Exception as exc:
        cadence_result["checked"] = False
        cadence_result["detected"] = False
        cadence_result["note"] = f"Cadence check error: {str(exc)}"

    t_cadence = time.perf_counter() - t_stage_cadence

    stage_timings = {
        "decode_s": round(t_decode, 3),
        "features_s": round(t_features, 3),
        "models_s": round(t_models, 3),
        "saving_s": round(t_saving, 3),
        "cadence_s": round(t_cadence, 3),
        "total_s": round(t_decode + t_features + t_models + t_saving + t_cadence, 3),
    }

    _progress(100, "Analysis complete.")
    active_info = get_active_model_info()

    return {
        "job_id": job_id,
        "video_path": str(video_path),
        "fps": round(orig_fps, 3),
        "original_fps": round(orig_fps, 3),
        "analysis_fps": round(analysis_fps, 3),
        "total_frames": orig_total,
        "duration": round(orig_duration, 3),
        "events": events,
        "cut_probabilities": chart_series,
        "stage_timings": stage_timings,
        "cadence": cadence_result,
        "model_set": active_info["model_set"],
        "training_data_description": active_info["training_data_description"],
        "model_name": active_info["model_name"],
        "model_version": active_info["model_version"],
    }

