#!/usr/bin/env python3
"""
standalone_predict.py
Standalone tamper detection inference script (independent of Flask).

Usage via CLI:
    python ai-service/service/standalone_predict.py /path/to/video.mp4

Usage via Python API:
    from service.standalone_predict import predict_video
    result = predict_video("/path/to/video.mp4")
    print(result)

Returns:
    {
        "video": "/path/to/video.mp4",
        "verdict": "tampered" | "authentic",
        "edit_type": "authentic" | "scene_cut" | "insertion" | "deletion" | "duplication" | "frame_drop",
        "start_frame": int,
        "end_frame": int,
        "confidence": float,
        "candidates_evaluated": int
    }
"""

from __future__ import annotations
import os, sys, json, pickle, argparse
from pathlib import Path
import numpy as np

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from service.inference import get_models, get_v5_stage2_models
from pipeline.features_v2 import stream_extract_features_v2
from pipeline.two_stage_v5 import (
    STAGE2_CLASSES,
    STAGE2_CLS2IDX,
    compute_reliability,
    extract_candidate_features,
    generate_stage1_candidates,
)

MODEL_DIR = AI_SERVICE_DIR / "models" / "v5_two_stage"


def load_production_models():
    """Loads Stage 1 detectors, Stage 2 RF classifier, and calibrated thresholds."""
    cut_det, fd_det, _ = get_models()
    rf_stage2, thresholds = get_v5_stage2_models()
    return cut_det, fd_det, rf_stage2, thresholds


def predict_video(video_path: str | Path, threshold_mode: str = "balanced") -> dict:
    """
    Performs full streaming two-stage tamper detection on a video file.
    """
    vpath = Path(video_path).resolve()
    if not vpath.exists():
        return {
            "video": str(vpath),
            "verdict": "error",
            "edit_type": "unknown",
            "reliability": "low",
            "threshold_mode": threshold_mode,
            "start_frame": -1,
            "end_frame": -1,
            "confidence": 0.0,
            "error": f"File not found: {vpath}"
        }

    cut_det, fd_det, rf_stage2, base_thresholds = load_production_models()

    mode = str(threshold_mode or os.environ.get("THRESHOLD_MODE", "balanced")).strip().lower()
    if mode == "strict":
        th_scale = 1.30
    elif mode == "sensitive":
        th_scale = 0.85
    else:
        mode = "balanced"
        th_scale = 1.0

    thresholds = {
        k: float(np.clip(v * th_scale, 0.10, 0.90))
        for k, v in base_thresholds.items()
    }

    # 1. Stream-decode downscaled to 640x360 and extract 27 temporal features
    feats, fps, total_frames, duration, n_analyzed = stream_extract_features_v2(
        vpath, target_fps=30.0, downscale_w=640, downscale_h=360
    )
    if n_analyzed < 15 or len(feats) == 0:
        return {
            "video": str(vpath),
            "verdict": "authentic",
            "edit_type": "authentic",
            "reliability": "high",
            "threshold_mode": mode,
            "start_frame": -1,
            "end_frame": -1,
            "confidence": 1.0,
            "candidates_evaluated": 0,
            "note": "Video too short (<15 frames)"
        }

    T = len(feats)

    # 2. Stage 1 Candidate Generator
    pruned_cands, prob_cut, prob_fd, z_mad = generate_stage1_candidates(feats, cut_det, fd_det, mask_fd_gop=False)
    
    if not pruned_cands:
        return {
            "video": str(vpath),
            "verdict": "authentic",
            "edit_type": "authentic",
            "reliability": "high",
            "threshold_mode": mode,
            "start_frame": -1,
            "end_frame": -1,
            "confidence": 1.0,
            "candidates_evaluated": 0
        }
        
    # 4. Extract cross-junction & motion-continuity features
    cand_feats = [extract_candidate_features(feats, c, T, prob_cut, prob_fd, z_mad) for c in pruned_cands]
    rf_probs = rf_stage2.predict_proba(np.vstack(cand_feats))
    
    # 5. Margined decision rule with calibrated per-class thresholds
    best_cand_idx = -1
    best_cls_name = "authentic"
    best_margin = 0.0
    best_prob = 0.0
    
    for ci in range(len(pruned_cands)):
        for cls_name, cls_th in thresholds.items():
            cls_idx = STAGE2_CLS2IDX[cls_name]
            p_val = rf_probs[ci, cls_idx]
            if p_val >= cls_th:
                margin = p_val / cls_th
                if margin > best_margin:
                    best_margin = margin
                    best_prob = p_val
                    best_cand_idx = ci
                    best_cls_name = cls_name
                    
    # Pair candidate check for insertion
    pair_override = False
    best_pair_entry = -1
    best_pair_exit = -1
    for i in range(len(pruned_cands)):
        for j in range(i + 1, len(pruned_cands)):
            e = pruned_cands[i]
            x = pruned_cands[j]
            if 5 <= (x - e) <= 150:
                p_e = rf_probs[i, STAGE2_CLS2IDX["insertion"]]
                p_x = rf_probs[j, STAGE2_CLS2IDX["scene_cut"]] + rf_probs[j, STAGE2_CLS2IDX["deletion"]] + rf_probs[j, STAGE2_CLS2IDX["insertion"]]
                pair_conf = (p_e + p_x) / 2.0
                if pair_conf >= thresholds.get("insertion", 0.30) and (pair_conf / thresholds.get("insertion", 0.30)) > best_margin:
                    best_margin = pair_conf / thresholds.get("insertion", 0.30)
                    best_prob = pair_conf
                    best_cls_name = "insertion"
                    best_pair_entry = e
                    best_pair_exit = x
                    pair_override = True
                    
    if best_margin > 0.0 and best_cls_name != "authentic":
        pred_cls = best_cls_name
        conf = float(best_prob)
        if pair_override:
            pred_st = best_pair_entry
            pred_en = best_pair_exit
        else:
            cand_t = pruned_cands[best_cand_idx]
            pred_st = cand_t
            if pred_cls == "duplication":
                pred_en = min(T - 1, cand_t + int(feats[cand_t, 25]))
            elif pred_cls == "insertion":
                pred_en = min(T - 1, cand_t + 25)
            else:
                pred_en = cand_t
        verdict = "tampered"
    else:
        pred_cls = "authentic"
        conf = float(1.0 - best_prob)
        pred_st = -1
        pred_en = -1
        verdict = "authentic"

    type_uncertain = False
    display_edit_type = pred_cls
    if verdict == "tampered" and pred_cls == "frame_drop" and conf < 0.5:
        display_edit_type = "possible_edit"
        type_uncertain = True
    reliability = compute_reliability(display_edit_type, conf)

    return {
        "video": str(vpath),
        "verdict": verdict,
        "edit_type": display_edit_type,
        "raw_edit_type": pred_cls,
        "type_uncertain": type_uncertain,
        "reliability": reliability,
        "threshold_mode": mode,
        "start_frame": int(pred_st),
        "end_frame": int(pred_en),
        "confidence": round(float(conf), 4),
        "candidates_evaluated": len(pruned_cands)
    }

def main():
    parser = argparse.ArgumentParser(description="Standalone Tamper Detection Inference")
    parser.add_argument("video_path", type=str, help="Path to input video file")
    args = parser.parse_args()
    
    res = predict_video(args.video_path)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
