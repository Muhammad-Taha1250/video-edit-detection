"""
app.py – Flask HTTP Service for Video Edit Detection (Port 5001).

Endpoints:
  GET  /health                      Service health and status
  POST /analyze                     Start async video analysis: {video_path, job_id}
  GET  /jobs/<job_id>               Poll analysis status, progress, and results
  GET  /frames/<job_id>/<filename>  Serve extracted event junction frames
"""

from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from werkzeug.utils import secure_filename

_HERE = Path(__file__).resolve().parent
AI_SERVICE = _HERE.parent
if str(AI_SERVICE) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE))

from service.inference import (
    EXTRACTED_FRAMES_DIR,
    analyze_video,
    get_active_model_info,
    get_models,
)

app = Flask(__name__)
CORS(app)

# Upload size & duration constraints (60 s demo cap by default)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", "500")) * 1024 * 1024
MAX_DURATION_SEC = int(os.environ.get("MAX_DURATION_SEC", "60"))
UPLOAD_TMP_DIR = Path(os.environ.get("UPLOAD_TMP_DIR", "/tmp/videoguard_uploads"))
UPLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_THRESHOLD_MODE = os.environ.get("THRESHOLD_MODE", "balanced").strip().lower()
if DEFAULT_THRESHOLD_MODE not in ("strict", "balanced", "sensitive"):
    DEFAULT_THRESHOLD_MODE = "balanced"

# In-memory job registry
jobs: dict[str, dict[str, Any]] = {}
jobs_lock = threading.Lock()


def _process_job(
    job_id: str,
    video_path: str,
    threshold_mode: str = "balanced",
    cleanup_after: bool = False,
):
    """Worker task executed in background thread."""
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id]["status"] = "processing"
            jobs[job_id]["progress"] = 5

    def progress_callback(pct: int, msg: str):
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]["progress"] = pct

    try:
        result = analyze_video(
            video_path=video_path,
            progress_cb=progress_callback,
            job_id=job_id,
            threshold_mode=threshold_mode,
        )
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]["status"] = "completed"
                jobs[job_id]["progress"] = 100
                jobs[job_id]["result"] = result
                jobs[job_id]["error"] = None
    except Exception as exc:
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]["status"] = "failed"
                jobs[job_id]["progress"] = 0
                jobs[job_id]["error"] = str(exc)
    finally:
        if cleanup_after:
            try:
                Path(video_path).unlink(missing_ok=True)
            except Exception:
                pass


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint confirming service status and model readiness."""
    models_ready = False
    info = get_active_model_info()
    try:
        get_models()
        if info["model_set"] == "v5_twostage":
            from service.inference import get_v5_stage2_models
            get_v5_stage2_models()
        models_ready = True
    except Exception:
        models_ready = False

    return jsonify({
        "status": "ok",
        "service": "video-edit-detection-ai",
        "version": info.get("model_version", "3.0.0"),
        "models_loaded": models_ready,
        "model_set": info["model_set"],
        "default_threshold_mode": DEFAULT_THRESHOLD_MODE,
        "max_duration_sec": MAX_DURATION_SEC,
        "training_data_description": info["training_data_description"],
    }), 200


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Starts an asynchronous video analysis job.
    Accepts either:
      - JSON: { "video_path": "...", "job_id": "..." (optional), "threshold_mode": "..." (optional) }
      - multipart/form-data: file under field 'video' or 'file' (used by remote Express backend)
    """
    cleanup_after = False
    uploaded_file = request.files.get("video") or request.files.get("file")

    if uploaded_file is not None:
        raw_job_id = request.form.get("job_id")
        if not raw_job_id or not str(raw_job_id).strip():
            job_id = uuid.uuid4().hex[:12]
        else:
            job_id = str(raw_job_id).strip()
        safe_name = secure_filename(uploaded_file.filename or "upload.mp4") or "upload.mp4"
        v_path = (UPLOAD_TMP_DIR / f"{job_id}_{safe_name}").resolve()
        uploaded_file.save(str(v_path))
        cleanup_after = True
        raw_path = safe_name
        req_threshold_mode = request.form.get("threshold_mode")
    else:
        data = request.get_json(silent=True)
        if not data or "video_path" not in data:
            return jsonify({
                "error": "Invalid request. Provide multipart 'video' file or JSON body with 'video_path'."
            }), 400

        raw_path = data.get("video_path")
        if not raw_path or not isinstance(raw_path, str) or not raw_path.strip():
            return jsonify({"error": "Field 'video_path' must be a non-empty string."}), 400

        v_path = Path(raw_path).expanduser().resolve()
        if not v_path.exists() or not v_path.is_file():
            return jsonify({
                "error": f"Video file not found at path: {raw_path}"
            }), 400

        job_id = data.get("job_id")
        if not job_id or not isinstance(job_id, str) or not job_id.strip():
            job_id = uuid.uuid4().hex[:12]
        else:
            job_id = job_id.strip()
        req_threshold_mode = data.get("threshold_mode")

    # Probe readability with OpenCV
    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        cap.release()
        if cleanup_after:
            v_path.unlink(missing_ok=True)
        return jsonify({
            "error": f"Cannot open video file (unsupported format or corrupted): {raw_path}"
        }), 400
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    duration = frame_count / fps if fps > 0 else 0.0
    cap.release()

    if frame_count < 2:
        if cleanup_after:
            v_path.unlink(missing_ok=True)
        return jsonify({
            "error": f"Video has {frame_count} frames; minimum 2 frames required for edit detection."
        }), 400

    max_dur = int(os.environ.get("MAX_DURATION_SEC", str(MAX_DURATION_SEC)))
    if duration > max_dur:
        if cleanup_after:
            v_path.unlink(missing_ok=True)
        return jsonify({
            "error": f"Video duration ({duration:.1f} s) exceeds maximum allowed limit of {max_dur} s."
        }), 400

    default_mode = os.environ.get("THRESHOLD_MODE", DEFAULT_THRESHOLD_MODE).strip().lower()
    if default_mode not in ("strict", "balanced", "sensitive"):
        default_mode = "balanced"
    threshold_mode = str(req_threshold_mode or default_mode).strip().lower()
    if threshold_mode not in ("strict", "balanced", "sensitive"):
        threshold_mode = "balanced"

    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "status": "pending",
            "progress": 0,
            "result": None,
            "error": None,
            "created_at": time.time(),
            "video_path": str(v_path),
            "threshold_mode": threshold_mode,
        }

    worker = threading.Thread(
        target=_process_job,
        args=(job_id, str(v_path), threshold_mode, cleanup_after),
        daemon=True,
    )
    worker.start()

    info = get_active_model_info()

    return jsonify({
        "job_id": job_id,
        "status": "pending",
        "message": "Analysis started in background.",
        "model_set": info["model_set"],
        "threshold_mode": threshold_mode,
        "training_data_description": info["training_data_description"],
    }), 202


@app.route("/jobs/<job_id>", methods=["GET"])
def get_job(job_id: str):
    """Returns the current status, progress, and results (if ready) for a job."""
    with jobs_lock:
        job = jobs.get(job_id)

    if job is None:
        return jsonify({
            "error": f"Job not found: '{job_id}'"
        }), 404

    return jsonify({
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "result": job["result"],
        "error": job["error"],
    }), 200


@app.route("/frames/<job_id>/<filename>", methods=["GET"])
def get_frame(job_id: str, filename: str):
    """Serves an extracted junction JPG frame."""
    target_dir = EXTRACTED_FRAMES_DIR / job_id
    target_file = target_dir / filename

    if not target_file.exists() or not target_file.is_file():
        return jsonify({
            "error": f"Frame '{filename}' not found for job '{job_id}'"
        }), 404

    return send_from_directory(str(target_dir), filename, mimetype="image/jpeg")


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 5001))
    print(f"Starting Video Edit Detection AI Service on {host}:{port}...")
    app.run(host=host, port=port, debug=False, threaded=True)

