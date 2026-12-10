# Video Tamper Detection Service - CPU-Only Production Dockerfile
FROM python:3.11-slim

# Install system runtime dependencies: ffmpeg for streaming decode & minimal graphics libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/ai-service

# Install pinned CPU-only Python dependencies
COPY requirements-prod.txt /app/ai-service/requirements-prod.txt
RUN pip install --no-cache-dir -r /app/ai-service/requirements-prod.txt

# Copy service code, pipelines, and frozen v5_two_stage model artifacts
COPY service /app/ai-service/service
COPY pipeline /app/ai-service/pipeline
COPY models/v5_two_stage/rf_candidate_model.pkl /app/ai-service/models/v5_two_stage/rf_candidate_model.pkl
COPY models/v5_two_stage/thresholds.json /app/ai-service/models/v5_two_stage/thresholds.json
COPY models/v5_two_stage/cut_detector.joblib /app/ai-service/models/v5_two_stage/cut_detector.joblib
COPY models/v5_two_stage/framedrop_detector.joblib /app/ai-service/models/v5_two_stage/framedrop_detector.joblib

# Environment configuration (CPU-only, balanced default, 60 s demo cap)
ENV PYTHONUNBUFFERED=1 \
    MODEL_SET=v5_twostage \
    THRESHOLD_MODE=balanced \
    PORT=5001 \
    MAX_UPLOAD_MB=500 \
    MAX_DURATION_SEC=60 \
    PYTHONPATH=/app/ai-service

EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:5001/health || exit 1

CMD ["python", "service/app.py"]
