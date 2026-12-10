#!/usr/bin/env bash
set -e
trap '' HUP

# Change directory to project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

export MODEL_SET="${MODEL_SET:-v5_twostage}"
export THRESHOLD_MODE="${THRESHOLD_MODE:-balanced}"
export MAX_DURATION_SEC="${MAX_DURATION_SEC:-60}"

echo "=== Starting All VideoGuard Demo Services ==="
echo "  MODEL_SET=$MODEL_SET | THRESHOLD_MODE=$THRESHOLD_MODE | MAX_DURATION_SEC=$MAX_DURATION_SEC"

# Check local MySQL availability (required by Express)
if command -v nc >/dev/null 2>&1; then
  if ! nc -z 127.0.0.1 3306 >/dev/null 2>&1; then
    echo "WARNING: Local MySQL does not appear to be listening on 127.0.0.1:3306."
    echo "         If Express fails DB queries, start MySQL (e.g., 'brew services start mysql')."
  fi
fi

# 1. Kill anything on ports 5001, 4000, 5173
echo "Stopping any existing processes on ports 5001, 4000, 5173..."
for PORT in 5001 4000 5173; do
  PIDS=$(lsof -ti :$PORT 2>/dev/null || true)
  if [ -n "$PIDS" ]; then
    echo "  Killing process(es) on port $PORT: $PIDS"
    echo "$PIDS" | xargs kill -9 2>/dev/null || true
  fi
done
sleep 1

# 2. Create logs/ directory
mkdir -p logs

# 3. Start Flask, Express, and Vite in background with logs
echo "Starting Flask AI service (port 5001, MODEL_SET=$MODEL_SET, THRESHOLD_MODE=$THRESHOLD_MODE)..."
nohup env HOST=127.0.0.1 PORT=5001 MODEL_SET="$MODEL_SET" THRESHOLD_MODE="$THRESHOLD_MODE" MAX_DURATION_SEC="$MAX_DURATION_SEC" PYTHONPATH=ai-service \
  ai-service/venv/bin/python ai-service/service/app.py > logs/flask.log 2>&1 &
disown $! 2>/dev/null || true

echo "Starting Express backend (port 4000)..."
(cd server && exec nohup env AI_SERVICE_URL=http://127.0.0.1:5001 node index.js > ../logs/express.log 2>&1) &
disown $! 2>/dev/null || true

echo "Starting Vite frontend (port 5173)..."
nohup node -e 'process.on("SIGHUP", ()=>{}); import("./node_modules/vite/bin/vite.js");' > logs/vite.log 2>&1 &
disown $! 2>/dev/null || true

# 4. Wait for services to initialize
echo "Waiting for services to initialize..."
for i in {1..25}; do
  if curl -s http://127.0.0.1:5001/health >/dev/null 2>&1 \
     && curl -s http://127.0.0.1:4000/api/health >/dev/null 2>&1 \
     && curl -s http://127.0.0.1:5173 >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

# 5. Print health JSONs
echo ""
echo "=== Health Checks ==="
echo "Flask Health JSON:"
curl -s http://127.0.0.1:5001/health || echo '{"error": "Failed to connect to Flask"}'
echo ""
echo "Express Health JSON:"
curl -s http://127.0.0.1:4000/api/health || echo '{"error": "Failed to connect to Express"}'
echo ""

# 6. Print service URLs and demo folder
echo ""
echo "=== Service URLs ==="
echo "  Frontend (open in browser): http://localhost:5173"
echo "  Express API:                http://127.0.0.1:4000"
echo "  Flask AI Service:           http://127.0.0.1:5001"
echo "  Demo Videos Folder:         ~/fyp_data/demo_videos/"
echo "  Stop All Services:          ./scripts/stop_all.sh"
echo "===================="
