#!/usr/bin/env bash
set -e
trap '' HUP

# Change directory to project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

echo "=== Starting All Services ==="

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
echo "Starting Flask AI service with MODEL_SET=v3..."
nohup env MODEL_SET=v3 PYTHONPATH=ai-service ai-service/venv/bin/python ai-service/service/app.py > logs/flask.log 2>&1 &
disown $! 2>/dev/null || true

echo "Starting Express backend..."
(cd server && exec nohup node index.js > ../logs/express.log 2>&1) &
disown $! 2>/dev/null || true

echo "Starting Vite frontend..."
nohup node -e 'process.on("SIGHUP", ()=>{}); import("./node_modules/vite/bin/vite.js");' > logs/vite.log 2>&1 &
disown $! 2>/dev/null || true

# 4. Wait for services to initialize
echo "Waiting for services to initialize..."
for i in {1..15}; do
  if curl -s http://localhost:5001/health >/dev/null 2>&1 && curl -s http://localhost:4000/api/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

# 5. Print the health JSON of Flask and Express
echo ""
echo "=== Health Checks ==="
echo "Flask Health JSON:"
curl -s http://localhost:5001/health || echo '{"error": "Failed to connect to Flask"}'
echo ""
echo "Express Health JSON:"
curl -s http://localhost:4000/api/health || echo '{"error": "Failed to connect to Express"}'
echo ""

# 6. Print the service URLs
echo ""
echo "=== Service URLs ==="
echo "  Flask AI Service:  http://localhost:5001"
echo "  Express API:       http://localhost:4000"
echo "  Vite Frontend:     http://localhost:5173"
echo "===================="
