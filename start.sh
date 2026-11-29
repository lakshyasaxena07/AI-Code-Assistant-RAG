#!/bin/bash
set -e

# Start FastAPI in the background (NO reload in production!)
cd /app/backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

# Wait (up to ~120s: first start downloads the embedding model) for the backend
for i in $(seq 1 120); do
  if python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/health', timeout=2)" 2>/dev/null; then
    echo "Backend is up"
    break
  fi
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "Backend exited during startup" >&2
    exit 1
  fi
  sleep 1
done

cd /app/frontend
exec streamlit run app.py --server.port=7860 --server.address=0.0.0.0
