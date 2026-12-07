#!/bin/bash
set -e
cd "$(dirname "$0")"
PYTHON_BIN=""
for candidate in python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3,11))'; then PYTHON_BIN="$candidate"; break; fi
done
if [ -z "$PYTHON_BIN" ]; then echo "Python 3.11 or newer is required."; read -r; exit 1; fi
[ -d .venv ] || "$PYTHON_BIN" -m venv .venv
source .venv/bin/activate
python -m pip --disable-pip-version-check install -r requirements.txt
python -c 'from database import init_db; init_db(); from seed_data import reset_demo_data; from sqlalchemy import select,func; from database import SessionLocal,Memory; s=SessionLocal(); n=s.scalar(select(func.count()).select_from(Memory)); s.close(); reset_demo_data() if not n else None'
streamlit run app.py --server.headless true &
APP_PID=$!
cleanup() { kill "$APP_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
for attempt in $(seq 1 60); do
  if curl -fsS "http://localhost:8501/_stcore/health" >/dev/null 2>&1; then
    open "http://localhost:8501" 2>/dev/null || true
    break
  fi
  sleep 1
done
wait "$APP_PID"
