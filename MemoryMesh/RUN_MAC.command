#!/bin/bash
# MemoryMesh one-click launcher for macOS. Double-click, or run:  ./RUN_MAC.command
cd "$(dirname "$0")" || exit 1
echo "=== MemoryMesh launcher (macOS) ==="

# 1. Find Python 3.11+
PY=""
for c in python3.13 python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)' 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "ERROR: Python 3.11 or newer was not found."
  echo "Install it from https://www.python.org/downloads/macos/ (or: brew install python@3.12) and run this file again."
  read -r -p "Press Enter to close..."; exit 1
fi
echo "Using $($PY --version)"

# 2. Virtual environment
if [ ! -d ".venv" ]; then echo "Creating virtual environment..."; "$PY" -m venv .venv || { echo "venv creation failed"; read -r -p "Press Enter..."; exit 1; }; fi
source .venv/bin/activate

# 3. Dependencies (only reinstalled when requirements.txt changes)
if [ ! -f ".venv/.deps_ok" ] || [ requirements.txt -nt ".venv/.deps_ok" ]; then
  echo "Installing dependencies (internet needed only for this step)..."
  python -m pip install --upgrade pip -q
  python -m pip install -r requirements.txt || { echo "Dependency installation failed. Check your internet connection."; read -r -p "Press Enter..."; exit 1; }
  touch .venv/.deps_ok
fi

# 4+5. Initialise SQLite and load sample data if the database is empty
python -c "from database import make_engine, DEFAULT_DB_PATH; from seed_data import seed_if_empty; print('Sample data loaded.' if seed_if_empty(make_engine(DEFAULT_DB_PATH)) else 'Existing database kept.')" || { read -r -p "Initialisation failed. Press Enter..."; exit 1; }

# 6+7. Start Streamlit and open the browser
PORT=8501
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
( sleep 4; open "http://localhost:$PORT" ) &
echo "Starting MemoryMesh at http://localhost:$PORT  (press Ctrl+C in this window to stop)"
streamlit run app.py --server.port $PORT --server.headless true
