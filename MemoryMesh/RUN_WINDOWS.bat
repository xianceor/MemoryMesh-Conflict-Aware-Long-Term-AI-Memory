@echo off
REM MemoryMesh one-click launcher for Windows. Double-click this file.
cd /d "%~dp0"
echo === MemoryMesh launcher (Windows) ===

set PY=
for %%c in (py python) do (
  if not defined PY (
    %%c -c "import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)" >nul 2>&1 && set PY=%%c
  )
)
if not defined PY (
  echo ERROR: Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^).
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PY% -m venv .venv || (echo venv creation failed & pause & exit /b 1)
)
call .venv\Scripts\activate.bat

if not exist ".venv\.deps_ok" (
  echo Installing dependencies ^(internet needed only for this step^)...
  python -m pip install --upgrade pip -q
  python -m pip install -r requirements.txt || (echo Dependency installation failed. & pause & exit /b 1)
  echo ok> .venv\.deps_ok
)

python -c "from database import make_engine, DEFAULT_DB_PATH; from seed_data import seed_if_empty; print('Sample data loaded.' if seed_if_empty(make_engine(DEFAULT_DB_PATH)) else 'Existing database kept.')" || (pause & exit /b 1)

set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
start "" /b cmd /c "timeout /t 4 >nul & start http://localhost:8501"
echo Starting MemoryMesh at http://localhost:8501  ^(close this window or press Ctrl+C to stop^)
streamlit run app.py --server.port 8501 --server.headless true
