@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (echo Install Python 3.11 or newer from python.org & pause & exit /b 1)
py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)"
if errorlevel 1 (echo Python 3.11 or newer is required. & pause & exit /b 1)
if not exist .venv py -3 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip --disable-pip-version-check install -r requirements.txt
python -c "from database import init_db,SessionLocal,Memory; from sqlalchemy import select,func; from seed_data import reset_demo_data; init_db(); s=SessionLocal(); n=s.scalar(select(func.count()).select_from(Memory)); s.close(); reset_demo_data() if not n else None"
start "" /b streamlit run app.py --server.headless true
powershell -NoProfile -Command "$deadline=(Get-Date).AddSeconds(60); do { try { $r=Invoke-WebRequest -UseBasicParsing http://localhost:8501/_stcore/health; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Milliseconds 500 } while ((Get-Date) -lt $deadline); exit 1"
if errorlevel 1 (echo MemoryMesh did not start. Check the messages above. & pause & exit /b 1)
start "" http://localhost:8501
echo MemoryMesh is running at http://localhost:8501. Close this window to stop the launcher.
pause
