@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Chua co moi truong app. Hay chay setup.ps1 truoc.
  pause
  exit /b 1
)
start "Local Video Studio" http://127.0.0.1:8765
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8765 --reload --reload-dir app
