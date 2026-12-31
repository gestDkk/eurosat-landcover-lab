@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.cmd first.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:5000/ after the server starts.
".venv\Scripts\python.exe" src/app.py
if errorlevel 1 pause
