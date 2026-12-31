@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.cmd first.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:6006/#scalars after startup.
".venv\Scripts\python.exe" -m tensorboard.main --logdir runs --host 127.0.0.1 --port 6006
if errorlevel 1 pause
