@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.cmd first.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
echo Open http://127.0.0.1:6006/#scalars after startup.
tensorboard --logdir runs --host 127.0.0.1 --port 6006
if errorlevel 1 pause
