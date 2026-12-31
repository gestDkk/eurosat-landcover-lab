@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.cmd first.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
echo Open http://127.0.0.1:5000/ after the server starts.
python src/app.py
if errorlevel 1 pause
