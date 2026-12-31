@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto failed
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
if errorlevel 1 goto failed
python src/prepare_data.py
if errorlevel 1 goto failed
if not exist models\best_model.pth echo Please train with python src/train.py before using the web app.
echo Setup complete.
pause
exit /b 0
:failed
echo Setup failed. See README.md for troubleshooting.
pause
exit /b 1
