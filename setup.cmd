@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" goto ready
echo Creating an isolated environment with 64-bit Python 3.11...
py -3.11 -m venv .venv
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto failed
:ready
".venv\Scripts\python.exe" -u src\launch.py --setup
if errorlevel 1 goto failed
echo Setup complete.
if /i not "%~1"=="--auto" pause
exit /b 0
:failed
echo Setup failed. Check Python 3.11 x64, Internet access for pip and the extracted files.
if /i not "%~1"=="--auto" pause
exit /b 1
