@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" goto ready
echo Creating an isolated environment with 64-bit Python 3.11...
py -3.11 -c "import sys; sys.exit(sys.maxsize <= 2**32)" >nul 2>&1
if errorlevel 1 goto usepath
py -3.11 -m venv .venv
if errorlevel 1 goto failed
goto ready
:usepath
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32)" >nul 2>&1
if errorlevel 1 goto missing
python -m venv .venv
if errorlevel 1 goto failed
:ready
".venv\Scripts\python.exe" -u src\launch.py --setup
if errorlevel 1 goto failed
echo Setup complete.
if /i not "%~1"=="--auto" pause
exit /b 0
:missing
echo Python 3.11 x64 is required. Install it with "Add python.exe to PATH" enabled.
:failed
echo Setup failed. Check Python 3.11 x64, Internet access for pip and the extracted files.
if /i not "%~1"=="--auto" pause
exit /b 1
