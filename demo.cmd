@echo off
setlocal
cd /d "%~dp0"
call setup.cmd --auto
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -u src\launch.py %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo Launch failed. Check the messages above and README.md.
if /i not "%~1"=="--no-browser" pause
exit /b 1
