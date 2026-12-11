@echo off
rem ============================================================
rem  Normal start. main.py checks elevation by itself: if Zhidao
rem  runs as Administrator it relaunches itself with UAC, so
rem  double-clicking this file works too.
rem  To elevate up front (recommended) use run_as_admin.bat.
rem ============================================================
setlocal
cd /d "%~dp0"

python -V >nul 2>nul
if errorlevel 1 goto no_python

echo Starting watcher, Ctrl+C to stop.
echo.
python main.py %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" echo [exit] code %RC% - see logs\watcher.log
if "%RC%"=="0" echo [exit] finished (if the log says relaunched as admin, it continues in the new window)
pause >nul
exit /b %RC%

:no_python
echo [x] python not found on PATH. Install Python 3.x and tick "Add python.exe to PATH".
pause >nul
exit /b 1
