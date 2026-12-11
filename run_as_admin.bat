@echo off
rem ============================================================
rem  Double-click this file.  DO NOT run:  python run_as_admin.bat
rem  (.bat is a Windows batch file, not Python - python would parse
rem   it as source and die with  SyntaxError: invalid character)
rem
rem  Why elevation: Zhidao runs as Administrator (started by the
rem  Tencent app-store container). Windows UIPI silently drops
rem  synthetic mouse input from a non-elevated process, so the
rem  script can read the quiz but never clicks it.
rem ============================================================
setlocal
cd /d "%~dp0"

python -V >nul 2>nul
if errorlevel 1 goto no_python

python -c "import rapidocr, mss, cv2, numpy" >nul 2>nul
if errorlevel 1 goto no_deps

echo Requesting Administrator privileges - click YES on the UAC dialog.

powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath 'python' -ArgumentList 'main.py %*' -WorkingDirectory '%~dp0' -Verb RunAs"
if errorlevel 1 goto denied

echo.
echo Started in a new Administrator console. This window can be closed.
timeout /t 3 >nul
exit /b 0

:denied
echo.
echo [x] Elevation failed or was cancelled.
echo     Right-click this file and choose "Run as administrator".
pause >nul
exit /b 1

:no_python
echo.
echo [x] python not found on PATH.
echo     Install Python 3.x and tick "Add python.exe to PATH".
pause >nul
exit /b 2

:no_deps
echo.
echo [x] python found, but deps are missing.
echo     Run:  pip install -r requirements.txt
pause >nul
exit /b 3
