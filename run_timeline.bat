@echo off
setlocal EnableDelayedExpansion
title MapTimeline - Travel Video Generator
cd /d "%~dp0"

echo ============================================================
echo          MAPTIMELINE - AUTO SETUP ^& LAUNCHER
echo ============================================================
echo.

:: 1. Find Python (or auto-install it via winget)
set "PY="
where python >nul 2>nul && set "PY=python"
if not defined PY (
    where py >nul 2>nul && set "PY=py"
)
if not defined PY (
    for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
        if exist "%%D\python.exe" set "PY=%%D\python.exe"
    )
)

if not defined PY (
    echo Python was not found. Installing Python automatically...
    echo ^(This only happens once and takes 1-2 minutes.^)
    echo.
    winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
    for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
        if exist "%%D\python.exe" set "PY=%%D\python.exe"
    )
)

if not defined PY (
    echo [ERROR] Could not install Python automatically.
    echo Please install Python 3.12 from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation, then re-run this file.
    pause
    exit /b 1
)

:: 2. Auto-install required packages if missing
"%PY%" -c "import numpy, PIL, requests, imageio_ffmpeg, cv2" >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo Installing required components ^(one-time setup^)...
    "%PY%" -m pip install --upgrade pip >nul 2>nul
    "%PY%" -m pip install numpy pillow requests imageio-ffmpeg opencv-python
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Failed to install required Python libraries. Check your internet connection.
        pause
        exit /b 1
    )
    echo Setup complete!
    echo.
)

:: 3. Make sure at least one .json file is in the folder or data\ subfolder
:CHECK_JSON
if not exist "*.json" if not exist "data\*.json" (
    echo [ACTION NEEDED] No Google Maps Timeline .json file found in this folder yet.
    echo.
    echo   1. Copy your exported Timeline .json file into:
    echo      "%~dp0data\"  ^(or "%~dp0"^)
    echo   2. Come back here and press any key to continue...
    echo.
    pause
    goto :CHECK_JSON
)

:: 4. Pick timeline_video.py first, or let user choose from available .py files
set "SCRIPT="
if exist "timeline_video.py" (
    set "SCRIPT=timeline_video.py"
    goto :RUN
)

echo timeline_video.py was not found. Available Python scripts:
echo.
set count=0
for %%f in (*.py) do (
    set /a count+=1
    set "file[!count!]=%%f"
    echo   [!count!] %%f
)

if %count%==0 (
    echo [ERROR] No .py scripts found in "%~dp0"
    pause
    exit /b 1
)
if %count%==1 (
    set "SCRIPT=!file[1]!"
    goto :RUN
)

echo.
:ASK
set "choice="
set /p "choice=Select a script number [1-%count%]: "
if not defined choice goto :ASK
for /f "delims=0123456789" %%i in ("%choice%") do goto :ASK
if %choice% LSS 1 goto :ASK
if %choice% GTR %count% goto :ASK
set "SCRIPT=!file[%choice%]!"

:RUN
"%PY%" "%SCRIPT%"
echo.
echo ============================================================
if %ERRORLEVEL% NEQ 0 (
    echo Script exited with an error ^(code %ERRORLEVEL%^).
) else (
    echo All done! Your video is saved in the outputs\ folder.
)
pause