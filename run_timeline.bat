@echo off
setlocal EnableDelayedExpansion
title Travel Timeline Video Generator
cd /d "%~dp0"

set "SCRIPT="

:: 1. First look specifically for timeline_video.py
if exist "timeline_video.py" (
    set "SCRIPT=timeline_video.py"
    echo Found timeline_video.py - launching...
    goto :RUN
)

:: 2. Otherwise search all .py files in this folder
echo timeline_video.py was not found in this folder.
echo Searching for available Python scripts...
echo.

set count=0
for %%f in (*.py) do (
    set /a count+=1
    set "file[!count!]=%%f"
    echo   [!count!] %%f
)

if %count%==0 (
    echo [ERROR] No .py scripts found in:
    echo   "%~dp0"
    echo.
    pause
    exit /b 1
)

if %count%==1 (
    set "SCRIPT=!file[1]!"
    echo.
    echo Auto-selecting the only script found: !SCRIPT!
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
echo.
python "%SCRIPT%"
echo.
echo ============================================================
if %ERRORLEVEL% NEQ 0 (
    echo Script exited with an error ^(code %ERRORLEVEL%^).
) else (
    echo Finished!
)
pause