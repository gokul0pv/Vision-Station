@echo off
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo  Python was not found. Run install.bat first.
    pause
    exit /b 1
)

rem Vision Result: runs an exported application package (.vsp) on the line
rem and shows its results; nothing can be taught there.
rem   run_result.bat                 the last package opened
rem   run_result.bat D:\line\app.vsp  that package

python -m vision_station.results_app %*
if errorlevel 1 (
    echo.
    echo  The program exited with an error. Checking the installation...
    echo.
    python scripts\preflight.py
    echo.
    pause
)
