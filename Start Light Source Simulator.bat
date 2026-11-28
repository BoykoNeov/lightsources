@echo off
rem Double-click to open the light source viewer on the reference lab.
rem To open the LED study instead, change "lab" below to "lab_led".
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found at %~dp0.venv
    echo Create it first, then try again.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m lss.cli view lab
if errorlevel 1 (
    echo.
    echo The viewer exited with an error.
    pause
)
