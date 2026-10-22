@echo off
REM ============================================================
REM  Credit Card Fraud Detection System - Windows launcher
REM  Double-click this file, or run it from a command prompt,
REM  to start the application without typing Python commands.
REM ============================================================

setlocal

cd /d "%~dp0"

REM Prefer a local virtual environment if one exists (.venv created by
REM "python -m venv .venv" as described in README > Installation).
if exist ".venv\Scripts\python.exe" (
    set PYTHON_EXE=.venv\Scripts\python.exe
) else (
    set PYTHON_EXE=python
)

echo Starting Credit Card Fraud Detection System...
"%PYTHON_EXE%" main.py

if errorlevel 1 (
    echo.
    echo The application exited with an error. See logs\app.log for details.
    pause
)

endlocal
