@echo off
rem Starts the Multi-Agent Claim Review app. Double-click this file.
rem The browser opens at http://localhost:8501. Close this window (or press Ctrl+C) to stop the app.

cd /d "%~dp0"
title Multi-Agent Claim Review (close this window to stop)

if not exist ".venv\Scripts\streamlit.exe" (
    echo The Python environment is missing. Run these two commands once in this folder first:
    echo    python -m venv .venv
    echo    .venv\Scripts\python -m pip install -r requirements.txt
    pause
    exit /b 1
)

set PYTHONIOENCODING=utf-8
echo Starting the app... your browser will open at http://localhost:8501
echo (Close this window to stop the app.)
".venv\Scripts\streamlit.exe" run app\streamlit_app.py --server.port 8501

echo.
echo The app has stopped.
pause
