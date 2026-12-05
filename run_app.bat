@echo off
title AI vs Human Text Detector
cd /d "%~dp0"
echo.
echo  Starting the AI vs Human Text Detector...
echo  A browser page will open in a few seconds (http://localhost:8501).
echo  Keep this black window open while you use the app. Close it to stop the app.
echo.
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8501"
python -m streamlit run app.py --server.headless true --browser.gatherUsageStats false
pause
