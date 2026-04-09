@echo off
REM Insider Threat Detection - Web UI Startup Script
REM This script starts the Flask development server

echo.
echo ========================================
echo  Insider Threat Detection - Web UI v2.0
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Check if Flask is installed
python -c "import flask" >nul 2>&1
if errorlevel 1 (
    echo Installing Flask and dependencies...
    pip install -r requirements.txt
)

REM Launch the application
echo.
echo Starting Flask server...
echo.
echo [INFO] Access the dashboard at: http://localhost:5000
echo [INFO] Press Ctrl+C to stop the server
echo.

python app.py

pause
