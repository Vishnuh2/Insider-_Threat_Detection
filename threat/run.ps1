# Insider Threat Detection - Web UI Startup Script
# PowerShell version

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Insider Threat Detection - Web UI v2.0" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if Python is installed
$pythonCheck = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Python is not installed or not in PATH" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "✓ Python detected: $pythonCheck" -ForegroundColor Green

# Check if Flask is installed
python -c "import flask" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing Flask and dependencies..." -ForegroundColor Yellow
    pip install -r requirements.txt
}

Write-Host "✓ Dependencies verified" -ForegroundColor Green
Write-Host ""
Write-Host "Starting Flask server..." -ForegroundColor Cyan
Write-Host ""
Write-Host "[INFO] Access the dashboard at: http://localhost:5000" -ForegroundColor Green
Write-Host "[INFO] Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host ""

python app.py

Read-Host "Press Enter to exit"
