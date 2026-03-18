# RailGuard AI — PowerShell Quick Start
# Run from project root: .\QUICKSTART.ps1

Write-Host ""
Write-Host "  =====================================================" -ForegroundColor Yellow
Write-Host "   RailGuard AI — Quick Start (PowerShell)" -ForegroundColor Yellow
Write-Host "  =====================================================" -ForegroundColor Yellow
Write-Host ""

# 1. Check Python
try {
    $pyver = python --version 2>&1
    Write-Host "[OK] $pyver" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Python not found. Install from https://python.org (check 'Add to PATH')" -ForegroundColor Red
    exit 1
}

# 2. Create venv if needed
if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Cyan
    python -m venv venv
    Write-Host "[OK] venv created" -ForegroundColor Green
} else {
    Write-Host "[OK] venv already exists" -ForegroundColor Green
}

# 3. Activate
Write-Host "Activating venv..." -ForegroundColor Cyan
& "venv\Scripts\Activate.ps1"

# 4. Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Cyan
python -m pip install --upgrade pip --quiet

# 5. Install requirements
Write-Host ""
Write-Host "Installing dependencies (~5-10 min, ~2GB download)..." -ForegroundColor Cyan
pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] pip install failed." -ForegroundColor Red
    exit 1
}
Write-Host "[OK] Dependencies installed" -ForegroundColor Green

# 6. Verify
Write-Host ""
Write-Host "Verifying installation..." -ForegroundColor Cyan
python scripts/verify_install.py

Write-Host ""
Write-Host "  =====================================================" -ForegroundColor Yellow
Write-Host "   NEXT STEPS:" -ForegroundColor Yellow
Write-Host "  =====================================================" -ForegroundColor Yellow
Write-Host ""
Write-Host "  1. Pull LLM model (one-time, ~4GB):" -ForegroundColor Cyan
Write-Host "     ollama pull mistral:7b-instruct-q4_K_M"
Write-Host ""
Write-Host "  2. Run full pipeline (~25-40 min):" -ForegroundColor Cyan
Write-Host "     python scripts/run_pipeline.py --full"
Write-Host ""
Write-Host "  3. Launch dashboard:" -ForegroundColor Cyan
Write-Host "     streamlit run app/dashboard.py"
Write-Host ""
Write-Host "  4. Interactive agent:" -ForegroundColor Cyan
Write-Host "     python scripts/agent_cli.py"
Write-Host ""
Write-Host "  See RUNBOOK.md for full documentation." -ForegroundColor White
Write-Host "  =====================================================" -ForegroundColor Yellow
