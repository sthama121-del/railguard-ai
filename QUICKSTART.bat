@echo off
REM ============================================================
REM  RailGuard AI — Windows Quick Start Script
REM  Double-click this file after unzipping to get started.
REM  Or run it from PowerShell: .\QUICKSTART.bat
REM ============================================================

echo.
echo  =====================================================
echo   RailGuard AI — Quick Start
echo  =====================================================
echo.

REM Check Python
python --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python not found. Install Python 3.11+ from https://python.org
    echo         Make sure to check "Add Python to PATH" during install.
    pause
    exit /b 1
)
echo [OK] Python found

REM Check if venv exists
IF NOT EXIST "venv\" (
    echo Creating virtual environment...
    python -m venv venv
    IF %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created
) ELSE (
    echo [OK] Virtual environment already exists
)

REM Activate and upgrade pip
echo Activating virtual environment...
call venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip --quiet

REM Install dependencies
echo.
echo Installing dependencies (this may take 5-10 minutes)...
echo (Downloading ~2GB of packages)
echo.
pip install -r requirements.txt
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] pip install failed. See error above.
    pause
    exit /b 1
)

echo.
echo [OK] All dependencies installed
echo.

REM Verify install
echo Verifying installation...
python scripts/verify_install.py

echo.
echo  =====================================================
echo   NEXT STEPS:
echo  =====================================================
echo.
echo  1. Pull the Ollama LLM model (one-time, ~4GB download):
echo     ollama pull mistral:7b-instruct-q4_K_M
echo.
echo  2. Run the full pipeline (~25-40 min):
echo     python scripts/run_pipeline.py --full
echo.
echo  3. Launch the dashboard:
echo     streamlit run app/dashboard.py
echo.
echo  4. Or use the interactive agent:
echo     python scripts/agent_cli.py
echo.
echo  See RUNBOOK.md for complete documentation.
echo  =====================================================
echo.
pause
