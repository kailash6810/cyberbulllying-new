@echo off
echo ========================================
echo Launching Cyberbullying Detection Dashboard
echo ========================================
echo.

REM Check if virtual environment exists
if not exist "venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    echo Please run setup.bat first to create the virtual environment.
    pause
    exit /b 1
)

echo Activating virtual environment...
call venv\Scripts\activate.bat
echo.

REM Check if model exists
if not exist "models\cyberbullying_model_*.pkl" (
    echo WARNING: No trained model found in models/ directory!
    echo.
    echo Please train the model first by running:
    echo   1. run_notebooks.bat
    echo   2. Execute all 4 notebooks in order
    echo.
    pause
    exit /b 1
)

echo Starting Streamlit dashboard...
echo.
echo The dashboard will open in your browser at:
echo   http://localhost:8501
echo.
echo Press Ctrl+C to stop the dashboard.
echo.

cd dashboard
streamlit run app.py

pause
