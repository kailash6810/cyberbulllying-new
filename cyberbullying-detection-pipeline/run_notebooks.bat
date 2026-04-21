@echo off
echo ========================================
echo Running Cyberbullying Detection Pipeline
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

echo ========================================
echo Starting Jupyter Notebook
echo ========================================
echo.
echo Please run the notebooks in this order:
echo   1. notebooks/01_data_cleaning.ipynb
echo   2. notebooks/02_exploratory_analysis.ipynb
echo   3. notebooks/03_feature_engineering.ipynb
echo   4. notebooks/04_model_training.ipynb
echo.
echo After completing all notebooks, close Jupyter and run:
echo   run_dashboard.bat
echo.
echo Press Ctrl+C to stop Jupyter when done.
echo.

jupyter notebook

pause
