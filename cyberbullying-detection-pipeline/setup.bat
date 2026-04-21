@echo off
echo ========================================
echo Cyberbullying Detection Pipeline Setup
echo ========================================
echo.

echo Checking for Python installation...
echo.

REM Try different Python commands
python --version >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=python
    goto :found_python
)

python3 --version >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=python3
    goto :found_python
)

py --version >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=py
    goto :found_python
)

REM Python not found
echo ERROR: Python is not installed or not in PATH!
echo.
echo Please install Python from: https://www.python.org/downloads/
echo.
echo IMPORTANT: During installation, check the box that says:
echo   [X] Add Python to PATH
echo.
echo After installing Python, run this setup script again.
echo.
pause
exit /b 1

:found_python
echo Found Python: %PYTHON_CMD%
%PYTHON_CMD% --version
echo.

echo Step 1: Creating virtual environment...
%PYTHON_CMD% -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    echo Please make sure Python is installed correctly
    pause
    exit /b 1
)
echo Virtual environment created successfully!
echo.

echo Step 2: Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)
echo Virtual environment activated!
echo.

echo Step 3: Upgrading pip...
%PYTHON_CMD% -m pip install --upgrade pip
echo.

echo Step 4: Installing dependencies...
%PYTHON_CMD% -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo.

echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo Virtual environment is ready at: venv\
echo.
echo To activate the virtual environment in the future, run:
echo   venv\Scripts\activate.bat
echo.
echo Next steps:
echo   1. Run: jupyter notebook
echo   2. Open and execute notebooks in order (01, 02, 03, 04)
echo   3. After training, run: cd dashboard ^&^& streamlit run app.py
echo.
pause
