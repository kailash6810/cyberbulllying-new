@echo off
echo ========================================
echo Fixing Jupyter Kernel for Virtual Environment
echo ========================================
echo.

echo Step 1: Activating virtual environment...
call .\venv\Scripts\activate.bat

echo.
echo Step 2: Installing ipykernel...
py -m pip install ipykernel

echo.
echo Step 3: Registering kernel with Jupyter...
py -m ipykernel install --user --name=cyberbullying-venv --display-name="Python (cyberbullying-venv)"

echo.
echo ========================================
echo Kernel registered successfully!
echo ========================================
echo.
echo NEXT STEPS:
echo 1. Close and reopen your Jupyter notebook
echo 2. Click "Kernel" menu ^> "Change Kernel"
echo 3. Select "Python (cyberbullying-venv)"
echo 4. Re-run the import cell
echo.
pause
