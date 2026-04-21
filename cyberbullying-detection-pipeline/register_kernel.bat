@echo off
echo ========================================
echo Registering Virtual Environment Kernel
echo ========================================
echo.

echo Activating virtual environment...
call venv\Scripts\activate.bat

echo.
echo Installing ipykernel...
py -m pip install --quiet ipykernel

echo.
echo Registering kernel...
py -m ipykernel install --user --name=cyberbullying-venv --display-name="Python (cyberbullying-venv)"

echo.
echo ========================================
echo SUCCESS! Kernel registered.
echo ========================================
echo.
echo NEXT STEPS IN VS CODE:
echo 1. Open your .ipynb file
echo 2. Look at the TOP-RIGHT corner for the kernel selector
echo 3. Click it and select "Python (cyberbullying-venv)"
echo 4. Re-run the cells
echo.
pause
