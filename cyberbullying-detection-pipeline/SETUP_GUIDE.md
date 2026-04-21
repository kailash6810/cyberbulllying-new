# Setup Guide for Windows

## Step-by-Step Installation

### Step 1: Create Virtual Environment

Open PowerShell in the `cyberbullying-detection-pipeline` folder and run:

```powershell
python -m venv venv
```

If `python` doesn't work, try:
```powershell
python3 -m venv venv
```

Or:
```powershell
py -m venv venv
```

### Step 2: Activate Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

If you get an execution policy error, run this first:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then try activating again.

### Step 3: Install Dependencies

Once activated (you'll see `(venv)` in your prompt):

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Verify Installation

```powershell
python -c "import numpy, pandas, sklearn, streamlit; print('All packages installed successfully!')"
```

## Running the Pipeline

### Option A: Run All Notebooks Sequentially

```powershell
# Make sure virtual environment is activated
.\venv\Scripts\Activate.ps1

# Start Jupyter
jupyter notebook
```

Then open and run notebooks in this order:
1. `notebooks/01_data_cleaning.ipynb`
2. `notebooks/02_exploratory_analysis.ipynb`
3. `notebooks/03_feature_engineering.ipynb`
4. `notebooks/04_model_training.ipynb`

### Option B: Use the Quick Start Script

We've created a batch file to automate everything:

```powershell
.\run_pipeline.bat
```

This will:
1. Activate virtual environment
2. Run all notebooks in sequence
3. Launch the Streamlit dashboard

### Option C: Run Dashboard Only (After Training)

If you've already trained the model:

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Navigate to dashboard
cd dashboard

# Run Streamlit
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## Troubleshooting

### Issue: "python is not recognized"

**Solution**: Install Python from https://www.python.org/downloads/
- Make sure to check "Add Python to PATH" during installation

### Issue: "Execution policy error"

**Solution**: Run PowerShell as Administrator and execute:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Issue: "pip is not recognized" (even in venv)

**Solution**: Use the full path:
```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Issue: "Module not found" errors

**Solution**: Make sure virtual environment is activated:
```powershell
.\venv\Scripts\Activate.ps1
```

You should see `(venv)` at the start of your prompt.

### Issue: Jupyter kernel not found

**Solution**: Install ipykernel in the virtual environment:
```powershell
pip install ipykernel
python -m ipykernel install --user --name=venv
```

## Quick Reference Commands

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Deactivate virtual environment
deactivate

# Install new package
pip install package-name

# List installed packages
pip list

# Run Jupyter
jupyter notebook

# Run Streamlit dashboard
cd dashboard
streamlit run app.py
```

## Expected Results

After running all notebooks:
- `data/cleaned_tweets.csv` - Cleaned dataset
- `data/vectorized_features.npz` - Vectorized features
- `models/cyberbullying_model_*.pkl` - Trained model

After launching dashboard:
- Web interface at http://localhost:8501
- Real-time cyberbullying detection
- Model analytics and performance metrics
