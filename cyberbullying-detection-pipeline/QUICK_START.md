# Quick Start Guide

## 🚀 Fastest Way to Get Started

### Step 1: Run Setup (One-Time Only)

Double-click: **`setup.bat`**

This will:
- Create a virtual environment
- Install all required packages
- Set everything up automatically

### Step 2: Run the Notebooks

Double-click: **`run_notebooks.bat`**

This will:
- Open Jupyter Notebook in your browser
- Run the 4 notebooks in order:
  1. Data Cleaning
  2. Exploratory Analysis
  3. Feature Engineering
  4. Model Training

**Important**: Execute each notebook completely before moving to the next one!

### Step 3: Launch the Dashboard

Double-click: **`run_dashboard.bat`**

This will:
- Start the Streamlit web application
- Open the dashboard in your browser
- Allow you to test cyberbullying detection in real-time

---

## 📋 Manual Setup (If Batch Files Don't Work)

### 1. Create Virtual Environment

```powershell
python -m venv venv
```

### 2. Activate Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

If you get an error, run this first:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 3. Install Packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run Jupyter

```powershell
jupyter notebook
```

### 5. Run Dashboard (After Training)

```powershell
cd dashboard
streamlit run app.py
```

---

## ✅ What You'll Get

After completing all steps:

1. **Cleaned Dataset** - `data/cleaned_tweets.csv`
2. **Trained Model** - `models/cyberbullying_model_*.pkl`
3. **Interactive Dashboard** - Web interface for real-time detection

---

## 🆘 Troubleshooting

### "python is not recognized"
- Install Python from https://www.python.org/downloads/
- Check "Add Python to PATH" during installation

### "pip is not recognized"
- Use: `python -m pip install -r requirements.txt`

### Batch files don't work
- Right-click the `.bat` file → "Run as administrator"
- Or follow the Manual Setup instructions above

### Need more help?
- See `SETUP_GUIDE.md` for detailed instructions
- Check the troubleshooting section

---

## 📊 Expected Performance

After training, your model should achieve:
- **Accuracy**: ~81%
- **Precision**: ~80%
- **Recall**: ~82%
- **F1-Score**: ~81%

---

## 🎯 Project Structure

```
cyberbullying-detection-pipeline/
├── setup.bat                    ← Run this first
├── run_notebooks.bat            ← Run this second
├── run_dashboard.bat            ← Run this third
├── data/                        ← Your dataset
├── notebooks/                   ← 4 Jupyter notebooks
├── models/                      ← Trained models
├── dashboard/                   ← Streamlit app
└── src/                         ← Shared code
```

---

**Ready to start? Double-click `setup.bat`!** 🚀
