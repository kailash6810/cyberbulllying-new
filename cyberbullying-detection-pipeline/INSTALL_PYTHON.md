# How to Install Python on Windows

## Step-by-Step Guide

### Step 1: Download Python

1. Go to: **https://www.python.org/downloads/**
2. Click the big yellow button: **"Download Python 3.x.x"**
3. Save the installer file

### Step 2: Run the Installer

1. **Double-click** the downloaded file (e.g., `python-3.12.0-amd64.exe`)

2. **IMPORTANT**: On the first screen, check these boxes:
   ```
   ☑ Install launcher for all users (recommended)
   ☑ Add python.exe to PATH  ← THIS IS CRITICAL!
   ```

3. Click **"Install Now"**

4. Wait for installation to complete

5. Click **"Close"**

### Step 3: Verify Installation

1. Open a **new** PowerShell window (close any old ones)

2. Type one of these commands:
   ```powershell
   python --version
   ```
   or
   ```powershell
   py --version
   ```

3. You should see something like: `Python 3.12.0`

### Step 4: Run Setup Again

Now that Python is installed:

1. Go back to the `cyberbullying-detection-pipeline` folder
2. Double-click **`setup.bat`** again
3. It should work now!

---

## Alternative: Check if Python is Already Installed

Sometimes Python is installed but not in PATH. Try these commands in PowerShell:

```powershell
# Try these one by one:
python --version
python3 --version
py --version

# Check where Python is installed:
where python
where py
```

If any of these work, you have Python installed! You just need to use the correct command.

---

## If You Already Have Python Installed

If Python is installed but not in PATH, you have two options:

### Option A: Add Python to PATH Manually

1. Search for "Environment Variables" in Windows Start menu
2. Click "Edit the system environment variables"
3. Click "Environment Variables" button
4. Under "System variables", find "Path" and click "Edit"
5. Click "New" and add these paths (adjust version number):
   ```
   C:\Users\YourUsername\AppData\Local\Programs\Python\Python312\
   C:\Users\YourUsername\AppData\Local\Programs\Python\Python312\Scripts\
   ```
6. Click OK on all windows
7. Close and reopen PowerShell

### Option B: Use Full Path in Setup

If you know where Python is installed, you can modify `setup.bat`:

1. Right-click `setup.bat` → Edit
2. Change line 7 from:
   ```batch
   python -m venv venv
   ```
   to (use your actual Python path):
   ```batch
   "C:\Users\YourUsername\AppData\Local\Programs\Python\Python312\python.exe" -m venv venv
   ```

---

## Recommended Python Version

- **Python 3.8 or higher** is recommended
- **Python 3.12** is the latest stable version
- Download from: https://www.python.org/downloads/

---

## Still Having Issues?

### Error: "Python was not found"
- Make sure you checked "Add Python to PATH" during installation
- Restart your computer after installing Python
- Try opening a new PowerShell window

### Error: "Microsoft Store opens"
- This means Windows is redirecting to the Store
- Disable this: Settings → Apps → Apps & features → App execution aliases
- Turn OFF the Python aliases

### Need More Help?
- Python Installation Guide: https://docs.python.org/3/using/windows.html
- Video Tutorial: Search YouTube for "Install Python on Windows"

---

## Quick Test After Installation

Open PowerShell and run:

```powershell
python --version
pip --version
```

Both should show version numbers. If they do, you're ready to run `setup.bat`!
