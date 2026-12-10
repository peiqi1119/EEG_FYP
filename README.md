# TactiSense — EEG FYP

Run these steps in PowerShell on Windows. You’ll need **Git**, **Python 3.12**, and access to the GitHub repository.

## 1. Get the source code

```powershell
git clone https://github.com/peiqi1119/ECG_FYP.git EEG_FYP
Set-Location EEG_FYP
```

If you already have the source code, open PowerShell in the folder containing `main.py`.

## 2. Install the dependencies

```powershell
py -3.12 -m venv .venv
& '.venv/Scripts/python.exe' -m pip install -r requirements-preprocessing.txt
```

Skip this step if the project already has a working `.venv`.

## 3. Add the demo files

Ask the project author for the prepared demo files. Place the supplied `data`
folder next to `main.py`, keeping its folder structure. It contains the trained
model, supporting analysis and timing files, and sample EEG recordings.
The GitHub checkout contains the source code. Running predictions requires
these files separately.

## 4. Start the app

```powershell
& '.venv/Scripts/python.exe' main.py serve-prototype
```

Open <http://127.0.0.1:8501/> in your browser. Keep PowerShell running while you
use the app. Press **Ctrl+C** to stop it.

## 5. Try a prediction

1. Select **Blindfolded · O01** and click **Try a held-out example**.
2. Turn on **Compare with actual questionnaire ratings** to see the six saved
   held-out predictions alongside the recorded ratings.

For your own recording, follow the [EDF upload instructions](prototype/README.md#demonstrate-the-application).
