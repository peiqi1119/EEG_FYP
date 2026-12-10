# TactiSense — EEG FYP

Run these steps in PowerShell on Windows. You’ll need **Git**, **Python 3.12**, and a GitHub account with access to the private repository.

## 1. Clone the application and demo files

```powershell
git clone https://github.com/peiqi1119/ECG_FYP.git EEG_FYP
Set-Location EEG_FYP
```

The clone includes the trained model, supporting data, and all three built-in
EEG examples. Keep the included `data` folder next to `main.py`.

If you cloned the repository earlier, open PowerShell in the folder containing
`main.py` and run `git pull` to get the demo files.

## 2. Install the dependencies

```powershell
py -3.12 -m venv .venv
& '.venv/Scripts/python.exe' -m pip install -r requirements-preprocessing.txt
```

Skip this step if the project already has a working `.venv`.

## 3. Start the app

```powershell
& '.venv/Scripts/python.exe' main.py serve-prototype
```

Open <http://127.0.0.1:8501/> in your browser. Keep PowerShell running while you
use the app. Press **Ctrl+C** to stop it.

## 4. Try a prediction

1. Select **Eyes open · O04** and click **Try a held-out example**.
2. Turn on **Compare with actual questionnaire ratings** to see the six saved
   held-out predictions alongside the recorded ratings.

The three examples are ordered by lowest average error across the six ratings.
See **Research performance** in the app for the results across all trials.

For your own recording, follow the [EDF upload instructions](prototype/README.md#demonstrate-the-application).
