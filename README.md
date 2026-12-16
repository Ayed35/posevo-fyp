# POSEVO

Real-time exercise posture correction with a normal webcam, built on MediaPipe Pose.
Final Year Project, BSc (Hons) Computer Science (Artificial Intelligence), Asia Pacific University of Technology & Innovation (APU).
Author: Ayed Alkoud (TP077906).

POSEVO watches five exercises (squat, push-up, lunge, deadlift, shoulder press), counts the repetitions and gives visual and spoken corrections during the set. The camera video is processed in memory on your computer and is never saved.

The system was tested on macOS only (MacBook with Apple silicon). The Windows steps below are the standard Python steps, but they were not tested.

## Quick start

Open a terminal in this project folder and run these commands.

macOS (Terminal):
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Windows (PowerShell):
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser and allow the camera.

## What you need
- Python 3.11
- A computer with a webcam
- Google Chrome or another modern browser

## Install (step by step)

### 1. Open a terminal in the project folder
- macOS: open the **Terminal** app. Type `cd ` (with a space), drag the project folder into the Terminal window, and press Enter.
- Windows: open the project folder in File Explorer, click the address bar, type `powershell` and press Enter. PowerShell opens in that folder.

### 2. Check that Python 3.11 is installed
- macOS: `python3.11 --version`
- Windows: `py -3.11 --version`

It should print `Python 3.11.x`. If it prints an error, download and install Python 3.11 from https://www.python.org/downloads/ and open a new terminal.

### 3. Create a virtual environment
This makes a private folder `.venv` for the project's packages.
- macOS: `python3.11 -m venv .venv`
- Windows: `py -3.11 -m venv .venv`

### 4. Activate the virtual environment
- macOS: `source .venv/bin/activate`
- Windows: `.venv\Scripts\activate`

When it works, the line in the terminal starts with `(.venv)`.

If PowerShell says that running scripts is disabled, run this command (it changes the setting for this PowerShell window only), then activate again:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 5. Install the packages
```bash
pip install -r requirements.txt
```
This can take a few minutes.

### 6. The pose model
The MediaPipe pose model (`pose_landmarker_full.task`) is already in this folder. Only if it is missing, download it into the project folder:
- macOS:
```bash
curl -L -o pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```
- Windows:
```powershell
curl.exe -L -o pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

## Run
1. Close Teams, Zoom or any other app that uses the camera.
2. In the terminal, with `(.venv)` active, run:
```bash
streamlit run app.py
```
3. Open http://localhost:8501 in your browser and allow camera access. Use `localhost` (not another address), because browsers only allow the webcam on a secure origin.
   If the camera stays black, allow the browser to use the camera in the system settings (macOS: System Settings > Privacy & Security > Camera. Windows: Settings > Privacy & security > Camera), then reload the page.
4. To stop the app, go back to the terminal and press `Ctrl+C`.

Every time you open a new terminal, activate `.venv` again (step 4) before you run the app.

## First start (create the admin account)
There are no fixed default passwords. Use one of these two ways:
- Start the app (see Run). On the first start it shows a "First start" screen where you create the admin account and choose its password.
- Or, before you start the app, run:
```bash
python seed_accounts.py
```
This creates an `admin` account and a `testuser` account and prints a one-time password for each in the terminal. Both passwords must be changed at the first sign-in.

## Tests
With `(.venv)` active:
```bash
pytest
```
The browser tests (`tests/test_e2e_ui.py`) need Playwright and are skipped without it. To run them too:
```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
```
21 tests replay landmarks extracted from the dataset videos. Without the datasets they are skipped; all other tests pass on a clean copy.

## Datasets
The datasets are not included. To run the scripts `01_...py` to `18_...py`, change `DATASET_DIR` in `config.py` to your dataset folder. The app itself runs without them. Sources:
- Mendeley "Multi-View Raw Video Dataset of Seven Fitness Exercises" (Prashanth et al., 2026), CC BY 4.0, https://doi.org/10.17632/kgbb3yn47p
- ALEX-GYM-1 (Hassan et al., 2025), https://github.com/AhmedYasserrr/ALEX-GYM-1
- Deadlift videos (Grymyr & Lawal, 2025), https://github.com/weggry/deadlift-classifier

The thresholds used by the app are already in `outputs/*_thresholds.json`, so the app runs without the datasets.
