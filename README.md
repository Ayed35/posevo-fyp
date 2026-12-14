# POSEVO

Real-time exercise posture correction with a normal webcam, built on MediaPipe Pose.
Final Year Project, BSc (Hons) Computer Science (Artificial Intelligence), Asia Pacific University of Technology & Innovation (APU).
Author: Ayed Alkoud (TP077906).

POSEVO watches five exercises (squat, push-up, lunge, deadlift, shoulder press), counts the repetitions and gives visual and spoken corrections during the set. The camera video is processed in memory and is never saved.

## Requirements
- Python 3.11
- A computer with a webcam (tested on a MacBook with Apple silicon)
- Google Chrome or another modern browser

## Install
```bash
git clone https://github.com/Ayed35/posevo-fyp.git
cd posevo-fyp
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the MediaPipe pose model into the project folder (it is not stored in this repository):
```bash
curl -L -o pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

## Create the first accounts
```bash
python seed_accounts.py
```
This creates an `admin` account and a `testuser` account and prints a one-time password for each. Both passwords must be changed at the first sign-in.

## Run
```bash
streamlit run app.py
```
Then open http://localhost:8501 in the browser and allow camera access. The app must run on `localhost`, because browsers only allow webcam access on a secure origin.

## Tests
```bash
pytest
```
The browser tests (`tests/test_e2e_ui.py`) need Playwright and are skipped without it:
```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
```
21 tests replay landmarks extracted from the dataset videos. Without the datasets they are skipped; all other tests pass on a clean clone.

## Datasets
The datasets are not included in this repository. The calibration and evaluation scripts (`01_...py` to `18_...py`) expect them in the folder set in `config.py` (`DATASET_DIR`). Sources:
- Mendeley "Multi-View Raw Video Dataset of Seven Fitness Exercises" (Prashanth et al., 2026), CC BY 4.0, https://doi.org/10.17632/kgbb3yn47p
- ALEX-GYM-1 (Hassan et al., 2025), https://github.com/AhmedYasserrr/ALEX-GYM-1
- Deadlift videos (Grymyr & Lawal, 2025), https://github.com/weggry/deadlift-classifier

The thresholds used by the app are already in `outputs/*_thresholds.json`, so the app runs without the datasets.
