"""Shared paths for the FYP project. Change DATASET_DIR here if the dataset moves."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = Path.home() / "Desktop" / "Year 3 sem 2" / "FYp" / "dataset"
MENDELEY_DIR = DATASET_DIR / "A Multi-View Raw Video Dataset of Seven Fitness Ex" / "Dataset Exercise Quality-wise"
DEADLIFT_DIR = DATASET_DIR / "deadlift-classifier-main" / "Raw MP4 Videos"
MODEL_PATH = PROJECT_DIR / "pose_landmarker_full.task"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
