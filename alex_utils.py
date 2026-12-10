import json
from functools import lru_cache

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import vision

from config import DATASET_DIR, OUTPUT_DIR, PROJECT_DIR
from pose_utils import LM, LM_FEET, make_landmarker

ALEX = {
    "squat": {"sheet": "squat.xlsx", "frames": "Squat_Frames", "json": "squat"},
    "lunges": {"sheet": "lunges.xlsx", "frames": "Lunges_Frames", "json": "lunges"},
}
VIEW_COLUMN = {"lat": "Num Video Lateral", "front": "Num Video Frontal"}
N_FRAMES = 16
NAMES = {**LM, **LM_FEET}


def load_reps(exercise):
    sheet = pd.read_excel(DATASET_DIR / ALEX[exercise]["sheet"])
    test = set(json.loads((PROJECT_DIR / "splits.json").read_text())["alex_lateral_videos"]["test"])
    sheet["part"] = np.where(sheet["Num Video Lateral"].isin(test), "test", "train")
    return sheet


def frame_paths(exercise, video, idx):
    folder = DATASET_DIR / ALEX[exercise]["frames"]
    return [folder / f"{video}_idx_{idx}_{k}.jpg" for k in range(1, N_FRAMES + 1)]


def _to_frames(arr):
    names = list(NAMES)
    return [None if np.isnan(row[0, 0]) else {n: tuple(row[j]) for j, n in enumerate(names)} for row in arr]


@lru_cache(maxsize=None)
def _landmark_cache(exercise, view):
    cache = OUTPUT_DIR / "landmark_cache" / f"alex_{exercise}_{view}.npz"
    if cache.exists():
        return np.load(cache)["landmarks"]
    reps = load_reps(exercise)
    arr = np.full((len(reps), N_FRAMES, len(NAMES), 3), np.nan)
    with make_landmarker(vision.RunningMode.IMAGE) as landmarker:
        for r, (video, idx) in enumerate(zip(reps[VIEW_COLUMN[view]], reps["NumIdx"])):
            for k, path in enumerate(frame_paths(exercise, video, idx)):
                bgr = cv2.imread(str(path))
                if bgr is None:
                    continue
                h, w = bgr.shape[:2]
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                result = landmarker.detect(image)
                if result.pose_landmarks:
                    lms = result.pose_landmarks[0]
                    arr[r, k] = [(lms[i].x * w, lms[i].y * h, lms[i].visibility) for i in NAMES.values()]
            if r % 25 == 0:
                print(f"  {exercise} {view}: rep {r}/{len(reps)}", flush=True)
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, landmarks=arr)
    return arr


def rep_landmarks(exercise, view, row):
    return _to_frames(_landmark_cache(exercise, view)[row])


def alex_json_landmarks(exercise, view, row):
    data = json.loads((DATASET_DIR / f"{view}_pose_{ALEX[exercise]['json']}.json").read_text())
    reps = load_reps(exercise)
    video, idx = reps.loc[row, VIEW_COLUMN[view]], reps.loc[row, "NumIdx"]
    out = []
    for path, lms in zip(frame_paths(exercise, video, idx), data[row]):
        h, w = cv2.imread(str(path)).shape[:2]
        lms = np.asarray(lms, dtype=float)
        out.append(None if not lms.any() else
                   {n: (lms[i, 0] * w, lms[i, 1] * h, 1.0) for n, i in NAMES.items()})
    return out
