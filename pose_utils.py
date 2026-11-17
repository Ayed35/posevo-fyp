"""Pose extraction and joint-angle helpers (MediaPipe Tasks PoseLandmarker)."""
import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from config import DATASET_DIR, MODEL_PATH, OUTPUT_DIR

# MediaPipe BlazePose landmark indices
LM = {
    "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16, "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26, "l_ankle": 27, "r_ankle": 28,
}
# Feet, used for the heel-lift check on ALEX frames. Kept apart from LM so the existing Mendeley
# landmark cache (built from LM) stays valid.
LM_FEET = {"l_heel": 29, "r_heel": 30, "l_foot_index": 31, "r_foot_index": 32}


def joint_angle(a, b, c):
    """Angle ABC in degrees (0-180) at vertex b, using atan2 on the two vectors b->a and b->c."""
    ang = math.degrees(math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0]))
    ang = abs(ang)
    return 360 - ang if ang > 180 else ang


def make_landmarker(mode=vision.RunningMode.VIDEO):
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mode,
        num_poses=1,
    )
    return vision.PoseLandmarker.create_from_options(options)


def extract_video_landmarks(video_path, names=None):
    """Return (fps, frames) where frames is a list of per-frame dicts:
    {name: (x_px, y_px, visibility)} or None when no person was detected. names: landmark set (default LM)."""
    names = names or LM
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    with make_landmarker() as landmarker:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(i * 1000 / fps))
            if result.pose_landmarks:
                lms = result.pose_landmarks[0]
                # pixel coordinates so angles are not distorted by the frame's aspect ratio
                frames.append({n: (lms[k].x * w, lms[k].y * h, lms[k].visibility) for n, k in names.items()})
            else:
                frames.append(None)
            i += 1
    cap.release()
    return fps, frames


def load_landmarks(video_path, feet=False):
    """Same output as extract_video_landmarks, cached in outputs/landmark_cache/ so each video
    goes through MediaPipe only once. Delete the cache folder if LM or the model changes.
    feet=True also extracts heel and toe (LM_FEET), cached in a separate '__feet' file."""
    names_map = {**LM, **LM_FEET} if feet else LM
    video_path = Path(video_path)
    try:
        key = "__".join(video_path.relative_to(DATASET_DIR).with_suffix("").parts)
    except ValueError:
        key = video_path.stem
    cache = OUTPUT_DIR / "landmark_cache" / f"{key}{'__feet' if feet else ''}.npz"
    names = list(names_map)
    if cache.exists():
        data = np.load(cache)
        arr, fps = data["landmarks"], float(data["fps"])
        frames = [None if np.isnan(row[0, 0]) else {n: tuple(row[j]) for j, n in enumerate(names)}
                  for row in arr]
        return fps, frames
    fps, frames = extract_video_landmarks(video_path, names_map)
    arr = np.full((len(frames), len(names), 3), np.nan)
    for i, f in enumerate(frames):
        if f:
            arr[i] = [f[n] for n in names]
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, landmarks=arr, fps=fps)
    return fps, frames


def best_side(frames, joints=("hip", "knee", "ankle")):
    """Pick the body side ('l' or 'r') the camera sees better, by mean landmark visibility."""
    score = {"l": 0.0, "r": 0.0}
    for f in frames:
        if f:
            for s in score:
                score[s] += sum(f[f"{s}_{j}"][2] for j in joints)
    return max(score, key=score.get)


def relabel_by_x(frames):
    """Front view: MediaPipe swaps the left/right labels between frames (CLAUDE.md decision 12).
    Re-key every joint by image position instead: 'il_<joint>' = point with the smaller x
    (image-left), 'ir_<joint>' = the other one. Use side='il' / 'ir' afterwards."""
    joints = sorted({n[2:] for n in LM})
    out = []
    for f in frames:
        if f is None:
            out.append(None)
            continue
        g = {}
        for j in joints:
            a, b = sorted((f[f"l_{j}"], f[f"r_{j}"]), key=lambda p: p[0])
            g[f"il_{j}"], g[f"ir_{j}"] = a, b
        out.append(g)
    return out
