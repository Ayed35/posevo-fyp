"""Pose extraction and joint-angle helpers (MediaPipe Tasks PoseLandmarker)."""
import math
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from config import MODEL_PATH

# MediaPipe BlazePose landmark indices
LM = {
    "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16, "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26, "l_ankle": 27, "r_ankle": 28,
}


def joint_angle(a, b, c):
    """Angle ABC in degrees (0-180) at vertex b, using atan2 on the two vectors b->a and b->c."""
    ang = math.degrees(math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0]))
    ang = abs(ang)
    return 360 - ang if ang > 180 else ang


def make_landmarker():
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    return vision.PoseLandmarker.create_from_options(options)


def extract_video_landmarks(video_path):
    """Return (fps, frames) where frames is a list of per-frame dicts:
    {name: (x_px, y_px, visibility)} or None when no person was detected."""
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
                frames.append({n: (lms[k].x * w, lms[k].y * h, lms[k].visibility) for n, k in LM.items()})
            else:
                frames.append(None)
            i += 1
    cap.release()
    return fps, frames


def best_side(frames, joints=("hip", "knee", "ankle")):
    """Pick the body side ('l' or 'r') the camera sees better, by mean landmark visibility."""
    score = {"l": 0.0, "r": 0.0}
    for f in frames:
        if f:
            for s in score:
                score[s] += sum(f[f"{s}_{j}"][2] for j in joints)
    return max(score, key=score.get)
