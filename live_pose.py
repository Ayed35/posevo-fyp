import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from config import MODEL_PATH
from pose_utils import LM, LM_FEET

NAMES = {**LM, **LM_FEET}


class LivePose:
    def __init__(self, num_poses=2):
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=num_poses,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ts = int(time.monotonic() * 1000)
        ts = max(ts, self._last_ts + 1)
        self._last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)
        people = []
        for lms in result.pose_landmarks:
            f = {n: (lms[k].x * w, lms[k].y * h, lms[k].visibility) for n, k in NAMES.items()}
            xs = [p[0] for p in f.values()]
            ys = [p[1] for p in f.values()]
            people.append(((max(xs) - min(xs)) * (max(ys) - min(ys)), f))
        if not people:
            return None, 0
        return max(people, key=lambda p: p[0])[1], len(people)

    def close(self):
        self.landmarker.close()
