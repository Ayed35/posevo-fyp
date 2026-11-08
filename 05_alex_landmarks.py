"""Step 5: why ALEX calibration uses our own PoseLandmarker run instead of the dataset's JSON
landmarks. For every lateral rep (all reps: this compares extraction, no labels or thresholds),
counts frames with a detected person and frames with a valid knee angle, and the knee-angle
difference on frames where both are valid.
Run:  python 05_alex_landmarks.py
Output: outputs/alex_landmark_comparison.csv
"""
import numpy as np
import pandas as pd

from alex_utils import alex_json_landmarks, load_reps, rep_landmarks
from config import OUTPUT_DIR
from pose_utils import best_side
from signal_utils import check_angle

KNEE = ("hip", "knee", "ankle")
rows = []
for exercise in ("squat", "lunges"):
    reps = load_reps(exercise)
    for r in reps.index:
        ours, theirs = rep_landmarks(exercise, "lat", r), alex_json_landmarks(exercise, "lat", r)
        side = best_side(ours, KNEE)
        # range + vertical-order checks only: the JSON has no visibility, bone refs need the video
        a = [check_angle(f, side, KNEE, None, "ankle", vis_thr=0)[0] for f in ours]
        b = [check_angle(f, side, KNEE, None, "ankle", vis_thr=0)[0] for f in theirs]
        both = [abs(x - y) for x, y in zip(a, b) if x is not None and y is not None]
        rows.append({"exercise": exercise, "row": r,
                     "ours_detected": sum(f is not None for f in ours),
                     "json_detected": sum(f is not None for f in theirs),
                     "ours_knee_valid": sum(x is not None for x in a),
                     "json_knee_valid": sum(x is not None for x in b),
                     "knee_abs_diff_median": np.median(both) if both else np.nan})
df = pd.DataFrame(rows)
df.to_csv(OUTPUT_DIR / "alex_landmark_comparison.csv", index=False)
summary = df.groupby("exercise").agg(
    frames=("row", lambda s: 16 * len(s)),
    ours_detected=("ours_detected", "sum"), json_detected=("json_detected", "sum"),
    ours_knee_valid=("ours_knee_valid", "sum"), json_knee_valid=("json_knee_valid", "sum"),
    knee_diff_median=("knee_abs_diff_median", "median"))
print(summary.to_string())
print("Saved: outputs/alex_landmark_comparison.csv")
