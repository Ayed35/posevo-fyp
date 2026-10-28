"""Per-exercise settings in one place: camera view, main joint triple and the geometric checks.
lowest: joint that must be lowest in the image (standing exercises only), None to skip.
bone_tol: allowed deviation of each segment from its reference pixel length (see signal_utils).
Lunge and deadlift are added when their sprint starts."""

EXERCISES = {
    "squat": {"view": "side", "joints": ("hip", "knee", "ankle"), "lowest": "ankle", "bone_tol": 0.30},
    "push_up": {"view": "side", "joints": ("shoulder", "elbow", "wrist"), "lowest": None, "bone_tol": 0.30},
    # front view: the arm shortens in the image when it points at the camera; bone_tol to be
    # confirmed with 04_bone_tol_check.py before calibration
    "shoulder": {"view": "front", "joints": ("shoulder", "elbow", "wrist"), "lowest": None, "bone_tol": 0.30},
}
