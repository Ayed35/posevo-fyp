"""Every text the user sees or hears, in one place (CLAUDE.md decision 15: English only, IR 1.5.2).
Short and clear: each correction is also spoken by the audio feedback, so keep it to a few words.
Keys of CORRECTIONS match the criterion names used in calibration (e.g. 06_squat_calibration.py).
Severity: 'advice' = technique/depth tip, 'warning' = posture that may load the body badly."""

CORRECTIONS = {
    "squat": {
        "hips_below_knees": ("Go lower", "advice"),  # depth advice, not a safety warning (decision 14)
        "hips_backwards": ("Push your hips back", "warning"),
        "forward_trunk_lean": ("Chest up, less forward lean", "advice"),  # mild cue (decision 14)
        "feet_flat": ("Keep your heels down", "warning"),
        "hips_knees_together": ("Bend hips and knees together", "advice"),
    },
    "push_up": {
        "sagging": ("Hips up, keep your body straight", "warning"),
        "piking": ("Lower your hips", "advice"),
        "not_deep_enough": ("Go lower", "advice"),
        # also said when the arms move but never straighten, so no rep is counted (decision 17)
        "incomplete_lockout": ("Straighten your arms", "advice"),
    },
    "lunge": {  # failed ALEX reps go TOO DEEP (REPORT_NOTES 2026-11-08); wording by Ayed (decision 21)
        "back_knee_low": ("Back knee off the floor", "warning"),
        "front_knee_90": ("Don't sink too low", "advice"),
        "straight_back": ("Chest up", "advice"),  # mild cue, conservative threshold
    },
}

GOOD_REP = "Good rep"

SETUP = {
    "body_not_in_frame": "Step back until your whole body is visible",
    "turn_side": "Turn sideways to the camera",
    "face_camera": "Face the camera",
    "hold_still": "Hold still for the body check",
    "ready": "Ready. Start when you like",
}

CAMERA_PLACEMENT = {
    "squat": "Place the camera at hip height, to your side, about 3 m away",
    "push_up": "Place the camera at floor level, to your side, about 2 m away",
    "lunge": "Place the camera at hip height, to your side, about 3 m away",
}


def correction(exercise, criterion):
    """Text of the correction for one failed criterion."""
    return CORRECTIONS[exercise][criterion][0]
