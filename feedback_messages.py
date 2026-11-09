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
    "shoulder": {  # final thresholds: 12_shoulder_calibration.py (decisions 23, 24)
        "incomplete_lockout": ("Press all the way up", "advice"),
        "not_low_enough": ("Lower to shoulder level", "advice"),  # mild cue, conservative threshold (decision 24)
        "asymmetry": ("Keep both arms level", "advice"),  # mild cue, conservative threshold (decision 24)
    },
    "deadlift": {  # ordered: excessive_trunk_flexion only if early_hip_elevation did not fire (decision 22)
        "early_hip_elevation": ("Hips and chest rise together", "warning"),
        "overextension": ("Don't lean back at the top", "warning"),
        "excessive_trunk_flexion": ("Keep your chest up, back flat", "warning"),
    },
    "lunge": {  # failed ALEX reps go TOO DEEP (REPORT_NOTES 2026-11-08); wording by Ayed (decision 21)
        "back_knee_low": ("Back knee off the floor", "advice"),  # mild cue, conservative threshold (decision 24)
        "front_knee_90": ("Don't sink too low", "advice"),
        "straight_back": ("Chest up", "advice"),  # mild cue, conservative threshold
    },
}

# Counter events for movement that is NOT counted (rep_counter.py, decision 17): which correction
# to say. incomplete_top = did not get back to the start position; incomplete_bottom = did not
# finish the effort phase. None = no message for that exercise (yet).
INCOMPLETE = {
    "squat": {"incomplete_top": None, "incomplete_bottom": ("squat", "hips_below_knees")},
    "push_up": {"incomplete_top": ("push_up", "incomplete_lockout"), "incomplete_bottom": ("push_up", "not_deep_enough")},
    "lunge": {"incomplete_top": None, "incomplete_bottom": None},
    # shoulder: incomplete_top = dumbbells not brought back down to the shoulders (024 bad)
    "shoulder": {"incomplete_top": ("shoulder", "not_low_enough"), "incomplete_bottom": ("shoulder", "incomplete_lockout")},
    "deadlift": {"incomplete_top": None, "incomplete_bottom": None},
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
