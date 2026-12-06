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
    "one_person": "Only one person in view, please",
    "turn_side": "Turn sideways to the camera",
    "face_camera": "Face the camera",
    "start_standing": "Stand tall to start",
    "start_plank": "Get into the plank, arms straight",
    "hold_still": "Hold still for the body check",
    "ready": "Ready. Start when you like",
    "countdown": "Hold still, starting now",
}

# Auto start (6 Dec 2026): after the body check, a 3-2-1 countdown on the video and in the voice, then "Go"
COUNTDOWN = {3: "3", 2: "2", 1: "1", "go": "Go"}

# Body check items on the setup screen (decision 9), in display order
BODY_CHECKS = {
    "in_frame": "Whole body in frame",
    "one_person": "One person only",
    "orientation_side": "Side-on to camera",
    "orientation_front": "Facing the camera",
    "start_pose": "Start position",
    "measuring": "Measuring proportions",
}

# Camera placement steps per exercise (decision 2: side view, shoulder press = front view)
CAMERA_PLACEMENT = {
    "squat": ["Stand side-on to the camera.", "Laptop about 2-3 m away, camera at hip height.",
              "Head to feet in view, nobody else behind you."],
    "push_up": ["Place the camera at floor level, to your side.", "About 2 m away, your whole body in view.",
                "Get into the plank, arms straight, and hold still."],
    "lunge": ["Stand side-on to the camera.", "Laptop about 3 m away, camera at hip height.",
              "Leave room in front of you for the step."],
    "deadlift": ["Stand side-on to the camera.", "Laptop about 3 m away, camera at hip height.",
                 "Conventional stance, bar or weights in view."],
    "shoulder": ["Face the camera.", "Laptop about 2 m away, camera at chest height.",
                 "Head to feet in view, both arms visible."],
}

EXERCISE_NAMES = {"squat": "Squat", "push_up": "Push-up", "lunge": "Lunge", "deadlift": "Deadlift",
                  "shoulder": "Shoulder press"}

# Short names of the form checks for the side panel and the summary
CHECK_LABELS = {
    "squat": {"hips_below_knees": "Depth", "hips_backwards": "Hips back", "forward_trunk_lean": "Trunk lean",
              "feet_flat": "Heels down", "hips_knees_together": "Hips and knees together"},
    "push_up": {"sagging": "Hips not sagging", "piking": "Hips not piking", "not_deep_enough": "Depth",
                "incomplete_lockout": "Arms straight at the top"},
    "lunge": {"front_knee_90": "Front knee depth", "back_knee_low": "Back knee height", "straight_back": "Chest up"},
    "deadlift": {"early_hip_elevation": "Hips and chest together", "excessive_trunk_flexion": "Back flat",
                 "overextension": "No lean back at the top"},
    "shoulder": {"incomplete_lockout": "Full lockout", "not_low_enough": "Depth", "asymmetry": "Arms level"},
}

# Label of the joint angle drawn on the camera frame
JOINT_LABELS = {"knee": "Knee", "elbow": "Elbow", "hip": "Hip"}

SEVERITY_LABELS = {"warning": "Correction", "advice": "Advice", "good": "Clean"}
STATUS_LABELS = {"ok": "Good", "waiting": "Waiting"}

def correction(exercise, criterion):
    """Text of the correction for one failed criterion."""
    return CORRECTIONS[exercise][criterion][0]


# "Next set tip" on the summary screen, for the most frequent correction of the set
TIPS = {
    "squat": {
        "hips_below_knees": "Sit back as if onto a low chair until your hips pass your knees, then drive up through your heels.",
        "hips_backwards": "Start each rep by pushing your hips back, then bend your knees.",
        "forward_trunk_lean": "Keep your chest up and your eyes forward as you go down.",
        "feet_flat": "Keep your whole foot on the floor. Push through your heels.",
        "hips_knees_together": "Bend at the hips and the knees at the same time, in one smooth movement.",
    },
    "push_up": {
        "sagging": "Squeeze your glutes and brace your stomach so your hips stay in line.",
        "piking": "Lower your hips until your body is one straight line from head to heels.",
        "not_deep_enough": "Lower your chest until your elbows reach about 90 degrees.",
        "incomplete_lockout": "Push all the way up until your arms are straight at the top of each rep.",
    },
    "lunge": {
        "front_knee_90": "Stop when your front knee reaches about 90 degrees.",
        "back_knee_low": "Lower the back knee until it is just above the floor, not on it.",
        "straight_back": "Keep your chest up and your body upright through the whole lunge.",
    },
    "deadlift": {
        "early_hip_elevation": "Push the floor away with your legs; hips and chest rise at the same speed.",
        "excessive_trunk_flexion": "Keep your chest up and your back flat; hinge at the hips.",
        "overextension": "Stand tall at the top. Do not lean back.",
    },
    "shoulder": {
        "incomplete_lockout": "Press until your arms are straight above your head.",
        "not_low_enough": "Bring the weights down to shoulder level on each rep.",
        "asymmetry": "Move both arms together, at the same height.",
    },
}
CLEAN_SET_TIP = "Clean set. Keep the same form, or add a few reps next time."


# Admin edits (decision 30). The texts above are the defaults; db.Store keeps only the admin's edited
# texts and applies them here at start-up and after each edit. Severity never changes.
import copy  # noqa: E402

DEFAULT_CORRECTIONS = copy.deepcopy(CORRECTIONS)


def set_overrides(overrides):
    """overrides: {(exercise, criterion): text}. CORRECTIONS is updated in place (the live engine reads it)."""
    for ex, items in DEFAULT_CORRECTIONS.items():
        for crit, (text, severity) in items.items():
            CORRECTIONS[ex][crit] = (overrides.get((ex, crit), text), severity)
