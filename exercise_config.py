"""Per-exercise settings in one place: camera view, main joint triple and the geometric checks.
lowest: joint that must be lowest in the image (standing exercises only), None to skip.
bone_tol: allowed deviation of each segment from its reference pixel length (see signal_utils).
min_valid_pct: per-video quality cut-off (% frames with a valid angle, 02_video_quality.py);
  Mendeley videos below it are not used. Justification in REPORT_NOTES.md (2026-11-08).
Lunge and deadlift are added when their sprint starts."""

EXERCISES = {
    "squat": {"view": "side", "joints": ("hip", "knee", "ankle"), "lowest": "ankle", "bone_tol": 0.30, "min_valid_pct": 80},
    "push_up": {"view": "side", "joints": ("shoulder", "elbow", "wrist"), "lowest": None, "bone_tol": 0.30,
                "min_valid_pct": 50},
    # bone_tol 0.3 for push-up and shoulder confirmed by the visual check of rejected frames
    # (CLAUDE.md decisions 11, 12). Shoulder: arms are assigned by image x (pose_utils.relabel_by_x)
    "shoulder": {"view": "front", "joints": ("shoulder", "elbow", "wrist"), "lowest": None, "bone_tol": 0.30,
                 "min_valid_pct": 80},
}
