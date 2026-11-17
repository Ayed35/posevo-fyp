"""Per-exercise settings in one place: camera view, main joint triple and the geometric checks.
lowest: joint that must be lowest in the image (standing exercises only), None to skip.
bone_tol: allowed deviation of each segment from its reference pixel length (see signal_utils).
rep_signal: signal of the repetition counter (rep_counter.py): 'angle' = the main joint angle;
  'shoulder_height' = features.shoulder_height (push-up: the elbow landmark is lost at the bottom).
rep_down / rep_up: counter thresholds on that signal (deg for an angle, ratio for shoulder_height):
  a rep starts below rep_down and is counted when the signal is back above rep_up.
  Chosen in 07_rep_counter_test.py on Mendeley train videos (REPORT_NOTES 2026-11-08).
rep_amplitude: smallest rise/fall that counts as a turning point for the incomplete-top check
  (a repetition that turns back down before reaching rep_up; decision 17).
plank_knee_min: push-up only: a rep counts only if the knees are straight (knee angle above this)
  in most of its frames, i.e. the body is in a plank (decision 19). 130, not 150: a real push-up
  with slightly bent knees (004 bad, knee 145-163 deg) must still count; kneeling is 45-90 deg.
min_valid_pct: per-video quality cut-off (% frames with a valid angle, 02_video_quality.py);
  Mendeley videos below it are not used. Justification in REPORT_NOTES.md (2026-11-08).
lunge: front-knee angle with the squat thresholds, NOT calibrated (decision 33): ALEX-GYM-1 has
  sampled frames, not continuous video; checked on Ayed's own side-view video (not a dataset)."""

EXERCISES = {
    "squat": {"view": "side", "joints": ("hip", "knee", "ankle"), "lowest": "ankle", "bone_tol": 0.30, "min_valid_pct": 80,
              "rep_signal": "angle", "rep_down": 130, "rep_up": 150,
              "rep_amplitude": 20},
    "push_up": {"view": "side", "joints": ("shoulder", "elbow", "wrist"), "lowest": None, "bone_tol": 0.30,
                "min_valid_pct": 50, "rep_signal": "shoulder_height", "rep_down": 0.80,
                "rep_up": 0.90, "rep_amplitude": 0.10,
                "plank_knee_min": 130},
    # lunge counter (decision 33): front knee = the knee higher in the image (features.lunge_legs)
    "lunge": {"view": "side", "joints": ("hip", "knee", "ankle"), "lowest": "ankle", "bone_tol": 0.30,
              "rep_signal": "front_knee", "rep_down": 130, "rep_up": 150, "rep_amplitude": 20},
    # deadlift: one rep = bottom -> standing -> bottom, counted on hip flexion (180 - hip angle);
    # bone_tol/rep thresholds are initial values, checked in 11_deadlift_calibration.py (1 rep per video)
    "deadlift": {"view": "side", "joints": ("shoulder", "hip", "knee"), "lowest": None, "bone_tol": 0.30,
                 "rep_signal": "hip_flexion", "rep_down": 30, "rep_up": 60, "rep_amplitude": 20},
    # bone_tol 0.3 for push-up and shoulder confirmed by the visual check of rejected frames
    # (CLAUDE.md decisions 11, 12). Shoulder: arms are assigned by image x (pose_utils.relabel_by_x)
    # shoulder press: both arms by image x; counted on elbow flexion (180 - mean elbow angle), start
    # position = dumbbells at the shoulders; one rep = bottom -> top -> bottom (shoulder_press.py)
    "shoulder": {"view": "front", "joints": ("shoulder", "elbow", "wrist"), "lowest": None, "bone_tol": 0.30,
                 "min_valid_pct": 80, "rep_signal": "elbow_flexion", "rep_down": 50, "rep_up": 80,
                 "rep_amplitude": 20},
}
