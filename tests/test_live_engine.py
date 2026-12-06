"""Tests for live_engine.py: thresholds, body check, counting and error events.
Synthetic side-view skeletons for the unit cases; recorded TRAIN landmarks (Mendeley, deadlift) replayed
through the engine for the comparison with 07_rep_counter_test.py and the calibration scripts
(skipped when the landmark cache is missing).  Run:  pytest -v"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import feedback_messages as fm  # noqa: E402
from config import DEADLIFT_DIR, MENDELEY_DIR, OUTPUT_DIR  # noqa: E402
from exercise_config import EXERCISES  # noqa: E402
from live_engine import (CHECK_HOLD_S, LiveEngine, body_check, fails, load_thresholds,  # noqa: E402
                         replay)

W, H, FPS = 1280, 720, 30
CACHE = OUTPUT_DIR / "landmark_cache"


# ---------------------------------------------------------------- synthetic skeleton

def side_frame(knee=175, lean=5, heel_lift=0.0, x0=640, ground=650, bone=150, vis_far=0.3):
    """Side view, person facing image-right, knee angle `knee` (deg), trunk lean from vertical `lean`.
    Near side 'l' fully visible, far side 'r' 4 px behind with low visibility."""
    bend = math.radians(180 - knee)
    s_, t_ = 0.25 * bend, 0.75 * bend          # shin tilts forward, thigh back: the hips sit back
    ankle = (x0, ground)
    k = (ankle[0] + bone * math.sin(s_), ankle[1] - bone * math.cos(s_))
    hip = (k[0] - bone * math.sin(t_), k[1] - bone * math.cos(t_))
    t = math.radians(lean)
    sh = (hip[0] + 1.3 * bone * math.sin(t), hip[1] - 1.3 * bone * math.cos(t))
    el = (sh[0] + 10, sh[1] + 0.9 * bone)
    wr = (sh[0] + 20, sh[1] + 1.7 * bone)
    lift = math.radians(heel_lift)
    heel = (ankle[0] - 20, ground + 10 - 60 * math.sin(lift))
    toe = (ankle[0] + 45, ground + 10)
    pts = {"shoulder": sh, "elbow": el, "wrist": wr, "hip": hip, "knee": k, "ankle": ankle,
           "heel": heel, "foot_index": toe}
    f = {}
    for j, (x, y) in pts.items():
        f[f"l_{j}"] = (x, y, 0.95)
        f[f"r_{j}"] = (x - 4, y, vis_far)
    return f


def squat_frames(knees, **kw):
    return [side_frame(k, **kw) for k in knees]


def wave(n_reps, low, high=175, period_s=2.4, fps=FPS, pause_s=0.5):
    """Knee angle over n_reps squats, with a short standing pause before each rep."""
    one = list(high - (high - low) * (1 - np.cos(2 * np.pi * np.arange(int(period_s * fps)) / (period_s * fps))) / 2)
    return ([high] * int(pause_s * fps) + one) * n_reps + [high] * int(fps)


def ready_engine(exercise="squat", frame=None):
    eng = LiveEngine(exercise, FPS)
    frame = frame or side_frame()
    for _ in range(int(CHECK_HOLD_S * FPS) + 1):
        res = eng.update(frame, W, H)
    assert res.phase == "ready"
    eng.start()
    return eng


def run(eng, frames):
    events = []
    for f in frames:
        events += eng.update(f, W, H).events
    return events


# ---------------------------------------------------------------- thresholds

def test_thresholds_are_the_final_online_values():
    data = json.loads((OUTPUT_DIR / "squat_thresholds.json").read_text())["criteria"]
    thr = load_thresholds("squat")
    assert thr["hips_below_knees"] == (data["hips_below_knees"]["threshold"], "above")
    push = json.loads((OUTPUT_DIR / "push_up_thresholds.json").read_text())["errors"]
    assert load_thresholds("push_up")["sagging"][0] == push["sagging"]["threshold_online"]


def test_sensitivity_moves_threshold_inside_the_ci():
    """Decision 30: gentle = CI end with fewer alerts, strict = the other end."""
    d = json.loads((OUTPUT_DIR / "squat_thresholds.json").read_text())["criteria"]["hips_below_knees"]
    # fail if ABOVE: fewer alerts = higher threshold
    assert load_thresholds("squat", "gentle")["hips_below_knees"][0] == d["ci_high"]
    assert load_thresholds("squat", "strict")["hips_below_knees"][0] == d["ci_low"]
    # a conservative threshold already sits at the gentle end (decision 24)
    assert load_thresholds("squat", "gentle")["forward_trunk_lean"] == load_thresholds("squat")["forward_trunk_lean"]
    with pytest.raises(ValueError):
        load_thresholds("squat", "extreme")


def test_fails_direction_and_missing_value():
    assert fails(70, (65, "above")) and not fails(60, (65, "above"))
    assert fails(0.3, (0.36, "below")) and not fails(np.nan, (0.36, "below")) and not fails(None, (1, "above"))


# ---------------------------------------------------------------- body check

def test_body_check_passes_for_standing_side_view():
    items = body_check("squat", side_frame(), W, H)
    assert all(items.values())


@pytest.mark.parametrize("case, item", [("outside", "in_frame"), ("two_people", "one_person"),
                                        ("facing", "orientation_side"), ("bent", "start_pose"),
                                        ("nobody", "in_frame")])
def test_body_check_fails(case, item):
    f, n = side_frame(), 1
    if case == "outside":
        f = side_frame(ground=H + 40)          # feet below the image
    elif case == "two_people":
        n = 2
    elif case == "facing":                     # shoulders far apart = facing the camera
        f["r_shoulder"] = (f["l_shoulder"][0] + 150, f["l_shoulder"][1], 0.9)
    elif case == "bent":
        f = side_frame(knee=100)
    elif case == "nobody":
        f = None
    assert body_check("squat", f, W, H, n)[item] is False


def test_check_needs_hold_time_then_ready_and_start():
    eng = LiveEngine("squat", FPS)
    with pytest.raises(RuntimeError):
        eng.start()
    for _ in range(int(CHECK_HOLD_S * FPS) - 2):
        res = eng.update(side_frame(), W, H)
    assert res.phase == "check" and not res.checks["measuring"]
    eng.update(None, W, H)                     # one bad frame restarts the hold
    for _ in range(int(CHECK_HOLD_S * FPS) - 2):
        res = eng.update(side_frame(), W, H)
    assert res.phase == "check"
    for _ in range(3):
        res = eng.update(side_frame(), W, H)
    assert res.phase == "ready" and res.checks["measuring"] and res.hint == fm.SETUP["countdown"]
    # reference bone lengths measured during the check (decision 9)
    thigh, shin = eng.an.refs[("hip", "knee", "ankle")]
    assert abs(thigh - 150) < 1 and abs(shin - 150) < 1


def test_check_hint_tells_what_to_fix():
    eng = LiveEngine("squat", FPS)
    assert eng.update(side_frame(ground=H + 40), W, H).hint == fm.SETUP["body_not_in_frame"]
    assert eng.update(side_frame(knee=100), W, H).hint == fm.SETUP["start_standing"]


def front_frame(arm_up=0.0):
    """Front view, arms by the shoulders (elbows bent) for the shoulder press."""
    f = {}
    for side, dx in (("l", 1), ("r", -1)):
        sh, hip = (640 + dx * 90, 250), (640 + dx * 60, 450)
        el = (sh[0] + dx * 70, sh[1] + 60)
        wr = (el[0], el[1] - 110 - arm_up)
        pts = {"shoulder": sh, "elbow": el, "wrist": wr, "hip": hip, "knee": (hip[0], 560), "ankle": (hip[0], 680),
               "heel": (hip[0], 690), "foot_index": (hip[0] + dx * 10, 700)}
        f.update({f"{side}_{j}": (x, y, 0.9) for j, (x, y) in pts.items()})
    return f


def test_shoulder_press_check_measures_both_arms():
    eng = LiveEngine("shoulder", FPS)
    for _ in range(int(CHECK_HOLD_S * FPS) + 1):
        res = eng.update(front_frame(), W, H)
    assert res.phase == "ready" and set(eng.an.refs) == {"il", "ir"}
    assert body_check("shoulder", side_frame(), W, H)["orientation_front"] is False


def test_push_up_check_needs_the_plank():
    assert body_check("push_up", side_frame(), W, H)["start_pose"] is False   # standing


# ---------------------------------------------------------------- synthetic counting and errors

def test_deep_squats_counted_and_clean():
    eng = ready_engine()
    events = run(eng, squat_frames(wave(4, low=60)))
    assert eng.counter.count == 4
    assert not any(e.criterion == "hips_below_knees" for e in events)


def test_shallow_counted_squats_get_go_lower():
    eng = ready_engine()
    events = run(eng, squat_frames(wave(3, low=100)))
    assert eng.counter.count == 3
    assert all("hips_below_knees" in failed for failed in eng.rep_failed)
    lower = [e for e in events if e.criterion == "hips_below_knees"]
    assert len(lower) == 3 and lower[0].text == fm.correction("squat", "hips_below_knees")
    s = eng.summary()        # "Go lower" is advice: the reps stay clean, with tips (decision 35)
    assert s["corrections"]["hips_below_knees"] == 3 and s["clean_reps"] == 3 and s["tip_reps"] == 3
    assert s["correction_reps"] == 0


def test_too_shallow_movement_is_reported_not_counted():
    """incomplete_bottom: never below rep_down -> 'Go lower' (feedback_messages.INCOMPLETE)."""
    eng = ready_engine()
    events = run(eng, squat_frames(wave(3, low=140)))
    assert eng.counter.count == 0 and eng.incomplete_count >= 2
    assert any(e.kind == "incomplete" and e.text == "Go lower" for e in events)


def test_heel_lift_flagged_at_rep_end():
    """Squat checks run at the rep end on 16 resampled frames (ALEX method): heels up at the bottom ->
    'Keep your heels down' for that rep."""
    eng = ready_engine()
    knees = wave(1, low=60)
    bottom = int(np.argmin(knees))
    frames = [side_frame(k, heel_lift=25 if abs(i - bottom) < 15 else 0) for i, k in enumerate(knees)]
    events = run(eng, frames)
    assert eng.counter.count == 1 and "feet_flat" in eng.rep_failed[0]
    assert any(e.criterion in eng.rep_failed[0] for e in events)


def test_heel_lift_dense_mode_fired_during_the_rep():
    """sparse=False (first version, kept for the comparison): the running check fired before the rep ended."""
    eng = LiveEngine("squat", FPS, sparse=False)
    eng.use_offline_references([side_frame()])
    knees = wave(1, low=60)
    bottom = int(np.argmin(knees))
    count_at_event = None
    for i, k in enumerate(knees):
        for e in eng.update(side_frame(k, heel_lift=25 if abs(i - bottom) < 15 else 0), W, H).events:
            if e.criterion == "feet_flat":
                count_at_event = eng.counter.count
    assert count_at_event == 0 and eng.counter.count == 1


def test_trunk_lean_is_a_mild_cue():
    eng = ready_engine()
    knees = wave(1, low=60)
    events = run(eng, [side_frame(k, lean=60 if k < 120 else 5) for k in knees])
    lean = [e for e in events if e.criterion == "forward_trunk_lean"]
    assert lean and lean[0].severity == "advice"


def test_highlight_and_angle_for_drawing():
    eng = ready_engine()
    res = eng.update(side_frame(knee=120), W, H)
    landmark, label, value = res.angle
    assert landmark.endswith("_knee") and label == "Knee" and abs(value - 120) < 1
    events = run(eng, squat_frames(wave(1, low=100)))
    assert events and eng.highlight == [("hip", "knee"), ("knee", "ankle")]


def test_every_event_text_comes_from_feedback_messages():
    eng = ready_engine()
    events = run(eng, squat_frames(wave(2, low=100)) + squat_frames(wave(2, low=60)))
    texts = {t for items in fm.CORRECTIONS.values() for t, _ in items.values()} | {fm.GOOD_REP}
    assert events and all(e.text in texts for e in events)


def test_summary_has_only_statistics():
    eng = ready_engine()
    run(eng, squat_frames(wave(2, low=60)))
    s = eng.summary()
    assert set(s) == {"exercise", "reps", "clean_reps", "tip_reps", "correction_reps", "unchecked_reps", "incomplete", "corrections",
                      "duration_s", "rep_quality"}
    assert s["reps"] == 2 and len(s["rep_quality"]) == 2


def lunge_frame(front_knee, x0=640, ground=650, bone=150):
    """Side view lunge facing image-right: front leg 'l' bends to front_knee, back leg 'r' bends
    a little less with the thigh near vertical, so its knee is the lower one (features.lunge_legs)."""
    bend = math.radians(180 - front_knee)
    ankle = (x0 + 100, ground)
    k = (ankle[0] + bone * math.sin(bend / 2), ankle[1] - bone * math.cos(bend / 2))
    hip = (k[0] - bone * math.sin(bend / 2), k[1] - bone * math.cos(bend / 2))
    a = 0.1 * bend
    b = a + math.radians(180 - min(178, front_knee + 20))
    bk = (hip[0] - bone * math.sin(a), hip[1] + bone * math.cos(a))
    ba = (bk[0] - bone * math.sin(b), bk[1] + bone * math.cos(b))
    sh = (hip[0] + 5, hip[1] - 1.3 * bone)
    f = {}
    for side, pts in (("l", {"hip": hip, "knee": k, "ankle": ankle}), ("r", {"hip": hip, "knee": bk, "ankle": ba})):
        pts.update({"shoulder": sh, "elbow": (sh[0], sh[1] + 130), "wrist": (sh[0], sh[1] + 250),
                    "heel": (pts["ankle"][0] - 15, pts["ankle"][1] + 5),
                    "foot_index": (pts["ankle"][0] + 30, pts["ankle"][1] + 5)})
        for j, (x, y) in pts.items():
            f[f"{side}_{j}"] = (x + (0 if side == "l" else 3), y, 0.9)
    return f


def test_lunge_counter_uses_front_knee():
    """Decision 33: lunge counted on the front knee, rep_down 130 / rep_up 150."""
    assert EXERCISES["lunge"]["rep_down"] == 130 and EXERCISES["lunge"]["rep_up"] == 150
    eng = LiveEngine("lunge", FPS)
    eng.use_offline_references([lunge_frame(170), lunge_frame(90)])
    events = run(eng, [lunge_frame(k) for k in wave(3, low=50, high=172)])
    assert eng.counter.count == 3
    assert all("front_knee_90" in failed for failed in eng.rep_failed)
    assert events and all(e.text in [t for t, _ in fm.CORRECTIONS["lunge"].values()] + [fm.GOOD_REP] for e in events)


# ---------------------------------------------------------------- replay of recorded TRAIN videos

def _cached(name):
    return any(CACHE.glob(f"*{Path(name).stem}*"))


COUNTS = pd.read_csv(OUTPUT_DIR / "rep_count_results.csv") if (OUTPUT_DIR / "rep_count_results.csv").exists() else None


@pytest.mark.parametrize("row", [] if COUNTS is None else COUNTS.to_dict("records"), ids=lambda r: r["file"][:-4])
def test_replay_counts_equal_07(row):
    if not _cached(row["file"]):
        pytest.skip("landmark cache missing")
    from pose_utils import load_landmarks
    fps, frames = load_landmarks(MENDELEY_DIR / row["exercise"] / row["quality"] / EXERCISES[row["exercise"]]["view"]
                                 / row["file"])
    eng, _ = replay(row["exercise"], frames, fps)
    assert eng.counter.count == row["counted"]


@pytest.mark.parametrize("exercise, csv, feats, view", [
    ("push_up", "push_up_rep_features.csv",
     {"sagging": "hip_bend_min", "piking": "hip_bend_max", "not_deep_enough": "depth_min"}, "side"),
    ("shoulder", "shoulder_rep_features.csv",
     {"incomplete_lockout": "lockout_worse_arm", "not_low_enough": "depth_worse_arm", "asymmetry": "asymmetry_max"},
     "front")])
def test_replay_rep_errors_equal_calibration(exercise, csv, feats, view):
    """Per-rep errors of the live engine = the calibration features compared with the final thresholds."""
    from pose_utils import load_landmarks
    df = pd.read_csv(OUTPUT_DIR / csv).dropna(subset=["rep"])
    thr = load_thresholds(exercise)
    checked = 0
    for video, d in list(df.groupby("video"))[:8]:
        if not _cached(video):
            continue
        fps, frames = load_landmarks(MENDELEY_DIR / exercise / d.quality.iloc[0] / view / video)
        eng, _ = replay(exercise, frames, fps)
        assert eng.counter.count == len(d)
        for (_, r), got in zip(d.iterrows(), eng.rep_failed):
            expected = sorted(c for c, f in feats.items() if fails(r[f], thr[c]))
            assert [g for g in got if g in feats] == expected, (video, r.rep)
            checked += 1
    if not checked:
        pytest.skip("landmark cache missing")


def test_replay_deadlift_ordered_rule_matches_calibration():
    from pose_utils import load_landmarks
    df = pd.read_csv(OUTPUT_DIR / "deadlift_rep_features.csv")
    names = {"ehe": "early_hip_elevation", "oe": "overextension", "etf": "excessive_trunk_flexion"}
    agree = n = 0
    for r in df.groupby("class").head(5).itertuples():
        if not _cached(r.video):
            continue
        fps, frames = load_landmarks(DEADLIFT_DIR / f"{r.video}.mp4")
        eng, _ = replay("deadlift", frames, fps)
        expected = sorted(names[x] for x in str(r.flags).split() if x != "nan")
        agree += eng.counter.count == 1 and eng.rep_failed[0] == expected
        n += 1
    if not n:
        pytest.skip("landmark cache missing")
    assert agree / n >= 0.9


def test_replay_push_up_021_bad_says_straighten_your_arms():
    """Decision 17: arms never straight, no rep counted -> 'Straighten your arms' (after 2 tops, decision 20)."""
    name = "subject_021_push_up_bad_side.mp4"
    if not _cached(name):
        pytest.skip("landmark cache missing")
    from pose_utils import load_landmarks
    fps, frames = load_landmarks(MENDELEY_DIR / "push_up" / "bad" / "side" / name)
    eng, events = replay("push_up", frames, fps)
    alerts = [e for e in events if e.text == "Straighten your arms"]
    assert eng.counter.count == 0 and len(alerts) >= 10


# ---------------------------------------------------------------- domain shift: 16 samples per rep

def _jitter_rep(fps, seed):
    """One squat with 1.5 px landmark jitter at this frame rate: (sparse heel_range, dense heel_range)."""
    rng = np.random.default_rng(seed)
    frames = [{n: (x + rng.normal(0, 1.5), y + rng.normal(0, 1.5), v) for n, (x, y, v) in side_frame(k).items()}
              for k in wave(1, low=60, fps=fps)]
    eng = LiveEngine("squat", fps)
    eng.use_offline_references([side_frame()])
    run(eng, frames)
    rep = eng.counter.reps[0]
    heel = eng.get("heel", 0, rep.end)
    return eng.an.rep_features(eng.get, rep, 0)["heel_range"], np.nanmax(heel) - np.nanmin(heel)


def test_sparse_rep_features_do_not_grow_with_frames_per_rep():
    """REPORT_NOTES 2026-11-18: a range over every frame grows with the number of frames (jitter); the
    16-sample features, like the ALEX calibration, stay the same at 15 and 90 fps."""
    low = np.mean([_jitter_rep(15, s) for s in range(20)], axis=0)
    high = np.mean([_jitter_rep(90, s) for s in range(20)], axis=0)
    assert high[1] - low[1] > 0.8              # dense: grows
    assert abs(high[0] - low[0]) < 0.5         # sparse: stable


def test_resample_rep_takes_16_evenly_spaced_frames_with_both_ends():
    from rep_features import resample_rep
    x = np.arange(100, dtype=float)
    s = resample_rep({"x": x}, 0, 99)["x"]
    assert len(s) == 16 and s[0] == 0 and s[-1] == 99 and np.all(np.diff(s) >= 6)


def test_calibration_and_live_engine_use_the_same_rep_feature_code():
    import live_engine
    import rep_features
    for script, name in (("06_squat_calibration.py", "squat_rep_features"), ("10_lunge_calibration.py", "lunge_rep_values")):
        src = (ROOT / script).read_text()
        assert f"from rep_features import MIN_MEASURED, {name}" in src and f"def {name}" not in src
        assert getattr(live_engine, name) is getattr(rep_features, name)


def test_clean_rep_definition_advice_does_not_break_clean():
    """Decision 35: clean = no correction (warning); advice-only reps are clean 'with tips'."""
    eng = LiveEngine("squat", FPS)
    eng.rep_quality = ["good", "advice", "warning", "advice", "good"]
    eng.counter.count = 5
    s = eng.summary(10.0)
    assert (s["clean_reps"], s["tip_reps"], s["correction_reps"]) == (4, 2, 1)
