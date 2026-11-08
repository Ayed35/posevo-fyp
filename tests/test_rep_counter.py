"""Unit tests for the repetition counter state machine.  Run:  pytest -v"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rep_counter import RepCounter  # noqa: E402


def run(angles, down=120, up=160, fps=10, min_rep_s=0.4):
    c = RepCounter(down, up, fps, min_rep_s)
    for a in angles:
        c.update(a)
    return c


def squat_wave(n_reps, fps=10, period_s=2.0, low=80, high=175):
    t = np.arange(int(n_reps * period_s * fps)) / fps
    return list(high - (high - low) * (1 - np.cos(2 * np.pi * t / period_s)) / 2)


def test_counts_full_reps():
    c = run(squat_wave(5))
    assert c.count == 5 and len(c.reps) == 5


def test_bottom_and_min_angle_recorded():
    c = run(squat_wave(1))
    assert abs(c.reps[0].min_angle - 80) < 1 and c.reps[0].start < c.reps[0].bottom < c.reps[0].end


def test_partial_rep_at_start_not_counted():
    # starts at the bottom (no standing seen first): first rise only arms the counter
    assert run([90, 120, 170, 100, 100, 100, 100, 170]).count == 1


def test_jitter_between_thresholds_is_ignored():
    assert run([170] + [150, 125, 155, 130, 150] * 4 + [170]).count == 0


def test_shallow_rep_not_counted():
    assert run([170, 140, 130, 140, 170]).count == 0


def test_missing_frames_do_not_change_state():
    assert run([170, None, 100, None, None, 100, 170]).count == 1


def test_too_fast_rep_is_rejected():
    assert run([170, 100, 170], fps=10, min_rep_s=0.4).count == 0


# incomplete tops (decision 17): repeated movement that the counter does not count must be detected
def incomplete_wave(n, fps=15, period_s=1.0, low=0.55, high=0.82):
    t = np.arange(int(n * period_s * fps)) / fps
    return list(high - (high - low) * (1 - np.cos(2 * np.pi * t / period_s)) / 2)


def test_repeated_movement_without_lockout_is_detected():
    # push-up-like signal that never reaches the top (up 0.90): no rep counted, every top reported
    c = RepCounter(0.80, 0.90, 15, amplitude=0.10)
    events = [c.update(v) for v in incomplete_wave(6)]
    assert c.count == 0
    assert events.count("incomplete_top") >= 5 and len(c.incomplete) == events.count("incomplete_top")


def test_full_reps_give_no_incomplete_top():
    c = RepCounter(0.80, 0.90, 15, amplitude=0.10)
    events = [c.update(v) for v in incomplete_wave(5, high=1.0)]
    assert c.count >= 4 and "incomplete_top" not in events


def test_small_wobble_at_bottom_is_not_an_incomplete_top():
    c = RepCounter(0.80, 0.90, 15, amplitude=0.10)
    signal = [1.0] * 5 + [0.5, 0.55, 0.53, 0.56, 0.5] * 3 + [1.0] * 5
    assert "incomplete_top" not in [c.update(v) for v in signal] and c.count == 1


def test_real_video_021_bad_arms_never_straight():
    """Mendeley push-up 021 bad (arms never straighten): 0 counted reps, many incomplete tops."""
    from config import MENDELEY_DIR, OUTPUT_DIR
    from exercise_config import EXERCISES
    cache = OUTPUT_DIR / "landmark_cache"
    if not any(cache.glob("*subject_021_push_up_bad_side*")):
        pytest.skip("landmark cache for push-up 021 bad not available")
    from pose_utils import load_landmarks
    from rep_counter import count_reps, counter_signal
    cfg = EXERCISES["push_up"]
    fps, frames = load_landmarks(MENDELEY_DIR / "push_up" / "bad" / "side" / "subject_021_push_up_bad_side.mp4")
    c = count_reps(counter_signal(frames, fps, cfg), fps, cfg["rep_down"], cfg["rep_up"], cfg["rep_amplitude"])
    assert c.count == 0 and len(c.incomplete) >= 10


# pose gate (decision 19): a "rep" done mostly out of plank (on the knees) is not counted
def test_rep_on_the_knees_is_rejected():
    c = RepCounter(0.80, 0.90, 10)
    for v, ok in [(1.0, True)] * 3 + [(0.5, False)] * 6 + [(1.0, False)] * 2:
        c.update(v, ok)
    assert c.count == 0 and len(c.rejected) == 1


def test_rep_in_plank_is_counted_and_unknown_pose_does_not_block():
    c = RepCounter(0.80, 0.90, 10)
    for v, ok in [(1.0, True)] * 3 + [(0.5, True)] * 3 + [(0.5, None)] * 3 + [(1.0, True)] * 2:
        c.update(v, ok)
    assert c.count == 1 and not c.rejected


# lockout alert only after 2 flagged tops in a row (decision 20)
def test_lockout_alert_needs_two_flagged_tops_in_a_row():
    from push_up import lockout_alerts
    assert lockout_alerts([True, False, True, False]) == [False, False, False, False]
    assert lockout_alerts([True, True, True, False, True]) == [False, True, True, False, False]


def test_shallow_repeated_movement_is_reported_as_incomplete_bottom():
    # starts in the start position (1.0) and dips to 0.85 > down 0.80 again and again: no rep, all reported
    c = RepCounter(0.80, 0.90, 15, amplitude=0.10)
    events = [c.update(v) for v in incomplete_wave(5, low=0.70, high=1.0)[:3] + incomplete_wave(5, low=0.84, high=1.0)]
    assert c.count == 0 and events.count("incomplete_bottom") >= 4 and len(c.shallow) >= 4
