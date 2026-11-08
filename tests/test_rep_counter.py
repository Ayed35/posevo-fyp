"""Unit tests for the repetition counter state machine.  Run:  pytest -v"""
import sys
from pathlib import Path

import numpy as np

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
