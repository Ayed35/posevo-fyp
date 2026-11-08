"""Unit tests for calibration helpers and squat features.  Run:  pytest -v"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration import auc, best_threshold, replay, upsample  # noqa: E402
from features import (heel_lift, hip_back, hip_bend, hip_depth, knee_height, lunge_legs, trunk_lean_signed,  # noqa: E402
                      shoulder_height, trunk_lean)


def test_upsample_interpolates_between_samples():
    up, idx = upsample([0.0, 30.0], dt=0.1, fps=30)
    assert list(idx) == [0, 3] and up == pytest.approx([0, 10, 20, 30])


def test_upsample_leaves_long_gap_empty():
    up, idx = upsample([0.0, np.nan, np.nan, 30.0], dt=0.15, fps=30)
    assert np.isnan(up[1:idx[3]]).all()


def test_replay_reads_only_measured_samples():
    offline, online = replay([170, np.nan, 150, 120, 100], dt=0.1)
    assert np.isnan(offline[1]) and np.isnan(online[1]) and not np.isnan(online[4])


def test_replay_online_lags_at_the_bottom():
    # the causal filter cannot reach a sharp minimum: live minimum >= true minimum
    x = [170, 150, 120, 90, 120, 150, 170]
    offline, online = replay(x, dt=0.15)
    assert np.nanmin(online) > 90


def test_auc_perfect_and_reversed():
    assert auc([5, 6], [1, 2]) == 1.0 and auc([1, 2], [5, 6]) == 0.0


def test_best_threshold_finds_gap_and_direction():
    r = best_threshold([1, 2, 3, 10, 11, 12], [False, False, False, True, True, True])
    assert r["fail_if"] == "above" and 3 < r["threshold"] < 10 and r["balanced_accuracy"] == 1.0
    r = best_threshold([1, 2, 3, 10, 11, 12], [True, True, True, False, False, False])
    assert r["fail_if"] == "below" and r["sensitivity"] == 1.0


def _f(**pts):
    return {k: (*v, 0.9) for k, v in pts.items()}


def test_hip_depth_positive_when_hip_below_knee():
    assert hip_depth(_f(l_hip=(0, 110), l_knee=(50, 100)), "l", 50) == pytest.approx(0.2)


def test_hip_back_positive_when_hip_behind_ankle():
    # facing right (+1): hip at x=0 is behind the ankle at x=40
    assert hip_back(_f(l_hip=(0, 100), l_ankle=(40, 200)), "l", 40, 1) == pytest.approx(1.0)


def test_trunk_lean_upright_and_horizontal():
    assert trunk_lean(_f(l_shoulder=(0, 0), l_hip=(0, 100)), "l") == pytest.approx(0)
    assert trunk_lean(_f(l_shoulder=(100, 100), l_hip=(0, 100)), "l") == pytest.approx(90)


def test_heel_lift_positive_when_heel_up():
    assert heel_lift(_f(l_heel=(0, 90), l_foot_index=(10, 100)), "l") == pytest.approx(45)


def test_shoulder_height_one_at_top_smaller_at_bottom():
    top = _f(l_shoulder=(0, 100), l_wrist=(0, 200))
    bottom = _f(l_shoulder=(0, 160), l_wrist=(0, 200))
    assert shoulder_height(top, "l", 100) == pytest.approx(1.0)
    assert shoulder_height(bottom, "l", 100) == pytest.approx(0.4)


def test_shoulder_height_none_when_wrist_hidden():
    f = {"l_shoulder": (0, 100, 0.9), "l_wrist": (0, 200, 0.1)}
    assert shoulder_height(f, "l", 100) is None


def test_hip_bend_straight_pike_sag():
    straight = _f(l_shoulder=(0, 100), l_hip=(50, 100), l_ankle=(100, 100))
    pike = _f(l_shoulder=(0, 100), l_hip=(50, 90), l_ankle=(100, 100))
    sag = _f(l_shoulder=(0, 100), l_hip=(50, 110), l_ankle=(100, 100))
    assert hip_bend(straight, "l") == pytest.approx(0, abs=1e-9)
    assert hip_bend(pike, "l") > 0 and hip_bend(sag, "l") < 0
    assert hip_bend(pike, "l") == pytest.approx(-hip_bend(sag, "l"))


def test_lunge_back_leg_is_the_lower_knee():
    assert lunge_legs(_f(l_knee=(0, 280), r_knee=(50, 200))) == ("r", "l")
    assert lunge_legs(_f(l_knee=(0, 200), r_knee=(50, 280))) == ("l", "r")


def test_knee_height_zero_on_floor():
    f = _f(l_knee=(0, 300), r_knee=(0, 200), l_ankle=(0, 300), r_ankle=(0, 300), l_heel=(0, 300),
           r_heel=(0, 300), l_foot_index=(0, 300), r_foot_index=(0, 300))
    assert knee_height(f, "l", 100) == pytest.approx(0) and knee_height(f, "r", 100) == pytest.approx(1)


def test_trunk_lean_signed_forward_and_back():
    fwd = _f(l_shoulder=(10, 0), l_hip=(0, 100))
    back = _f(l_shoulder=(-10, 0), l_hip=(0, 100))
    assert trunk_lean_signed(fwd, "l", 1) > 0 and trunk_lean_signed(back, "l", 1) < 0
    assert trunk_lean_signed(fwd, "l", -1) < 0
