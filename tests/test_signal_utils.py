"""Unit tests for joint_angle and the signal-cleaning functions.  Run:  pytest -v"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose_utils import joint_angle  # noqa: E402
from signal_utils import (OnlineAngleFilter, fill_short_gaps, smooth_angles,  # noqa: E402
                          valid_angle, valid_ratio)

KNEE = ("hip", "knee", "ankle")


def frame(hip, knee, ankle, vis=(0.9, 0.9, 0.9)):
    return {"l_hip": (*hip, vis[0]), "l_knee": (*knee, vis[1]), "l_ankle": (*ankle, vis[2])}


# joint_angle
def test_angle_straight_leg_is_180():
    assert joint_angle((0, 0), (0, 1), (0, 2)) == pytest.approx(180)


def test_angle_right_angle_is_90():
    assert joint_angle((0, 0), (0, 1), (1, 1)) == pytest.approx(90)


def test_angle_is_never_above_180():
    assert joint_angle((1, 0), (0, 0), (-1, -0.1)) <= 180


# valid_angle
def test_valid_angle_no_person():
    assert valid_angle(None, "l", KNEE) is None


def test_valid_angle_ok():
    assert valid_angle(frame((0, 0), (0, 1), (1, 1)), "l", KNEE) == pytest.approx(90)


def test_valid_angle_low_visibility_rejected():
    f = frame((0, 0), (0, 1), (1, 1), vis=(0.9, 0.3, 0.9))
    assert valid_angle(f, "l", KNEE) is None


def test_valid_angle_impossible_knee_rejected():
    # ankle almost on top of the hip -> about 11 degrees, below the 30 degree knee limit
    f = frame((0, 0), (0, 1), (0.2, 0))
    assert valid_angle(f, "l", KNEE) is None


# valid_ratio
def test_valid_ratio():
    assert valid_ratio([1, np.nan, 3, np.nan]) == pytest.approx(50)


# fill_short_gaps (fps 10 and 0.3 s -> gaps up to 3 frames are filled)
def test_short_gap_is_interpolated():
    x = fill_short_gaps([100, np.nan, np.nan, 130], fps=10)
    assert np.allclose(x, [100, 110, 120, 130])


def test_long_gap_stays_missing():
    x = fill_short_gaps([100, np.nan, np.nan, np.nan, np.nan, 150], fps=10)
    assert np.isnan(x[1:5]).all()


def test_edge_gap_not_extrapolated():
    x = fill_short_gaps([np.nan, 100, 110], fps=10)
    assert np.isnan(x[0])


# smooth_angles
def test_single_frame_spike_removed():
    x = np.full(30, 160.0)
    x[15] = 40.0
    assert smooth_angles(x, fps=15)[15] > 150


def test_smoothed_values_stay_in_range():
    x = np.full(30, 179.0)
    x[::2] = 180.0
    s = smooth_angles(x, fps=15)
    assert s.max() <= 180 and s.min() >= 0


def test_smoothing_keeps_long_gap():
    x = np.concatenate([np.full(20, 150.0), np.full(10, np.nan), np.full(20, 150.0)])
    assert np.isnan(smooth_angles(x, fps=15)[20:30]).all()


# OnlineAngleFilter (live webcam)
def test_online_filter_holds_value_in_short_gap():
    flt = OnlineAngleFilter(fps=10)
    flt.update(150)
    assert flt.update(None) == pytest.approx(150)


def test_online_filter_resets_after_long_gap():
    flt = OnlineAngleFilter(fps=10)
    flt.update(150)
    for _ in range(4):
        out = flt.update(None)
    assert out is None


def test_online_filter_damps_spike():
    flt = OnlineAngleFilter(fps=15)
    for _ in range(5):
        flt.update(160)
    assert flt.update(40) > 150
