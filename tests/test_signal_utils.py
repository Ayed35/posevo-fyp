"""Unit tests for joint_angle and the signal-cleaning functions.  Run:  pytest -v"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose_utils import LM, joint_angle, relabel_by_x  # noqa: E402
from signal_utils import (OnlineAngleFilter, body_in_frame, check_angle,  # noqa: E402
                          fill_short_gaps, measured_only, reference_lengths, smooth_angles,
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


# geometric checks (image y grows downwards; thigh and shin reference length 100 px)
REF = (100, 100)


def test_bone_too_short_rejected():
    # thigh 50 px instead of 100 (collapsed skeleton)
    f = frame((100, 150), (100, 200), (100, 300))
    assert check_angle(f, "l", KNEE, ref_lengths=REF) == (None, "bone_length")


def test_bone_within_tolerance_accepted():
    # thigh 120 px, shin 100 px: within +-30%
    f = frame((100, 80), (100, 200), (100, 300))
    assert check_angle(f, "l", KNEE, ref_lengths=REF)[1] == "ok"


def test_ankle_above_knee_rejected():
    f = frame((0, 0), (0, 100), (60, 20))
    assert check_angle(f, "l", KNEE, lowest="ankle") == (None, "vertical_order")


def test_deep_squat_hip_below_knee_accepted():
    # hip lower than the knee (y 210 > 200) but ankle still lowest: a correct deep squat
    f = frame((0, 210), (100, 200), (40, 280))
    assert check_angle(f, "l", KNEE, ref_lengths=REF, lowest="ankle")[1] == "ok"


def test_reference_lengths_is_median():
    frames = [frame((0, 0), (0, 100), (0, 200)), frame((0, 0), (0, 100), (0, 200)),
              frame((0, 0), (0, 10), (0, 20)), None]
    assert reference_lengths(frames, "l", KNEE) == pytest.approx((100, 100))


# body_in_frame (live pre-exercise check)
def test_body_inside_frame():
    assert body_in_frame(frame((50, 50), (50, 100), (50, 150)), width=200, height=200)


def test_body_partly_outside_frame():
    assert not body_in_frame(frame((50, 50), (50, 100), (50, 250)), width=200, height=200)


def test_body_low_visibility_fails_check():
    assert not body_in_frame(frame((50, 50), (50, 100), (50, 150), vis=(0.9, 0.9, 0.2)), 200, 200)


# measured_only
def test_measured_only_drops_interpolated_frames():
    s = measured_only([150, 120, 140], [150, np.nan, 140])
    assert np.isnan(s[1]) and s[0] == 150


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


# relabel_by_x (front view, decision 12)
def test_relabel_by_x_fixes_swapped_labels():
    # MediaPipe calls the image-right wrist "l_wrist" in this frame: relabelling follows x, not the label
    f = {n: (100.0 if n.startswith("l_") else 300.0, 50.0, 0.9) for n in LM}
    f["l_wrist"], f["r_wrist"] = (320.0, 40.0, 0.9), (90.0, 40.0, 0.8)
    g = relabel_by_x([f, None])
    assert g[1] is None
    assert g[0]["il_wrist"] == (90.0, 40.0, 0.8) and g[0]["ir_wrist"] == (320.0, 40.0, 0.9)
    assert g[0]["il_elbow"][0] == 100.0 and g[0]["ir_elbow"][0] == 300.0
