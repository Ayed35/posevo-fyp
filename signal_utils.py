"""Cleaning of joint-angle signals: visibility filter, plausibility check, gap filling, smoothing.
The same rules are used offline (dataset calibration) and online (live webcam, OnlineAngleFilter)."""
from collections import deque

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from pose_utils import joint_angle

VIS_THRESHOLD = 0.5   # MediaPipe landmark visibility below this = joint not trusted
MAX_GAP_S = 0.3       # gaps up to this long are interpolated; longer gaps stay missing

# Anatomically plausible range (degrees) of the angle at the middle joint.
# Values outside are tracking errors, not posture. Initial values; revisited during calibration.
ANGLE_LIMITS = {
    "knee": (30, 180),   # hip-knee-ankle; even a very deep squat stays above ~35
    "hip": (30, 180),    # shoulder-hip-knee
    "elbow": (20, 180),  # shoulder-elbow-wrist
}


def valid_angle(frame, side, joints, vis_thr=VIS_THRESHOLD):
    """Angle at joints[1] for one frame, or None if no person, a landmark is not visible
    enough, or the angle is outside ANGLE_LIMITS."""
    if frame is None:
        return None
    pts = [frame[f"{side}_{j}"] for j in joints]
    if min(p[2] for p in pts) < vis_thr:
        return None
    angle = joint_angle(pts[0][:2], pts[1][:2], pts[2][:2])
    lo, hi = ANGLE_LIMITS[joints[1]]
    return angle if lo <= angle <= hi else None


def angle_series(frames, side, joints, vis_thr=VIS_THRESHOLD):
    """Return (raw, valid) float arrays, NaN = missing.
    raw: angle whenever a person was detected (no filtering). valid: after valid_angle() rules."""
    raw = np.full(len(frames), np.nan)
    valid = np.full(len(frames), np.nan)
    for i, f in enumerate(frames):
        if f is None:
            continue
        pts = [f[f"{side}_{j}"][:2] for j in joints]
        raw[i] = joint_angle(*pts)
        a = valid_angle(f, side, joints, vis_thr)
        if a is not None:
            valid[i] = a
    return raw, valid


def valid_ratio(x):
    """Percentage of frames with a non-missing value (per-video quality metric)."""
    x = np.asarray(x, dtype=float)
    return 100.0 * np.count_nonzero(~np.isnan(x)) / max(len(x), 1)


def fill_short_gaps(x, fps, max_gap_s=MAX_GAP_S):
    """Linearly interpolate runs of NaN no longer than max_gap_s that have data on both sides.
    (pandas' `limit` alone would half-fill long gaps, so long runs are masked back to NaN.)"""
    s = pd.Series(x, dtype=float)
    max_len = int(round(max_gap_s * fps))
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("size")
    filled = s.interpolate(limit_area="inside")
    filled[isna & (run_len > max_len)] = np.nan
    return filled.to_numpy()


def _odd(value, minimum):
    n = max(minimum, int(round(value)))
    return n if n % 2 else n + 1


def _segments(mask):
    """(start, end) index pairs of consecutive True runs."""
    edges = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def smooth_angles(x, fps, max_gap_s=MAX_GAP_S):
    """Offline smoothing: fill short gaps, then per continuous segment a median filter (~0.2 s,
    removes single-frame spikes) and a Savitzky-Golay filter (~0.4 s, order 2, keeps the depth
    of the movement's lowest point better than a moving average)."""
    x = fill_short_gaps(x, fps, max_gap_s)
    out = np.full(len(x), np.nan)
    med_k = _odd(0.2 * fps, 3)
    sg_w = _odd(0.4 * fps, 5)
    for start, end in _segments(~np.isnan(x)):
        seg = x[start:end]
        if len(seg) >= med_k:
            seg = median_filter(seg, size=med_k, mode="nearest")
        if len(seg) >= sg_w:
            seg = savgol_filter(seg, sg_w, polyorder=2)
        out[start:end] = seg
    return np.clip(out, 0, 180)  # Savitzky-Golay can overshoot slightly at peaks near 180


class OnlineAngleFilter:
    """Causal smoother for the live webcam (uses past frames only).
    update() takes the angle from valid_angle() (or None) and returns the smoothed angle or None.
    A missing frame repeats the last output for up to max_gap_s, then the filter resets."""

    def __init__(self, fps, alpha=0.4, max_gap_s=MAX_GAP_S):
        self.alpha = alpha
        self.max_missing = int(round(max_gap_s * fps))
        self.recent = deque(maxlen=3)
        self.value = None
        self.missing = 0

    def update(self, angle):
        if angle is None:
            self.missing += 1
            if self.missing > self.max_missing:
                self.recent.clear()
                self.value = None
            return self.value
        self.missing = 0
        self.recent.append(angle)
        med = float(np.median(self.recent))
        self.value = med if self.value is None else self.alpha * med + (1 - self.alpha) * self.value
        return self.value


def online_series(x, fps, **kwargs):
    """Pass a recorded angle series (NaN = missing) frame by frame through OnlineAngleFilter,
    i.e. what the live app would have shown. Used for calibration (CLAUDE.md decision 6)."""
    flt = OnlineAngleFilter(fps, **kwargs)
    out = [flt.update(None if np.isnan(a) else float(a)) for a in np.asarray(x, dtype=float)]
    return np.array([np.nan if v is None else v for v in out])
