"""Cleaning of joint-angle signals: visibility filter, geometric checks, plausibility check,
gap filling, smoothing. The same rules are used offline (dataset calibration) and online
(live webcam, OnlineAngleFilter)."""
import math
from collections import deque

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from pose_utils import joint_angle

VIS_THRESHOLD = 0.5   # MediaPipe landmark visibility below this = joint not trusted
BONE_TOL = 0.30       # a bone may differ at most 30% from its reference pixel length
MAX_GAP_S = 0.3       # gaps up to this long are interpolated; longer gaps stay missing

# Anatomically plausible range (degrees) of the angle at the middle joint.
# Values outside are tracking errors, not posture. Initial values; revisited during calibration.
ANGLE_LIMITS = {
    "knee": (30, 180),   # hip-knee-ankle; even a very deep squat stays above ~35
    "hip": (30, 180),    # shoulder-hip-knee
    "elbow": (20, 180),  # shoulder-elbow-wrist
}


def bone_lengths(frame, side, joints):
    """Pixel lengths of the two segments of the joint triple, e.g. (thigh, shin) for hip-knee-ankle."""
    a, b, c = (frame[f"{side}_{j}"][:2] for j in joints)
    return math.dist(a, b), math.dist(b, c)


def reference_lengths(frames, side, joints, vis_thr=VIS_THRESHOLD):
    """Offline reference bone lengths: median over all frames where the 3 landmarks are visible.
    (The live app measures them during the pre-exercise body check instead.)"""
    lengths = [bone_lengths(f, side, joints) for f in frames
               if f and min(f[f"{side}_{j}"][2] for j in joints) >= vis_thr]
    return tuple(np.median(lengths, axis=0)) if lengths else None


def check_angle(frame, side, joints, ref_lengths=None, lowest=None,
                vis_thr=VIS_THRESHOLD, bone_tol=BONE_TOL):
    """Angle at joints[1] for one frame plus the reason it was accepted or rejected:
    'ok', 'no_person', 'low_visibility', 'bone_length', 'vertical_order', 'out_of_range'.
    ref_lengths: reference (segment1, segment2) pixel lengths, or None to skip that check.
    lowest: joint that must be lowest in the image (e.g. 'ankle' for standing exercises), or None."""
    if frame is None:
        return None, "no_person"
    pts = [frame[f"{side}_{j}"] for j in joints]
    if min(p[2] for p in pts) < vis_thr:
        return None, "low_visibility"
    if ref_lengths is not None:
        for length, ref in zip(bone_lengths(frame, side, joints), ref_lengths):
            if abs(length - ref) > bone_tol * ref:
                return None, "bone_length"
    if lowest is not None:
        y_low = frame[f"{side}_{lowest}"][1]  # image y grows downwards
        if any(frame[f"{side}_{j}"][1] > y_low for j in joints if j != lowest):
            return None, "vertical_order"
    angle = joint_angle(pts[0][:2], pts[1][:2], pts[2][:2])
    lo, hi = ANGLE_LIMITS[joints[1]]
    if not lo <= angle <= hi:
        return None, "out_of_range"
    return angle, "ok"


def valid_angle(frame, side, joints, **kwargs):
    """Angle at joints[1] for one frame, or None if any check fails (see check_angle)."""
    return check_angle(frame, side, joints, **kwargs)[0]


def angle_series(frames, side, joints, lowest=None, bone_tol=BONE_TOL, vis_thr=VIS_THRESHOLD):
    """Return (raw, valid, reasons) per frame. raw: angle whenever a person was detected
    (no filtering); valid: NaN unless check_angle accepts the frame; reasons: check_angle reason.
    Reference bone lengths are the median of the video. bone_tol=None skips the length check."""
    ref = reference_lengths(frames, side, joints, vis_thr) if bone_tol is not None else None
    raw = np.full(len(frames), np.nan)
    valid = np.full(len(frames), np.nan)
    reasons = []
    for i, f in enumerate(frames):
        if f is not None:
            raw[i] = joint_angle(*(f[f"{side}_{j}"][:2] for j in joints))
        angle, reason = check_angle(f, side, joints, ref, lowest, vis_thr, bone_tol or BONE_TOL)
        if angle is not None:
            valid[i] = angle
        reasons.append(reason)
    return raw, valid, np.array(reasons)


def body_in_frame(frame, width, height, vis_thr=VIS_THRESHOLD):
    """Pre-exercise check for the live app: every tracked landmark is visible and inside the image."""
    if frame is None:
        return False
    return all(p[2] >= vis_thr and 0 <= p[0] <= width and 0 <= p[1] <= height for p in frame.values())


def valid_ratio(x):
    """Percentage of frames with a non-missing value (per-video quality metric)."""
    x = np.asarray(x, dtype=float)
    return 100.0 * np.count_nonzero(~np.isnan(x)) / max(len(x), 1)


def measured_only(signal, valid):
    """Keep smoothed/filtered values only on frames that had a real measurement (valid not NaN).
    Calibration min/max must use this: interpolated or held frames are not measurements."""
    signal = np.asarray(signal, dtype=float)
    return np.where(np.isnan(np.asarray(valid, dtype=float)), np.nan, signal)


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


def smooth_angles(x, fps, max_gap_s=MAX_GAP_S, clip=(0, 180)):
    """Offline smoothing: fill short gaps, then per continuous segment a median filter (~0.2 s,
    removes single-frame spikes) and a Savitzky-Golay filter (~0.4 s, order 2, keeps the depth
    of the movement's lowest point better than a moving average).
    clip=None for signals that are not angles (e.g. a height ratio that can be negative)."""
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
    if clip is None:
        return out
    return np.clip(out, *clip)  # Savitzky-Golay can overshoot slightly at peaks near 180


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
