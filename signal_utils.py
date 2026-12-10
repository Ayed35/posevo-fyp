import math
from collections import deque

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from pose_utils import joint_angle

VIS_THRESHOLD = 0.5
BONE_TOL = 0.30
MAX_GAP_S = 0.3

ANGLE_LIMITS = {
    "knee": (30, 180),
    "hip": (30, 180),
    "elbow": (20, 180),
}


def bone_lengths(frame, side, joints):
    a, b, c = (frame[f"{side}_{j}"][:2] for j in joints)
    return math.dist(a, b), math.dist(b, c)


def reference_lengths(frames, side, joints, vis_thr=VIS_THRESHOLD):
    lengths = [bone_lengths(f, side, joints) for f in frames
               if f and min(f[f"{side}_{j}"][2] for j in joints) >= vis_thr]
    return tuple(np.median(lengths, axis=0)) if lengths else None


def check_angle(frame, side, joints, ref_lengths=None, lowest=None,
                vis_thr=VIS_THRESHOLD, bone_tol=BONE_TOL):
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
        y_low = frame[f"{side}_{lowest}"][1]
        if any(frame[f"{side}_{j}"][1] > y_low for j in joints if j != lowest):
            return None, "vertical_order"
    angle = joint_angle(pts[0][:2], pts[1][:2], pts[2][:2])
    lo, hi = ANGLE_LIMITS[joints[1]]
    if not lo <= angle <= hi:
        return None, "out_of_range"
    return angle, "ok"


def valid_angle(frame, side, joints, **kwargs):
    return check_angle(frame, side, joints, **kwargs)[0]


def angle_series(frames, side, joints, lowest=None, bone_tol=BONE_TOL, vis_thr=VIS_THRESHOLD):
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
    if frame is None:
        return False
    return all(p[2] >= vis_thr and 0 <= p[0] <= width and 0 <= p[1] <= height for p in frame.values())


def valid_ratio(x):
    x = np.asarray(x, dtype=float)
    return 100.0 * np.count_nonzero(~np.isnan(x)) / max(len(x), 1)


def measured_only(signal, valid):
    signal = np.asarray(signal, dtype=float)
    return np.where(np.isnan(np.asarray(valid, dtype=float)), np.nan, signal)


def fill_short_gaps(x, fps, max_gap_s=MAX_GAP_S):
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
    edges = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def smooth_angles(x, fps, max_gap_s=MAX_GAP_S, clip=(0, 180)):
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
    return np.clip(out, *clip)


class OnlineAngleFilter:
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
    flt = OnlineAngleFilter(fps, **kwargs)
    out = [flt.update(None if np.isnan(a) else float(a)) for a in np.asarray(x, dtype=float)]
    return np.array([np.nan if v is None else v for v in out])
