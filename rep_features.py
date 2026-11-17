"""Rep features for the exercises calibrated on ALEX-GYM-1 (squat, lunge), shared by the calibration
scripts (06, 10) and the live engine, so both compute EXACTLY the same thing.

ALEX-GYM-1 gives 16 frames per rep (standing at the start, bottom near frame 9-10, back up to about
140 deg knee at frame 16). Calibration treats them as samples DT seconds apart, upsamples them to 30 fps,
runs the live filter (OnlineAngleFilter) and reads the result back at the 16 samples (calibration.replay).
A live webcam rep has ~60-90 frames; taking max / range over all of them adds frame-to-frame jitter
that the 16-sample calibration never saw, so the live values were systematically larger (domain shift,
REPORT_NOTES 2026-11-18). The live engine therefore resamples each rep to N_SAMPLES evenly spaced frames
(resample_rep) and calls the same functions below."""
import numpy as np

from calibration import replay

N_SAMPLES = 16      # frames per rep in ALEX-GYM-1
DT = 0.15           # assumed time step between them (06 / 10; sensitivity checked in 06)
MIN_MEASURED = 8    # a rep is used only if >= 8 of its 16 samples have the main angle


def resample_rep(series, start, end, n=N_SAMPLES):
    """series: {name: per-frame raw values (NaN = not measured)} covering frames start..end of one rep.
    Returns {name: n values} at n evenly spaced frames from start to end (nearest frame, no interpolation:
    like the 16 frames ALEX cut from its videos)."""
    idx = np.round(np.linspace(start, end, n)).astype(int)
    return {k: np.asarray(v, dtype=float)[idx - start] for k, v in series.items()}


def _nanmin(x):
    return np.nanmin(x) if np.any(~np.isnan(x)) else np.nan


def _nanmax(x):
    return np.nanmax(x) if np.any(~np.isnan(x)) else np.nan


def sync(knee, hip, min_range=10):
    """Max difference between knee and hip 'progress' (0 = start of the rep, 1 = deepest) up to the
    deepest knee frame; NaN if either joint moves less than min_range degrees or too few frames."""
    both = ~np.isnan(knee) & ~np.isnan(hip)
    if both.sum() < 4:
        return np.nan
    bottom = int(np.nanargmin(knee))
    k, h = knee[: bottom + 1], hip[: bottom + 1]
    m = ~np.isnan(k) & ~np.isnan(h)
    if m.sum() < 3:
        return np.nan
    k, h = k[m], h[m]
    if k[0] - k.min() < min_range or h[0] - h.min() < min_range:
        return np.nan
    pk, ph = (k[0] - k) / (k[0] - k.min()), (h[0] - h) / (h[0] - h.min())
    return float(np.max(np.abs(pk - ph)))


def squat_rep_features(s, dt=DT, versions=("offline", "online")):
    """s: 16 raw samples per value: knee, hip, depth, back, trunk, heel, optional thigh (NaN = not measured).
    Returns {version: {feature: value}} (06_squat_calibration.py)."""
    out = {}
    replayed = {k: replay(v, dt, clip=(0, 180) if k in ("knee", "hip", "trunk") else None) for k, v in s.items()}  # thigh: signed, no clip
    for j, version in enumerate(("offline", "online")):
        if version not in versions:
            continue
        r = {k: v[j] for k, v in replayed.items()}
        knee = r["knee"]
        bottom = int(np.nanargmin(knee))
        out[version] = {
            "knee_min": np.nanmin(knee),
            "hip_min": _nanmin(r["hip"]),
            "depth_max": np.nanmax(r["depth"]),
            "back_at_bottom": r["back"][bottom],
            "trunk_max": _nanmax(r["trunk"]),
            "heel_range": (np.nanmax(r["heel"]) - np.nanmin(r["heel"])) if np.sum(~np.isnan(r["heel"])) >= 2
            else np.nan,
            "sync_max": sync(knee, r["hip"]),
        }
        if "thigh" in r:   # decision 35: depth = smallest thigh angle above horizontal (deepest point)
            out[version]["thigh_min"] = _nanmin(r["thigh"])
    return out


def lunge_rep_values(s, dt=DT, versions=("offline", "online")):
    """s: 16 raw samples per value: front_knee, back_knee, back_height, trunk.
    Returns {version: {feature: value}} (10_lunge_calibration.py)."""
    out = {}
    clips = {"front_knee": (0, 180), "back_knee": (0, 180), "trunk": (0, 180), "back_height": None}
    replayed = {k: replay(v, dt, clip=clips[k]) for k, v in s.items()}
    for j, version in enumerate(("offline", "online")):
        if version not in versions:
            continue
        r = {k: v[j] for k, v in replayed.items()}
        out[version] = {"front_knee_min": _nanmin(r["front_knee"]), "back_knee_min": _nanmin(r["back_height"]),
                        "back_knee_angle_min": _nanmin(r["back_knee"]), "trunk_max": _nanmax(r["trunk"])}
    return out
