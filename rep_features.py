import numpy as np

from calibration import replay

N_SAMPLES = 16
DT = 0.15
MIN_MEASURED = 8


def resample_rep(series, start, end, n=N_SAMPLES):
    idx = np.round(np.linspace(start, end, n)).astype(int)
    return {k: np.asarray(v, dtype=float)[idx - start] for k, v in series.items()}


def _nanmin(x):
    return np.nanmin(x) if np.any(~np.isnan(x)) else np.nan


def _nanmax(x):
    return np.nanmax(x) if np.any(~np.isnan(x)) else np.nan


def sync(knee, hip, min_range=10):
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
    out = {}
    replayed = {k: replay(v, dt, clip=(0, 180) if k in ("knee", "hip", "trunk") else None) for k, v in s.items()}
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
        if "thigh" in r:
            out[version]["thigh_min"] = _nanmin(r["thigh"])
    return out


def lunge_rep_values(s, dt=DT, versions=("offline", "online")):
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
