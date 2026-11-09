"""Shoulder press analysis of one recorded FRONT-view video, shared by 12_shoulder_calibration.py.
Both arms are analysed, assigned by image x position (pose_utils.relabel_by_x: 'il' = arm on the
image left, 'ir' = image right), because MediaPipe swaps the left/right labels in the front view
(decision 12). Per frame: elbow angle per arm, wrist height above the shoulder / straight-arm length
per arm. Per rep: worse-arm lockout at the top, worse-arm depth at the bottom, and left-right
asymmetry (only on frames where both arms are valid)."""

import warnings

import numpy as np

from exercise_config import EXERCISES
from features import straight_arm_length, visible
from pose_utils import load_landmarks, relabel_by_x
from rep_counter import count_reps
from signal_utils import OnlineAngleFilter, check_angle, online_series, reference_lengths, smooth_angles

CFG = EXERCISES["shoulder"]
ARMS = ("il", "ir")


def wrist_height(frame, arm, arm_ref):
    """(shoulder y - wrist y) / straight-arm length: 0 = wrist at shoulder level, ~1 = arm straight up."""
    if not visible(frame, (f"{arm}_shoulder", f"{arm}_wrist")):
        return None
    return (frame[f"{arm}_shoulder"][1] - frame[f"{arm}_wrist"][1]) / arm_ref


def press_signal(elbow, fps):
    """Counter signal: 180 - mean elbow angle of the valid arms, filtered (high at the bottom = the
    start position, low with the arms straight overhead; one rep = bottom -> top -> bottom)."""
    flt = OnlineAngleFilter(fps)
    with warnings.catch_warnings():  # frames where neither arm is valid give NaN (expected)
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(np.vstack([elbow[a] for a in ARMS]), axis=0)
    return [flt.update(None if np.isnan(m) else 180 - float(m)) for m in mean]


def arm_series(frames):
    """Per arm ('il', 'ir'): elbow angle and wrist height per frame (NaN where the arm fails the checks)."""
    n = len(frames)
    elbow = {a: np.full(n, np.nan) for a in ARMS}
    height = {a: np.full(n, np.nan) for a in ARMS}
    for a in ARMS:
        ref = reference_lengths(frames, a, CFG["joints"])
        arm_ref = straight_arm_length(frames, a)
        for i, f in enumerate(frames):
            if f is None:
                continue
            e = check_angle(f, a, CFG["joints"], ref, None, bone_tol=CFG["bone_tol"])[0]
            if e is not None:
                elbow[a][i] = e
                h = wrist_height(f, a, arm_ref)   # only on frames whose arm passed the checks
                height[a][i] = np.nan if h is None else h
    return elbow, height


def counter_signal(path):
    """(fps, filtered press signal per frame) of one video, as the live counter sees it."""
    fps, frames = load_landmarks(path)
    elbow, _ = arm_series(relabel_by_x(frames))
    return fps, press_signal(elbow, fps)


def analyse_video(path, version="online"):
    fps, frames = load_landmarks(path)
    frames = relabel_by_x(frames)
    n = len(frames)
    elbow, height = arm_series(frames)
    counter = count_reps(press_signal(elbow, fps), fps, CFG["rep_down"], CFG["rep_up"], CFG["rep_amplitude"])
    filt = (lambda x: online_series(x, fps)) if version == "online" else (lambda x: smooth_angles(x, fps, clip=None))
    el = {a: np.where(np.isnan(elbow[a]), np.nan, filt(elbow[a])) for a in ARMS}
    ht = {a: np.where(np.isnan(height[a]), np.nan, filt(height[a])) for a in ARMS}
    asym = np.abs(ht["il"] - ht["ir"])   # NaN unless both arms valid in that frame

    def worst(argfn, window, pick):
        """(value, frame) of the worse arm: argfn = np.nanargmax / np.nanargmin per arm,
        pick = min / max over the arms' values. (nan, None) if no arm measured."""
        cands = []
        for x in el.values():
            seg = x[window]
            if np.any(~np.isnan(seg)):
                k = int(argfn(seg))
                cands.append((float(seg[k]), window.start + k))
        return pick(cands, key=lambda c: c[0]) if cands else (np.nan, None)

    reps = []
    for k, rep in enumerate(counter.reps):
        w = slice(rep.start, rep.end + 1)
        # rep.start = going up from the bottom; the top is inside the rep, the bottom before/after it:
        # widen the window by 0.5 s on both sides to include both bottoms
        pad = int(round(0.5 * fps))
        wide = slice(max(0, rep.start - pad), min(n, rep.end + pad + 1))
        lock, lock_f = worst(np.nanargmax, w, min)       # straightest point, worse arm
        depth, depth_f = worst(np.nanargmin, wide, max)  # lowest point, worse arm
        has_asym = np.any(~np.isnan(asym[wide]))
        asym_f = wide.start + int(np.nanargmax(asym[wide])) if has_asym else None
        reps.append({"rep": k, "start_s": round(rep.start / fps, 2), "end_s": round(rep.end / fps, 2),
                     "lockout_worse_arm": lock, "lockout_worse_arm_frame": lock_f,
                     "depth_worse_arm": depth, "depth_worse_arm_frame": depth_f,
                     "asymmetry_max": asym[asym_f] if has_asym else np.nan, "asymmetry_max_frame": asym_f,
                     "both_arms_%": round(100 * np.mean(~np.isnan(asym[wide])), 1)})
    return {"fps": fps, "frames": frames, "counter": counter, "reps": reps, "incomplete": counter.incomplete,
            "shallow": counter.shallow}
