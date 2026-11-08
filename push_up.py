"""Push-up analysis of one recorded side-view video, shared by 08_push_up_calibration.py and
09_push_up_suspects.py: per-frame values, repetitions from the counter, and per-rep values with
the frame where each value was reached (for visual checks).
Per frame: hip_bend (body line, signed), shoulder_height (depth), elbow angle (lockout; the elbow
landmark is reliable at the top, it only collapses at the bottom, decision 11)."""
import numpy as np

from exercise_config import EXERCISES
from features import hip_bend, shoulder_height, straight_arm_length
from pose_utils import best_side, load_landmarks
from rep_counter import count_reps, counter_signal, pose_gate
from signal_utils import check_angle, online_series, reference_lengths, smooth_angles

CFG = EXERCISES["push_up"]
BODY = ("shoulder", "hip", "ankle")
PRE_S = 0.5          # rep window starts this long before the signal goes below rep_down
TOP_S = 0.2          # elbow at a top = max elbow angle within +-TOP_S of the top
LOCKOUT_STREAK = 2   # "Straighten your arms" only after this many flagged tops in a row (decision 20)
MIN_MEASURED = 0.5   # body-line values need >= 50% measured frames in the rep


def frame_values(frames, side, body_ref, arm_ref, elbow_ref, gate):
    """Raw per-frame arrays (NaN = not measured): hip_bend, shoulder_height, elbow angle.
    hip_bend only on plank frames (gate not False): dropping to the knees is not a pike (005 good)."""
    n = len(frames)
    bend, depth, elbow = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i, f in enumerate(frames):
        if f is None:
            continue
        if gate[i] is not False and \
                check_angle(f, side, BODY, body_ref, None, bone_tol=CFG["bone_tol"])[0] is not None:
            b = hip_bend(f, side)
            bend[i] = np.nan if b is None else b
        h = shoulder_height(f, side, arm_ref)
        depth[i] = np.nan if h is None else h
        e = check_angle(f, side, CFG["joints"], elbow_ref, None, bone_tol=CFG["bone_tol"])[0]
        elbow[i] = np.nan if e is None else e
    return bend, depth, elbow


def _extreme(values, window, fn):
    """(value, absolute frame) of nanmin/nanmax over values[window]; (nan, None) if all missing."""
    seg = values[window]
    if not np.any(~np.isnan(seg)):
        return np.nan, None
    k = int(fn(seg))
    return float(seg[k]), window.start + k


def _top_elbow(elbow, frame, fps):
    w = int(round(TOP_S * fps))
    return _extreme(elbow, slice(max(0, frame - w), frame + w + 1), np.nanargmax)


def analyse_video(path, version="online"):
    """Returns dict: fps, frames, side, counter, series {bend, depth, elbow} (filtered, measured
    frames only), reps [per-rep dict], incomplete [per incomplete top dict]."""
    fps, frames = load_landmarks(path)
    side = best_side(frames, CFG["joints"])
    gate = pose_gate(frames, CFG)
    bend, depth, elbow = frame_values(frames, side, reference_lengths(frames, side, BODY),
                                      straight_arm_length(frames, side), reference_lengths(frames, side, CFG["joints"]),
                                      gate)
    counter = count_reps(counter_signal(frames, fps, CFG), fps, CFG["rep_down"], CFG["rep_up"],
                         CFG["rep_amplitude"], gate)
    if version == "online":
        filt = lambda x: online_series(x, fps)  # noqa: E731
    else:
        filt = lambda x: smooth_angles(x, fps, clip=None)  # noqa: E731
    # filtered values kept only where the frame was measured (CLAUDE.md decision 7)
    series = {k: np.where(np.isnan(raw), np.nan, filt(raw)) for k, raw in
              (("bend", bend), ("depth", depth), ("elbow", elbow))}

    reps = []
    for k, rep in enumerate(counter.reps):
        w = slice(max(0, rep.start - int(round(PRE_S * fps))), rep.end + 1)
        enough = np.mean(~np.isnan(bend[w])) >= MIN_MEASURED
        bmin, bmin_f = _extreme(series["bend"], w, np.nanargmin) if enough else (np.nan, None)
        bmax, bmax_f = _extreme(series["bend"], w, np.nanargmax) if enough else (np.nan, None)
        dmin, dmin_f = _extreme(series["depth"], w, np.nanargmin)
        etop, etop_f = _top_elbow(series["elbow"], rep.end, fps)
        reps.append({"rep": k, "start_s": round(w.start / fps, 2), "end_s": round(rep.end / fps, 2),
                     "bend_measured_%": round(100 * np.mean(~np.isnan(bend[w])), 1),
                     "hip_bend_min": bmin, "hip_bend_min_frame": bmin_f,
                     "hip_bend_max": bmax, "hip_bend_max_frame": bmax_f,
                     "depth_min": dmin, "depth_min_frame": dmin_f,
                     "elbow_top": etop, "elbow_top_frame": etop_f})
    incomplete = []
    for frame in counter.incomplete:
        etop, etop_f = _top_elbow(series["elbow"], frame, fps)
        incomplete.append({"top_s": round(frame / fps, 2), "top_frame": frame,
                           "elbow_top": etop, "elbow_top_frame": etop_f})
    return {"fps": fps, "frames": frames, "side": side, "counter": counter, "series": series,
            "reps": reps, "incomplete": incomplete}


def lockout_alerts(flags, streak=LOCKOUT_STREAK):
    """flags: per top, in time order, True if the arms were not straight at that top. Returns per
    top whether the app says "Straighten your arms": only when this top AND the previous
    streak-1 tops were all flagged (one bent-arm top alone is not enough; decision 20)."""
    alerts, run = [], 0
    for flag in flags:
        run = run + 1 if flag else 0
        alerts.append(run >= streak)
    return alerts
