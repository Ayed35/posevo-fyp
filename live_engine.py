import json
import math
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

import feedback_messages as fm
from config import OUTPUT_DIR
from exercise_config import EXERCISES
from features import (facing, facing_from_knees, heel_lift, hip_back, hip_bend, hip_depth, knee_height,
                      lunge_legs, shoulder_height, straight_arm_length, thigh_angle, trunk_lean, trunk_lean_signed, visible)
from pose_utils import best_side
from app_log import get_logger
from rep_counter import RepCounter
from rep_features import DT, MIN_MEASURED, lunge_rep_values, resample_rep, squat_rep_features
from signal_utils import VIS_THRESHOLD, OnlineAngleFilter, bone_lengths, check_angle, reference_lengths

KNEE = ("hip", "knee", "ankle")
HIP = ("shoulder", "hip", "knee")
ELBOW = ("shoulder", "elbow", "wrist")
BODY = ("shoulder", "hip", "ankle")
SIDE_JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")

CHECK_HOLD_S = 1.0
REF_HEIGHT = 720.0
COUNTDOWN_S = 3.0
STILL_MAX_SHIFT = 0.35
STILL_MAX_SCALE = 0.15
HISTORY_S = 30.0
HIGHLIGHT_S = 2.5
SIDE_MAX_RATIO = 0.45
FRONT_MIN_RATIO = 0.45
STAND_KNEE_MIN = 150
STAND_TRUNK_MAX = 30
PLANK_BODY_MAX = 40
PLANK_ELBOW_MIN = 140
STAND_TOL = 5

THRESHOLD_FILES = {"squat": "squat", "push_up": "push_up", "lunge": "lunge", "deadlift": "deadlift",
                   "shoulder": "shoulder"}
SENSITIVITIES = ("gentle", "standard", "strict")

SEGMENTS = {
    "squat": {"hips_below_knees": [("hip", "knee"), ("knee", "ankle")],
              "hips_backwards": [("shoulder", "hip"), ("hip", "knee")],
              "forward_trunk_lean": [("shoulder", "hip")],
              "feet_flat": [("ankle", "heel"), ("heel", "foot_index"), ("ankle", "foot_index")],
              "hips_knees_together": [("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle")]},
    "push_up": {"sagging": [("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle")],
                "piking": [("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle")],
                "not_deep_enough": [("shoulder", "elbow"), ("elbow", "wrist")],
                "incomplete_lockout": [("shoulder", "elbow"), ("elbow", "wrist")]},
    "lunge": {"front_knee_90": [("hip", "knee"), ("knee", "ankle")],
              "back_knee_low": [("hip", "knee"), ("knee", "ankle")],
              "straight_back": [("shoulder", "hip")]},
    "deadlift": {"early_hip_elevation": [("shoulder", "hip"), ("hip", "knee")],
                 "excessive_trunk_flexion": [("shoulder", "hip")],
                 "overextension": [("shoulder", "hip")]},
    "shoulder": {k: [("shoulder", "elbow"), ("elbow", "wrist")]
                 for k in ("incomplete_lockout", "not_low_enough", "asymmetry")},
}


def load_thresholds(exercise, sensitivity="standard"):
    if sensitivity not in SENSITIVITIES:
        raise ValueError(f"unknown sensitivity {sensitivity}")
    data = json.loads((OUTPUT_DIR / f"{THRESHOLD_FILES[exercise]}_thresholds.json").read_text())
    items = data.get("criteria") or data["errors"]
    out = {}
    for name, d in items.items():
        thr = d["threshold_online"] if "threshold_online" in d else d["threshold"]
        fail_if = d["fail_if"]
        if sensitivity != "standard" and d.get("ci_low") is not None:
            fewer = d["ci_high"] if fail_if == "above" else d["ci_low"]
            more = d["ci_low"] if fail_if == "above" else d["ci_high"]
            thr = fewer if sensitivity == "gentle" else more
        out[name] = (float(thr), fail_if)
    if exercise == "push_up":
        out["_lockout_streak"] = (int(data.get("lockout_streak", 2)), None)
    return out


def fails(value, threshold):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    thr, fail_if = threshold
    return value > thr if fail_if == "above" else value < thr


@dataclass
class Event:
    kind: str
    text: str
    severity: str
    criterion: str = None
    rep: int = None
    frame: int = 0


@dataclass
class FrameResult:
    phase: str
    count: int = 0
    events: list = field(default_factory=list)
    angle: tuple = None
    highlight: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    hint: str = None


def _nan(x):
    return np.nan if x is None else float(x)


def _nanmin(x):
    return float(np.nanmin(x)) if np.any(~np.isnan(x)) else np.nan


def _nanmax(x):
    return float(np.nanmax(x)) if np.any(~np.isnan(x)) else np.nan


class Analysis:
    counter_key = None
    running = ()
    eval_delay_s = 0.0
    angle_joint = None

    def __init__(self, exercise, thresholds, sparse=True):
        self.exercise = exercise
        self.cfg = EXERCISES[exercise]
        self.thr = thresholds
        self.refs = None
        self.sparse = sparse

    def sparse_samples(self, get, rep, seg_start, keys):
        lead = get(self.counter_key, seg_start, rep.start)
        start = seg_start
        if np.any(~np.isnan(lead)):
            standing = np.nanmax(lead)
            start = seg_start + int(np.flatnonzero(lead >= standing - STAND_TOL)[-1])
        series = {k: get(k, start, rep.end, measured=False) for k in keys}
        n = len(series[self.counter_key])
        if n < 2:
            return None
        samples = resample_rep(series, 0, n - 1)
        if np.sum(~np.isnan(samples[self.counter_key])) < MIN_MEASURED:
            return None
        return samples

    def measure_refs(self, frames):
        raise NotImplementedError

    def offline_refs(self, frames):
        raise NotImplementedError

    def raw(self, frame):
        raise NotImplementedError

    def pose_ok(self, frame):
        return None

    def rep_window(self, rep, seg_start, fps):
        return seg_start, rep.end

    def running_checks(self, get, a, b):
        return []

    def rep_checks(self, get, rep, seg_start, fps):
        return []

    def angle(self, frame):
        if self.angle_joint is None or frame is None:
            return None
        side, joints = self.angle_joint
        a = check_angle(frame, side, joints, None, None)[0]
        return None if a is None else (f"{side}_{joints[1]}", fm.JOINT_LABELS[joints[1]], a)


def _feet_facing(frames, side):
    frames = [f for f in frames if f is not None and f"{side}_heel" in f]
    return facing(frames, side) if frames else None


def _side_refs(frames, side, joint_sets):
    return {j: reference_lengths(frames, side, j) for j in joint_sets}


class SquatAnalysis(Analysis):
    counter_key = "knee"
    KEYS = ("knee", "hip", "depth", "back", "trunk", "heel", "thigh")

    @property
    def running(self):
        return () if self.sparse else ("forward_trunk_lean", "feet_flat")

    def offline_refs(self, frames):
        side = best_side(frames, KNEE)
        return {"side": side, **_side_refs(frames, side, (KNEE, HIP)),
                "face": _feet_facing(frames, side) or facing_from_knees(frames, side)}

    def measure_refs(self, frames):
        side = self.side
        return {"side": side, **_side_refs(frames, side, (KNEE, HIP)), "face": _feet_facing(frames, side)}

    def raw(self, f):
        r, side = self.refs, self.refs["side"]
        out = dict.fromkeys(self.KEYS)
        knee, self.last_reason = check_angle(f, side, KNEE, r[KNEE], self.cfg["lowest"], bone_tol=self.cfg["bone_tol"])
        if knee is None:
            return out
        out["knee"] = knee
        out["depth"] = hip_depth(f, side, r[KNEE][0])
        out["thigh"] = thigh_angle(f, side)
        if r["face"] is None:
            r["face"] = facing_from_knees([f], side)
        if r["face"] is not None:
            out["back"] = hip_back(f, side, r[KNEE][0], r["face"])
        if f"{side}_heel" in f:
            out["heel"] = heel_lift(f, side)
        hip = check_angle(f, side, HIP, r[HIP], None, bone_tol=self.cfg["bone_tol"])[0]
        if hip is not None:
            out["hip"] = hip
            out["trunk"] = trunk_lean(f, side)
        return out

    @property
    def angle_joint(self):
        return (self.refs["side"], KNEE) if self.refs else None

    def running_checks(self, get, a, b):
        out = []
        if fails(_nanmax(get("trunk", a, b)), self.thr["forward_trunk_lean"]):
            out.append("forward_trunk_lean")
        heel = get("heel", a, b)
        if np.sum(~np.isnan(heel)) >= 2 and fails(_nanmax(heel) - _nanmin(heel), self.thr["feet_flat"]):
            out.append("feet_flat")
        return out

    def rep_features(self, get, rep, seg_start):
        samples = self.sparse_samples(get, rep, seg_start, self.KEYS)
        self.last_features = None if samples is None else \
            squat_rep_features(samples, DT, versions=("online",))["online"]
        return self.last_features

    def rep_checks(self, get, rep, seg_start, fps):
        if self.sparse:
            f = self.rep_features(get, rep, seg_start)
            if f is None:
                return []
            feature = {"hips_below_knees": "knee_min", "hips_backwards": "back_at_bottom",
                       "forward_trunk_lean": "trunk_max", "feet_flat": "heel_range",
                       "hips_knees_together": "sync_max"}
            return [c for c, k in feature.items() if fails(f[k], self.thr[c])]
        a, b = seg_start, rep.end
        knee, hip = get("knee", a, b), get("hip", a, b)
        out = []
        if fails(_nanmin(knee), self.thr["hips_below_knees"]):
            out.append("hips_below_knees")
        if np.any(~np.isnan(knee)):
            bottom = int(np.nanargmin(knee))
            if fails(get("back", a, b)[bottom], self.thr["hips_backwards"]):
                out.append("hips_backwards")
            start = int(np.nanargmax(knee[:bottom + 1]))
            if fails(squat_sync(knee[start:], hip[start:]), self.thr["hips_knees_together"]):
                out.append("hips_knees_together")
        return out + self.running_checks(get, a, b)


def squat_sync(knee, hip, min_range=10):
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


class PushUpAnalysis(Analysis):
    counter_key = "depth"
    running = ("sagging", "piking")
    PRE_S, TOP_S, MIN_MEASURED = 0.5, 0.2, 0.5
    eval_delay_s = TOP_S

    def offline_refs(self, frames):
        side = best_side(frames, ELBOW)
        return {"side": side, "knee_side": best_side(frames, KNEE),
                ELBOW: reference_lengths(frames, side, ELBOW), BODY: reference_lengths(frames, side, BODY),
                "arm": straight_arm_length(frames, side)}

    def measure_refs(self, frames):
        side = self.side
        d = [math.dist(f[f"{side}_shoulder"][:2], f[f"{side}_wrist"][:2]) for f in frames]
        return {"side": side, "knee_side": side, **_side_refs(frames, side, (ELBOW, BODY)),
                "arm": float(np.median(d))}

    def pose_ok(self, f):
        if f is None:
            return None
        knee = check_angle(f, self.refs["knee_side"], KNEE, None, None)[0]
        return None if knee is None else knee > self.cfg["plank_knee_min"]

    def raw(self, f):
        r, side = self.refs, self.refs["side"]
        out = {"bend": None, "depth": None, "elbow": None}
        if f is None:
            return out
        if self.pose_ok(f) is not False and \
                check_angle(f, side, BODY, r[BODY], None, bone_tol=self.cfg["bone_tol"])[0] is not None:
            out["bend"] = hip_bend(f, side)
        out["depth"] = shoulder_height(f, side, r["arm"])
        out["elbow"] = check_angle(f, side, ELBOW, r[ELBOW], None, bone_tol=self.cfg["bone_tol"])[0]
        return out

    @property
    def angle_joint(self):
        return (self.refs["side"], ELBOW) if self.refs else None

    def _bend(self, get, a, b):
        bend = get("bend", a, b, measured=False)
        if np.mean(~np.isnan(bend)) < self.MIN_MEASURED:
            return np.nan, np.nan
        f = get("bend", a, b)
        return _nanmin(f), _nanmax(f)

    def running_checks(self, get, a, b):
        lo, hi = self._bend(get, a, b)
        out = []
        if fails(lo, self.thr["sagging"]):
            out.append("sagging")
        if fails(hi, self.thr["piking"]):
            out.append("piking")
        return out

    def rep_window(self, rep, seg_start, fps):
        return max(0, rep.start - int(round(self.PRE_S * fps))), rep.end

    def rep_checks(self, get, rep, seg_start, fps):
        a, b = self.rep_window(rep, seg_start, fps)
        out = self.running_checks(get, a, b)
        if fails(_nanmin(get("depth", a, b)), self.thr["not_deep_enough"]):
            out.append("not_deep_enough")
        return out

    def elbow_at_top(self, get, top, fps):
        w = int(round(self.TOP_S * fps))
        return _nanmax(get("elbow", max(0, top - w), top + w))


class LungeAnalysis(Analysis):
    counter_key = "front_knee"
    KEYS = ("front_knee", "back_knee", "back_height", "trunk")

    @property
    def running(self):
        return () if self.sparse else ("front_knee_90", "back_knee_low", "straight_back")

    def offline_refs(self, frames):
        refs = {s: reference_lengths(frames, s, KNEE) for s in ("l", "r")}
        refs.update({f"hip_{s}": reference_lengths(frames, s, HIP) for s in ("l", "r")})
        return refs

    def measure_refs(self, frames):
        refs = self.offline_refs(frames)
        for a, b in (("l", "r"), ("r", "l")):
            for k in (a, f"hip_{a}"):
                if refs[k] is None:
                    refs[k] = refs[k.replace(a, b)]
        return refs

    def raw(self, f):
        out = dict.fromkeys(self.KEYS)
        if f is None:
            return out
        r, tol = self.refs, self.cfg["bone_tol"]
        front, back = lunge_legs(f)
        out["front_knee"] = check_angle(f, front, KNEE, r[front], "ankle", bone_tol=tol)[0]
        out["back_knee"] = check_angle(f, back, KNEE, r[back], None, bone_tol=tol)[0]
        if out["back_knee"] is not None:
            out["back_height"] = knee_height(f, back, r[back][1])
        if check_angle(f, front, HIP, r[f"hip_{front}"], None, bone_tol=tol)[0] is not None:
            out["trunk"] = trunk_lean(f, front)
        return out

    def angle(self, frame):
        if frame is None or self.refs is None:
            return None
        front, _ = lunge_legs(frame)
        a = check_angle(frame, front, KNEE, None, None)[0]
        return None if a is None else (f"{front}_knee", fm.JOINT_LABELS["knee"], a)

    def running_checks(self, get, a, b):
        out = []
        if fails(_nanmin(get("front_knee", a, b)), self.thr["front_knee_90"]):
            out.append("front_knee_90")
        if fails(_nanmin(get("back_height", a, b)), self.thr["back_knee_low"]):
            out.append("back_knee_low")
        if fails(_nanmax(get("trunk", a, b)), self.thr["straight_back"]):
            out.append("straight_back")
        return out

    def rep_checks(self, get, rep, seg_start, fps):
        if not self.sparse:
            return self.running_checks(get, seg_start, rep.end)
        samples = self.sparse_samples(get, rep, seg_start, self.KEYS)
        if samples is None:
            return []
        f = lunge_rep_values(samples, DT, versions=("online",))["online"]
        feature = {"front_knee_90": "front_knee_min", "back_knee_low": "back_knee_min", "straight_back": "trunk_max"}
        return [c for c, k in feature.items() if fails(f[k], self.thr[c])]


class DeadliftAnalysis(Analysis):
    counter_key = "flex"
    TOP_WINDOW_S, MIN_RANGE = 0.5, 10

    def offline_refs(self, frames):
        side = best_side(frames, KNEE)
        return {"side": side, **_side_refs(frames, side, (KNEE, HIP)), "face": facing_from_knees(frames, side)}

    def measure_refs(self, frames):
        side = self.side
        return {"side": side, **_side_refs(frames, side, (KNEE, HIP)), "face": None}

    def raw(self, f):
        r, side, tol = self.refs, self.refs["side"], self.cfg["bone_tol"]
        out = dict.fromkeys(("knee", "hip", "trunk", "flex"))
        if f is None:
            return out
        out["knee"] = check_angle(f, side, KNEE, r[KNEE], "ankle", bone_tol=tol)[0]
        hip = check_angle(f, side, HIP, r[HIP], None, bone_tol=tol)[0]
        if hip is not None:
            out["hip"], out["flex"] = hip, 180 - hip
            if r["face"] is None:
                r["face"] = facing_from_knees([f], side)
            if r["face"] is not None:
                out["trunk"] = trunk_lean_signed(f, side, r["face"])
        return out

    @property
    def angle_joint(self):
        return (self.refs["side"], HIP) if self.refs else None

    def rep_checks(self, get, rep, seg_start, fps):
        a, b = seg_start, rep.end
        knee, hip, trunk = get("knee", a, b), get("hip", a, b), get("trunk", a, b)
        if not np.any(~np.isnan(hip)):
            return []
        top = int(np.nanargmax(hip))
        bottom = int(np.nanargmin(hip[:top + 1])) if top > 0 else 0
        w = int(round(self.TOP_WINDOW_S * fps))
        lead = deadlift_lead(knee, hip, bottom, top, self.MIN_RANGE)
        out = []
        if fails(_nanmin(trunk[max(0, top - w):top + w + 1]), self.thr["overextension"]):
            out.append("overextension")
        ehe = fails(lead, self.thr["early_hip_elevation"])
        if ehe:
            out.append("early_hip_elevation")
        elif fails(_nanmax(trunk), self.thr["excessive_trunk_flexion"]):
            out.append("excessive_trunk_flexion")
        return out


def deadlift_lead(knee, hip, bottom, top, min_range=10):
    k, h = knee[bottom:top + 1], hip[bottom:top + 1]
    m = ~np.isnan(k) & ~np.isnan(h)
    if m.sum() < 5:
        return np.nan
    k, h = k[m], h[m]
    if k.max() - k[0] < min_range or h.max() - h[0] < min_range:
        return np.nan
    pk, ph = (k - k[0]) / (k.max() - k[0]), (h - h[0]) / (h.max() - h[0])
    return float(np.max(pk - ph))


class ShoulderAnalysis(Analysis):
    counter_key = "press"
    PAD_S = 0.5
    eval_delay_s = PAD_S
    ARMS = ("il", "ir")

    def offline_refs(self, frames):
        return {a: {"elbow": reference_lengths(frames, a, ELBOW), "arm": straight_arm_length(frames, a)}
                for a in self.ARMS}

    def measure_refs(self, frames):
        from pose_utils import relabel_by_x
        frames = relabel_by_x(frames)
        refs = {}
        for a in self.ARMS:
            ref = reference_lengths(frames, a, ELBOW)
            refs[a] = {"elbow": ref, "arm": None if ref is None else float(sum(ref))}
        return refs

    def raw(self, f):
        out = {f"{k}_{a}": None for k in ("elbow", "height") for a in self.ARMS}
        out["press"] = None
        if f is None:
            return out
        from pose_utils import relabel_by_x
        g = relabel_by_x([f])[0]
        valid = []
        for a in self.ARMS:
            ref = self.refs[a]
            e = check_angle(g, a, ELBOW, ref["elbow"], None, bone_tol=self.cfg["bone_tol"])[0]
            if e is not None:
                out[f"elbow_{a}"] = e
                valid.append(e)
                if visible(g, (f"{a}_shoulder", f"{a}_wrist")):
                    out[f"height_{a}"] = (g[f"{a}_shoulder"][1] - g[f"{a}_wrist"][1]) / ref["arm"]
        if valid:
            out["press"] = 180 - float(np.mean(valid))
        return out

    def angle(self, frame):
        if frame is None:
            return None
        vals = [(check_angle(frame, s, ELBOW, None, None)[0], s) for s in ("l", "r")]
        vals = [(v, s) for v, s in vals if v is not None]
        if not vals:
            return None
        v, s = min(vals)
        return (f"{s}_elbow", fm.JOINT_LABELS["elbow"], v)

    def _worst(self, get, a, b, per_arm, pick):
        vals = [per_arm(get(f"elbow_{arm}", a, b)) for arm in self.ARMS]
        vals = [v for v in vals if not np.isnan(v)]
        return pick(vals) if vals else np.nan

    def rep_checks(self, get, rep, seg_start, fps):
        pad = int(round(self.PAD_S * fps))
        a, b = rep.start, rep.end
        wa, wb = max(0, a - pad), b + pad
        out = []
        if fails(self._worst(get, a, b, _nanmax, min), self.thr["incomplete_lockout"]):
            out.append("incomplete_lockout")
        if fails(self._worst(get, wa, wb, _nanmin, max), self.thr["not_low_enough"]):
            out.append("not_low_enough")
        asym = np.abs(get("height_il", wa, wb) - get("height_ir", wa, wb))
        if fails(_nanmax(asym), self.thr["asymmetry"]):
            out.append("asymmetry")
        return out


ANALYSES = {"squat": SquatAnalysis, "push_up": PushUpAnalysis, "lunge": LungeAnalysis,
            "deadlift": DeadliftAnalysis, "shoulder": ShoulderAnalysis}


def key_landmarks(exercise, side):
    if EXERCISES[exercise]["view"] == "front":
        return [f"{s}_{j}" for s in ("l", "r") for j in ("shoulder", "elbow", "wrist", "hip")]
    joints = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
    if exercise == "lunge":
        return [f"{side}_{j}" for j in joints] + [f"{o}_{j}" for o in ("l", "r") for j in ("knee", "ankle")]
    return [f"{side}_{j}" for j in joints]


def visible_side(frame):
    score = {s: sum(frame[f"{s}_{j}"][2] for j in ("shoulder", "hip", "knee", "ankle", "elbow", "wrist"))
             for s in ("l", "r")}
    return max(score, key=score.get)


def body_check(exercise, frame, width, height, n_people=1):
    view = EXERCISES[exercise]["view"]
    orient = "orientation_front" if view == "front" else "orientation_side"
    items = {"in_frame": False, "one_person": n_people <= 1, orient: False, "start_pose": False}
    if frame is None:
        return items
    side = visible_side(frame)
    inside = all(0 <= p[0] <= width and 0 <= p[1] <= height for p in frame.values())
    items["in_frame"] = inside and visible(frame, key_landmarks(exercise, side))
    if not items["in_frame"]:
        return items
    torso = math.dist(frame[f"{side}_shoulder"][:2], frame[f"{side}_hip"][:2])
    ratio = math.dist(frame["l_shoulder"][:2], frame["r_shoulder"][:2]) / max(torso, 1e-6)
    items[orient] = ratio > FRONT_MIN_RATIO if view == "front" else ratio < SIDE_MAX_RATIO
    items["start_pose"] = start_pose_ok(exercise, frame, side)
    return items


def to_ref_height(frame, width, height):
    s = REF_HEIGHT / float(height)
    if frame is not None and s != 1.0:
        frame = {k: (p[0] * s, p[1] * s, *p[2:]) for k, p in frame.items()}
    return frame, (None if width is None else width * s), REF_HEIGHT


def _size_text(size):
    return "?" if size is None else f"{size[0]}x{size[1]}"


def _centre_and_torso(frame):
    mid = lambda j: ((frame[f"l_{j}"][0] + frame[f"r_{j}"][0]) / 2, (frame[f"l_{j}"][1] + frame[f"r_{j}"][1]) / 2)
    hip, sh = mid("hip"), mid("shoulder")
    return hip, max(math.dist(hip, sh), 1e-6)


def still(anchor, frame):
    if anchor is None or frame is None:
        return True
    (h0, t0), (h1, t1) = _centre_and_torso(anchor), _centre_and_torso(frame)
    return math.dist(h0, h1) / t0 < STILL_MAX_SHIFT and abs(t1 / t0 - 1) < STILL_MAX_SCALE


def start_pose_ok(exercise, frame, side):
    if exercise == "shoulder":
        return True
    knee = check_angle(frame, side, KNEE, None, None)[0]
    if exercise == "push_up":
        elbow = check_angle(frame, side, ELBOW, None, None)[0]
        (sx, sy), (ax, ay) = frame[f"{side}_shoulder"][:2], frame[f"{side}_ankle"][:2]
        line = math.degrees(math.atan2(abs(ay - sy), abs(ax - sx) + 1e-6))
        return (knee is not None and knee > EXERCISES["push_up"]["plank_knee_min"] and line < PLANK_BODY_MAX
                and elbow is not None and elbow > PLANK_ELBOW_MIN)
    return knee is not None and knee > STAND_KNEE_MIN and trunk_lean(frame, side) < STAND_TRUNK_MAX


def check_hint(exercise, items):
    if not items.get("one_person", True):
        return fm.SETUP["one_person"]
    if not items["in_frame"]:
        return fm.SETUP["body_not_in_frame"]
    if items.get("orientation_side") is False:
        return fm.SETUP["turn_side"]
    if items.get("orientation_front") is False:
        return fm.SETUP["face_camera"]
    if not items["start_pose"]:
        return fm.SETUP["start_plank"] if exercise == "push_up" else fm.SETUP["start_standing"]
    return fm.SETUP["hold_still"]


class LiveEngine:
    def __init__(self, exercise, fps=30.0, sensitivity="standard", thresholds=None, sparse=True, auto_start=True):
        self.exercise = exercise
        self.cfg = EXERCISES[exercise]
        self.fps = float(fps)
        self.thr = thresholds or load_thresholds(exercise, sensitivity)
        self.an = ANALYSES[exercise](exercise, self.thr, sparse)
        self.auto_start = auto_start
        self.phase = "check"
        self._check_frames = []
        self.check_progress = 0.0
        self.countdown = None
        self._number = None
        self.check_side = None
        self.size = None
        self.check_size = None
        self._reset_live()

    @property
    def _check_needed(self):
        return max(1, int(round(CHECK_HOLD_S * self.fps)))

    def _reset_live(self):
        self.counter = RepCounter(self.cfg["rep_down"], self.cfg["rep_up"], self.fps,
                                  amplitude=self.cfg.get("rep_amplitude", 0.0))
        self.filters = {}
        self.hist = deque(maxlen=int(HISTORY_S * self.fps))
        self.frame = -1
        self.seg_start = 0
        self.fired = set()
        self.pending = []
        self.rep_quality = []
        self.rep_failed = []
        self.corrections = {c: 0 for c in fm.CORRECTIONS[self.exercise]}
        self.incomplete_count = 0
        self.tops = []
        self.check_state = {c: "ok" for c in fm.CORRECTIONS[self.exercise]}
        self.highlight_until = -1
        self.highlight = []
        self.last_event = None
        self.an.last_reason = None
        self.reasons = Counter()
        self.valid = []
        self.eval_errors = []
        self.live_lengths = []
        self.sizes = []


    def update(self, frame, width=None, height=None, n_people=1):
        if height:
            self.size = (int(round(width)), int(round(height))) if width else (None, int(round(height)))
            frame, width, height = to_ref_height(frame, width, height)
        if self.phase in ("check", "ready"):
            return self._update_check(frame, width, height, n_people)
        return self._update_live(frame)

    def _measure(self, frames):
        self.an.side = best_side(frames, SIDE_JOINTS)
        refs = self.an.measure_refs(frames)
        if not _refs_complete(refs):
            return False
        self.an.refs = refs
        self.check_side = self.an.side
        self.check_size = self.size
        return True

    def _update_check(self, frame, width, height, n_people):
        items = body_check(self.exercise, frame, width, height, n_people)
        ok = all(items.values())
        anchor = self._check_frames[0] if self._check_frames else None
        events = []
        if ok and still(anchor, frame):
            self._check_frames.append(frame)
        else:
            if self.phase == "ready":
                self.phase, self.countdown, self._number = "check", None, None
                events.append(Event("countdown_cancel", "", "advice"))
            self._check_frames = [frame] if ok else []
        needed = self._check_needed
        if self.phase == "check" and len(self._check_frames) >= needed:
            if self._measure(self._check_frames):
                self.phase = "ready"
            else:
                self._check_frames = []
        if self.phase == "ready" and self.auto_start:
            left = COUNTDOWN_S - (len(self._check_frames) - needed) / self.fps
            if left <= 0:
                self.start()
                res = FrameResult("live", 0, events + [Event("go", fm.COUNTDOWN["go"], "good")])
                res.angle = self.an.angle(frame)
                return res
            self.countdown = left
            number = math.ceil(left)
            if number != self._number:
                self._number = number
                events.append(Event("countdown", fm.COUNTDOWN[number], "good"))
        self.check_progress = min(1.0, len(self._check_frames) / needed)
        items["measuring"] = self.phase == "ready"
        res = FrameResult(self.phase, checks=items, events=events)
        if self.phase == "ready":
            res.hint = fm.SETUP["countdown"] if self.auto_start else fm.SETUP["ready"]
        elif ok:
            res.hint = fm.SETUP["hold_still"]
        else:
            res.hint = check_hint(self.exercise, items)
        if frame is not None and self.an.refs is not None:
            res.angle = self.an.angle(frame)
        return res

    def start(self):
        if self.phase != "ready":
            raise RuntimeError("body check has not passed")
        self._measure(self._check_frames)
        self.phase, self.countdown, self._number = "live", None, None
        self._reset_live()

    def use_offline_references(self, frames, height=None):
        if height:
            frames = [to_ref_height(f, None, height)[0] for f in frames]
        if self.exercise == "shoulder":
            from pose_utils import relabel_by_x
            frames = relabel_by_x(frames)
        self.an.refs = self.an.offline_refs(frames)
        self.phase = "live"
        self._reset_live()


    def _filtered(self, raw):
        rec, held = {}, {}
        for k, v in raw.items():
            flt = self.filters.setdefault(k, OnlineAngleFilter(self.fps))
            out = flt.update(v)
            held[k] = out
            rec[k] = np.nan if v is None or out is None else out
            rec[f"_raw_{k}"] = np.nan if v is None else v
        return rec, held

    def get(self, name, a, b, measured=True):
        first = self.hist[0]["_frame"] if self.hist else 0
        key = name if measured else f"_raw_{name}"
        lo, hi = max(a, first), min(b, self.frame)
        if hi < lo:
            return np.full(0, np.nan)
        return np.array([self.hist[i - first].get(key, np.nan) for i in range(lo, hi + 1)], dtype=float)

    def _update_live(self, frame):
        self.frame += 1
        raw = self.an.raw(frame)
        rec, held = self._filtered(raw)
        rec["_frame"] = self.frame
        self.hist.append(rec)
        pose_ok = self.an.pose_ok(frame)
        measured = raw.get(self.an.counter_key) is not None
        self.valid.append(int(measured))
        self.sizes.append(self.size)
        joint = self.an.angle_joint
        if joint is not None and frame is not None and \
                min(frame[f"{joint[0]}_{j}"][2] for j in joint[1]) >= VIS_THRESHOLD:
            self.live_lengths.append(bone_lengths(frame, *joint))
        self.reasons["no_person" if frame is None else "ok" if measured else (self.an.last_reason or "not_measured")] += 1
        event = self.counter.update(held.get(self.an.counter_key), pose_ok)
        events = []

        if self.counter.state == "down" and self.an.running:
            try:
                for crit in self.an.running_checks(self.get, self.seg_start, self.frame):
                    if crit not in self.fired:
                        self.fired.add(crit)
                        events.append(self._correction(crit, self.counter.count + 1))
            except Exception as exc:
                self._eval_failed(exc, None, "running checks")

        if event == "rep":
            rep = self.counter.reps[-1]
            self.pending.append((self.frame + int(round(self.an.eval_delay_s * self.fps)), "rep",
                                 (rep, self.seg_start, set(self.fired), self.counter.count)))
            self.seg_start = rep.end
            self.fired = set()
        elif event in ("incomplete_top", "incomplete_bottom"):
            self.incomplete_count += 1
            if self.exercise == "push_up" and event == "incomplete_top":
                top = self.counter.incomplete[-1]
                self.pending.append((top + int(round(PushUpAnalysis.TOP_S * self.fps)), "top", top))
            else:
                events += self._incomplete(event)
            self.fired = set()

        for item in [p for p in self.pending if p[0] <= self.frame]:
            self.pending.remove(item)
            try:
                events += self._evaluate(item)
            except Exception as exc:
                rep_no = item[2][3] if item[1] == "rep" else None
                self._eval_failed(exc, rep_no, f"{item[1]} evaluation")
                if item[1] == "rep" and len(self.rep_quality) < rep_no:
                    self.rep_quality.append("unchecked")
                    self.rep_failed.append([])

        res = FrameResult("live", self.counter.count, events)
        res.angle = self.an.angle(frame)
        if events:
            self.last_event = events[-1]
        if self.frame <= self.highlight_until:
            res.highlight = self.highlight
        return res

    def _eval_failed(self, exc, rep_no, what):
        self.eval_errors.append((self.frame, rep_no, f"{type(exc).__name__}: {exc}"))
        get_logger().error("%s failed (%s, frame %d, rep %s); counting continues", what, self.exercise,
                           self.frame, rep_no, exc_info=exc)

    def _correction(self, crit, rep_no):
        text, severity = fm.CORRECTIONS[self.exercise][crit]
        self.check_state[crit] = severity
        self.highlight = SEGMENTS[self.exercise].get(crit, [])
        self.highlight_until = self.frame + int(HIGHLIGHT_S * self.fps)
        return Event("correction", text, severity, crit, rep_no, self.frame)

    def _incomplete(self, kind):
        target = fm.INCOMPLETE[self.exercise][kind]
        if target is None:
            return []
        ex, crit = target
        self.corrections[crit] += 1
        ev = self._correction(crit, None)
        ev.kind = "incomplete"
        return [ev]

    def _evaluate(self, item):
        _, kind, payload = item
        if kind == "top":
            if self._lockout_top(payload):
                self.corrections["incomplete_lockout"] += 1
                ev = self._correction("incomplete_lockout", None)
                ev.kind = "incomplete"
                return [ev]
            return []
        rep, seg_start, fired, rep_no = payload
        failed = list(dict.fromkeys(self.an.rep_checks(self.get, rep, seg_start, self.fps)))
        if self.exercise == "push_up" and self._lockout_top(rep.end):
            failed.append("incomplete_lockout")
        events = []
        new = [c for c in failed if c not in fired]
        for c in fm.CORRECTIONS[self.exercise]:
            if c not in failed:
                self.check_state[c] = "ok"
        for c in set(failed):
            self.corrections[c] += 1
            self.check_state[c] = fm.CORRECTIONS[self.exercise][c][1]
        severities = [fm.CORRECTIONS[self.exercise][c][1] for c in failed]
        quality = "warning" if "warning" in severities else "advice" if severities else "good"
        self.rep_quality.append(quality)
        self.rep_failed.append(sorted(set(failed)))
        order = list(fm.CORRECTIONS[self.exercise])
        new.sort(key=lambda c: (fm.CORRECTIONS[self.exercise][c][1] != "warning", order.index(c)))
        if new:
            events.insert(0, self._correction(new[0], rep_no))
        if not failed:
            events.append(Event("rep", fm.GOOD_REP, "good", None, rep_no, self.frame))
        return events

    def _lockout_top(self, top):
        elbow = self.an.elbow_at_top(self.get, top, self.fps)
        self.tops.append(fails(elbow, self.thr["incomplete_lockout"]))
        streak = self.thr["_lockout_streak"][0]
        return len(self.tops) >= streak and all(self.tops[-streak:])


    def summary(self, duration_s=None):
        reps = self.counter.count
        clean = sum(q in ("good", "advice") for q in self.rep_quality)
        tips = sum(q == "advice" for q in self.rep_quality)
        unchecked = sum(q == "unchecked" for q in self.rep_quality)
        return {"exercise": self.exercise, "reps": reps, "clean_reps": clean, "tip_reps": tips,
                "correction_reps": reps - clean - unchecked, "unchecked_reps": unchecked,
                "incomplete": self.incomplete_count,
                "corrections": {c: n for c, n in self.corrections.items()},
                "duration_s": duration_s if duration_s is not None else round((self.frame + 1) / self.fps, 1),
                "rep_quality": list(self.rep_quality)}

    def diagnostics(self, block_s=5.0):
        n = max(1, int(round(block_s * self.fps)))
        v = self.valid
        blocks = [round(100 * sum(v[i:i + n]) / len(v[i:i + n])) for i in range(0, len(v), n)]
        size_blocks = []
        for i in range(0, len(self.sizes), n):
            seen = list(dict.fromkeys(_size_text(x) for x in self.sizes[i:i + n]))
            size_blocks.append(">".join(seen))
        joint = self.an.angle_joint
        ref = self.an.refs.get(joint[1]) if joint is not None and isinstance(self.an.refs, dict) else None
        live = np.median(self.live_lengths, axis=0) if self.live_lengths else None
        return {"frames": len(v), "reps": self.counter.count, "rep_end_frames": [r.end for r in self.counter.reps],
                "counter_state": self.counter.state, "incomplete": self.incomplete_count,
                "eval_errors": len(self.eval_errors), "reasons": dict(self.reasons),
                "valid_pct_per_block": blocks, "check_side": self.check_side,
                "check_frame_size": None if self.check_size is None else _size_text(self.check_size),
                "frame_size_per_block": size_blocks,
                "ref_lengths": None if ref is None else [round(float(x)) for x in ref],
                "live_lengths_median": None if live is None else [round(float(x)) for x in live]}


def _refs_complete(refs):
    def ok(v):
        if isinstance(v, dict):
            return all(ok(x) for x in v.values())
        return v is not None
    return all(ok(v) for k, v in refs.items() if k != "face")


def replay(exercise, frames, fps, **kwargs):
    eng = LiveEngine(exercise, fps, **kwargs)
    eng.use_offline_references(frames)
    events = []
    for f in frames:
        events += eng.update(f).events
    return eng, events
