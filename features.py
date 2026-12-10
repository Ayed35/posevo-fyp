import math

import numpy as np

from pose_utils import joint_angle
from signal_utils import VIS_THRESHOLD


def visible(frame, names, vis_thr=VIS_THRESHOLD):
    return frame is not None and all(frame[n][2] >= vis_thr for n in names)


def facing(frames, side, vis_thr=VIS_THRESHOLD):
    dx = [f[f"{side}_foot_index"][0] - f[f"{side}_heel"][0] for f in frames
          if visible(f, (f"{side}_foot_index", f"{side}_heel"), vis_thr)]
    return None if not dx else (1 if np.median(dx) > 0 else -1)


def hip_depth(frame, side, thigh_ref):
    return (frame[f"{side}_hip"][1] - frame[f"{side}_knee"][1]) / thigh_ref


def hip_back(frame, side, thigh_ref, face):
    return (frame[f"{side}_ankle"][0] - frame[f"{side}_hip"][0]) * face / thigh_ref


def trunk_lean(frame, side):
    sx, sy = frame[f"{side}_shoulder"][:2]
    hx, hy = frame[f"{side}_hip"][:2]
    return math.degrees(math.atan2(abs(sx - hx), hy - sy))


def heel_lift(frame, side, vis_thr=VIS_THRESHOLD):
    if not visible(frame, (f"{side}_heel", f"{side}_foot_index"), vis_thr):
        return None
    hx, hy = frame[f"{side}_heel"][:2]
    tx, ty = frame[f"{side}_foot_index"][:2]
    return math.degrees(math.atan2(ty - hy, abs(tx - hx)))


def shoulder_height(frame, side, arm_ref, vis_thr=VIS_THRESHOLD):
    if not visible(frame, (f"{side}_shoulder", f"{side}_wrist"), vis_thr):
        return None
    return (frame[f"{side}_wrist"][1] - frame[f"{side}_shoulder"][1]) / arm_ref


def straight_arm_length(frames, side, vis_thr=VIS_THRESHOLD):
    d = [math.dist(f[f"{side}_shoulder"][:2], f[f"{side}_wrist"][:2]) for f in frames
         if visible(f, (f"{side}_shoulder", f"{side}_wrist"), vis_thr)]
    return float(np.percentile(d, 90)) if d else None


def hip_bend(frame, side):
    sx, sy = frame[f"{side}_shoulder"][:2]
    hx, hy = frame[f"{side}_hip"][:2]
    ax, ay = frame[f"{side}_ankle"][:2]
    if abs(ax - sx) < 1e-6:
        return None
    line_y = sy + (ay - sy) * (hx - sx) / (ax - sx)
    bend = 180 - joint_angle((sx, sy), (hx, hy), (ax, ay))
    return bend if hy <= line_y else -bend


def lunge_legs(frame):
    return ("r", "l") if frame["l_knee"][1] > frame["r_knee"][1] else ("l", "r")


def knee_height(frame, side, shin_ref):
    floor = max(frame[f"{s}_{j}"][1] for s in ("l", "r") for j in ("ankle", "heel", "foot_index"))
    return (floor - frame[f"{side}_knee"][1]) / shin_ref


def facing_from_knees(frames, side, vis_thr=VIS_THRESHOLD):
    dx = []
    for f in frames:
        if visible(f, (f"{side}_shoulder", f"{side}_hip", f"{side}_knee"), vis_thr):
            hip = joint_angle(f[f"{side}_shoulder"][:2], f[f"{side}_hip"][:2], f[f"{side}_knee"][:2])
            if hip < 140:
                dx.append(f[f"{side}_knee"][0] - f[f"{side}_hip"][0])
    return None if not dx else (1 if np.median(dx) > 0 else -1)


def trunk_lean_signed(frame, side, face):
    sx, sy = frame[f"{side}_shoulder"][:2]
    hx, hy = frame[f"{side}_hip"][:2]
    return math.degrees(math.atan2((sx - hx) * face, hy - sy))


def torso_length(frame, side):
    return math.dist(frame[f"{side}_shoulder"][:2], frame[f"{side}_hip"][:2])


def thigh_angle(frame, side):
    hx, hy = frame[f"{side}_hip"][:2]
    kx, ky = frame[f"{side}_knee"][:2]
    return math.degrees(math.atan2(ky - hy, abs(kx - hx)))
