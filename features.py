"""Per-frame posture features (side view) from one frame's landmarks in pose_utils format
{name: (x_px, y_px, visibility)}. Shared by the calibration scripts and the live app.
Image y grows downwards. Lengths are divided by a reference thigh length so the features do not
depend on how far the person stands from the camera.
The caller only computes a feature on frames whose main angle passed check_angle (signal_utils),
so the landmarks are already known to be on the body."""
import math

import numpy as np

from pose_utils import joint_angle
from signal_utils import VIS_THRESHOLD


def visible(frame, names, vis_thr=VIS_THRESHOLD):
    return frame is not None and all(frame[n][2] >= vis_thr for n in names)


def facing(frames, side, vis_thr=VIS_THRESHOLD):
    """+1 if the person faces image-right, -1 if image-left (toes point the way the person faces),
    from the median heel->toe x direction over the frames; None if the feet are never visible."""
    dx = [f[f"{side}_foot_index"][0] - f[f"{side}_heel"][0] for f in frames
          if visible(f, (f"{side}_foot_index", f"{side}_heel"), vis_thr)]
    return None if not dx else (1 if np.median(dx) > 0 else -1)


def hip_depth(frame, side, thigh_ref):
    """(hip y - knee y) / thigh length. > 0: hip below the knee (ALEX 'hips lower than knees')."""
    return (frame[f"{side}_hip"][1] - frame[f"{side}_knee"][1]) / thigh_ref


def hip_back(frame, side, thigh_ref, face):
    """Horizontal distance of the hip BEHIND the ankle / thigh length (ALEX 'hips backwards').
    > 0: hip behind the ankle (sitting back), < 0: hip in front of it."""
    return (frame[f"{side}_ankle"][0] - frame[f"{side}_hip"][0]) * face / thigh_ref


def trunk_lean(frame, side):
    """Angle of the hip->shoulder line from vertical, degrees (0 = upright, 90 = horizontal)."""
    sx, sy = frame[f"{side}_shoulder"][:2]
    hx, hy = frame[f"{side}_hip"][:2]
    return math.degrees(math.atan2(abs(sx - hx), hy - sy))


def heel_lift(frame, side, vis_thr=VIS_THRESHOLD):
    """Angle of the heel->toe line from horizontal, degrees; > 0 when the heel is higher than the
    toes. None if heel or toe is not visible."""
    if not visible(frame, (f"{side}_heel", f"{side}_foot_index"), vis_thr):
        return None
    hx, hy = frame[f"{side}_heel"][:2]
    tx, ty = frame[f"{side}_foot_index"][:2]
    return math.degrees(math.atan2(ty - hy, abs(tx - hx)))


def shoulder_height(frame, side, arm_ref, vis_thr=VIS_THRESHOLD):
    """Push-up repetition signal: (wrist y - shoulder y) / straight-arm length. About 1 at the top
    (arms straight under the shoulders), smaller as the chest goes down. Uses only the shoulder and
    wrist, which stay well tracked when the elbow landmark collapses onto the shoulder at the
    bottom (decision 11). None if either landmark is not visible."""
    if not visible(frame, (f"{side}_shoulder", f"{side}_wrist"), vis_thr):
        return None
    return (frame[f"{side}_wrist"][1] - frame[f"{side}_shoulder"][1]) / arm_ref


def straight_arm_length(frames, side, vis_thr=VIS_THRESHOLD):
    """Offline reference for shoulder_height: 90th percentile of the shoulder-wrist pixel distance
    (arms straight). The live app measures it in the starting plank instead."""
    d = [math.dist(f[f"{side}_shoulder"][:2], f[f"{side}_wrist"][:2]) for f in frames
         if visible(f, (f"{side}_shoulder", f"{side}_wrist"), vis_thr)]
    return float(np.percentile(d, 90)) if d else None


def hip_bend(frame, side):
    """Push-up body line: 180 - shoulder-hip-ankle angle, in degrees, SIGNED: > 0 when the hip is
    above the shoulder-ankle line (piking), < 0 when below it (sagging), 0 for a straight body.
    None if the shoulder-ankle line is vertical (not a push-up position)."""
    sx, sy = frame[f"{side}_shoulder"][:2]
    hx, hy = frame[f"{side}_hip"][:2]
    ax, ay = frame[f"{side}_ankle"][:2]
    if abs(ax - sx) < 1e-6:
        return None
    line_y = sy + (ay - sy) * (hx - sx) / (ax - sx)
    bend = 180 - joint_angle((sx, sy), (hx, hy), (ax, ay))
    return bend if hy <= line_y else -bend  # image y grows downwards: smaller y = higher


def lunge_legs(frame):
    """Lunge: ('front', 'back') side letters for one frame. The back knee is the LOWER knee in the
    image (larger y): it goes down towards the floor. Chosen per frame by position, not by the
    MediaPipe left/right label (labels swap, and the facing direction from the feet fails when the
    back foot is on its toes; checked visually on ALEX frames, REPORT_NOTES 2026-11-08)."""
    return ("r", "l") if frame["l_knee"][1] > frame["r_knee"][1] else ("l", "r")


def knee_height(frame, side, shin_ref):
    """Lunge: height of this leg's knee above the floor / shin length. The floor is the lowest
    ankle/heel/toe point in the image (largest y). 0 = knee on the floor."""
    floor = max(frame[f"{s}_{j}"][1] for s in ("l", "r") for j in ("ankle", "heel", "foot_index"))
    return (floor - frame[f"{side}_knee"][1]) / shin_ref


def facing_from_knees(frames, side, vis_thr=VIS_THRESHOLD):
    """+1 / -1 facing image-right / left, from the knee being in front of the hip when the hips are
    bent (deadlift, squat). Works without foot landmarks. None if never measurable."""
    dx = []
    for f in frames:
        if visible(f, (f"{side}_shoulder", f"{side}_hip", f"{side}_knee"), vis_thr):
            hip = joint_angle(f[f"{side}_shoulder"][:2], f[f"{side}_hip"][:2], f[f"{side}_knee"][:2])
            if hip < 140:
                dx.append(f[f"{side}_knee"][0] - f[f"{side}_hip"][0])
    return None if not dx else (1 if np.median(dx) > 0 else -1)


def trunk_lean_signed(frame, side, face):
    """Trunk angle from vertical, degrees, SIGNED: > 0 shoulder in front of the hip (bent forward),
    < 0 shoulder behind the hip (leaning back, deadlift overextension)."""
    sx, sy = frame[f"{side}_shoulder"][:2]
    hx, hy = frame[f"{side}_hip"][:2]
    return math.degrees(math.atan2((sx - hx) * face, hy - sy))


def torso_length(frame, side):
    """Shoulder-hip pixel distance. Flexing the spine (rounded back) shortens this straight-line
    distance, so torso_length / straight-torso length is a proxy for back rounding (no spine
    landmarks in MediaPipe)."""
    return math.dist(frame[f"{side}_shoulder"][:2], frame[f"{side}_hip"][:2])


def thigh_angle(frame, side):
    """Squat depth (decision 35): angle of the hip->knee line above the horizontal, degrees, SIGNED:
    > 0 hip above the knee (not yet parallel), 0 = thigh parallel to the floor, < 0 hip below the knee
    (ALEX 'hips lower than knees'). Image y grows downwards."""
    hx, hy = frame[f"{side}_hip"][:2]
    kx, ky = frame[f"{side}_knee"][:2]
    return math.degrees(math.atan2(ky - hy, abs(kx - hx)))
