"""Drawing on the camera frame (UI_SPEC: live workout screen). Skeleton with OpenCV: correct limbs lime,
limbs of the current error orange (pulsing); angle label at the key joint; exercise chip and
"LIVE · FPS · Local" top left; big rep counter top right; feedback banner at the bottom (orange =
correction, yellow = advice, lime = good rep); after the body check a big 3-2-1 countdown in the centre,
then "GO" (auto start). Text with PIL and the fonts in static/fonts (offline).
Status is never colour only: the banner also says "Correction" / "Advice" (UI_SPEC)."""
import math
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import feedback_messages as fm

FONTS = Path(__file__).resolve().parent / "static" / "fonts"
# UI_SPEC colours, as RGB (PIL) and BGR (OpenCV)
LIME, ORANGE, YELLOW = (200, 245, 66), (255, 122, 47), (255, 194, 61)
INK, MUTED, BG, BORDER = (242, 244, 247), (167, 175, 186), (11, 13, 16), (46, 51, 60)
SEVERITY_COLOUR = {"warning": ORANGE, "advice": YELLOW, "good": LIME}


def bgr(rgb):
    return rgb[::-1]


BONES = [("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"),
         ("ankle", "heel"), ("heel", "foot_index"), ("ankle", "foot_index")]
CROSS = [("l_shoulder", "r_shoulder"), ("l_hip", "r_hip")]


@lru_cache(maxsize=None)
def font(kind, size):
    path = FONTS / ("BarlowCondensed-ExtraBold.ttf" if kind == "display" else "Inter-Variable.ttf")
    try:
        f = ImageFont.truetype(str(path), size)
        if kind != "display":
            try:
                f.set_variation_by_axes([14, 600])
            except Exception:
                pass
        return f
    except OSError:
        return ImageFont.load_default()


def _pt(p):
    return int(round(p[0])), int(round(p[1]))


def draw_skeleton(img, lm, highlight=(), vis_thr=0.5):
    """Lines on img (BGR, in place). highlight: joint pairs of the current error, drawn orange on both sides."""
    if lm is None:
        return
    hl = {frozenset(p) for p in highlight}
    pulse = 0.55 + 0.45 * math.sin(time.monotonic() * 2 * math.pi)       # 1 Hz pulse for error limbs
    scale = max(img.shape[:2]) / 1280
    for side in ("l", "r"):
        for a, b in BONES:
            pa, pb = lm.get(f"{side}_{a}"), lm.get(f"{side}_{b}")
            if pa is None or pb is None or min(pa[2], pb[2]) < vis_thr:
                continue
            bad = frozenset((a, b)) in hl
            colour = tuple(int(c * pulse) for c in bgr(ORANGE)) if bad else bgr(LIME)
            cv2.line(img, _pt(pa), _pt(pb), (0, 0, 0), int(9 * scale) + 2, cv2.LINE_AA)
            cv2.line(img, _pt(pa), _pt(pb), colour, int((8 if bad else 5) * scale), cv2.LINE_AA)
    for a, b in CROSS:
        pa, pb = lm[a], lm[b]
        if min(pa[2], pb[2]) >= vis_thr:
            cv2.line(img, _pt(pa), _pt(pb), bgr(LIME), int(3 * scale), cv2.LINE_AA)
    for name, p in lm.items():
        if p[2] >= vis_thr and not name.endswith(("heel", "foot_index")):
            cv2.circle(img, _pt(p), int(6 * scale), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, _pt(p), int(6 * scale), (0, 0, 0), 1, cv2.LINE_AA)


def _pill(d, xy, text, fnt, fill=BG, outline=BORDER, colour=INK, pad=(14, 8), radius=999, dot=None):
    x, y = xy
    l, t, r, b = d.textbbox((0, 0), text, font=fnt)
    extra = 16 if dot else 0
    w, h = r - l + 2 * pad[0] + extra, b - t + 2 * pad[1]
    d.rounded_rectangle((x, y, x + w, y + h), radius=min(radius, h // 2), fill=fill, outline=outline, width=1)
    if dot:
        cy = y + h // 2
        d.ellipse((x + pad[0], cy - 4, x + pad[0] + 8, cy + 4), fill=dot)
    d.text((x + pad[0] + extra - l, y + pad[1] - t), text, font=fnt, fill=colour)
    return w, h


def _ease_out(t):
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def _disc(d, w, h, s, text, grow, fill, ring, colour):
    """Big centred disc with one word or number in the display font (countdown / GO)."""
    r = int(120 * s * grow)
    cx, cy = w // 2, h // 2
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill, outline=ring, width=max(2, int(6 * s)))
    fnt = font("display", int((150 if len(text) == 1 else 110) * s * grow))
    l, t, rr, b = d.textbbox((0, 0), text, font=fnt)
    d.text((cx - (rr - l) / 2 - l, cy - (b - t) / 2 - t), text, font=fnt, fill=colour)


def draw_hud(img, *, exercise, fps, count=None, banner=None, angle=None, lm=None, hint=None, paused=False,
             phase="live", pulse=0.0, flash=0.0, banner_age=None, countdown=None, go=0.0):
    """Text layer (in place on the BGR image). banner = (text, severity, reason) or None;
    angle = (landmark name, label, degrees) or None; hint = setup instruction (check phase).
    Short event effects only (no continuous motion on the video): pulse 1 -> 0 = the rep counter was just
    incremented (number grows, then settles); flash 1 -> 0 = a clean rep (lime frame border that thins out);
    banner_age = seconds since the banner appeared (slides up during its first 0.25 s).
    countdown = seconds left before the set starts by itself (big number, pops in for 0.25 s each second);
    go 1 -> 0 = the countdown just reached "Go" (lime disc with GO, fades by shrinking)."""
    h, w = img.shape[:2]
    s = w / 1280
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    m = int(20 * s)
    if flash > 0:          # clean rep: solid lime border, thinner every frame (no alpha blending: cheap)
        bw_ = max(1, int(16 * s * flash))
        d.rectangle((0, 0, w - 1, h - 1), outline=LIME, width=bw_)
    # top left: exercise chip + live chip
    cw, ch = _pill(d, (m, m), fm.EXERCISE_NAMES[exercise].upper(), font("text", int(15 * s)))
    status = "PAUSED" if paused else ("LIVE" if phase == "live" else "BODY CHECK")
    _pill(d, (m + cw + 10, m), f"{status} · {fps:.0f} FPS · Local", font("text", int(13 * s)), colour=MUTED,
          dot=YELLOW if paused or phase != "live" else ORANGE)
    # angle label at the joint
    if angle is not None and lm is not None and angle[0] in lm:
        x, y = lm[angle[0]][:2]
        _pill(d, (int(x + 18 * s), int(y - 18 * s)), f"{angle[1]} {angle[2]:.0f}°", font("text", int(15 * s)),
              radius=10, pad=(10, 6))
    # top right: rep counter
    if count is not None:
        grow = 1 + 0.18 * pulse ** 2 if pulse > 0 else 1.0     # pulse: the new number pops, then settles
        lab, num = font("text", int(12 * s)), font("display", int(96 * s * grow))
        nb = d.textbbox((0, 0), str(count), font=num)
        bw = max(nb[2] - nb[0], int(60 * s)) + int(48 * s)
        bh = int(132 * s) + int(96 * s * (grow - 1))     # the box grows downwards with the number
        x0 = w - m - bw
        d.rounded_rectangle((x0, m, w - m, m + bh), radius=int(18 * s), fill=BG,
                            outline=LIME if pulse > 0 else BORDER, width=2 if pulse > 0 else 1)
        tb = d.textbbox((0, 0), "REPS", font=lab)
        d.text((x0 + (bw - tb[2]) / 2, m + 14 * s), "REPS", font=lab, fill=MUTED)
        ny = m + 30 * s + 4 * s
        d.text((x0 + (bw - (nb[2] - nb[0])) / 2 - nb[0], ny - nb[1]), str(count), font=num, fill=LIME)
    # centre: countdown 3-2-1, then GO
    if countdown is not None and countdown > 0:
        number = math.ceil(countdown)
        pop = max(0.0, 1 - (number - countdown) / 0.25)          # first 0.25 s of each number
        _disc(d, w, h, s, str(number), grow=1 + 0.25 * pop ** 2, fill=BG, ring=LIME, colour=LIME)
    elif go > 0:
        _disc(d, w, h, s, "GO", grow=0.85 + 0.15 * go, fill=LIME, ring=LIME, colour=BG)
    # bottom banner (feedback) or setup hint
    if banner is not None:
        text, severity, reason = banner
        colour = SEVERITY_COLOUR.get(severity, ORANGE)
        big, small = font("display", int(44 * s)), font("text", int(15 * s))
        bh = int(96 * s) if reason else int(72 * s)
        dy = 0 if banner_age is None else int((1 - _ease_out(banner_age / 0.25)) * (bh + m))   # slide-in
        d.rounded_rectangle((m, h - m - bh + dy, w - m, h - m + dy), radius=int(16 * s), fill=colour)
        tx, ty = m + 24 * s, h - m - bh + 14 * s + dy
        if severity == "good":     # tick drawn with lines (the display font has no check-mark glyph)
            u = 30 * s
            d.line([(tx, ty + 0.55 * u), (tx + 0.35 * u, ty + 0.9 * u), (tx + u, ty + 0.15 * u)], fill=BG,
                   width=max(2, int(6 * s)), joint="curve")
            d.text((tx + 1.6 * u, ty), text.upper(), font=big, fill=BG)
        else:
            d.text((tx, ty), f"!  {text.upper()}", font=big, fill=BG)
        if reason:
            d.text((m + 24 * s, h - m - 32 * s + dy), reason, font=small, fill=BG)
    elif hint:
        fnt = font("text", int(18 * s))
        tb = d.textbbox((0, 0), hint, font=fnt)
        tw = tb[2] - tb[0] + int(40 * s)
        x0 = (w - tw) // 2
        d.rounded_rectangle((x0, h - m - int(56 * s), x0 + tw, h - m), radius=int(14 * s), fill=BG, outline=BORDER)
        d.text((x0 + 20 * s - tb[0], h - m - int(56 * s) + (int(56 * s) - (tb[3] - tb[1])) / 2 - tb[1]), hint,
               font=fnt, fill=INK)
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
