"""Step 3: visual check of the deepest knee-angle minima. Are they real squat bottoms or tracking
errors on the privacy blur? For each video, the 3 lowest separate minima (>= 0.5 s apart) of the
offline and of the live (online) signal are drawn on the video frame with the skeleton and angles.
Run:  python 03_inspect_minima.py            (default subject 001)
Outputs: outputs/minima_squat_<subject>_<good|bad>.png
"""
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MENDELEY_DIR, OUTPUT_DIR
from pose_utils import load_landmarks, best_side
from signal_utils import angle_series, online_series, smooth_angles

JOINTS = ("hip", "knee", "ankle")
N_MINIMA = 3
MIN_SEPARATION_S = 0.5
BONES = [("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"), ("shoulder", "elbow"), ("elbow", "wrist")]


def lowest_minima(x, n, min_sep):
    """Indices of the n lowest values of x that are at least min_sep frames apart."""
    picked = []
    for i in np.argsort(np.where(np.isnan(x), np.inf, x)):
        if np.isnan(x[i]) or len(picked) == n:
            break
        if all(abs(i - j) >= min_sep for j in picked):
            picked.append(int(i))
    return picked


def read_frame(path, idx):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = cap.read()
    cap.release()
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if ok else None


def draw(img, f, side):
    img = img.copy()
    thick = max(2, img.shape[1] // 300)
    if f is None:
        return img
    for a, b in BONES:
        pa, pb = f[f"{side}_{a}"], f[f"{side}_{b}"]
        main = (a, b) in (("hip", "knee"), ("knee", "ankle"))
        cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])),
                 (255, 60, 60) if main else (200, 200, 200), thick * (2 if main else 1))
    for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        p = f[f"{side}_{j}"]
        cv2.circle(img, (int(p[0]), int(p[1])), thick * 3, (255, 255, 0), -1)
    return img


subject = sys.argv[1] if len(sys.argv) > 1 else "001"
for quality in ("good", "bad"):
    path = MENDELEY_DIR / "squat" / quality / "side" / f"subject_{subject}_squat_{quality}_side.mp4"
    fps, frames = load_landmarks(path)
    side = best_side(frames, JOINTS)
    raw, valid = angle_series(frames, side, JOINTS)
    signals = {"offline": smooth_angles(valid, fps), "online": online_series(valid, fps)}
    sep = int(round(MIN_SEPARATION_S * fps))

    fig, axes = plt.subplots(2, N_MINIMA, figsize=(4.2 * N_MINIMA, 9.5))
    for row, (name, sig) in enumerate(signals.items()):
        for col, idx in enumerate(lowest_minima(sig, N_MINIMA, sep)):
            ax = axes[row, col]
            img = read_frame(path, idx)
            if img is not None:
                ax.imshow(draw(img, frames[idx], side))
            f = frames[idx]
            vis = "-" if f is None else " / ".join(f"{f[f'{side}_{j}'][2]:.2f}" for j in JOINTS)
            ax.set_title(f"{name} min #{col + 1}: frame {idx} (t={idx / fps:.2f} s)\n"
                         f"raw {raw[idx]:.0f}°  offline {signals['offline'][idx]:.0f}°  "
                         f"online {signals['online'][idx]:.0f}°\nvisibility hip/knee/ankle: {vis}",
                         fontsize=8.5, loc="left")
            ax.axis("off")
    fig.suptitle(f"Lowest knee-angle minima, squat subject {subject}, {quality} form, side view "
                 f"(side '{side}'; red = hip-knee-ankle)", fontsize=11)
    fig.tight_layout()
    out = OUTPUT_DIR / f"minima_squat_{subject}_{quality}.png"
    fig.savefig(out, dpi=110)
    print(f"Saved: {out.relative_to(OUTPUT_DIR.parent)}")
