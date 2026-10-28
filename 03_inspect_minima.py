"""Step 3: visual check of the deepest angle minima. Are they real movement bottoms or tracking
errors (privacy blur, background people)? For each video, the 3 lowest separate minima (>= 0.5 s
apart, measured frames only) of the offline and of the live (online) signal are drawn on the video
frame with the skeleton and angles.
Run:  python 03_inspect_minima.py                    (squat, subject 001)
      python 03_inspect_minima.py push_up 002        (exercise from exercise_config.py, subject)
Outputs: outputs/minima_<exercise>_<subject>_<good|bad>.png
"""
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MENDELEY_DIR, OUTPUT_DIR
from exercise_config import EXERCISES
from pose_utils import load_landmarks, best_side
from signal_utils import angle_series, measured_only, online_series, smooth_angles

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


def draw(img, f, side, joints):
    img = img.copy()
    thick = max(2, img.shape[1] // 300)
    if f is None:
        return img
    main_bones = {(joints[0], joints[1]), (joints[1], joints[2])}
    for a, b in BONES:
        pa, pb = f[f"{side}_{a}"], f[f"{side}_{b}"]
        main = (a, b) in main_bones
        cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])),
                 (255, 60, 60) if main else (200, 200, 200), thick * (2 if main else 1))
    for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        p = f[f"{side}_{j}"]
        cv2.circle(img, (int(p[0]), int(p[1])), thick * 3, (255, 255, 0), -1)
    return img


exercise = sys.argv[1] if len(sys.argv) > 1 else "squat"
subject = sys.argv[2] if len(sys.argv) > 2 else "001"
cfg = EXERCISES[exercise]
joints, view = cfg["joints"], cfg["view"]

for quality in ("good", "bad"):
    path = MENDELEY_DIR / exercise / quality / view / f"subject_{subject}_{exercise}_{quality}_{view}.mp4"
    fps, frames = load_landmarks(path)
    side = best_side(frames, joints)
    raw, valid, reasons = angle_series(frames, side, joints, cfg["lowest"], cfg["bone_tol"])
    signals = {"offline": smooth_angles(valid, fps), "online": online_series(valid, fps)}
    sep = int(round(MIN_SEPARATION_S * fps))

    fig, axes = plt.subplots(2, N_MINIMA, figsize=(4.2 * N_MINIMA, 9.5), squeeze=False)
    for row, (name, sig) in enumerate(signals.items()):
        picks = lowest_minima(measured_only(sig, valid), N_MINIMA, sep)
        for col in range(N_MINIMA):
            ax = axes[row, col]
            ax.axis("off")
            if col >= len(picks):
                continue
            idx = picks[col]
            img = read_frame(path, idx)
            if img is not None:
                ax.imshow(draw(img, frames[idx], side, joints))
            f = frames[idx]
            vis = "-" if f is None else " / ".join(f"{f[f'{side}_{j}'][2]:.2f}" for j in joints)
            ax.set_title(f"{name} min #{col + 1}: frame {idx} (t={idx / fps:.2f} s)\n"
                         f"raw {raw[idx]:.0f}°  offline {signals['offline'][idx]:.0f}°  "
                         f"online {signals['online'][idx]:.0f}°\nvisibility {'/'.join(joints)}: {vis}",
                         fontsize=8.5, loc="left")
    fig.suptitle(f"Lowest {joints[1]}-angle minima, {exercise} subject {subject}, {quality} form, "
                 f"{view} view (side '{side}'; red = {'-'.join(joints)})", fontsize=11)
    fig.tight_layout()
    out = OUTPUT_DIR / f"minima_{exercise}_{subject}_{quality}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Saved: {out.relative_to(OUTPUT_DIR.parent)}")
