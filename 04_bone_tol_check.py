"""Step 4: is the bone-length check (BONE_TOL) rejecting tracking errors or real poses?
For each video: % frames rejected and lowest valid angle for several tolerances, plus 6 frames
rejected at the exercise's configured bone_tol, drawn with the segment lengths vs reference.
Run:  python 04_bone_tol_check.py push_up good 023 [bad 005 ...]   (pairs of label + subject)
Outputs: outputs/bonetol_<exercise>_<subject>_<label>.png, printed table
"""
import sys
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MENDELEY_DIR, OUTPUT_DIR
from exercise_config import EXERCISES
from pose_utils import load_landmarks, best_side
from signal_utils import angle_series, bone_lengths, reference_lengths

TOLERANCES = [0.2, 0.3, 0.4, 0.5, None]
N_SHOW = 6

exercise = sys.argv[1]
pairs = list(zip(sys.argv[2::2], sys.argv[3::2]))
cfg = EXERCISES[exercise]
joints, view = cfg["joints"], cfg["view"]
rows = []

for label, subject in pairs:
    path = MENDELEY_DIR / exercise / label / view / f"subject_{subject}_{exercise}_{label}_{view}.mp4"
    fps, frames = load_landmarks(path)
    side = best_side(frames, joints)
    for tol in TOLERANCES:
        _, valid, reasons = angle_series(frames, side, joints, cfg["lowest"], tol)
        rows.append({"video": f"{subject} {label}", "bone_tol": tol if tol is not None else "off",
                     "rejected_bone_%": round(100 * np.mean(reasons == "bone_length"), 1),
                     "valid_%": round(100 * np.mean(~np.isnan(valid)), 1),
                     "min_angle": round(np.nanmin(valid), 1) if np.any(~np.isnan(valid)) else None})

    # show frames rejected at the configured tolerance
    ref = reference_lengths(frames, side, joints)
    _, _, reasons = angle_series(frames, side, joints, cfg["lowest"], cfg["bone_tol"])
    rejected = np.flatnonzero(reasons == "bone_length")
    if len(rejected) == 0:
        continue
    show = rejected[np.linspace(0, len(rejected) - 1, min(N_SHOW, len(rejected))).astype(int)]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 9.5))
    for ax, idx in zip(axes.flat, show):
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, img = cap.read()
        cap.release()
        f = frames[idx]
        if ok:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            thick = max(2, img.shape[1] // 300)
            pts = [f[f"{side}_{j}"] for j in joints]
            for a, b in ((0, 1), (1, 2)):
                cv2.line(img, (int(pts[a][0]), int(pts[a][1])), (int(pts[b][0]), int(pts[b][1])),
                         (255, 60, 60), thick * 2)
            for p in pts:
                cv2.circle(img, (int(p[0]), int(p[1])), thick * 3, (255, 255, 0), -1)
            ax.imshow(img)
        l1, l2 = bone_lengths(f, side, joints)
        ax.set_title(f"frame {idx} (t={idx / fps:.2f} s)\n{joints[0]}-{joints[1]} {l1 / ref[0]:.2f}x ref, "
                     f"{joints[1]}-{joints[2]} {l2 / ref[1]:.2f}x ref", fontsize=9, loc="left")
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(f"Frames rejected by bone length (tol {cfg['bone_tol']}), {exercise} subject {subject}, "
                 f"{label}, {view} view, side '{side}' ({len(rejected)} of {len(frames)} frames)", fontsize=11)
    fig.tight_layout()
    out = OUTPUT_DIR / f"bonetol_{exercise}_{subject}_{label}.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"Saved: {out.relative_to(OUTPUT_DIR.parent)}")

print(pd.DataFrame(rows).to_string(index=False))
