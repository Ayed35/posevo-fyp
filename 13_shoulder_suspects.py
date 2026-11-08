"""Step 13: visual check of GOOD shoulder press videos that the thresholds flag often
(12_shoulder_calibration.py). For each video, the 3 reps with the worst value of the suspect error;
the frame where that value was reached, with both arms drawn (assigned by image x) and a horizontal
line through each wrist (for asymmetry).
Run:  python 13_shoulder_suspects.py
Outputs: outputs/shoulder_suspect_good_{022_lockout,001_asymmetry,021_depth}.png
"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import MENDELEY_DIR, OUTPUT_DIR
from shoulder_press import analyse_video

THR = pd.read_csv(OUTPUT_DIR / "shoulder_thresholds.csv").set_index("feature")["threshold_online"].to_dict()
SUSPECTS = [  # (subject, name, rep feature, worst = smallest or largest)
    ("022", "lockout", "lockout_worse_arm", "smallest"),
    ("001", "asymmetry", "asymmetry_max", "largest"),
    ("021", "depth", "depth_worse_arm", "largest"),
]
ARM_COLOURS = {"il": "#2a78d6", "ir": "#eb6834"}


def read_frame(path, index):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = cap.read()
    cap.release()
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None


for subject, name, feat, worst in SUSPECTS:
    path = MENDELEY_DIR / "shoulder" / "good" / "front" / f"subject_{subject}_shoulder_good_front.mp4"
    res = analyse_video(path)
    reps = [r for r in res["reps"] if r[f"{feat}_frame"] is not None]
    reps.sort(key=lambda r: r[feat], reverse=(worst == "largest"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.2))
    for ax, r in zip(axes, reps[:3]):
        k = r[f"{feat}_frame"]
        ax.imshow(read_frame(path, k))
        f = res["frames"][k]
        if f is not None:
            for arm, colour in ARM_COLOURS.items():
                pts = [f[f"{arm}_{j}"][:2] for j in ("shoulder", "elbow", "wrist")]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, linewidth=3)
                ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=26, color=colour, edgecolors="white", zorder=3)
                ax.axhline(f[f"{arm}_wrist"][1], color=colour, linestyle=":", linewidth=1.2)
        thr = THR[feat]
        hit = r[feat] < thr if worst == "smallest" else r[feat] > thr
        ax.set_title(f"rep {r['rep']}, t = {k / res['fps']:.1f} s\n{feat} = {r[feat]:.2f} "
                     f"(threshold {thr:.2f}) {'FLAGGED' if hit else 'ok'}", fontsize=9, loc="left")
        ax.axis("off")
    fig.suptitle(f"Shoulder press {subject} GOOD, suspect error: {name}. Blue = arm on the image left, "
                 "orange = image right, dotted = wrist heights", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    out = OUTPUT_DIR / f"shoulder_suspect_good_{subject}_{name}.png"
    fig.savefig(out, dpi=110)
    print("Saved:", out.name)
