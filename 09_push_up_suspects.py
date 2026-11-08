"""Step 9: visual check of GOOD push-up videos that the thresholds flag often (08_push_up_calibration.py).
For each video, the 3 reps with the worst value of the suspect error; the frame where that value was
reached is drawn with the skeleton (shoulder-elbow-wrist, shoulder-hip-knee-ankle) and the
shoulder-ankle line (dashed) that sagging/piking is measured against.
Run:  python 09_push_up_suspects.py
Outputs: outputs/pushup_suspect_good_{004_sag,005_pike,022_depth}.png
"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MENDELEY_DIR, OUTPUT_DIR
from push_up import analyse_video

THRESHOLDS = {"hip_bend_min": -12.4, "hip_bend_max": 13.1, "depth_min": 0.637}  # 08, not final
SUSPECTS = [  # (subject, error name, rep feature, worst = smallest or largest)
    ("004", "sag", "hip_bend_min", "smallest"),
    ("005", "pike", "hip_bend_max", "largest"),
    ("022", "depth", "depth_min", "largest"),
]
SKELETON = [("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle")]


def read_frame(path, index):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = cap.read()
    cap.release()
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None


for subject, name, feat, worst in SUSPECTS:
    path = MENDELEY_DIR / "push_up" / "good" / "side" / f"subject_{subject}_push_up_good_side.mp4"
    res = analyse_video(path)
    reps = [r for r in res["reps"] if r[f"{feat}_frame"] is not None]
    reps.sort(key=lambda r: r[feat], reverse=(worst == "largest"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, r in zip(axes, reps[:3]):
        k = r[f"{feat}_frame"]
        img, f, s = read_frame(path, k), res["frames"][k], res["side"]
        ax.imshow(img)
        pt = {j: f[f"{s}_{j}"][:2] for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")}
        for a, b in SKELETON:
            ax.plot([pt[a][0], pt[b][0]], [pt[a][1], pt[b][1]], color="#1baf7a", linewidth=2.5)
        ax.plot([pt["shoulder"][0], pt["ankle"][0]], [pt["shoulder"][1], pt["ankle"][1]],
                color="#eda100", linewidth=1.8, linestyle="--")
        for j, (x, y) in pt.items():
            ax.scatter(x, y, s=28, color="#eb6834", edgecolors="white", linewidths=1, zorder=3)
        flag = "FLAGGED" if (r[feat] < THRESHOLDS[feat] if worst == "smallest" else r[feat] > THRESHOLDS[feat]) else "ok"
        ax.set_title(f"rep {r['rep']}, t = {k / res['fps']:.1f} s\n{feat} = {r[feat]:.2f} "
                     f"(threshold {THRESHOLDS[feat]}) {flag}", fontsize=9, loc="left")
        ax.axis("off")
    fig.suptitle(f"Push-up {subject} GOOD, suspect error: {name}. Green = skeleton ({res['side']} side), "
                 "dashed = shoulder-ankle line", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    out = OUTPUT_DIR / f"pushup_suspect_good_{subject}_{name}.png"
    fig.savefig(out, dpi=120)
    print("Saved:", out.name)
