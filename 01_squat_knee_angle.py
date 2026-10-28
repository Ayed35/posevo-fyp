"""Step 1 sanity check: knee angle over time for one correct and one incorrect squat (side view).
Run:  python 01_squat_knee_angle.py            (default subject 001)
      python 01_squat_knee_angle.py 007        (another subject)
Outputs: outputs/squat_knee_<subject>.csv and .png
"""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MENDELEY_DIR, OUTPUT_DIR
from pose_utils import extract_video_landmarks, joint_angle, best_side

subject = sys.argv[1] if len(sys.argv) > 1 else "001"
rows, summary = [], []

for quality in ("good", "bad"):
    path = MENDELEY_DIR / "squat" / quality / "side" / f"subject_{subject}_squat_{quality}_side.mp4"
    print(f"Processing {path.name} ...")
    fps, frames = extract_video_landmarks(path)
    side = best_side(frames)
    detected = 0
    for i, f in enumerate(frames):
        angle = None
        if f:
            detected += 1
            angle = joint_angle(f[f"{side}_hip"][:2], f[f"{side}_knee"][:2], f[f"{side}_ankle"][:2])
        rows.append({"quality": quality, "frame": i, "time_s": i / fps, "knee_angle": angle})
    angles = [r["knee_angle"] for r in rows if r["quality"] == quality and r["knee_angle"] is not None]
    summary.append({
        "quality": quality, "frames": len(frames), "fps": round(fps, 1),
        "detection_rate_%": round(100 * detected / max(len(frames), 1), 1), "side": side,
        "min_knee_angle": round(min(angles), 1) if angles else None,
        "max_knee_angle": round(max(angles), 1) if angles else None,
    })

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_DIR / f"squat_knee_{subject}.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 4.5))
for quality, color in (("good", "#1a9850"), ("bad", "#d73027")):
    d = df[df.quality == quality]
    ax.plot(d.time_s, d.knee_angle, color=color, label=f"{quality} form", linewidth=1.6)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Knee angle (degrees)")
ax.set_title(f"Squat knee angle - subject {subject}, side view (Mendeley dataset)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / f"squat_knee_{subject}.png", dpi=150)

print("\nSummary")
print(pd.DataFrame(summary).to_string(index=False))
print(f"\nSaved: outputs/squat_knee_{subject}.csv and outputs/squat_knee_{subject}.png")
