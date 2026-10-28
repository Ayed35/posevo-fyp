"""Step 1 sanity check: knee angle over time for one correct and one incorrect squat (side view),
raw signal vs cleaned signal (visibility + geometric + range checks, gap filling, smoothing).
Mendeley squat videos are used for robustness testing only (CLAUDE.md decision 10).
Run:  python 01_squat_knee_angle.py            (default subject 001)
      python 01_squat_knee_angle.py 007        (another subject)
Outputs: outputs/squat_knee_<subject>.csv and .png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MENDELEY_DIR, OUTPUT_DIR
from exercise_config import EXERCISES
from pose_utils import load_landmarks, best_side
from signal_utils import angle_series, measured_only, online_series, smooth_angles, valid_ratio

CFG = EXERCISES["squat"]


def jitter(x):
    """Mean absolute frame-to-frame change in degrees (lower = less noisy)."""
    d = np.abs(np.diff(x))
    return float(np.nanmean(d)) if np.any(~np.isnan(d)) else float("nan")


subject = sys.argv[1] if len(sys.argv) > 1 else "001"
parts, summary = [], []

for quality in ("good", "bad"):
    path = MENDELEY_DIR / "squat" / quality / "side" / f"subject_{subject}_squat_{quality}_side.mp4"
    print(f"Processing {path.name} ...")
    fps, frames = load_landmarks(path)
    side = best_side(frames, CFG["joints"])
    raw, valid, reasons = angle_series(frames, side, CFG["joints"], CFG["lowest"], CFG["bone_tol"])
    smooth = smooth_angles(valid, fps)
    online = online_series(valid, fps)  # what the live app would see (past frames only)
    parts.append(pd.DataFrame({
        "quality": quality, "frame": np.arange(len(frames)), "time_s": np.arange(len(frames)) / fps,
        "knee_angle_raw": raw, "knee_angle_valid": valid, "knee_angle_smooth": smooth,
        "knee_angle_online": online, "interpolated": np.isnan(valid) & ~np.isnan(smooth),
        "reason": reasons,
    }))
    # min/max of the filtered signals are taken on measured frames only (decision 7)
    for stage, x, x_minmax in (("raw (detected)", raw, raw), ("valid (all checks)", valid, valid),
                               ("smoothed (offline)", smooth, measured_only(smooth, valid)),
                               ("online filter (live)", online, measured_only(online, valid))):
        summary.append({
            "quality": quality, "side": side, "fps": round(fps, 1), "stage": stage,
            "frames_with_angle_%": round(valid_ratio(x), 1),
            "min_angle": round(np.nanmin(x_minmax), 1), "max_angle": round(np.nanmax(x_minmax), 1),
            "jitter_deg_per_frame": round(jitter(x), 2),
        })

df = pd.concat(parts, ignore_index=True)
df.to_csv(OUTPUT_DIR / f"squat_knee_{subject}.csv", index=False)

fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, sharey=True)
for ax, quality in zip(axes, ("good", "bad")):
    d = df[df.quality == quality]
    ax.plot(d.time_s, d.knee_angle_raw, color="#9e9e9e", linewidth=1, label="raw (all detections)")
    ax.plot(d.time_s, d.knee_angle_smooth, color="#1f5fa8", linewidth=2, label="cleaned, offline smoothing")
    ax.plot(d.time_s, d.knee_angle_online, color="#e07b00", linewidth=1.4, label="cleaned, live filter (causal)")
    ax.set_title(f"{quality} form", loc="left", fontsize=11)
    ax.set_ylabel("Knee angle (degrees)")
    ax.set_ylim(0, 185)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].legend(loc="lower right", frameon=False)
axes[-1].set_xlabel("Time (s)")
fig.suptitle(f"Squat knee angle, subject {subject}, side view (Mendeley): raw vs cleaned", fontsize=12)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / f"squat_knee_{subject}.png", dpi=150)

print("\nBefore / after (min/max of filtered signals on measured frames only)")
print(pd.DataFrame(summary).to_string(index=False))
print("\nRejection reasons (% of frames)")
print((100 * pd.crosstab(df.quality, df.reason, normalize="index")).round(1).to_string())
print(f"\nSaved: outputs/squat_knee_{subject}.csv and outputs/squat_knee_{subject}.png")
