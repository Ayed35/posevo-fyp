"""Step 2: per-video quality metric = % frames with a valid joint angle (visibility, geometric and
range checks), over every Mendeley video used by the system, plus the share of each rejection
reason per exercise. Files with a byte-identical copy (md5) are skipped.
Run:  python 02_video_quality.py
Outputs: outputs/video_quality.csv, outputs/rejection_reasons.csv, outputs/video_quality_hist.png
"""
import hashlib
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MENDELEY_DIR, OUTPUT_DIR
from exercise_config import EXERCISES
from pose_utils import load_landmarks, best_side, relabel_by_x
from signal_utils import angle_series, valid_ratio

REASONS = ["ok", "no_person", "low_visibility", "bone_length", "vertical_order", "out_of_range"]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


rows = []
for exercise, cfg in EXERCISES.items():
    view, joints = cfg["view"], cfg["joints"]
    # duplicates are checked across all views and labels of the exercise
    by_hash = defaultdict(list)
    for p in (MENDELEY_DIR / exercise).rglob("*.mp4"):
        by_hash[md5(p)].append(p)
    duplicated = {p for group in by_hash.values() if len(group) > 1 for p in group}

    for quality in ("good", "bad"):
        for path in sorted((MENDELEY_DIR / exercise / quality / view).glob("*.mp4")):
            if path in duplicated:
                print(f"skip duplicate {path.name}")
                continue
            fps, frames = load_landmarks(path)
            if view == "front":
                # both arms, assigned by image x (decision 12); a frame is valid if at least one arm is
                frames = relabel_by_x(frames)
                series = [angle_series(frames, s, joints, cfg["lowest"], cfg["bone_tol"]) for s in ("il", "ir")]
                raw = np.fmax(series[0][0], series[1][0])
                valid = np.fmax(series[0][1], series[1][1])
                both = ~np.isnan(series[0][1]) & ~np.isnan(series[1][1])
                reasons = np.concatenate([series[0][2], series[1][2]])  # reasons counted per arm
                side = "both"
            else:
                side = best_side(frames, joints)
                raw, valid, reasons = angle_series(frames, side, joints, cfg["lowest"], cfg["bone_tol"])
                both = None
            rows.append({
                "exercise": exercise, "quality": quality, "view": view, "file": path.name,
                "frames": len(frames), "fps": round(fps, 1), "side": side,
                "detected_%": round(valid_ratio(raw), 1), "valid_%": round(valid_ratio(valid), 1),
                "both_arms_valid_%": None if both is None else round(100 * both.mean(), 1),
                **{f"n_{r}": int(np.sum(reasons == r)) for r in REASONS},
            })
            print(f"{path.name}: detected {rows[-1]['detected_%']}%, valid {rows[-1]['valid_%']}%", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_DIR / "video_quality.csv", index=False)

# share of all frames per rejection reason, per exercise
counts = df.groupby("exercise")[[f"n_{r}" for r in REASONS]].sum()
reasons_pct = (100 * counts.div(counts.sum(axis=1), axis=0)).round(1)
reasons_pct.columns = [f"{r}_%" for r in REASONS]
reasons_pct.to_csv(OUTPUT_DIR / "rejection_reasons.csv")

fig, axes = plt.subplots(1, len(EXERCISES), figsize=(12, 3.8), sharey=True)
bins = np.arange(0, 105, 5)
for ax, exercise in zip(axes, EXERCISES):
    d = df[df.exercise == exercise]
    ax.hist(d["valid_%"], bins=bins, color="#1f5fa8", edgecolor="white", linewidth=1.5)
    cut = EXERCISES[exercise]["min_valid_pct"]
    ax.axvline(cut, color="#333333", linestyle="--", linewidth=1.2)
    ax.text(cut - 1, ax.get_ylim()[1] * 0.95, f"cut-off {cut}%", ha="right", va="top", fontsize=8)
    ax.set_title(f"{exercise} ({EXERCISES[exercise]['view']} view, n={len(d)})", loc="left", fontsize=10)
    ax.set_xlabel("Frames with a valid angle (%)")
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Videos")
fig.suptitle("Per-video pose quality, Mendeley dataset (duplicates excluded)", fontsize=12)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "video_quality_hist.png", dpi=150)

print("\nShare of frames per reason (%)")
print(reasons_pct.to_string())
print("\nSummary of valid_% per exercise")
print(df.groupby("exercise")["valid_%"].describe(percentiles=[0.1, 0.25, 0.5, 0.75]).round(1).to_string())
df["kept"] = df["valid_%"] >= df["exercise"].map(lambda e: EXERCISES[e]["min_valid_pct"])
print("\nKept at the per-exercise cut-off:")
print(df.groupby(["exercise", "quality"])["kept"].agg(["sum", "count"]).to_string())
df.to_csv(OUTPUT_DIR / "video_quality.csv", index=False)
print("\nSaved: outputs/video_quality.csv, outputs/rejection_reasons.csv, outputs/video_quality_hist.png")
