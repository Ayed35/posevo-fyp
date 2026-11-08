"""Step 7: repetition counter on continuous Mendeley videos (train subjects) vs manual counts.
Pipeline per frame, as in the live app: counter signal -> OnlineAngleFilter -> RepCounter.
Squat signal: knee angle after check_angle (visibility, bone length vs the video median, vertical
order, range). Push-up signal: shoulder height above the wrist / straight-arm length
(features.shoulder_height), because the elbow angle loses the bottoms (first run, see REPORT_NOTES). Ground truth: data/manual_rep_counts.csv
(full top-bottom-top cycles only; videos without a count are reported but not scored).
Run:  python 07_rep_counter_test.py
Outputs: outputs/rep_count_results.csv, outputs/rep_count_sweep.csv, outputs/rep_count_signals.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MENDELEY_DIR, OUTPUT_DIR, PROJECT_DIR
from exercise_config import EXERCISES
from features import shoulder_height, straight_arm_length
from pose_utils import best_side, load_landmarks
from rep_counter import RepCounter
from signal_utils import OnlineAngleFilter, check_angle, reference_lengths

SWEEP = {"squat": [(down, up) for down in (120, 130, 140) for up in (150, 160)],
         "push_up": [(down, up) for down in (0.75, 0.80, 0.85) for up in (0.90, 0.95)]}
Y_RANGE = {"angle": (40, 185), "shoulder_height": (0.2, 1.3)}


def live_signal(frames, fps, cfg):
    """Filtered counter signal per frame (None where the filter has nothing), as the live app sees it."""
    side = best_side(frames, cfg["joints"])
    flt = OnlineAngleFilter(fps)
    out = []
    if cfg["rep_signal"] == "shoulder_height":
        arm = straight_arm_length(frames, side)
        for f in frames:
            out.append(flt.update(None if f is None else shoulder_height(f, side, arm)))
        return out
    ref = reference_lengths(frames, side, cfg["joints"])
    for f in frames:
        angle, _ = check_angle(f, side, cfg["joints"], ref, cfg["lowest"], bone_tol=cfg["bone_tol"])
        out.append(flt.update(angle))
    return out


def count(angles, fps, down, up):
    c = RepCounter(down, up, fps)
    for a in angles:
        c.update(a)
    return c


truth = pd.read_csv(PROJECT_DIR / "data" / "manual_rep_counts.csv")
signals, rows, sweep = {}, [], []
for t in truth.itertuples():
    cfg = EXERCISES[t.exercise]
    fps, frames = load_landmarks(MENDELEY_DIR / t.exercise / t.quality / "side" / t.file)
    angles = live_signal(frames, fps, cfg)
    signals[t.file] = (fps, angles)
    c = count(angles, fps, cfg["rep_down"], cfg["rep_up"])
    rows.append({"exercise": t.exercise, "quality": t.quality, "file": t.file,
                 "manual": t.manual_count, "counted": c.count,
                 "error": c.count - t.manual_count if not np.isnan(t.manual_count) else np.nan,
                 "signal_available_%": round(100 * np.mean([a is not None for a in angles]), 1)})
    for down, up in SWEEP[t.exercise]:
        sweep.append({"exercise": t.exercise, "file": t.file, "down": down, "up": up,
                      "manual": t.manual_count, "counted": count(angles, fps, down, up).count})

res = pd.DataFrame(rows)
res.to_csv(OUTPUT_DIR / "rep_count_results.csv", index=False)
print(res.to_string(index=False))

scored = res.dropna(subset=["manual"])
print("\nSummary on videos with a manual count")
for ex, d in scored.groupby("exercise"):
    total, counted = d["manual"].sum(), d["counted"].sum()
    print(f"  {ex}: videos {len(d)}, exact {int((d.error == 0).sum())}/{len(d)}, "
          f"MAE {d.error.abs().mean():.2f} reps, true {int(total)}, counted {int(counted)}, "
          f"count accuracy {100 * (1 - d.error.abs().sum() / total):.1f}%")

sw = pd.DataFrame(sweep).dropna(subset=["manual"])
sw["abs_err"] = (sw["counted"] - sw["manual"]).abs()
summary = sw.groupby(["exercise", "down", "up"]).agg(exact=("abs_err", lambda e: int((e == 0).sum())),
                                                    abs_err=("abs_err", "sum"), true=("manual", "sum"))
summary["count_accuracy_%"] = (100 * (1 - summary["abs_err"] / summary["true"])).round(1)
summary.to_csv(OUTPUT_DIR / "rep_count_sweep.csv")
print("\nThreshold sweep (videos with a manual count)")
print(summary.to_string())

# Figure: filtered angle per video, thresholds, counted reps (bottom markers)
INK, MUTED, LINE, MARK = "#2b2b2b", "#6b6b6b", "#2a78d6", "#eb6834"
fig, axes = plt.subplots(len(truth) // 2, 2, figsize=(14, 2.1 * len(truth) // 2), sharey=False)
for ax, t, r in zip(axes.T.flat, truth.itertuples(), rows):
    cfg = EXERCISES[t.exercise]
    fps, angles = signals[t.file]
    y = np.array([np.nan if a is None else a for a in angles])
    time = np.arange(len(y)) / fps
    ax.plot(time, y, color=LINE, linewidth=1.4)
    for thr in (cfg["rep_down"], cfg["rep_up"]):
        ax.axhline(thr, color=MUTED, linestyle="--", linewidth=0.8)
    c = count(angles, fps, cfg["rep_down"], cfg["rep_up"])
    ax.scatter([rep.bottom / fps for rep in c.reps], [rep.min_angle for rep in c.reps], s=22, color=MARK,
               zorder=3, edgecolors="white", linewidths=0.8)
    manual = "?" if np.isnan(t.manual_count) else int(t.manual_count)
    ax.set_title(f"{t.file[:-4]}: counted {c.count}, manual {manual}", loc="left", fontsize=9, color=INK)
    ax.set_ylim(*Y_RANGE[cfg["rep_signal"]])
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("time (s)")
fig.suptitle("Repetition counter on Mendeley train videos: live-filtered signal (squat: knee angle, deg; "
             "push-up: shoulder height / straight arm), "
             "dashed = down/up thresholds, dots = counted reps", fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "rep_count_signals.png", dpi=130)
print("\nSaved: outputs/rep_count_results.csv, outputs/rep_count_sweep.csv, outputs/rep_count_signals.png")
