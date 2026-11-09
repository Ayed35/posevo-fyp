"""Step 7: repetition counter on continuous Mendeley videos (train subjects) vs manual counts.
Pipeline per frame, as in the live app: counter signal -> OnlineAngleFilter -> RepCounter.
Squat signal: knee angle after check_angle (visibility, bone length vs the video median, vertical
order, range). Shoulder press (front view): 180 - mean elbow angle of both arms (shoulder_press.py).
Push-up signal: shoulder height above the wrist / straight-arm length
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
from pose_utils import load_landmarks
from rep_counter import count_reps, counter_signal, pose_gate
import shoulder_press

SWEEP = {"squat": [(down, up) for down in (120, 130, 140) for up in (150, 160)],
         "push_up": [(down, up) for down in (0.75, 0.80, 0.85) for up in (0.90, 0.95)],
         "shoulder": [(down, up) for down in (40, 50, 60) for up in (70, 80, 90)]}
Y_RANGE = {"angle": (40, 185), "shoulder_height": (0.2, 1.3), "elbow_flexion": (0, 130)}


def signal_and_gate(t, cfg):
    """(fps, filtered counter signal, pose gate) for one video, as in the live app."""
    path = MENDELEY_DIR / t.exercise / t.quality / cfg["view"] / t.file
    if t.exercise == "shoulder":  # both arms by image x (decision 12)
        fps, sig = shoulder_press.counter_signal(path)
        return fps, sig, None
    fps, frames = load_landmarks(path)
    return fps, counter_signal(frames, fps, cfg), pose_gate(frames, cfg)  # push-up gate: plank (decision 19)


truth = pd.read_csv(PROJECT_DIR / "data" / "manual_rep_counts.csv")
signals, rows, sweep = {}, [], []
for t in truth.itertuples():
    cfg = EXERCISES[t.exercise]
    fps, angles, gate = signal_and_gate(t, cfg)
    signals[t.file] = (fps, angles, gate)
    c = count_reps(angles, fps, cfg["rep_down"], cfg["rep_up"], gate=gate)
    rows.append({"exercise": t.exercise, "quality": t.quality, "file": t.file,
                 "manual": t.manual_count, "counted": c.count,
                 "error": c.count - t.manual_count if not np.isnan(t.manual_count) else np.nan,
                 "signal_available_%": round(100 * np.mean([a is not None for a in angles]), 1)})
    for down, up in SWEEP[t.exercise]:
        sweep.append({"exercise": t.exercise, "file": t.file, "down": down, "up": up,
                      "manual": t.manual_count, "counted": count_reps(angles, fps, down, up, gate=gate).count})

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
    fps, angles, gate = signals[t.file]
    y = np.array([np.nan if a is None else a for a in angles])
    time = np.arange(len(y)) / fps
    ax.plot(time, y, color=LINE, linewidth=1.4)
    for thr in (cfg["rep_down"], cfg["rep_up"]):
        ax.axhline(thr, color=MUTED, linestyle="--", linewidth=0.8)
    c = count_reps(angles, fps, cfg["rep_down"], cfg["rep_up"], gate=gate)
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
             "push-up: shoulder height / straight arm; shoulder press: elbow flexion, deg),\n"
             "dashed = down/up thresholds, dots = counted reps", fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "rep_count_signals.png", dpi=130)
print("\nSaved: outputs/rep_count_results.csv, outputs/rep_count_sweep.csv, outputs/rep_count_signals.png")
