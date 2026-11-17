"""Step 10: lunge thresholds from ALEX-GYM-1 lateral frames, TRAIN persons only (splits.json).
Same method as the squat (06_squat_calibration.py): per-frame features replayed through
OnlineAngleFilter (live) and smooth_angles (offline) at 30 fps from 16 sampled frames; rep values
from measured samples only; threshold = best balanced accuracy on train; 95% CI by resampling videos.
Only the LATERAL criteria are used (the app films the lunge from the side, decision 2).
Run:  python 10_lunge_calibration.py
Outputs: outputs/lunge_rep_features.csv, outputs/lunge_thresholds.csv/.json, outputs/lunge_auc_matrix.csv,
         outputs/lunge_calibration.png
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alex_utils import load_reps, rep_landmarks
from calibration import (PASS_PCT, best_threshold, bootstrap_pass_ci, evaluate_threshold, flagged_pct,
                         pass_threshold)
from config import OUTPUT_DIR
from features import knee_height, lunge_legs, trunk_lean
from rep_features import MIN_MEASURED, lunge_rep_values  # shared with the live engine
from signal_utils import check_angle, reference_lengths

DT = 0.15            # assumed time step between the 16 frames (as for the squat)
N_BOOT = 1000
KNEE = ("hip", "knee", "ankle")
HIP = ("shoulder", "hip", "knee")
BONE_TOL = 0.30
# criterion -> (xlsx column, feature, meaning); features chosen from the criterion's wording
CRITERIA = {
    "front_knee_90": ("Bend knees slowly 90° (0.5 point) L", "front_knee_min", "min front knee angle (deg)"),
    "back_knee_low": ("Back knee is just above the floor (0.5 point) L", "back_knee_min",
                      "min back-knee height above floor / shin"),
    "straight_back": ("Straight back (0.5 point) L", "trunk_max", "max trunk lean from vertical (deg), proxy"),
}
# mild cue with a conservative threshold: the end of the 95% CI that reduces false alerts
# (straight back: decision 21, as the squat; back knee: decision 24, AUC 0.67 < 0.7)
USE_CI_EDGE = {"straight_back", "back_knee_low"}
# Decision 34: front knee (separation >= 0.7) uses the specificity-first rule (calibration.pass_threshold)
PASS_RULE = {"front_knee_90"}
FEATURES = ["front_knee_min", "back_knee_min", "back_knee_angle_min", "trunk_max"]


def frame_series(frames, refs):
    """Per-frame raw values; front/back legs chosen per frame by knee height (features.lunge_legs)."""
    n = len(frames)
    s = {k: np.full(n, np.nan) for k in ("front_knee", "back_knee", "back_height", "trunk")}
    for i, f in enumerate(frames):
        if f is None:
            continue
        front, back = lunge_legs(f)
        a, _ = check_angle(f, front, KNEE, refs[front], "ankle", bone_tol=BONE_TOL)
        if a is not None:
            s["front_knee"][i] = a
        b, _ = check_angle(f, back, KNEE, refs[back], None, bone_tol=BONE_TOL)  # back ankle is not lowest
        if b is not None:
            s["back_knee"][i] = b
            s["back_height"][i] = knee_height(f, back, refs[back][1])
        h, _ = check_angle(f, front, HIP, refs[f"hip_{front}"], None, bone_tol=BONE_TOL)
        if h is not None:
            s["trunk"][i] = trunk_lean(f, front)
    return s


def compute(reps, frames_by_row, dt):
    rows = []
    for video, group in reps.groupby("Num Video Lateral"):
        vf = [f for r in group.index for f in frames_by_row[r]]
        # bone references per label; left and right legs have about the same length, so a label
        # swap between frames does not break the +-30% check
        refs = {s: reference_lengths(vf, s, KNEE) for s in ("l", "r")}
        refs.update({f"hip_{s}": reference_lengths(vf, s, HIP) for s in ("l", "r")})
        for r in group.index:
            row = {"row": r, "video": video, "idx": group.loc[r, "NumIdx"]}
            row.update({name: int(group.loc[r, col] > 0) for name, (col, _, _) in CRITERIA.items()})
            s = frame_series(frames_by_row[r], refs)
            row["n_measured"] = int(np.sum(~np.isnan(s["front_knee"])))
            if row["n_measured"] >= MIN_MEASURED:
                for version, vals in lunge_rep_values(s, dt).items():
                    row.update({f"{k}_{version}": v for k, v in vals.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_ci(df, feat, crit, rng):
    videos = df["video"].unique()
    by_video = {v: df[df["video"] == v] for v in videos}
    thr = []
    for _ in range(N_BOOT):
        d = pd.concat([by_video[v] for v in rng.choice(videos, len(videos))])
        thr.append(best_threshold(d[feat], d[crit] == 0)["threshold"])
    return np.nanpercentile(thr, [2.5, 97.5])


reps = load_reps("lunges")
train = reps[reps["part"] == "train"]
frames_by_row = {r: rep_landmarks("lunges", "lat", r) for r in train.index}
df = compute(train, frames_by_row, DT)
used = df[df["n_measured"] >= MIN_MEASURED].copy()
print(f"Train reps: {len(train)} from {train['Num Video Lateral'].nunique()} videos; "
      f"used (>= {MIN_MEASURED}/16 front-knee frames): {len(used)}")
df.to_csv(OUTPUT_DIR / "lunge_rep_features.csv", index=False)

rng = np.random.default_rng(42)
pass_rng = np.random.default_rng(34)   # decision 34 CIs; separate so the previous CIs stay reproducible
rows = []
for c, (_, feat, meaning) in CRITERIA.items():
    on = best_threshold(used[f"{feat}_online"], used[c] == 0)
    off = best_threshold(used[f"{feat}_offline"], used[c] == 0)
    lo, hi = bootstrap_ci(used, f"{feat}_online", c, rng)
    rec = {"criterion": c, "feature": feat, "meaning": meaning, **on, "best_threshold": on["threshold"],
           "threshold_offline": off["threshold"], "ci_low": lo, "ci_high": hi, "separation": max(on["auc"], 1 - on["auc"])}
    x, passed = used[f"{feat}_online"], used[c] == 1
    rec["rule"] = "balanced_accuracy"
    if c in USE_CI_EDGE:
        rec["threshold"] = hi if on["fail_if"] == "above" else lo
        rec.update(evaluate_threshold(x, used[c] == 0, rec["threshold"], on["fail_if"]))
        rec["rule"] = "conservative_ci_end"
    for col in ("threshold", "ci_low", "ci_high", "sensitivity", "specificity", "balanced_accuracy"):
        rec[f"{col}_previous"] = rec[col]
    rec["pass_flagged_previous_%"] = flagged_pct(x[passed], rec["threshold"], on["fail_if"])
    if c in PASS_RULE:     # decision 34: specificity first (mild cues keep decision 24)
        rec["threshold"] = pass_threshold(x, passed, on["fail_if"])
        rec["ci_low"], rec["ci_high"] = bootstrap_pass_ci(used, f"{feat}_online", c, on["fail_if"], pass_rng)
        rec.update(evaluate_threshold(x, used[c] == 0, rec["threshold"], on["fail_if"]))
        rec["rule"] = f"pass_p{PASS_PCT}"
    rec["pass_flagged_%"] = flagged_pct(x[passed], rec["threshold"], on["fail_if"])
    rows.append(rec)
thr = pd.DataFrame(rows).set_index("criterion")
thr.reset_index().to_csv(OUTPUT_DIR / "lunge_thresholds.csv", index=False)
print("\nThresholds (online; offline in brackets)")
for c, o in thr.iterrows():
    print(f"  {c:15s} {o.feature:15s} fail if {o.fail_if} {o.threshold:7.2f} [{o.threshold_offline:7.2f}] "
          f"(best {o.best_threshold:.2f}) CI [{o.ci_low:.2f}, {o.ci_high:.2f}] sep {o.separation:.2f} sens {o.sensitivity:.2f} "
          f"spec {o.specificity:.2f} bal {o.balanced_accuracy:.2f} fail/pass {o.n_fail}/{o.n_pass}")

print("\nDecision 34: rule, % of trainer-PASSED reps flagged and sensitivity, previous -> final")
for c, o in thr.iterrows():
    print(f"  {c:15s} {o.rule:20s} thr {o.threshold_previous:7.3f} -> {o.threshold:7.3f}  pass flagged "
          f"{o['pass_flagged_previous_%']:5.1f}% -> {o['pass_flagged_%']:5.1f}%  sens {o.sensitivity_previous:.2f} -> "
          f"{o.sensitivity:.2f}  CI [{o.ci_low:.3f}, {o.ci_high:.3f}]")

auc_matrix = pd.DataFrame({c: {f: best_threshold(used[f"{f}_online"], used[c] == 0)["auc"] for f in FEATURES}
                           for c in CRITERIA}).round(2)
auc_matrix.to_csv(OUTPUT_DIR / "lunge_auc_matrix.csv")
print("\nAUC matrix (online)")
print(auc_matrix.to_string())
diff = {f: (used[f"{f}_online"] - used[f"{f}_offline"]).describe()[["mean", "std"]].round(2).to_dict() for f in FEATURES}
print("\nOnline - offline per rep feature (mean, std)")
for f, d in diff.items():
    print(f"  {f:20s} {d['mean']:7.2f} {d['std']:6.2f}")

json.dump({"source": "ALEX-GYM-1 lunges lateral, train persons (splits.json)", "filter": "OnlineAngleFilter",
           "frame_step_s": DT, "n_reps": len(used),
           "criteria": {c: {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in o.to_dict().items()}
                        for c, o in thr.iterrows()},
           "online_minus_offline": diff},
          open(OUTPUT_DIR / "lunge_thresholds.json", "w"), indent=1, default=float)

PASS, FAIL, INK, MUTED = "#2a78d6", "#eb6834", "#2b2b2b", "#6b6b6b"
jit = np.random.default_rng(0)
fig, axes = plt.subplots(1, len(CRITERIA), figsize=(13, 4.3))
for ax, (c, o) in zip(axes, thr.iterrows()):
    for k, (colour, mask) in enumerate(((PASS, used[c] == 1), (FAIL, used[c] == 0))):
        y = used.loc[mask, f"{o.feature}_online"].dropna()
        ax.scatter(k + jit.uniform(-0.18, 0.18, len(y)), y, s=16, color=colour, alpha=0.75, edgecolors="white", linewidths=0.5)
        ax.hlines(y.median(), k - 0.3, k + 0.3, color=INK, linewidth=2)
    if not np.isnan(o.threshold):
        ax.axhspan(o.ci_low, o.ci_high, color=MUTED, alpha=0.12, linewidth=0)
        ax.axhline(o.threshold, color=INK, linestyle="--", linewidth=1)
        ax.text(0.5, o.threshold, f" {o.threshold:.2f} ", ha="center", va="center", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xticks([0, 1], [f"passed\n(n={o.n_pass})", f"failed\n(n={o.n_fail})"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_title(f"{c.replace('_', ' ')} (fail if {o.fail_if})\nseparation {o.separation:.2f}, "
                 f"bal. acc. {o.balanced_accuracy:.2f}", loc="left", fontsize=9.5)
    ax.set_ylabel(o.meaning, fontsize=8, color=MUTED)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle("Lunge calibration (straight back, back knee: conservative threshold = CI end), ALEX-GYM-1 train reps, live filter (bar = median, dashed = threshold, "
             "band = 95% bootstrap interval over videos)", fontsize=10.5, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "lunge_calibration.png", dpi=150)
print("\nSaved: outputs/lunge_rep_features.csv, lunge_thresholds.csv/.json, lunge_auc_matrix.csv, lunge_calibration.png")
