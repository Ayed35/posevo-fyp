"""Step 6: squat thresholds from ALEX-GYM-1 lateral frames, TRAIN persons only (splits.json).
Per rep: per-frame features (knee angle, hip angle, hip depth, hip back, trunk lean, heel lift),
each replayed through OnlineAngleFilter (live) and smooth_angles (offline) at 30 fps; rep features
are taken at measured samples only. For every trainer criterion the a-priori feature is
thresholded to best separate failed from passed reps (balanced accuracy); final thresholds use the
ONLINE version (CLAUDE.md decision 6).
Run:  python 06_squat_calibration.py
Outputs: outputs/squat_rep_features.csv, outputs/squat_thresholds.csv, outputs/squat_thresholds.json,
         outputs/squat_auc_matrix.csv, outputs/squat_dt_sensitivity.csv, outputs/squat_calibration.png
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
from exercise_config import EXERCISES
from features import facing, heel_lift, hip_back, hip_depth, thigh_angle, trunk_lean
from pose_utils import best_side
from rep_features import MIN_MEASURED, squat_rep_features
from signal_utils import check_angle, reference_lengths

# The 16 frames of a rep are samples with no stated time step. DT = 0.15 s makes 16 frames
# 2.4 s, about one squat; DT_SENSITIVITY checks how much the live-filter thresholds depend on it.
DT = 0.15
DT_SENSITIVITY = (0.10, 0.15, 0.25)
# MIN_MEASURED (rep_features.py): a rep is used only if >= 8 of its 16 frames have a valid knee angle.
# Rep features: rep_features.squat_rep_features, shared with the live engine (same code).
KNEE = ("hip", "knee", "ankle")
HIP = ("shoulder", "hip", "knee")
CFG = EXERCISES["squat"]

# criterion -> (xlsx column, feature, what the feature measures). Features were first chosen from
# the biomechanics of each criterion; after the first run Ayed chose (CLAUDE.md decision 14):
# knee_min for hips_below_knees (separation 0.96 vs 0.87 for depth_max), heel_range kept for
# feet_flat, and "lower back neutral" kept as the mild cue "forward_trunk_lean".
CRITERIA = {
    "hips_below_knees": ("Hips are lower than knees level (1 point) L", "knee_min",
                         "min knee angle (deg)"),
    "hips_backwards": ("Hips backwards (1) L", "back_at_bottom",
                       "hip behind ankle / thigh, at the deepest frame"),
    "forward_trunk_lean": ("Lower back neural (1) L", "trunk_max",
                           "max trunk lean from vertical (deg), proxy: no spine landmarks"),
    "feet_flat": ("Whole Feet Flat On the Floor (1) L", "heel_range",
                  "heel lift range within the rep (deg)"),
    "hips_knees_together": ("Bend Hips and Knees Simultaniously (1) L", "sync_max",
                            "max |knee progress - hip progress| on the way down"),
}
N_BOOT = 1000  # bootstrap resamples of videos for the threshold confidence interval
# strongest other feature per criterion in the AUC matrix (train), reported as an alternative
ALTERNATIVES = {"hips_below_knees": "depth_max", "feet_flat": "back_at_bottom"}
# criteria whose live threshold is moved to the upper end of the 95% CI to reduce false alerts
# (weak proxy, decision 14)
USE_CI_EDGE = {"forward_trunk_lean"}
# Decision 34: checks with separation >= 0.7 use the specificity-first rule (calibration.pass_threshold)
PASS_RULE = {"hips_below_knees", "hips_backwards", "feet_flat", "hips_knees_together"}
MILD_MAX_FALSE = 20   # % of passed reps; a conservative mild cue above this also gets the pass rule
FEATURES = ["knee_min", "hip_min", "depth_max", "back_at_bottom", "trunk_max", "heel_range", "sync_max", "thigh_min"]


def frame_series(frames, side, knee_ref, hip_ref, face):
    """Per-frame raw features for one rep (NaN where the frame fails the checks)."""
    n = len(frames)
    s = {k: np.full(n, np.nan) for k in ("knee", "hip", "depth", "back", "trunk", "heel", "thigh")}
    for i, f in enumerate(frames):
        knee, _ = check_angle(f, side, KNEE, knee_ref, CFG["lowest"], bone_tol=CFG["bone_tol"])
        if knee is None:
            continue
        s["knee"][i] = knee
        s["depth"][i] = hip_depth(f, side, knee_ref[0])
        s["thigh"][i] = thigh_angle(f, side)   # decision 35 (measured frames only: knee check passed)
        if face is not None:
            s["back"][i] = hip_back(f, side, knee_ref[0], face)
        heel = heel_lift(f, side)
        s["heel"][i] = np.nan if heel is None else heel
        hip, _ = check_angle(f, side, HIP, hip_ref, None, bone_tol=CFG["bone_tol"])
        if hip is not None:
            s["hip"][i] = hip
            s["trunk"][i] = trunk_lean(f, side)
    return s


def compute(reps, frames_by_row, dt):
    rows = []
    for video, group in reps.groupby("Num Video Lateral"):
        video_frames = [f for r in group.index for f in frames_by_row[r]]
        side = best_side(video_frames, KNEE)
        knee_ref = reference_lengths(video_frames, side, KNEE)
        hip_ref = reference_lengths(video_frames, side, HIP)
        face = facing(video_frames, side)
        for r in group.index:
            s = frame_series(frames_by_row[r], side, knee_ref, hip_ref, face)
            n_measured = int(np.sum(~np.isnan(s["knee"])))
            row = {"row": r, "video": video, "idx": group.loc[r, "NumIdx"], "side": side,
                   "n_measured": n_measured}
            row.update({name: int(group.loc[r, col]) for name, (col, _, _) in CRITERIA.items()})
            if n_measured >= MIN_MEASURED:
                for version, feats in squat_rep_features(s, dt).items():
                    row.update({f"{k}_{version}": v for k, v in feats.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def thresholds(df, version):
    rows = []
    for name, (_, feat, meaning) in CRITERIA.items():
        res = best_threshold(df[f"{feat}_{version}"], df[name] == 0)
        rows.append({"criterion": name, "feature": feat, "meaning": meaning, "version": version, **res})
    return pd.DataFrame(rows)


def bootstrap_ci(df, feat, criterion, rng, n=N_BOOT):
    """95% interval of the threshold when whole videos (not single reps) are resampled, because the
    5 reps of one video are not independent."""
    videos = df["video"].unique()
    by_video = {v: df[df["video"] == v] for v in videos}
    thr = []
    for _ in range(n):
        d = pd.concat([by_video[v] for v in rng.choice(videos, len(videos))])
        thr.append(best_threshold(d[feat], d[criterion] == 0)["threshold"])
    return np.nanpercentile(thr, [2.5, 97.5])


reps = load_reps("squat")
train = reps[reps["part"] == "train"]
frames_by_row = {r: rep_landmarks("squat", "lat", r) for r in train.index}
print(f"Train reps: {len(train)} from {train['Num Video Lateral'].nunique()} videos")

df = compute(train, frames_by_row, DT)
used = df[df["n_measured"] >= MIN_MEASURED].copy()
print(f"Reps with >= {MIN_MEASURED}/16 measured knee frames: {len(used)}/{len(df)}")
df.to_csv(OUTPUT_DIR / "squat_rep_features.csv", index=False)

table = pd.concat([thresholds(used, "online"), thresholds(used, "offline")])
table.to_csv(OUTPUT_DIR / "squat_thresholds.csv", index=False)
online = table[table.version == "online"].set_index("criterion")
offline = table[table.version == "offline"].set_index("criterion")
boot_rng = np.random.default_rng(42)
for c, (_, feat, _) in CRITERIA.items():
    online.loc[c, ["ci_low", "ci_high"]] = bootstrap_ci(used, f"{feat}_online", c, boot_rng)
online["separation"] = np.maximum(online["auc"], 1 - online["auc"])
online["best_threshold"] = online["threshold"]
for c in USE_CI_EDGE:
    o = online.loc[c]
    edge = o.ci_high if o.fail_if == "above" else o.ci_low
    online.loc[c, "threshold"] = edge
    for k, v in evaluate_threshold(used[f"{o.feature}_online"], used[c] == 0, edge, o.fail_if).items():
        online.loc[c, k] = v
# Decision 34 (specificity first): the threshold lets through PASS_PCT % of the trainer-PASSED train reps,
# for every check with separation >= 0.7 (decision 24 still gives the AUC < 0.7 checks their conservative
# CI end + advice). A conservative mild cue also gets this rule if it flags more than MILD_MAX_FALSE % of
# passed reps. The previous threshold and CI are kept as *_previous for the comparison in the report.
online["rule"] = ["conservative_ci_end" if c in USE_CI_EDGE else "balanced_accuracy" for c in online.index]
for col in ("threshold", "ci_low", "ci_high", "sensitivity", "specificity", "balanced_accuracy"):
    online[f"{col}_previous"] = online[col]
pass_rng = np.random.default_rng(34)       # separate generator: the previous CIs stay reproducible
for c, (_, feat, _) in CRITERIA.items():
    o = online.loc[c]
    x, passed = used[f"{feat}_online"], used[c] == 1
    online.loc[c, "pass_flagged_previous_%"] = flagged_pct(x[passed], o.threshold, o.fail_if)
    if c in PASS_RULE or (c in USE_CI_EDGE and online.loc[c, "pass_flagged_previous_%"] > MILD_MAX_FALSE):
        thr = pass_threshold(x, passed, o.fail_if)
        online.loc[c, ["ci_low", "ci_high"]] = bootstrap_pass_ci(used, f"{feat}_online", c, o.fail_if, pass_rng)
        online.loc[c, "threshold"] = thr
        online.loc[c, "rule"] = f"pass_p{PASS_PCT}"
        for k, v in evaluate_threshold(x, used[c] == 0, thr, o.fail_if).items():
            online.loc[c, k] = v
    online.loc[c, "pass_flagged_%"] = flagged_pct(x[passed], online.loc[c, "threshold"], o.fail_if)
print(f"\nDecision 34: rule per check, % of trainer-PASSED reps flagged and sensitivity, previous -> final")
for c in CRITERIA:
    o = online.loc[c]
    print(f"  {c:20s} {o.rule:20s} thr {o.threshold_previous:7.3f} -> {o.threshold:7.3f}  "
          f"pass flagged {o['pass_flagged_previous_%']:5.1f}% -> {o['pass_flagged_%']:5.1f}%  "
          f"sens {o.sensitivity_previous:.2f} -> {o.sensitivity:.2f}  CI [{o.ci_low:.3f}, {o.ci_high:.3f}]")
print("\nThresholds (online = live filter; offline best threshold in brackets)")
for c in CRITERIA:
    o, f = online.loc[c], offline.loc[c]
    print(f"  {c:20s} {o.feature:15s} fail if {o.fail_if} {o.threshold:7.2f} [{f.threshold:7.2f}]  "
          f"(best {o.best_threshold:.2f}) CI [{o.ci_low:.2f}, {o.ci_high:.2f}]  sep {o.separation:.2f}  sens {o.sensitivity:.2f} "
          f"spec {o.specificity:.2f}  bal {o.balanced_accuracy:.2f}  fail/pass {o.n_fail}/{o.n_pass}")
online.reset_index().to_csv(OUTPUT_DIR / "squat_thresholds_final.csv", index=False)

alt_rows = []
for c, feat in ALTERNATIVES.items():
    r = best_threshold(used[f"{feat}_online"], used[c] == 0)
    lo, hi = bootstrap_ci(used, f"{feat}_online", c, boot_rng)
    alt_rows.append({"criterion": c, "feature": feat, **r, "ci_low": lo, "ci_high": hi})
    print(f"  alternative {c}: {feat} fail if {r['fail_if']} {r['threshold']:.2f} CI [{lo:.2f}, {hi:.2f}] "
          f"sep {max(r['auc'], 1 - r['auc']):.2f} sens {r['sensitivity']:.2f} spec {r['specificity']:.2f} "
          f"bal {r['balanced_accuracy']:.2f}")
pd.DataFrame(alt_rows).to_csv(OUTPUT_DIR / "squat_thresholds_alternatives.csv", index=False)

# AUC of every feature for every criterion (online), to show whether the a-priori choice is sensible
auc_matrix = pd.DataFrame({c: {f: best_threshold(used[f"{f}_online"], used[c] == 0)["auc"] for f in FEATURES}
                           for c in CRITERIA}).round(2)
auc_matrix.to_csv(OUTPUT_DIR / "squat_auc_matrix.csv")
print("\nAUC matrix (online; 0.5 = no separation, far from 0.5 either way = separates)")
print(auc_matrix.to_string())

# sensitivity of the online thresholds to the assumed time step between frames
sens_rows = []
for dt in DT_SENSITIVITY:
    d = compute(train, frames_by_row, dt)
    d = d[d["n_measured"] >= MIN_MEASURED]
    t = thresholds(d, "online")
    sens_rows += [{"dt": dt, "criterion": r.criterion, "threshold": r.threshold, "auc": r.auc,
                   "knee_min_median": d["knee_min_online"].median()} for r in t.itertuples()]
sens = pd.DataFrame(sens_rows)
sens.to_csv(OUTPUT_DIR / "squat_dt_sensitivity.csv", index=False)
print("\nOnline threshold vs assumed frame step")
print(sens.pivot(index="criterion", columns="dt", values="threshold").round(2).to_string())

# offline vs online on the rep features
diff = {f: (used[f"{f}_online"] - used[f"{f}_offline"]).describe()[["mean", "std"]].round(2).to_dict()
        for f in FEATURES}
print("\nOnline - offline per rep feature (mean, std)")
for f, d in diff.items():
    print(f"  {f:15s} {d['mean']:7.2f} {d['std']:6.2f}")

json.dump({"source": "ALEX-GYM-1 lateral, train persons (splits.json)", "filter": "OnlineAngleFilter",
           "frame_step_s": DT, "min_measured_frames": MIN_MEASURED, "n_reps": len(used),
           "criteria": {c: {k: (None if isinstance(v, float) and np.isnan(v) else v)
                            for k, v in online.loc[c].drop("version").to_dict().items()}
                        for c in CRITERIA},
           "alternatives": alt_rows,
           "online_minus_offline": diff},
          open(OUTPUT_DIR / "squat_thresholds.json", "w"), indent=1, default=float)

# Figure: one panel per criterion, primary feature (online), passed vs failed reps + threshold
PASS, FAIL, INK, MUTED = "#2a78d6", "#eb6834", "#2b2b2b", "#6b6b6b"
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, len(CRITERIA), figsize=(15, 4.2))
for ax, (c, (_, feat, meaning)) in zip(axes, CRITERIA.items()):
    o = online.loc[c]
    for k, (label, colour, mask) in enumerate((("passed", PASS, used[c] == 1), ("failed", FAIL, used[c] == 0))):
        y = used.loc[mask, f"{feat}_online"].dropna()
        ax.scatter(k + rng.uniform(-0.18, 0.18, len(y)), y, s=14, color=colour, alpha=0.75,
                   edgecolors="white", linewidths=0.5)
        ax.hlines(y.median(), k - 0.3, k + 0.3, color=INK, linewidth=2)
    if not np.isnan(o.threshold):
        ax.axhspan(o.ci_low, o.ci_high, color=MUTED, alpha=0.12, linewidth=0)
        ax.axhline(o.threshold, color=INK, linestyle="--", linewidth=1)
        ax.text(0.5, o.threshold, f" {o.threshold:.2f} ", va="center", ha="center", fontsize=8, color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xticks([0, 1], [f"passed\n(n={o.n_pass})", f"failed\n(n={o.n_fail})"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_title(f"{c.replace('_', ' ')} (fail if {o.fail_if})\n"
                 f"separation {o.separation:.2f}, bal. acc. {o.balanced_accuracy:.2f}",
                 loc="left", fontsize=9.5, color=INK)
    ax.set_ylabel(meaning, fontsize=8, color=MUTED)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle("Squat calibration, ALEX-GYM-1 train reps, live filter "
             "(bar = median, dashed = threshold, band = 95% bootstrap interval over videos)",
             fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "squat_calibration.png", dpi=150)
print("\nSaved: outputs/squat_rep_features.csv, squat_thresholds.csv/.json, squat_auc_matrix.csv,",
      "squat_thresholds_final.csv, squat_thresholds_alternatives.csv, squat_dt_sensitivity.csv, squat_calibration.png")
