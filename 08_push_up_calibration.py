"""Step 8: push-up thresholds from Mendeley side videos, TRAIN subjects only (splits.json), videos
that pass the quality cut-off (02_video_quality.py). Labels are per VIDEO (good / bad), with no
error type, so thresholds come from the distribution of reps in GOOD videos and are only checked
on BAD videos (they should be flagged more often).
Errors (definitions from the literature, numbers from the data; REPORT_NOTES 2026-11-08):
  sagging      : hip below the shoulder-ankle line  -> min hip_bend per rep  (fail if below)
  piking       : hip above the shoulder-ankle line  -> max hip_bend per rep  (fail if above)
  not deep     : chest not low enough               -> min shoulder_height per rep (fail if above)
Reps are cut by the repetition counter (rep_counter.py). Per-frame values go through
OnlineAngleFilter (live) and smooth_angles (offline); rep values use measured frames only.
Run:  python 08_push_up_calibration.py
Outputs: outputs/push_up_rep_features.csv, outputs/push_up_thresholds.csv/.json,
         outputs/push_up_validation.csv, outputs/push_up_calibration.png
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calibration import auc
from config import MENDELEY_DIR, OUTPUT_DIR, PROJECT_DIR
from exercise_config import EXERCISES
from features import hip_bend, shoulder_height, straight_arm_length
from pose_utils import best_side, load_landmarks
from rep_counter import count_reps, counter_signal
from signal_utils import check_angle, online_series, reference_lengths, smooth_angles

CFG = EXERCISES["push_up"]
BODY = ("shoulder", "hip", "ankle")
PERCENTILE = 95       # a threshold lets through 95% of the reps in good videos (~5% false alerts each)
PRE_S = 0.5           # the rep window starts this long before the signal goes below rep_down
MIN_MEASURED = 0.5    # a rep is used for the body-line errors only if >= 50% of its frames are measured
N_BOOT = 1000
# error -> (rep feature, fail_if, literature definition)
ERRORS = {
    "sagging": ("hip_bend_min", "below", "hips drop below the shoulder-ankle line"),
    "piking": ("hip_bend_max", "above", "hips rise above the shoulder-ankle line"),
    "not_deep_enough": ("depth_min", "above", "chest not lowered enough (elbows short of ~90 deg)"),
}


def frame_values(frames, side, body_ref, arm):
    """Raw per-frame hip_bend (body-line checks passed) and shoulder_height, NaN if not measured."""
    bend = np.full(len(frames), np.nan)
    depth = np.full(len(frames), np.nan)
    for i, f in enumerate(frames):
        if f is None:
            continue
        if check_angle(f, side, BODY, body_ref, None, bone_tol=CFG["bone_tol"])[0] is not None:
            b = hip_bend(f, side)
            bend[i] = np.nan if b is None else b
        h = shoulder_height(f, side, arm)
        depth[i] = np.nan if h is None else h
    return bend, depth


def rep_rows(path, quality, subject):
    fps, frames = load_landmarks(path)
    side = best_side(frames, CFG["joints"])
    body_ref = reference_lengths(frames, side, BODY)
    arm = straight_arm_length(frames, side)
    counter = count_reps(counter_signal(frames, fps, CFG), fps, CFG["rep_down"], CFG["rep_up"])
    bend, depth = frame_values(frames, side, body_ref, arm)
    versions = {"online": {"bend": online_series(bend, fps), "depth": online_series(depth, fps)},
                "offline": {"bend": smooth_angles(bend, fps, clip=None), "depth": smooth_angles(depth, fps, clip=None)}}
    rows = []
    for k, rep in enumerate(counter.reps):
        w = slice(max(0, rep.start - int(round(PRE_S * fps))), rep.end + 1)
        measured_bend = ~np.isnan(bend[w])
        row = {"video": path.name, "subject": subject, "quality": quality, "rep": k,
               "start_s": round(w.start / fps, 2), "end_s": round(rep.end / fps, 2),
               "bend_measured_%": round(100 * measured_bend.mean(), 1)}
        for name, v in versions.items():
            b = np.where(measured_bend, v["bend"][w], np.nan)          # measured frames only (decision 7)
            d = np.where(~np.isnan(depth[w]), v["depth"][w], np.nan)
            ok = measured_bend.mean() >= MIN_MEASURED
            row[f"hip_bend_min_{name}"] = np.nanmin(b) if ok else np.nan
            row[f"hip_bend_max_{name}"] = np.nanmax(b) if ok else np.nan
            row[f"depth_min_{name}"] = np.nanmin(d) if np.any(~np.isnan(d)) else np.nan
        rows.append(row)
    return rows


def percentile_threshold(x, fail_if):
    return float(np.nanpercentile(x, PERCENTILE if fail_if == "above" else 100 - PERCENTILE))


def bootstrap_ci(good, feat, fail_if, rng):
    videos = good["video"].unique()
    by_video = {v: good.loc[good.video == v, feat].to_numpy() for v in videos}
    thr = [percentile_threshold(np.concatenate([by_video[v] for v in rng.choice(videos, len(videos))]), fail_if)
           for _ in range(N_BOOT)]
    return np.nanpercentile(thr, [2.5, 97.5])


# videos: train subjects, quality cut-off passed (kept), duplicates already excluded by 02_video_quality.py
train_subjects = set(json.loads((PROJECT_DIR / "splits.json").read_text())["mendeley_subjects"]["train"])
quality = pd.read_csv(OUTPUT_DIR / "video_quality.csv")
quality["subject"] = quality["file"].str.extract(r"subject_(\d+)")[0]
videos = quality[(quality.exercise == "push_up") & quality.kept & quality.subject.isin(train_subjects)]
print(f"Train push-up videos used: {len(videos)} ({(videos.quality == 'good').sum()} good, "
      f"{(videos.quality == 'bad').sum()} bad)")

rows = []
for v in videos.itertuples():
    rows += rep_rows(MENDELEY_DIR / "push_up" / v.quality / "side" / v.file, v.quality, v.subject)
reps = pd.DataFrame(rows)
reps.to_csv(OUTPUT_DIR / "push_up_rep_features.csv", index=False)
good, bad = reps[reps.quality == "good"], reps[reps.quality == "bad"]
print(f"Reps: {len(good)} in good videos, {len(bad)} in bad videos; "
      f"with body line measured: {good.hip_bend_min_online.notna().sum()} good, {bad.hip_bend_min_online.notna().sum()} bad")

rng = np.random.default_rng(42)
table = []
for err, (feat, fail_if, meaning) in ERRORS.items():
    rec = {"error": err, "feature": feat, "fail_if": fail_if, "definition": meaning}
    for version in ("online", "offline"):
        col = f"{feat}_{version}"
        rec[f"threshold_{version}"] = percentile_threshold(good[col], fail_if)
    col = f"{feat}_online"
    rec["ci_low"], rec["ci_high"] = bootstrap_ci(good, col, fail_if, rng)
    g, b = good[col].dropna(), bad[col].dropna()
    flag = (lambda x: x > rec["threshold_online"]) if fail_if == "above" else (lambda x: x < rec["threshold_online"])
    rec["flagged_good_pct"] = round(100 * flag(g).mean(), 1)
    rec["flagged_bad_pct"] = round(100 * flag(b).mean(), 1)
    a = auc(b, g)  # bad reps vs good reps
    rec["separation"] = max(a, 1 - a)
    rec["bad_direction_ok"] = (a > 0.5) == (fail_if == "above")
    rec["n_good"], rec["n_bad"] = len(g), len(b)
    table.append(rec)
thr = pd.DataFrame(table)
thr.to_csv(OUTPUT_DIR / "push_up_thresholds.csv", index=False)
print("\nThresholds (online, offline in brackets) and check on bad videos")
for r in thr.itertuples():
    print(f"  {r.error:16s} {r.feature:13s} fail if {r.fail_if} {r.threshold_online:7.3f} [{r.threshold_offline:7.3f}] "
          f"CI [{r.ci_low:.3f}, {r.ci_high:.3f}]  flagged good {r.flagged_good_pct}% "
          f"bad {r.flagged_bad_pct}%  sep {r.separation:.2f} dir_ok {r.bad_direction_ok}")

# per-video check: share of reps flagged by each error (bad videos should be higher)
per_video = []
for (video, q), d in reps.groupby(["video", "quality"]):
    rec = {"video": video, "quality": q, "reps": len(d)}
    for r in thr.itertuples():
        x = d[f"{r.feature}_online"].dropna()
        hit = x > r.threshold_online if r.fail_if == "above" else x < r.threshold_online
        rec[f"{r.error}_%"] = round(100 * hit.mean(), 1) if len(x) else np.nan
    rec["any_%"] = np.nanmax([rec[f"{e}_%"] for e in ERRORS])
    per_video.append(rec)
pv = pd.DataFrame(per_video).sort_values(["quality", "video"])
pv.to_csv(OUTPUT_DIR / "push_up_validation.csv", index=False)
print("\nPer video, % of reps flagged")
print(pv.to_string(index=False))
a_video = auc(pv.loc[pv.quality == "bad", "any_%"].dropna(), pv.loc[pv.quality == "good", "any_%"].dropna())
print(f"\nVideo level: AUC of 'max % reps flagged by one error' bad vs good = {a_video:.2f}")

json.dump({"source": "Mendeley push_up side, train subjects, quality >= cut-off", "filter": "OnlineAngleFilter",
           "rule": f"{PERCENTILE}th percentile of reps in good videos", "video_auc_any": a_video,
           "errors": {r["error"]: {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in r.items()
                                   if k != "error"} for r in table}},
          open(OUTPUT_DIR / "push_up_thresholds.json", "w"), indent=1, default=float)

# Figure: per error, reps of good vs bad videos (online), threshold + 95% CI band
PASS, FAIL, INK, MUTED = "#2a78d6", "#eb6834", "#2b2b2b", "#6b6b6b"
LABEL = {"hip_bend_min": "min hip bend per rep (deg, < 0 = sag)", "hip_bend_max": "max hip bend per rep (deg, > 0 = pike)",
         "depth_min": "min shoulder height / straight arm"}
jit = np.random.default_rng(0)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
for ax, r in zip(axes, thr.itertuples()):
    for k, (label, colour, d) in enumerate((("good videos", PASS, good), ("bad videos", FAIL, bad))):
        y = d[f"{r.feature}_online"].dropna()
        ax.scatter(k + jit.uniform(-0.2, 0.2, len(y)), y, s=10, color=colour, alpha=0.7, edgecolors="white", linewidths=0.4)
        ax.hlines(y.median(), k - 0.3, k + 0.3, color=INK, linewidth=2)
    ax.axhspan(r.ci_low, r.ci_high, color=MUTED, alpha=0.12, linewidth=0)
    ax.axhline(r.threshold_online, color=INK, linestyle="--", linewidth=1)
    ax.text(0.5, r.threshold_online, f" {r.threshold_online:.2f} ", ha="center", va="center", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xticks([0, 1], [f"good videos\n(n={r.n_good} reps)", f"bad videos\n(n={r.n_bad} reps)"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_title(f"{r.error.replace('_', ' ')} (fail if {r.fail_if})\nflagged: good {r.flagged_good_pct}%, bad {r.flagged_bad_pct}%",
                 loc="left", fontsize=9.5)
    ax.set_ylabel(LABEL[r.feature], fontsize=8, color=MUTED)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle(f"Push-up calibration, Mendeley train videos, live filter (threshold = {PERCENTILE}th percentile of "
             "reps in good videos, band = 95% bootstrap interval over videos)", fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "push_up_calibration.png", dpi=150)
print("\nSaved: outputs/push_up_rep_features.csv, push_up_thresholds.csv/.json, push_up_validation.csv, "
      "push_up_calibration.png")
