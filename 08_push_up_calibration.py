"""Step 8: push-up thresholds from Mendeley side videos, TRAIN subjects only (splits.json), videos
that pass the quality cut-off (02_video_quality.py). Labels are per VIDEO (good / bad), with no
error type, so thresholds come from the distribution of reps in GOOD videos and are only checked
on BAD videos (they should be flagged more often).
Errors (definitions from the literature, numbers from the data; REPORT_NOTES 2026-11-08):
  sagging            : hip below the shoulder-ankle line -> min hip_bend per rep  (fail if below)
  piking             : hip above the shoulder-ankle line -> max hip_bend per rep  (fail if above)
  not_deep_enough    : chest not low enough              -> min shoulder_height    (fail if above)
  incomplete_lockout : arms not straight at the top      -> max elbow angle at the top (fail if below);
                       checked at every top: counted reps AND incomplete tops (decision 17)
Per-frame values go through OnlineAngleFilter (live) and smooth_angles (offline); measured frames only.
Run:  python 08_push_up_calibration.py
Outputs: outputs/push_up_rep_features.csv, outputs/push_up_tops.csv, outputs/push_up_thresholds.csv/.json,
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
from push_up import analyse_video

PERCENTILE = 95   # a threshold lets through 95% of the values in good videos (~5% false alerts each)
N_BOOT = 1000
# error -> (rep feature, fail_if, literature definition)
ERRORS = {
    "sagging": ("hip_bend_min", "below", "hips drop below the shoulder-ankle line"),
    "piking": ("hip_bend_max", "above", "hips rise above the shoulder-ankle line"),
    "not_deep_enough": ("depth_min", "above", "chest not lowered enough (elbows short of ~90 deg)"),
    "incomplete_lockout": ("elbow_top", "below", "arms not fully extended at the top"),
}


def percentile_threshold(x, fail_if):
    return float(np.nanpercentile(x, PERCENTILE if fail_if == "above" else 100 - PERCENTILE))


def flagged(x, thr, fail_if):
    return x > thr if fail_if == "above" else x < thr


def bootstrap_ci(good, feat, fail_if, rng):
    videos = good["video"].unique()
    by_video = {v: good.loc[good.video == v, feat].to_numpy() for v in videos}
    thr = [percentile_threshold(np.concatenate([by_video[v] for v in rng.choice(videos, len(videos))]), fail_if)
           for _ in range(N_BOOT)]
    return np.nanpercentile(thr, [2.5, 97.5])


train_subjects = set(json.loads((PROJECT_DIR / "splits.json").read_text())["mendeley_subjects"]["train"])
quality = pd.read_csv(OUTPUT_DIR / "video_quality.csv")
quality["subject"] = quality["file"].str.extract(r"subject_(\d+)")[0]
videos = quality[(quality.exercise == "push_up") & quality.kept & quality.subject.isin(train_subjects)]
print(f"Train push-up videos used: {len(videos)} ({(videos.quality == 'good').sum()} good, "
      f"{(videos.quality == 'bad').sum()} bad)")

rep_rows, top_rows = [], []
for v in videos.itertuples():
    path = MENDELEY_DIR / "push_up" / v.quality / "side" / v.file
    res = {ver: analyse_video(path, ver) for ver in ("online", "offline")}
    for on, off in zip(res["online"]["reps"], res["offline"]["reps"]):
        row = {"video": v.file, "subject": v.subject, "quality": v.quality, **on}
        row.update({f"{k}_offline": off[k] for k in ("hip_bend_min", "hip_bend_max", "depth_min", "elbow_top")})
        rep_rows.append(row)
    # every top: the end of a counted rep, and every incomplete top
    for r in res["online"]["reps"]:
        top_rows.append({"video": v.file, "quality": v.quality, "kind": "counted_rep", "top_s": r["end_s"],
                         "elbow_top": r["elbow_top"], "elbow_top_frame": r["elbow_top_frame"]})
    for t in res["online"]["incomplete"]:
        top_rows.append({"video": v.file, "quality": v.quality, "kind": "incomplete_top", **t})
reps = pd.DataFrame(rep_rows)
tops = pd.DataFrame(top_rows)
reps.to_csv(OUTPUT_DIR / "push_up_rep_features.csv", index=False)
tops.to_csv(OUTPUT_DIR / "push_up_tops.csv", index=False)
good, bad = reps[reps.quality == "good"], reps[reps.quality == "bad"]
print(f"Reps: {len(good)} in good videos, {len(bad)} in bad videos; incomplete tops: "
      f"{(tops[tops.quality == 'good'].kind == 'incomplete_top').sum()} good, "
      f"{(tops[tops.quality == 'bad'].kind == 'incomplete_top').sum()} bad")

rng = np.random.default_rng(42)
table = []
for err, (feat, fail_if, meaning) in ERRORS.items():
    # lockout threshold from the tops of COUNTED reps in good videos; checked on all tops
    calib = good
    rec = {"error": err, "feature": feat, "fail_if": fail_if, "definition": meaning,
           "threshold_online": percentile_threshold(calib[feat], fail_if),
           "threshold_offline": percentile_threshold(calib[f"{feat}_offline"], fail_if)}
    rec["ci_low"], rec["ci_high"] = bootstrap_ci(calib, feat, fail_if, rng)
    g, b = good[feat].dropna(), bad[feat].dropna()
    rec["flagged_good_pct"] = round(100 * flagged(g, rec["threshold_online"], fail_if).mean(), 1)
    rec["flagged_bad_pct"] = round(100 * flagged(b, rec["threshold_online"], fail_if).mean(), 1)
    a = auc(b, g)
    rec["separation"] = max(a, 1 - a)
    rec["n_good"], rec["n_bad"] = len(g), len(b)
    table.append(rec)
thr = pd.DataFrame(table).set_index("error")
thr.reset_index().to_csv(OUTPUT_DIR / "push_up_thresholds.csv", index=False)
print("\nThresholds (online, offline in brackets) and check on bad videos (counted reps)")
for e, r in thr.iterrows():
    print(f"  {e:19s} {r.feature:13s} fail if {r.fail_if} {r.threshold_online:8.3f} [{r.threshold_offline:8.3f}] "
          f"CI [{r.ci_low:.3f}, {r.ci_high:.3f}]  flagged good {r.flagged_good_pct}% bad {r.flagged_bad_pct}%  "
          f"sep {r.separation:.2f}")

# incomplete tops: lockout alert if the elbow at that top is below the lockout threshold
lock = thr.loc["incomplete_lockout"]
inc = tops[tops.kind == "incomplete_top"].copy()
inc["alert"] = flagged(inc["elbow_top"], lock.threshold_online, "below")
inc["elbow_missing"] = inc["elbow_top"].isna()
print("\nIncomplete tops per video (lockout alert = elbow at the top below the threshold)")
print(inc.groupby(["quality", "video"]).agg(incomplete=("kind", "size"), alerts=("alert", "sum"),
                                            elbow_missing=("elbow_missing", "sum")).to_string())

# per video: share of reps flagged by each error (bad videos should be higher)
per_video = []
for (video, q), d in reps.groupby(["video", "quality"]):
    rec = {"video": video, "quality": q, "reps": len(d)}
    for e, r in thr.iterrows():
        x = d[r.feature].dropna()
        rec[f"{e}_%"] = round(100 * flagged(x, r.threshold_online, r.fail_if).mean(), 1) if len(x) else np.nan
    i = inc[inc.video == video]
    rec["incomplete_tops"], rec["lockout_alerts_on_incomplete"] = len(i), int(i["alert"].sum())
    rec["any_%"] = np.nanmax([rec[f"{e}_%"] for e in ERRORS])
    per_video.append(rec)
# videos where the counter found no rep still need a row (e.g. arms never straightened)
for video, i in inc.groupby("video"):
    if video not in reps.video.values:
        per_video.append({"video": video, "quality": i.quality.iloc[0], "reps": 0, "incomplete_tops": len(i),
                          "lockout_alerts_on_incomplete": int(i["alert"].sum()), "any_%": np.nan})
pv = pd.DataFrame(per_video).sort_values(["quality", "video"])
pv.to_csv(OUTPUT_DIR / "push_up_validation.csv", index=False)
print("\nPer video, % of counted reps flagged; incomplete tops and lockout alerts on them")
print(pv.to_string(index=False))
a_video = auc(pv.loc[pv.quality == "bad", "any_%"].dropna(), pv.loc[pv.quality == "good", "any_%"].dropna())
print(f"\nVideo level (videos with counted reps): AUC of 'max % reps flagged by one error' bad vs good = {a_video:.2f}")

json.dump({"source": "Mendeley push_up side, train subjects, quality >= cut-off", "filter": "OnlineAngleFilter",
           "rule": f"{PERCENTILE}th percentile of reps in good videos", "video_auc_any": a_video,
           "status": "NOT FINAL: waiting for Ayed's visual check of suspect good videos",
           "errors": {e: r.to_dict() for e, r in thr.iterrows()}},
          open(OUTPUT_DIR / "push_up_thresholds.json", "w"), indent=1, default=float)

# Figure: per error, counted reps of good vs bad videos (online), threshold + 95% CI band
PASS, FAIL, INK, MUTED = "#2a78d6", "#eb6834", "#2b2b2b", "#6b6b6b"
LABEL = {"hip_bend_min": "min hip bend per rep (deg, < 0 = sag)",
         "hip_bend_max": "max hip bend per rep (deg, > 0 = pike)",
         "depth_min": "min shoulder height / straight arm", "elbow_top": "max elbow angle at the top (deg)"}
jit = np.random.default_rng(0)
fig, axes = plt.subplots(1, len(ERRORS), figsize=(16, 4.3))
for ax, (e, r) in zip(axes, thr.iterrows()):
    for k, (colour, d) in enumerate(((PASS, good), (FAIL, bad))):
        y = d[r.feature].dropna()
        ax.scatter(k + jit.uniform(-0.2, 0.2, len(y)), y, s=10, color=colour, alpha=0.7, edgecolors="white", linewidths=0.4)
        ax.hlines(y.median(), k - 0.3, k + 0.3, color=INK, linewidth=2)
    ax.axhspan(r.ci_low, r.ci_high, color=MUTED, alpha=0.12, linewidth=0)
    ax.axhline(r.threshold_online, color=INK, linestyle="--", linewidth=1)
    ax.text(0.5, r.threshold_online, f" {r.threshold_online:.2f} ", ha="center", va="center", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xticks([0, 1], [f"good videos\n(n={r.n_good} reps)", f"bad videos\n(n={r.n_bad} reps)"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_title(f"{e.replace('_', ' ')} (fail if {r.fail_if})\nflagged: good {r.flagged_good_pct}%, "
                 f"bad {r.flagged_bad_pct}%", loc="left", fontsize=9.5)
    ax.set_ylabel(LABEL[r.feature], fontsize=8, color=MUTED)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle(f"Push-up calibration, Mendeley train videos, counted reps, live filter (threshold = {PERCENTILE}th "
             "percentile of reps in good videos, band = 95% bootstrap interval over videos). NOT FINAL.",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "push_up_calibration.png", dpi=150)
print("\nSaved: outputs/push_up_rep_features.csv, push_up_tops.csv, push_up_thresholds.csv/.json, "
      "push_up_validation.csv, push_up_calibration.png")
