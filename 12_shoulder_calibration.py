"""Step 12: shoulder press thresholds from Mendeley FRONT videos, TRAIN subjects only (splits.json),
videos that pass the quality cut-off. Labels are per video (good / bad, no error type), so as for the
push-up: threshold = 95th / 5th percentile of the reps in GOOD videos, checked on BAD videos.
Label audit (decision 23): 022 good is left out of the GOOD calibration set (real incomplete lockout).
Weak checks (decision 24): depth and asymmetry use the conservative end of their 95% CI (fewer false
alerts) and are mild cues ("advice"), because of the visual evidence (021 good: depth threshold too
strict; 001 good: asymmetry flags from a tracking error under the face blur).
Errors (both arms by image x, shoulder_press.py):
  incomplete_lockout : arms not straight overhead -> straightest elbow angle in the rep, worse arm (fail if below)
  not_low_enough     : dumbbells not lowered      -> lowest elbow angle around the rep, worse arm (fail if above)
  asymmetry          : one arm higher than the other -> max |left - right wrist height| / arm (fail if above),
                       only on frames where both arms are valid (decision 12)
Run:  python 12_shoulder_calibration.py
Outputs: outputs/shoulder_rep_features.csv, outputs/shoulder_thresholds.csv/.json, outputs/shoulder_validation.csv,
         outputs/shoulder_calibration.png
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calibration import auc
from config import MENDELEY_DIR, OUTPUT_DIR, PROJECT_DIR
from shoulder_press import analyse_video

PERCENTILE = 95
N_BOOT = 1000
ERRORS = {
    "incomplete_lockout": ("lockout_worse_arm", "below", "arms not fully straight overhead"),
    "not_low_enough": ("depth_worse_arm", "above", "dumbbells not lowered to about shoulder level"),
    "asymmetry": ("asymmetry_max", "above", "one arm higher than the other"),
}
# Label audit (Ayed, 2026-11-08, outputs/shoulder_suspect_good_*.png): left out of the GOOD
# calibration set only (not removed from the dataset; still listed in the video-level table)
LABEL_AUDIT_EXCLUDE = {"subject_022_shoulder_good_front.mp4": "real incomplete lockout, elbows 128-132 deg at the top"}
# conservative threshold = end of the 95% CI that reduces false alerts (decision 24)
USE_CI_EDGE = {"not_low_enough", "asymmetry"}
LABEL = {"lockout_worse_arm": "straightest elbow angle in the rep, worse arm (deg)",
         "depth_worse_arm": "lowest elbow angle, worse arm (deg)",
         "asymmetry_max": "max |left - right wrist height| / arm"}


def percentile_threshold(x, fail_if):
    return float(np.nanpercentile(x, PERCENTILE if fail_if == "above" else 100 - PERCENTILE))


def flagged(x, thr, fail_if):
    return x > thr if fail_if == "above" else x < thr


train_subjects = set(json.loads((PROJECT_DIR / "splits.json").read_text())["mendeley_subjects"]["train"])
quality = pd.read_csv(OUTPUT_DIR / "video_quality.csv")
quality["subject"] = quality["file"].str.extract(r"subject_(\d+)")[0]
videos = quality[(quality.exercise == "shoulder") & quality.kept & quality.subject.isin(train_subjects)]
print(f"Train shoulder videos: {len(videos)} ({(videos.quality == 'good').sum()} good, {(videos.quality == 'bad').sum()} bad)")

rows = []
for v in videos.itertuples():
    path = MENDELEY_DIR / "shoulder" / v.quality / "front" / v.file
    on, off = analyse_video(path, "online"), analyse_video(path, "offline")
    for r_on, r_off in zip(on["reps"], off["reps"]):
        rows.append({"video": v.file, "quality": v.quality, "incomplete_tops": len(on["incomplete"]),
                     "incomplete_bottoms": len(on["shallow"]), **r_on,
                     **{f"{k}_offline": r_off[k] for k in ("lockout_worse_arm", "depth_worse_arm", "asymmetry_max")}})
    if not on["reps"]:
        rows.append({"video": v.file, "quality": v.quality, "incomplete_tops": len(on["incomplete"]),
                     "incomplete_bottoms": len(on["shallow"]), "rep": None})
reps = pd.DataFrame(rows)
reps.to_csv(OUTPUT_DIR / "shoulder_rep_features.csv", index=False)
counted = reps.dropna(subset=["rep"])
good_all, bad = counted[counted.quality == "good"], counted[counted.quality == "bad"]
good = good_all[~good_all.video.isin(LABEL_AUDIT_EXCLUDE)]   # calibration set after the label audit
print(f"Label audit: {len(good_all) - len(good)} reps of {len(LABEL_AUDIT_EXCLUDE)} good video(s) left out "
      f"of the good calibration set")
per_video_counts = reps.groupby("video")["rep"].count()
print(f"Reps: {len(good)} good, {len(bad)} bad; reps per video median {per_video_counts.median():.0f} "
      f"(min {per_video_counts.min()}, max {per_video_counts.max()}); "
      f"both arms valid median {counted['both_arms_%'].median():.0f}% of rep frames")

rng = np.random.default_rng(42)
table = []
for err, (feat, fail_if, meaning) in ERRORS.items():
    rec = {"error": err, "feature": feat, "fail_if": fail_if, "definition": meaning,
           "threshold_online": percentile_threshold(good[feat], fail_if),
           "threshold_offline": percentile_threshold(good[f"{feat}_offline"], fail_if)}
    vids = good["video"].unique()
    by_video = {v: good.loc[good.video == v, feat].to_numpy() for v in vids}
    boot = [percentile_threshold(np.concatenate([by_video[v] for v in rng.choice(vids, len(vids))]), fail_if)
            for _ in range(N_BOOT)]
    rec["ci_low"], rec["ci_high"] = np.nanpercentile(boot, [2.5, 97.5])
    rec["percentile_threshold"] = rec["threshold_online"]
    rec["conservative"] = err in USE_CI_EDGE
    if rec["conservative"]:
        rec["threshold_online"] = rec["ci_high"] if fail_if == "above" else rec["ci_low"]
    g, b = good[feat].dropna(), bad[feat].dropna()
    rec["flagged_good_pct"] = round(100 * flagged(g, rec["threshold_online"], fail_if).mean(), 1)
    rec["flagged_bad_pct"] = round(100 * flagged(b, rec["threshold_online"], fail_if).mean(), 1)
    a = auc(b, g)
    rec["separation"], rec["n_good"], rec["n_bad"] = max(a, 1 - a), len(g), len(b)
    table.append(rec)
thr = pd.DataFrame(table).set_index("error")
thr.reset_index().to_csv(OUTPUT_DIR / "shoulder_thresholds.csv", index=False)
print("\nThresholds (online, offline in brackets) and check on bad videos")
for e, r in thr.iterrows():
    print(f"  {e:19s} {r.feature:18s} fail if {r.fail_if} {r.threshold_online:7.2f} [{r.threshold_offline:7.2f}] "
          f"CI [{r.ci_low:.2f}, {r.ci_high:.2f}] flagged good {r.flagged_good_pct}% bad {r.flagged_bad_pct}% "
          f"sep {r.separation:.2f}")

# video level (as for the push-up): each bad video usually has ONE kind of error, so look at the
# share of its reps flagged by each error, plus the incomplete_bottom events ("Press all the way up"
# for presses that are never finished and therefore not counted, e.g. 003 bad)
per_video = []
for (video, q), d in reps.groupby(["video", "quality"]):
    c = d.dropna(subset=["rep"])
    rec = {"video": video, "quality": q, "reps": len(c), "incomplete_bottoms": int(d["incomplete_bottoms"].iloc[0]),
           "label_audit": LABEL_AUDIT_EXCLUDE.get(video, "")}
    for e, r in thr.iterrows():
        x = c[r.feature].dropna()
        rec[f"{e}_%"] = round(100 * flagged(x, r.threshold_online, r.fail_if).mean(), 1) if len(x) else np.nan
    pct = {e: rec[f"{e}_%"] for e in ERRORS if not np.isnan(rec[f"{e}_%"])}
    rec["any_%"] = max(pct.values()) if pct else np.nan
    rec["dominant_error"] = max(pct, key=pct.get) if pct and max(pct.values()) > 0 else ""
    if rec["reps"] == 0 and rec["incomplete_bottoms"] > 0:
        rec["dominant_error"], rec["any_%"] = "incomplete_lockout (not counted)", 100.0
    per_video.append(rec)
pv = pd.DataFrame(per_video).sort_values(["quality", "any_%"], ascending=[True, False])
pv.to_csv(OUTPUT_DIR / "shoulder_validation.csv", index=False)
print("\nPer video, % of reps flagged by each error (sorted)")
print(pv.to_string(index=False))
print("\nVideos with one error in >= X% of their reps (incomplete presses that were not counted count as 100%)")
for x in (100, 80, 50):
    print(f"  >= {x}%: " + ", ".join(f"{q} {int((pv[pv.quality == q]['any_%'] >= x).sum())}/{(pv.quality == q).sum()}"
                                     for q in ("bad", "good")))
pv_good = pv[(pv.quality == "good") & (pv.label_audit == "")]
a_video = auc(pv.loc[pv.quality == "bad", "any_%"].dropna(), pv_good["any_%"].dropna())
print(f"\nVideo level (audited good): AUC of 'max % reps flagged by one error' bad vs good = {a_video:.2f}")

json.dump({"source": "Mendeley shoulder front, train subjects, quality >= cut-off", "filter": "OnlineAngleFilter",
           "rule": f"{PERCENTILE}th percentile of reps in audited good videos; depth and asymmetry: conservative "
                   "end of the 95% CI (decision 24)", "video_auc_any": a_video,
           "label_audit_excluded_from_good": LABEL_AUDIT_EXCLUDE,
           "status": "FINAL (decisions 23, 24; train only, test untouched until Sprint 5)",
           "errors": {e: r.to_dict() for e, r in thr.iterrows()}},
          open(OUTPUT_DIR / "shoulder_thresholds.json", "w"), indent=1, default=float)

PASS, FAIL, INK, MUTED = "#2a78d6", "#eb6834", "#2b2b2b", "#6b6b6b"
jit = np.random.default_rng(0)
fig, axes = plt.subplots(1, len(ERRORS), figsize=(13.5, 4.3))
for ax, (e, r) in zip(axes, thr.iterrows()):
    for k, (colour, d) in enumerate(((PASS, good), (FAIL, bad))):
        y = d[r.feature].dropna()
        ax.scatter(k + jit.uniform(-0.2, 0.2, len(y)), y, s=10, color=colour, alpha=0.7, edgecolors="white", linewidths=0.4)
        ax.hlines(y.median(), k - 0.3, k + 0.3, color=INK, linewidth=2)
    ax.axhspan(r.ci_low, r.ci_high, color=MUTED, alpha=0.12, linewidth=0)
    ax.axhline(r.threshold_online, color=INK, linestyle="--", linewidth=1)
    ax.text(0.5, r.threshold_online, f" {r.threshold_online:.2f} ", ha="center", va="center", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xticks([0, 1], [f"good videos, audited\n(n={r.n_good} reps)", f"bad videos\n(n={r.n_bad} reps)"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_title(f"{e.replace('_', ' ')} (fail if {r.fail_if}{', conservative' if r.conservative else ''})\nflagged: good {r.flagged_good_pct}%, "
                 f"bad {r.flagged_bad_pct}%", loc="left", fontsize=9.5)
    ax.set_ylabel(LABEL[r.feature], fontsize=8, color=MUTED)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle(f"Shoulder press calibration, Mendeley train front videos, live filter (threshold = {PERCENTILE}th "
             "percentile of audited good reps;\n"
             "depth and asymmetry: conservative CI end; band = 95% bootstrap interval over videos)", fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "shoulder_calibration.png", dpi=150)
print("\nSaved: outputs/shoulder_rep_features.csv, shoulder_thresholds.csv/.json, shoulder_validation.csv, "
      "shoulder_calibration.png")
