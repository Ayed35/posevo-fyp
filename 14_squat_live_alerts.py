"""Step 14: domain shift between the ALEX calibration (16 frames per rep) and the live video (~60-90 frames
per rep). Replays Mendeley squat SIDE videos (train subjects, quality cut-off passed; robustness set,
decision 10; test subjects untouched) through live_engine twice:
  dense  = first live version: rep values from EVERY frame (+ running checks during the rep)
  sparse = fix: each rep resampled to 16 evenly spaced frames and passed through the SAME function as the
           calibration (rep_features.squat_rep_features)
and reports, per check, the % of counted reps flagged, and per rep: no cue / tips only (advice) / a
correction (warning); clean = no correction (decision 35).
Thresholds: 'previous' (balanced accuracy / conservative CI end, decisions 14, 24) or 'final' (decision 34:
specificity first, threshold lets through 90% of trainer-passed ALEX train reps). Landmarks include heel/toe (pose_utils feet=True).
Also per rep: the facing direction and how lateral the view is (shoulder-to-shoulder / torso length), to
see whether "hips backwards" depends on the camera angle or on the direction the person faces.
Run:  python 14_squat_live_alerts.py
Outputs: outputs/squat_live_alerts.csv (per video and mode), outputs/squat_live_alerts_summary.csv,
         outputs/squat_live_rep_features.csv (sparse, per rep)"""
import json
import math

import numpy as np
import pandas as pd

import feedback_messages as fm
from config import MENDELEY_DIR, OUTPUT_DIR, PROJECT_DIR
from live_engine import load_thresholds, replay
from pose_utils import load_landmarks

CRITERIA = list(fm.CORRECTIONS["squat"])
RUNS = [("dense", "previous"), ("sparse", "previous"), ("sparse", "final")]


def thresholds(version):
    """'final' = outputs/squat_thresholds.json as the app uses it; 'previous' = the *_previous values."""
    if version == "final":
        return load_thresholds("squat")
    crit = json.loads((OUTPUT_DIR / "squat_thresholds.json").read_text())["criteria"]
    return {c: (d["threshold_previous"], d["fail_if"]) for c, d in crit.items()}


def lateral_ratio(frames, side):
    """Median shoulder-to-shoulder distance / torso length: ~0 = truly lateral view, larger = turned."""
    r = [math.dist(f["l_shoulder"][:2], f["r_shoulder"][:2]) / max(math.dist(f[f"{side}_shoulder"][:2],
                                                                              f[f"{side}_hip"][:2]), 1e-6)
         for f in frames if f is not None]
    return float(np.median(r)) if r else np.nan


train = set(json.loads((PROJECT_DIR / "splits.json").read_text())["mendeley_subjects"]["train"])
q = pd.read_csv(OUTPUT_DIR / "video_quality.csv")
q["subject"] = q.file.str.extract(r"subject_(\d+)")[0]
videos = q[(q.exercise == "squat") & q.kept & q.subject.isin(train)].sort_values(["quality", "file"])

rows, rep_rows = [], []
for v in videos.itertuples():
    fps, frames = load_landmarks(MENDELEY_DIR / "squat" / v.quality / "side" / v.file, feet=True)
    for mode, version in RUNS:
        eng, _ = replay("squat", frames, fps, sparse=mode == "sparse", thresholds=thresholds(version))
        n = eng.counter.count
        rec = {"file": v.file, "quality": v.quality, "mode": mode, "thresholds": version, "reps": n}
        for c in CRITERIA:
            rec[c] = 100 * np.mean([c in f for f in eng.rep_failed]) if n else np.nan
        q = eng.rep_quality      # decision 35: clean = no correction; tips (advice) do not break it
        rec["no_cue"] = 100 * np.mean([x == "good" for x in q]) if n else np.nan
        rec["tips_only"] = 100 * np.mean([x == "advice" for x in q]) if n else np.nan
        rec["correction"] = 100 * np.mean([x == "warning" for x in q]) if n else np.nan
        rec["clean"] = rec["no_cue"] + rec["tips_only"] if n else np.nan
        rows.append(rec)
        if (mode, version) == ("sparse", "final"):
            side, face = eng.an.refs["side"], eng.an.refs["face"]
            ratio = lateral_ratio(frames, side)
            for k, rep in enumerate(eng.counter.reps):    # features of every counted rep, recomputed
                seg = eng.counter.reps[k - 1].end if k else 0
                f = eng.an.rep_features(eng.get, rep, seg) or {}
                rep_rows.append({"file": v.file, "quality": v.quality, "rep": k, "side": side, "face": face,
                                 "lateral_ratio": round(ratio, 3), **f,
                                 "flags": " ".join(eng.rep_failed[k])})
    print(f"{v.file:36s} reps {n:3d}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_DIR / "squat_live_alerts.csv", index=False)
pd.DataFrame(rep_rows).to_csv(OUTPUT_DIR / "squat_live_rep_features.csv", index=False)

# summary: % of ALL counted reps flagged per check (reps pooled over videos), per quality and mode
summary = []
for (quality, mode, version), d in df.groupby(["quality", "mode", "thresholds"], sort=False):
    w = d["reps"]
    summary.append({"quality": quality, "mode": mode, "thresholds": version, "videos": len(d), "reps": int(w.sum()),
                    **{c: round(float(np.nansum(d[c] * w) / w.sum()), 1) for c in CRITERIA + ["no_cue", "tips_only", "correction", "clean"]}})
summary = pd.DataFrame(summary)
summary.to_csv(OUTPUT_DIR / "squat_live_alerts_summary.csv", index=False)
print("\n% of counted reps flagged (rows: video label, method)")
print(summary.to_string(index=False))
