"""Step 11: deadlift thresholds from Grymyr & Lawal (2025), conventional style only, TRAIN originals
(splits.json; `_flipped` copies are not used: a mirror image adds no new movement and would count
the same lift twice). One rep per video (bottom -> standing -> bottom). Classes: conv_corr
(correct), conv_ehe (early hip elevation), conv_oe (overextension at the top), conv_rb (rounded back;
checked here as "excessive trunk flexion", decision 22: MediaPipe has no spine landmarks).
Per error, the threshold separates conv_corr from that error class (best balanced accuracy);
95% CI from 1000 bootstrap resamples of videos; the other classes show how specific each check is.
Features (side view, measured frames only, OnlineAngleFilter = live, smooth_angles = offline):
  ehe_lead  : max (knee progress - hip progress) on the way up; > 0 = knees straighten first
  oe_back   : most backward trunk lean (signed, deg) within 0.5 s of the top; < 0 = leaning back
  trunk_fwd_max : max forward trunk lean (deg) = excessive trunk flexion (class conv_rb)
  rb_torso  : min shoulder-hip distance / straight-torso length (first proxy for rounding; failed,
              kept in the AUC matrix only)
Ordered rule (decision 22): early hip elevation is checked first; excessive trunk flexion is reported
only if early hip elevation did not fire (both raise the trunk lean). Overextension is independent.
Run:  python 11_deadlift_calibration.py
Outputs: outputs/deadlift_rep_features.csv, outputs/deadlift_thresholds.csv/.json, outputs/deadlift_flag_matrix.csv,
         outputs/deadlift_calibration.png
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calibration import best_threshold
from config import DEADLIFT_DIR, OUTPUT_DIR, PROJECT_DIR
from exercise_config import EXERCISES
from features import facing_from_knees, torso_length, trunk_lean_signed
from pose_utils import best_side, load_landmarks
from rep_counter import count_reps, counter_signal
from signal_utils import check_angle, online_series, reference_lengths, smooth_angles

CFG = EXERCISES["deadlift"]
KNEE, HIP = ("hip", "knee", "ankle"), ("shoulder", "hip", "knee")
TOP_WINDOW_S = 0.5
MIN_RANGE = 10   # a joint must move at least this much (deg) for the progress comparison
N_BOOT = 1000
CLASSES = ["conv_corr", "conv_ehe", "conv_oe", "conv_rb"]
ERRORS = {  # error -> (class, feature, fail_if, meaning)
    "early_hip_elevation": ("conv_ehe", "ehe_lead", "above", "max (knee - hip progress) on the way up"),
    "overextension": ("conv_oe", "oe_back", "below", "most backward trunk lean near the top (deg)"),
    "excessive_trunk_flexion": ("conv_rb", "trunk_fwd_max", "above", "max forward trunk lean (deg)"),
}
FEATURES = ["ehe_lead", "oe_back", "rb_torso", "hip_min", "knee_min", "trunk_fwd_max"]


def progress_lead(knee, hip, bottom, top):
    """max(knee progress - hip progress) from the bottom to the top, progress 0 at the bottom, 1 at the top."""
    k, h = knee[bottom:top + 1], hip[bottom:top + 1]
    m = ~np.isnan(k) & ~np.isnan(h)
    if m.sum() < 5:
        return np.nan
    k, h = k[m], h[m]
    if k.max() - k[0] < MIN_RANGE or h.max() - h[0] < MIN_RANGE:
        return np.nan
    pk, ph = (k - k[0]) / (k.max() - k[0]), (h - h[0]) / (h.max() - h[0])
    return float(np.max(pk - ph))


def video_features(path):
    fps, frames = load_landmarks(path)
    side = best_side(frames, KNEE)
    face = facing_from_knees(frames, side)
    kref, href = reference_lengths(frames, side, KNEE), reference_lengths(frames, side, HIP)
    n = len(frames)
    raw = {k: np.full(n, np.nan) for k in ("knee", "hip", "trunk", "torso")}
    for i, f in enumerate(frames):
        k = check_angle(f, side, KNEE, kref, "ankle", bone_tol=CFG["bone_tol"])[0]
        if k is not None:
            raw["knee"][i] = k
        h = check_angle(f, side, HIP, href, None, bone_tol=CFG["bone_tol"])[0]
        if h is not None:
            raw["hip"][i] = h
            raw["torso"][i] = torso_length(f, side)
            if face is not None:
                raw["trunk"][i] = trunk_lean_signed(f, side, face)
    torso_ref = np.nanpercentile(raw["torso"], 90) if np.any(~np.isnan(raw["torso"])) else np.nan
    raw["torso"] = raw["torso"] / torso_ref
    counted = count_reps(counter_signal(frames, fps, CFG), fps, CFG["rep_down"], CFG["rep_up"]).count
    out = {"frames": n, "fps": round(fps, 1), "side": side, "face": face, "reps_counted": counted,
           "knee_measured_%": round(100 * np.mean(~np.isnan(raw["knee"])), 1),
           "hip_measured_%": round(100 * np.mean(~np.isnan(raw["hip"])), 1)}
    for version in ("online", "offline"):
        filt = (lambda x: online_series(x, fps)) if version == "online" else \
               (lambda x: smooth_angles(x, fps, clip=None))
        s = {k: np.where(np.isnan(v), np.nan, filt(v)) for k, v in raw.items()}   # measured frames only
        if not np.any(~np.isnan(s["hip"])):
            continue
        top = int(np.nanargmax(s["hip"]))
        bottom = int(np.nanargmin(s["hip"][:top + 1])) if top > 0 else 0
        w = int(round(TOP_WINDOW_S * fps))
        near_top = s["trunk"][max(0, top - w):top + w + 1]
        out.update({
            f"ehe_lead_{version}": progress_lead(s["knee"], s["hip"], bottom, top),
            f"oe_back_{version}": np.nanmin(near_top) if np.any(~np.isnan(near_top)) else np.nan,
            f"rb_torso_{version}": np.nanmin(s["torso"]),
            f"hip_min_{version}": np.nanmin(s["hip"]),
            f"knee_min_{version}": np.nanmin(s["knee"]) if np.any(~np.isnan(s["knee"])) else np.nan,
            f"trunk_fwd_max_{version}": np.nanmax(s["trunk"]) if np.any(~np.isnan(s["trunk"])) else np.nan,
        })
    return out


originals = json.loads((PROJECT_DIR / "splits.json").read_text())["deadlift_originals"]["train"]
rows = []
for o in originals:
    cls = o.rsplit("_", 1)[0]
    if cls in CLASSES:
        rows.append({"video": o, "class": cls, **video_features(DEADLIFT_DIR / f"{o}.mp4")})
df = pd.DataFrame(rows)
df.to_csv(OUTPUT_DIR / "deadlift_rep_features.csv", index=False)
print(f"Train conventional videos: {len(df)}  ({df['class'].value_counts().to_dict()})")
print(f"Reps counted per video: {df.reps_counted.value_counts().to_dict()} (expected 1 each)")
print(f"Frames measured: knee {df['knee_measured_%'].median()}%, hip {df['hip_measured_%'].median()}% (median per video)")

rng = np.random.default_rng(42)
table = []
for err, (cls, feat, fail_if, meaning) in ERRORS.items():
    d = df[df["class"].isin(["conv_corr", cls])]
    on = best_threshold(d[f"{feat}_online"], d["class"] == cls)
    off = best_threshold(d[f"{feat}_offline"], d["class"] == cls)
    boot = [best_threshold(b[f"{feat}_online"], b["class"] == cls)["threshold"]
            for b in (d.sample(len(d), replace=True, random_state=int(rng.integers(1e9))) for _ in range(N_BOOT))]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    table.append({"error": err, "class": cls, "feature": feat, "meaning": meaning, "expected_fail_if": fail_if,
                  **on, "threshold_offline": off["threshold"], "ci_low": lo, "ci_high": hi,
                  "separation": max(on["auc"], 1 - on["auc"]), "direction_as_expected": on["fail_if"] == fail_if})
thr = pd.DataFrame(table).set_index("error")
thr.reset_index().to_csv(OUTPUT_DIR / "deadlift_thresholds.csv", index=False)
print("\nThresholds (online; offline in brackets): conv_corr vs the error's class")
for e, r in thr.iterrows():
    print(f"  {e:20s} {r.feature:9s} fail if {r.fail_if} {r.threshold:7.3f} [{r.threshold_offline:7.3f}] "
          f"CI [{r.ci_low:.3f}, {r.ci_high:.3f}] sep {r.separation:.2f} sens {r.sensitivity:.2f} "
          f"spec {r.specificity:.2f} bal {r.balanced_accuracy:.2f} dir_ok {r.direction_as_expected}")

# ordered rule (decision 22): predicted label per video
t = thr["threshold"]
ehe = df["ehe_lead_online"] > t["early_hip_elevation"]
oe = df["oe_back_online"] < t["overextension"]
etf = ~ehe & (df["trunk_fwd_max_online"] > t["excessive_trunk_flexion"])
df["pred"] = np.select([oe, ehe, etf], ["conv_oe", "conv_ehe", "conv_rb"], default="conv_corr")
df["flags"] = (ehe.map({True: "ehe ", False: ""}) + oe.map({True: "oe ", False: ""}) +
               etf.map({True: "etf", False: ""})).str.strip()
confusion = pd.crosstab(df["class"], df["pred"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
confusion.to_csv(OUTPUT_DIR / "deadlift_confusion_ordered.csv")
recall = {c: round(100 * confusion.loc[c, c] / confusion.loc[c].sum(), 1) for c in CLASSES}
precision = {c: round(100 * confusion.loc[c, c] / max(confusion[c].sum(), 1), 1) for c in CLASSES}
print("\nOrdered rule: rows = true class, columns = predicted (train)")
print(confusion.to_string())
print(f"  recall %: {recall}\n  precision %: {precision}\n  accuracy: {100 * np.mean(df['pred'] == df['class']):.1f}%")
df.to_csv(OUTPUT_DIR / "deadlift_rep_features.csv", index=False)

# how specific is each check: % of videos of every class flagged by each error's threshold
matrix = pd.DataFrame({e: {c: 100 * np.mean((df.loc[df["class"] == c, f"{r.feature}_online"] > r.threshold)
                                            if r.fail_if == "above" else
                                            (df.loc[df["class"] == c, f"{r.feature}_online"] < r.threshold))
                           for c in CLASSES} for e, r in thr.iterrows()}).round(1)
matrix.to_csv(OUTPUT_DIR / "deadlift_flag_matrix.csv")
print("\n% of videos flagged (rows = true class, columns = check)")
print(matrix.to_string())
auc_matrix = pd.DataFrame({e: {f: best_threshold(df.loc[df["class"].isin(["conv_corr", r["class"]]), f"{f}_online"],
                                                 df.loc[df["class"].isin(["conv_corr", r["class"]]), "class"] == r["class"])["auc"]
                               for f in FEATURES} for e, r in thr.iterrows()}).round(2)
auc_matrix.to_csv(OUTPUT_DIR / "deadlift_auc_matrix.csv")
print("\nAUC matrix (online, conv_corr vs class)")
print(auc_matrix.to_string())
diff = {f: (df[f"{f}_online"] - df[f"{f}_offline"]).describe()[["mean", "std"]].round(3).to_dict() for f in FEATURES}
print("\nOnline - offline (mean, std)")
for f, d in diff.items():
    print(f"  {f:14s} {d['mean']:8.3f} {d['std']:7.3f}")

json.dump({"source": "Grymyr & Lawal (2025) conventional, train originals (splits.json)", "filter": "OnlineAngleFilter",
           "ordered_rule": {"order": ["overextension (independent)", "early_hip_elevation",
                                      "excessive_trunk_flexion only if no early_hip_elevation"],
                            "recall_pct": recall, "precision_pct": precision,
                            "accuracy_pct": 100 * float(np.mean(df["pred"] == df["class"]))},
           "errors": {e: {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in r.to_dict().items()}
                      for e, r in thr.iterrows()},
           "online_minus_offline": diff},
          open(OUTPUT_DIR / "deadlift_thresholds.json", "w"), indent=1, default=float)

COLOURS = {"conv_corr": "#2a78d6", "conv_ehe": "#eb6834", "conv_oe": "#1baf7a", "conv_rb": "#e87ba4"}
INK, MUTED = "#2b2b2b", "#6b6b6b"
jit = np.random.default_rng(0)
fig, axes = plt.subplots(1, len(ERRORS), figsize=(15, 4.4))
for ax, (e, r) in zip(axes, thr.iterrows()):
    for k, c in enumerate(CLASSES):
        y = df.loc[df["class"] == c, f"{r.feature}_online"].dropna()
        ax.scatter(k + jit.uniform(-0.18, 0.18, len(y)), y, s=14, color=COLOURS[c], alpha=0.8,
                   edgecolors="white", linewidths=0.5)
        ax.hlines(y.median(), k - 0.3, k + 0.3, color=INK, linewidth=2)
    ax.axhspan(r.ci_low, r.ci_high, color=MUTED, alpha=0.12, linewidth=0)
    ax.axhline(r.threshold, color=INK, linestyle="--", linewidth=1)
    ax.set_xticks(range(len(CLASSES)), [c.replace("conv_", "") for c in CLASSES])
    ax.set_title(f"{e.replace('_', ' ')} (fail if {r.fail_if} {r.threshold:.2f})\n"
                 f"corr vs {r['class'].replace('conv_', '')}: separation {r.separation:.2f}, bal. acc. {r.balanced_accuracy:.2f}",
                 loc="left", fontsize=9.5)
    ax.set_ylabel(r.meaning, fontsize=8, color=MUTED)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle("Deadlift calibration, Grymyr & Lawal conventional, train originals, live filter "
             "(one dot = one video, dashed = threshold, band = 95% bootstrap interval)", fontsize=10.5, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "deadlift_calibration.png", dpi=150)
print("\nSaved: outputs/deadlift_rep_features.csv, deadlift_thresholds.csv/.json, deadlift_flag_matrix.csv, "
      "deadlift_auc_matrix.csv, deadlift_calibration.png")
