"""Step 17: FINAL evaluation on the held-out TEST split (Sprint 5, Objective 3; report 5.3).

Rules (Ayed, 9 Dec 2026): the thresholds (outputs/*_thresholds.json) and this script are frozen and their md5
written in REPORT_NOTES BEFORE the test run; the test split is run ONCE; nothing is changed afterwards, even if
the numbers are bad. `--part train` runs the SAME code on the train split first: it must reproduce the
calibration numbers (a check that this script measures what the calibration measured) and gives the train
column of every comparison.

The live path: final thresholds at sensitivity "standard" (live_engine.load_thresholds), live filter
(OnlineAngleFilter), landmarks scaled to REF_HEIGHT = 720 (live_engine.to_ref_height, finding 6), and:
- Squat / lunge (ALEX-GYM-1, 16 frames per rep): the per-frame features and rep values of the calibration
  scripts 06 / 10 (the SAME functions, loaded from those files, not copied; rep_features.py is shared with
  the live engine, which resamples every live rep to the same 16 frames). Rep level, per trainer criterion:
  sensitivity (failed reps flagged), specificity (passed reps not flagged), balanced accuracy, 95% CI by
  bootstrapping PERSONS (splits.json person groups; reps of one person are not independent).
- Push-up (side) / shoulder press (front) (Mendeley, good/bad label per VIDEO): every video replayed through
  live_engine.LiveEngine (offline references = video medians, as 07/08/12), frames scaled to 720. Per video:
  reps counted, % reps with each error, clean reps (decision 35: no correction). Video level: AUC bad vs good of
  (a) the largest % of reps flagged by one error (the 08/12 video score) and (b) % reps with a correction;
  95% CI by bootstrapping videos within each label.
- Deadlift (Grymyr & Lawal, conventional, originals only, one lift per video): features of 11 (SAME
  function), final thresholds, ordered rule (decision 22) -> predicted class; 4x4 confusion matrix,
  accuracy with a bootstrap CI over videos. Rep count: every video through LiveEngine (truth = 1 lift).
- Rep counting on ALEX clips: each clip is ONE rep, but a clip stops on the way up (train: median knee
  137.6 deg at frame 16, below rep_up 150), so a full count is impossible by construction. Reported: counted
  (full cycle) AND descent detected (filtered angle went below rep_down).
- Mendeley rep counts: no ground truth for the test videos yet. --count-sheet writes
  data/manual_counts_test.csv (2 good + 2 bad test videos per exercise, fixed seed) for Ayed to count by hand;
  the comparison is a separate step after he fills it in.
- FPS / processing time per frame: outputs/perf_log.csv (live webcam sets).

Usage:  python 17_final_evaluation.py --part train        (check, any number of times)
        python 17_final_evaluation.py --part test         (ONCE, after the freeze commit)
        python 17_final_evaluation.py --count-sheet       (writes data/manual_counts_test.csv, no evaluation)
Outputs: outputs/final_eval/<part>_*.csv and <part>_summary.json"""
import argparse
import ast
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")       # the calibration scripts import pyplot; no window here

from alex_utils import frame_paths, load_reps, rep_landmarks
from calibration import upsample
from config import DEADLIFT_DIR, MENDELEY_DIR, OUTPUT_DIR, PROJECT_DIR
from exercise_config import EXERCISES
from live_engine import LiveEngine, fails, load_thresholds, to_ref_height
from pose_utils import best_side, load_landmarks
from rep_counter import count_reps
from rep_features import DT, MIN_MEASURED
from signal_utils import online_series, reference_lengths

OUT = OUTPUT_DIR / "final_eval"
SPLITS = json.loads((PROJECT_DIR / "splits.json").read_text())
N_BOOT, SEED = 2000, 17
COUNT_SEED = 2026
SENSITIVITY = "standard"
# label audit of the calibration (decisions 18, 23): these TRAIN good videos were left out of the good set;
# the train column leaves them out too, so it matches 08 / 12. No test video is in these lists.
AUDIT = {"push_up": {"subject_005_push_up_good_side.mp4", "subject_022_push_up_good_side.mp4"},
         "shoulder": {"subject_022_shoulder_good_front.mp4"}}
MENDELEY_VIEW = {"push_up": "side", "shoulder": "front", "squat": "side"}
DEADLIFT_CLASSES = ["conv_corr", "conv_ehe", "conv_oe", "conv_rb"]


# ------------------------------------------------------------------ helpers

def script_functions(filename):
    """Imports, constants and functions of a calibration script WITHOUT running the calibration: the
    evaluation uses the same code as the calibration, not a copy of it."""
    tree = ast.parse((PROJECT_DIR / filename).read_text())
    def upper_names(target):
        if isinstance(target, ast.Tuple):
            return all(upper_names(e) for e in target.elts)
        return isinstance(target, ast.Name) and target.id.isupper()
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef)) or
            (isinstance(n, ast.Assign) and all(upper_names(t) for t in n.targets))]
    ns = {"__name__": f"defs_{filename}"}
    exec(compile(ast.Module(body=keep, type_ignores=[]), filename, "exec"), ns)
    return ns


def scaled(frames, height):
    """Landmarks scaled to REF_HEIGHT as in the live engine (angles and length ratios unchanged)."""
    return [to_ref_height(f, None, height)[0] if f is not None else None for f in frames]


def video_size(path):
    cap = cv2.VideoCapture(str(path))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def ci(values):
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], float)
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def rates(flagged, failed):
    """sensitivity, specificity, balanced accuracy (NaN when a class is empty)."""
    flagged, failed = np.asarray(flagged, bool), np.asarray(failed, bool)
    sens = flagged[failed].mean() if failed.any() else np.nan
    spec = (~flagged[~failed]).mean() if (~failed).any() else np.nan
    return sens, spec, (sens + spec) / 2


def auc(x_pos, x_neg):
    x_pos, x_neg = np.asarray(x_pos, float), np.asarray(x_neg, float)
    if not len(x_pos) or not len(x_neg):
        return np.nan
    d = x_pos[:, None] - x_neg[None, :]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def fmt(x, nd=2):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


# ------------------------------------------------------------------ ALEX: squat, lunge

ALEX = {"squat": {"sheet": "squat", "script": "06_squat_calibration.py", "counter": "knee"},
        "lunge": {"sheet": "lunges", "script": "10_lunge_calibration.py", "counter": "front_knee"}}


def person_of(part):
    groups = SPLITS["alex_lateral_videos"][f"{part}_persons"]
    return {v: k for k, g in enumerate(groups) for v in g}


def alex_frames(sheet, reps):
    """16 frames per rep, scaled to REF_HEIGHT with the height of that rep's images."""
    out = {}
    for r in reps.index:
        video, idx = reps.loc[r, "Num Video Lateral"], reps.loc[r, "NumIdx"]
        height = next((img.shape[0] for p in frame_paths(sheet, video, idx)
                       if (img := cv2.imread(str(p))) is not None), None)
        frames = rep_landmarks(sheet, "lat", r)
        out[r] = scaled(frames, height) if height else frames
    return out


def alex_series(ex, ns, reps, frames_by_row):
    """Counter series per rep (squat: knee; lunge: front knee), as in the calibration frame_series."""
    out = {}
    for video, group in reps.groupby("Num Video Lateral"):
        vf = [f for r in group.index for f in frames_by_row[r]]
        if ex == "squat":
            side = best_side(vf, ns["KNEE"])
            kref, href = reference_lengths(vf, side, ns["KNEE"]), reference_lengths(vf, side, ns["HIP"])
            face = ns["facing"](vf, side)
            for r in group.index:
                out[r] = ns["frame_series"](frames_by_row[r], side, kref, href, face)["knee"]
        else:
            refs = {s: reference_lengths(vf, s, ns["KNEE"]) for s in ("l", "r")}
            refs.update({f"hip_{s}": reference_lengths(vf, s, ns["HIP"]) for s in ("l", "r")})
            for r in group.index:
                out[r] = ns["frame_series"](frames_by_row[r], refs)["front_knee"]
    return out


def alex_eval(ex, part, rng):
    cfg = ALEX[ex]
    ns = script_functions(cfg["script"])
    reps = load_reps(cfg["sheet"])
    reps = reps[reps["part"] == part]
    frames_by_row = alex_frames(cfg["sheet"], reps)
    df = ns["compute"](reps, frames_by_row, DT)
    used = df[df["n_measured"] >= MIN_MEASURED].copy()
    persons = person_of(part)
    used["person"] = used["video"].map(lambda v: persons.get(v, f"v{v}"))
    thr = load_thresholds(ex, SENSITIVITY)
    rows = []
    groups = {p: d.index.to_numpy() for p, d in used.groupby("person")}
    keys = list(groups)
    for crit, (_, feat, _) in ns["CRITERIA"].items():
        x = used[f"{feat}_online"]
        ok = ~x.isna()
        flagged = np.array([fails(v, thr[crit]) for v in x])
        failed = (used[crit] == 0).to_numpy()
        sens, spec, bal = rates(flagged[ok.to_numpy()], failed[ok.to_numpy()])
        boot = []
        pos = {i: k for k, i in enumerate(used.index)}
        for _ in range(N_BOOT):
            idx = np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
            ii = [pos[i] for i in idx if ok[i]]
            boot.append(rates(flagged[ii], failed[ii]))
        boot = np.array(boot, float)
        rows.append({"exercise": ex, "part": part, "criterion": crit, "feature": feat,
                     "threshold": thr[crit][0], "fail_if": thr[crit][1], "reps": int(ok.sum()),
                     "failed": int(failed[ok.to_numpy()].sum()), "passed": int((~failed[ok.to_numpy()]).sum()),
                     "sensitivity": sens, "sens_ci": ci(boot[:, 0]), "specificity": spec, "spec_ci": ci(boot[:, 1]),
                     "balanced_accuracy": bal, "bal_ci": ci(boot[:, 2])})
    # rep counting on the clips (one rep each; see the docstring: a full count is impossible by construction)
    c = EXERCISES[ex]
    counts = []
    for r, k in alex_series(ex, ns, reps, frames_by_row).items():
        up, _ = upsample(k, DT)
        sig = online_series(up, 30)
        counter = count_reps(list(sig), 30, c["rep_down"], c["rep_up"])
        low = np.nanmin(sig) if np.any(~np.isnan(sig)) else np.nan
        counts.append({"row": r, "counted": counter.count, "descent_detected": bool(low < c["rep_down"])})
    counts = pd.DataFrame(counts)
    info = {"clips": len(df), "used_reps": len(used), "videos": int(used["video"].nunique()),
            "persons": len(keys), "count_full_cycle_pct": 100 * float((counts.counted == 1).mean()),
            "count_over_pct": 100 * float((counts.counted > 1).mean()),
            "descent_detected_pct": 100 * float(counts.descent_detected.mean())}
    return pd.DataFrame(rows), info, df


# ------------------------------------------------------------------ Mendeley: push-up, shoulder press

def mendeley_videos(ex, part):
    subjects = set(SPLITS["mendeley_subjects"][part])
    q = pd.read_csv(OUTPUT_DIR / "video_quality.csv")       # 02: duplicates excluded, quality cut-off 'kept'
    q["subject"] = q.file.str.extract(r"subject_(\d+)")[0]
    v = q[(q.exercise == ex) & (q.view == MENDELEY_VIEW[ex]) & q.kept & q.subject.isin(subjects)]
    if part == "train":
        v = v[~v.file.isin(AUDIT.get(ex, set()))]
    return v.sort_values(["quality", "file"])


def live_replay(ex, path, feet=False):
    """One recorded video through LiveEngine exactly as the live app runs it (frames scaled to 720)."""
    fps, frames = load_landmarks(path, feet=feet)
    w, h = video_size(path)
    eng = LiveEngine(ex, fps, sensitivity=SENSITIVITY)
    eng.use_offline_references(frames, height=h)
    for f in frames:
        eng.update(f, w, h)
    return eng


def mendeley_eval(ex, part, rng):
    crits = list(load_thresholds(ex, SENSITIVITY))
    crits = [c for c in crits if not c.startswith("_")]
    rows = []
    for v in mendeley_videos(ex, part).itertuples():
        eng = live_replay(ex, MENDELEY_DIR / ex / v.quality / MENDELEY_VIEW[ex] / v.file)
        q = eng.rep_quality
        n = len(q)          # evaluated reps (a rep counted in the last ~second has no evaluation when the video ends)
        rec = {"exercise": ex, "part": part, "file": v.file, "subject": v.subject, "quality": v.quality,
               "reps_counted": eng.counter.count, "reps": n, "incomplete": eng.incomplete_count,
               "eval_errors": len(eng.eval_errors),
               "clean": sum(x in ("good", "advice") for x in q), "corrected": sum(x == "warning" for x in q),
               "any_cue": sum(x in ("advice", "warning") for x in q)}
        for c in crits:
            rec[f"{c}_%"] = 100 * np.mean([c in f for f in eng.rep_failed]) if n else np.nan
        rec["any_%"] = np.nanmax([rec[f"{c}_%"] for c in crits]) if n else np.nan
        rec["correction_%"] = 100 * rec["corrected"] / n if n else np.nan
        rec["cue_%"] = 100 * rec["any_cue"] / n if n else np.nan
        rows.append(rec)
    per_video = pd.DataFrame(rows)
    scored = per_video[per_video.reps > 0]
    good, bad = scored[scored.quality == "good"], scored[scored.quality == "bad"]
    out = {"videos_good": int((per_video.quality == "good").sum()), "videos_bad": int((per_video.quality == "bad").sum()),
           "videos_without_reps": int((per_video.reps == 0).sum()),
           "reps_good": int(good.reps.sum()), "reps_bad": int(bad.reps.sum())}
    for score in ("any_%", "correction_%", "cue_%"):
        a = auc(bad[score], good[score])
        boot = [auc(rng.choice(bad[score].to_numpy(), len(bad)), rng.choice(good[score].to_numpy(), len(good)))
                for _ in range(N_BOOT)] if len(bad) and len(good) else []
        out[f"auc_{score}"] = a
        out[f"auc_{score}_ci"] = ci(boot)
    for label, d in (("good", good), ("bad", bad)):
        out[f"clean_rate_{label}"] = 100 * d.clean.sum() / d.reps.sum() if d.reps.sum() else np.nan
        out[f"clean_rate_{label}_video_mean"] = float((100 * d.clean / d.reps).mean()) if len(d) else np.nan
        out[f"no_cue_rate_{label}"] = 100 * (d.reps.sum() - d.any_cue.sum()) / d.reps.sum() if d.reps.sum() else np.nan
        for c in crits:
            out[f"{c}_flagged_{label}"] = float(np.nansum(d[f"{c}_%"] * d.reps) / d.reps.sum()) if d.reps.sum() else np.nan
    return per_video, out


# ------------------------------------------------------------------ deadlift

def deadlift_eval(part, rng):
    ns = script_functions("11_deadlift_calibration.py")

    def scaled_loader(path, feet=False):                 # 11's loader, landmarks scaled to 720 (live path)
        fps, frames = load_landmarks(path, feet=feet)
        return fps, scaled(frames, video_size(path)[1])
    ns["load_landmarks"] = scaled_loader
    thr = load_thresholds("deadlift", SENSITIVITY)
    rows = []
    for o in SPLITS["deadlift_originals"][part]:
        cls = o.rsplit("_", 1)[0]
        if cls not in DEADLIFT_CLASSES:
            continue
        path = DEADLIFT_DIR / f"{o}.mp4"
        f = ns["video_features"](path)
        oe = fails(f.get("oe_back_online"), thr["overextension"])
        ehe = fails(f.get("ehe_lead_online"), thr["early_hip_elevation"])
        etf = (not ehe) and fails(f.get("trunk_fwd_max_online"), thr["excessive_trunk_flexion"])
        pred = "conv_oe" if oe else "conv_ehe" if ehe else "conv_rb" if etf else "conv_corr"   # as 11 (np.select)
        eng = live_replay("deadlift", path)
        live_flags = eng.rep_failed[0] if eng.rep_failed else []
        rows.append({"part": part, "video": o, "class": cls, "pred": pred, "flags": " ".join(
            k for k, b in (("oe", oe), ("ehe", ehe), ("etf", etf)) if b),
            "live_reps": eng.counter.count, "live_incomplete": eng.incomplete_count,
            "live_first_rep_flags": " ".join(live_flags)})
    df = pd.DataFrame(rows)
    conf = pd.crosstab(df["class"], df["pred"]).reindex(index=DEADLIFT_CLASSES, columns=DEADLIFT_CLASSES, fill_value=0)
    correct = (df["class"] == df["pred"]).to_numpy()
    boot = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(N_BOOT)]
    info = {"videos": len(df), "accuracy": float(correct.mean()), "accuracy_ci": ci(boot),
            "recall": {c: float(conf.loc[c, c] / max(conf.loc[c].sum(), 1)) for c in DEADLIFT_CLASSES},
            "precision": {c: float(conf.loc[c, c] / max(conf[c].sum(), 1)) for c in DEADLIFT_CLASSES},
            "count_exact_1_pct": 100 * float((df.live_reps == 1).mean()),
            "count_mae": float((df.live_reps - 1).abs().mean()),
            "count_distribution": {int(k): int(v) for k, v in df.live_reps.value_counts().sort_index().items()}}
    return df, conf, info


# ------------------------------------------------------------------ FPS

def fps_summary():
    p = pd.read_csv(OUTPUT_DIR / "perf_log.csv")

    def agg(d):
        w = d["frames"]
        return {"sets": len(d), "frames": int(w.sum()),
                "fps_mean": float(np.average(d["mean_fps"], weights=w)),
                "fps_min_set": float(d["mean_fps"].min()), "fps_max_set": float(d["mean_fps"].max()),
                "proc_ms_mean": float(np.average(d["proc_ms_mean"], weights=w)),
                "proc_ms_p50_median_of_sets": float(d["proc_ms_p50"].median()),
                "proc_ms_p95_median_of_sets": float(d["proc_ms_p95"].median()),
                "proc_ms_p95_max_set": float(d["proc_ms_p95"].max()),
                "machine": "; ".join(sorted(set(d["machine"] + ", " + d["cpu_count"].astype(str) + " cores")))}
    out = {"all": agg(p), **{ex: agg(d) for ex, d in p.groupby("exercise")}}
    out["all"]["first_set"], out["all"]["last_set"] = str(p.timestamp.min()), str(p.timestamp.max())
    return out


# ------------------------------------------------------------------ manual count sheet

def count_sheet():
    """2 good + 2 bad TEST videos per exercise (fixed seed), for Ayed's manual counts. No evaluation here."""
    rng = np.random.default_rng(COUNT_SEED)
    rows = []
    for ex in ("squat", "push_up", "shoulder"):
        v = mendeley_videos(ex, "test")
        for q in ("good", "bad"):
            files = sorted(v[v.quality == q].file)
            for f in rng.choice(files, size=min(2, len(files)), replace=False):
                rows.append({"exercise": ex, "quality": q, "view": MENDELEY_VIEW[ex], "file": f,
                             "manual_count": "", "confidence": "", "counted_by": "", "note": ""})
    path = PROJECT_DIR / "data" / "manual_counts_test.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"written {path} ({len(rows)} videos); count full top-bottom-top cycles, as data/manual_rep_counts.csv")


# ------------------------------------------------------------------ main

def main(part):
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    summary = {"part": part, "sensitivity": SENSITIVITY, "n_boot": N_BOOT, "seed": SEED}

    alex_tables = []
    for ex in ("squat", "lunge"):
        t, info, feats = alex_eval(ex, part, rng)
        alex_tables.append(t)
        feats.to_csv(OUT / f"{part}_{ex}_rep_features.csv", index=False)
        summary[ex] = {"info": info, "criteria": t.drop(columns=["exercise", "part"]).to_dict("records")}
        print(f"\n{ex} ({part}): {info}")
        for r in t.itertuples():
            print(f"  {r.criterion:20s} n={r.reps:3d} (fail {r.failed:3d})  sens {fmt(r.sensitivity)} {tuple(round(x, 2) for x in r.sens_ci)}"
                  f"  spec {fmt(r.specificity)} {tuple(round(x, 2) for x in r.spec_ci)}  bal {fmt(r.balanced_accuracy)} "
                  f"{tuple(round(x, 2) for x in r.bal_ci)}")
    pd.concat(alex_tables).to_csv(OUT / f"{part}_alex_criteria.csv", index=False)

    for ex in ("push_up", "shoulder"):
        per_video, info = mendeley_eval(ex, part, rng)
        per_video.to_csv(OUT / f"{part}_{ex}_videos.csv", index=False)
        summary[ex] = info
        print(f"\n{ex} ({part}):")
        print(per_video.drop(columns=["exercise", "part"]).round(1).to_string(index=False))
        print("  " + ", ".join(f"{k}={fmt(v) if isinstance(v, float) else v}" for k, v in info.items()))

    df, conf, info = deadlift_eval(part, rng)
    df.to_csv(OUT / f"{part}_deadlift_videos.csv", index=False)
    conf.to_csv(OUT / f"{part}_deadlift_confusion.csv")
    summary["deadlift"] = {**info, "confusion": conf.to_dict()}
    print(f"\ndeadlift ({part}): rows = true class, columns = predicted")
    print(conf.to_string())
    print("  " + json.dumps(info, default=float))

    summary["fps"] = fps_summary()
    print("\nFPS / processing time (perf_log.csv):", json.dumps(summary["fps"]["all"], default=float))
    (OUT / f"{part}_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nSaved: outputs/final_eval/{part}_*")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("train", "test"))
    ap.add_argument("--count-sheet", action="store_true")
    a = ap.parse_args()
    if a.count_sheet:
        count_sheet()
    elif a.part:
        main(a.part)
    else:
        ap.error("give --part train|test or --count-sheet")
