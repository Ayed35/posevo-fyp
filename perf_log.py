"""Performance log of the live app (Objective 3: efficiency; report Chapter 5).
One row per workout set in outputs/perf_log.csv: date, exercise, number of processed frames, mean FPS,
processing time per frame (ms: mean, 50th and 95th percentile) and the machine type. Numbers only:
no image, no landmark, no user name."""
import csv
import json
import os
import platform
from datetime import datetime

import numpy as np

from config import OUTPUT_DIR

PERF_LOG = OUTPUT_DIR / "perf_log.csv"
FIELDS = ["timestamp", "exercise", "frames", "mean_fps", "proc_ms_mean", "proc_ms_p50", "proc_ms_p95",
          "machine", "cpu_count"]


def perf_row(exercise, proc_ms, active_s, now=None):
    """proc_ms: processing time of every frame of the set (ms); active_s: set duration without pauses."""
    proc = np.asarray(proc_ms, dtype=float)
    n = int(proc.size)
    return {"timestamp": (now or datetime.now()).isoformat(timespec="seconds"), "exercise": exercise,
            "frames": n,
            "mean_fps": round(n / active_s, 1) if active_s and active_s > 0 else None,
            "proc_ms_mean": round(float(proc.mean()), 1) if n else None,
            "proc_ms_p50": round(float(np.percentile(proc, 50)), 1) if n else None,
            "proc_ms_p95": round(float(np.percentile(proc, 95)), 1) if n else None,
            "machine": f"{platform.system()} {platform.release()} {platform.machine()}",
            "cpu_count": os.cpu_count()}


def append_perf(row, path=PERF_LOG):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


LIVE_DIAG = OUTPUT_DIR / "live_diag.csv"
DIAG_FIELDS = ["timestamp", "exercise", "frames", "reps", "rep_end_frames", "counter_state", "incomplete",
               "eval_errors", "frame_errors", "reasons", "valid_pct_per_block",
               # 6 Dec 2026: side and counter-joint bone lengths (px), body-check reference vs median in the set
               "check_side", "ref_lengths", "live_lengths_median",
               # finding 6: camera frame size (pixels) at the body check and per 5 s block ("a>b" = changed)
               "check_frame_size", "frame_size_per_block"]


def append_diag(exercise, diag, path=LIVE_DIAG, now=None):
    """One row per set: why the counter angle was missing (check_angle reasons per frame), % of frames
    with a measured angle per 5 s block, failed evaluations / frames. Numbers only (REPORT_NOTES 2026-11-24)."""
    row = {"timestamp": (now or datetime.now()).isoformat(timespec="seconds"), "exercise": exercise}
    for k in DIAG_FIELDS[2:]:
        v = diag.get(k)
        row[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
    if path.exists():                      # older header (fewer columns): keep that file, start a new one
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != DIAG_FIELDS:
            path.rename(path.with_name(f"{path.stem}_old_{len(header)}cols{path.suffix}"))
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DIAG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row
