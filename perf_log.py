"""Performance log of the live app (Objective 3: efficiency; report Chapter 5).
One row per workout set in outputs/perf_log.csv: date, exercise, number of processed frames, mean FPS,
processing time per frame (ms: mean, 50th and 95th percentile) and the machine type. Numbers only:
no image, no landmark, no user name."""
import csv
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
