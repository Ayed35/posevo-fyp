"""Shared calibration helpers: replay sampled frames through the live filter, and pick a threshold
that separates correct from incorrect repetitions."""
import numpy as np
import pandas as pd

from signal_utils import MAX_GAP_S, online_series, smooth_angles

LIVE_FPS = 30  # webcam frame rate the live filter is tuned for (IR Table 3: 720p 30 fps)


def upsample(samples, dt, fps=LIVE_FPS, max_gap_s=MAX_GAP_S):
    """Sampled series (one value every dt seconds, NaN = not measured) -> series at fps by linear
    interpolation between consecutive measured samples. Grid points between samples further apart
    than max_gap_s stay NaN, like a gap in the live stream. Returns (series, grid index of every sample)."""
    samples = np.asarray(samples, dtype=float)
    t_samples = np.arange(len(samples)) * dt
    grid = np.arange(int(round(t_samples[-1] * fps)) + 1) / fps
    idx = np.round(t_samples * fps).astype(int)
    out = np.full(len(grid), np.nan)
    m = np.flatnonzero(~np.isnan(samples))
    out[idx[m]] = samples[m]
    for a, b in zip(m[:-1], m[1:]):
        if t_samples[b] - t_samples[a] <= max_gap_s + 1e-9:
            seg = slice(idx[a], idx[b] + 1)
            out[seg] = np.interp(grid[seg], [t_samples[a], t_samples[b]], [samples[a], samples[b]])
    return out, idx


def replay(samples, dt, clip=(0, 180), fps=LIVE_FPS):
    """(offline, online) versions of a sampled series, read back at the measured samples only
    (CLAUDE.md decisions 6, 7). online = OnlineAngleFilter as in the live app; offline = smooth_angles."""
    samples = np.asarray(samples, dtype=float)
    up, idx = upsample(samples, dt, fps)
    measured = ~np.isnan(samples)
    offline = np.where(measured, smooth_angles(up, fps, clip=clip)[idx], np.nan)
    online = np.where(measured, online_series(up, fps)[idx], np.nan)
    return offline, online


def auc(x_fail, x_pass):
    """Probability that a failed rep has a larger value than a passed rep (ties count 1/2).
    0.5 = no separation; < 0.5 means failed reps have SMALLER values."""
    x_fail, x_pass = np.asarray(x_fail, float), np.asarray(x_pass, float)
    if not len(x_fail) or not len(x_pass):
        return np.nan
    diff = x_fail[:, None] - x_pass[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def best_threshold(x, failed):
    """Threshold on feature x that best separates failed (True) from passed reps: maximises balanced
    accuracy (= Youden's J + 1 / 2). The direction comes from the AUC.
    Returns dict: threshold, fail_if ('above'/'below'), auc, sensitivity (failed reps caught),
    specificity (passed reps not flagged), balanced_accuracy, n_fail, n_pass."""
    x, failed = np.asarray(x, float), np.asarray(failed, bool)
    keep = ~np.isnan(x)
    x, failed = x[keep], failed[keep]
    a = auc(x[failed], x[~failed])
    res = {"auc": a, "n_fail": int(failed.sum()), "n_pass": int((~failed).sum())}
    if np.isnan(a) or len(np.unique(x)) < 2:
        return {**res, "threshold": np.nan, "fail_if": None, "sensitivity": np.nan,
                "specificity": np.nan, "balanced_accuracy": np.nan}
    above = a >= 0.5
    values = np.unique(x)
    best = None
    for thr in (values[:-1] + values[1:]) / 2:
        flagged = x > thr if above else x < thr
        sens, spec = flagged[failed].mean(), (~flagged[~failed]).mean()
        if best is None or (sens + spec) / 2 > best[0]:
            best = ((sens + spec) / 2, thr, sens, spec)
    bal, thr, sens, spec = best
    return {**res, "threshold": float(thr), "fail_if": "above" if above else "below",
            "sensitivity": float(sens), "specificity": float(spec), "balanced_accuracy": float(bal)}


def evaluate_threshold(x, failed, threshold, fail_if):
    """Sensitivity, specificity and balanced accuracy of a GIVEN threshold (e.g. one moved on purpose
    to reduce false alerts)."""
    x, failed = np.asarray(x, float), np.asarray(failed, bool)
    keep = ~np.isnan(x)
    x, failed = x[keep], failed[keep]
    flagged = x > threshold if fail_if == "above" else x < threshold
    sens, spec = flagged[failed].mean(), (~flagged[~failed]).mean()
    return {"sensitivity": float(sens), "specificity": float(spec), "balanced_accuracy": float((sens + spec) / 2)}


# Decision 34 (2026-11-18): specificity-first thresholds for ALEX-calibrated checks (squat, lunge).
# Best balanced accuracy on strongly imbalanced labels accepted many false alerts (REPORT_NOTES finding 5);
# in live coaching a false alert costs more trust than a missed error. New rule: the threshold that lets
# through PASS_PCT % of the reps the TRAINER PASSED (train split only), as the push-up / shoulder rule.
PASS_PCT = 90


def pass_threshold(x, passed, fail_if, pct=PASS_PCT):
    """Value that lets through pct % of the passed reps: their pct-th percentile if errors are ABOVE,
    their (100 - pct)-th percentile if errors are BELOW."""
    x = np.asarray(x, float)[np.asarray(passed, bool)]
    x = x[~np.isnan(x)]
    if not len(x):
        return np.nan
    return float(np.percentile(x, pct if fail_if == "above" else 100 - pct))


def flagged_pct(x, threshold, fail_if):
    """% of the (non-missing) values beyond the threshold."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return np.nan
    return float(100 * np.mean(x > threshold if fail_if == "above" else x < threshold))


def bootstrap_pass_ci(df, feat, criterion, fail_if, rng, n=1000, group="video", pct=PASS_PCT):
    """95% interval of pass_threshold when whole videos are resampled (reps of one video are not
    independent). df: one row per rep, df[criterion] == 1 = trainer passed."""
    videos = df[group].unique()
    by_video = {v: df[df[group] == v] for v in videos}
    thr = []
    for _ in range(n):
        d = pd.concat([by_video[v] for v in rng.choice(videos, len(videos))])
        thr.append(pass_threshold(d[feat], d[criterion] == 1, fail_if, pct))
    return tuple(np.nanpercentile(thr, [2.5, 97.5]))
