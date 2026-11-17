"""Final thresholds after decision 34 (specificity first for the ALEX-calibrated checks), decision 24 (weak
checks: conservative CI end + advice) and the deadlift check on correct lifts.  Run:  pytest -v"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import feedback_messages as fm  # noqa: E402
from calibration import flagged_pct, pass_threshold  # noqa: E402

OUT = ROOT / "outputs"
SQUAT = json.loads((OUT / "squat_thresholds.json").read_text())["criteria"]
LUNGE = json.loads((OUT / "lunge_thresholds.json").read_text())["criteria"]
PASS_RULE = {"squat": ["hips_below_knees", "hips_backwards", "feet_flat", "hips_knees_together"],
             "lunge": ["front_knee_90"]}
MILD = {"squat": ["forward_trunk_lean"], "lunge": ["back_knee_low", "straight_back"]}


def test_pass_threshold_lets_through_90_percent_of_passed():
    x = np.arange(100.0)
    passed = np.ones(100, bool)
    assert pass_threshold(x, passed, "above") == pytest.approx(89.1)
    assert flagged_pct(x, pass_threshold(x, passed, "above"), "above") == pytest.approx(10.0)
    assert flagged_pct(x, pass_threshold(x, passed, "below"), "below") == pytest.approx(10.0)


@pytest.mark.parametrize("exercise, data, csv", [("squat", SQUAT, "squat_rep_features.csv"),
                                                 ("lunge", LUNGE, "lunge_rep_features.csv")])
def test_decision_34_checks_use_the_90_percent_rule_on_train(exercise, data, csv):
    reps = pd.read_csv(OUT / csv)
    for c in PASS_RULE[exercise]:
        d = data[c]
        x = reps[f"{d['feature']}_online"]
        expected = pass_threshold(x, reps[c] == 1, d["fail_if"])
        assert d["rule"] == "pass_p90" and d["threshold"] == pytest.approx(expected)
        assert d["pass_flagged_%"] <= 11 and d["ci_low"] <= d["threshold"] <= d["ci_high"]
        assert d["separation"] >= 0.7


@pytest.mark.parametrize("exercise, data", [("squat", SQUAT), ("lunge", LUNGE)])
def test_weak_checks_keep_conservative_threshold_and_advice(exercise, data):
    """Decision 24 unchanged: AUC < 0.7 -> conservative CI end + advice. Squat trunk lean stays because it
    flags at most 20% of trainer-passed reps (decision 34)."""
    for c in MILD[exercise]:
        d = data[c]
        edge = d["ci_high"] if d["fail_if"] == "above" else d["ci_low"]
        assert d["rule"] == "conservative_ci_end" and d["threshold"] == edge and d["separation"] < 0.7
        assert fm.CORRECTIONS[exercise][c][1] == "advice"
    assert SQUAT["forward_trunk_lean"]["pass_flagged_%"] <= 20


def test_previous_thresholds_are_kept_for_the_report():
    assert SQUAT["feet_flat"]["threshold_previous"] == pytest.approx(10.841, abs=1e-3)
    assert SQUAT["hips_knees_together"]["threshold_previous"] == pytest.approx(0.0716, abs=1e-4)
    assert LUNGE["front_knee_90"]["threshold_previous"] == pytest.approx(76.563, abs=1e-3)


def test_deadlift_checks_flag_at_most_20_percent_of_correct_lifts():
    d = json.loads((OUT / "deadlift_thresholds.json").read_text())["errors"]
    corr = pd.read_csv(OUT / "deadlift_rep_features.csv").query("`class` == 'conv_corr'")
    for e, r in d.items():
        assert flagged_pct(corr[f"{r['feature']}_online"], r["threshold"], r["fail_if"]) <= 20, e
