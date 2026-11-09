"""Every calibrated criterion must have an English correction message (decision 15).  Run:  pytest -v"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feedback_messages import CORRECTIONS, correction  # noqa: E402


def test_every_squat_criterion_has_a_message():
    criteria = json.loads((ROOT / "outputs" / "squat_thresholds.json").read_text())["criteria"]
    assert set(criteria) == set(CORRECTIONS["squat"])


def test_every_push_up_error_has_a_message():
    errors = json.loads((ROOT / "outputs" / "push_up_thresholds.json").read_text())["errors"]
    assert set(errors) == set(CORRECTIONS["push_up"])


def test_every_lunge_criterion_has_a_message():
    criteria = json.loads((ROOT / "outputs" / "lunge_thresholds.json").read_text())["criteria"]
    assert set(criteria) == set(CORRECTIONS["lunge"])


def test_every_deadlift_error_has_a_message():
    errors = json.loads((ROOT / "outputs" / "deadlift_thresholds.json").read_text())["errors"]
    assert set(errors) == set(CORRECTIONS["deadlift"])


def test_every_shoulder_error_has_a_message():
    errors = json.loads((ROOT / "outputs" / "shoulder_thresholds.json").read_text())["errors"]
    assert set(errors) == set(CORRECTIONS["shoulder"])


def test_conservative_shoulder_checks_are_mild_cues():
    """Decision 24: depth and asymmetry use the conservative CI end and are 'advice'."""
    errors = json.loads((ROOT / "outputs" / "shoulder_thresholds.json").read_text())["errors"]
    for name in ("not_low_enough", "asymmetry"):
        e = errors[name]
        assert e["conservative"] and e["threshold_online"] == e["ci_high"]
        assert CORRECTIONS["shoulder"][name][1] == "advice"


def test_messages_are_short_ascii_english():
    for exercise, items in CORRECTIONS.items():
        for criterion, (text, severity) in items.items():
            assert text.isascii() and len(text.split()) <= 6 and severity in ("advice", "warning")
            assert correction(exercise, criterion) == text
