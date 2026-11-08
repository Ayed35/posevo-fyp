"""Leakage checks on splits.json (decision 13).  Run:  pytest -v"""
import json
from pathlib import Path

import pytest

SPLITS = Path(__file__).resolve().parents[1] / "splits.json"
splits = json.loads(SPLITS.read_text())


@pytest.mark.parametrize("key", ["mendeley_subjects", "alex_lateral_videos", "deadlift_originals"])
def test_train_and_test_do_not_overlap(key):
    assert not set(map(str, splits[key]["train"])) & set(map(str, splits[key]["test"]))


def test_alex_person_never_in_both_parts():
    a = splits["alex_lateral_videos"]
    for group in a["train_persons"] + a["test_persons"]:
        parts = {"test" if v in a["test"] else "train" for v in group}
        assert len(parts) == 1


def test_deadlift_split_has_no_flipped_ids():
    # flipped copies follow their original, so only original ids are stored
    d = splits["deadlift_originals"]
    assert not any(o.endswith("_flipped") for o in d["train"] + d["test"])
