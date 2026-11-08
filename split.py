"""Train/test split for every dataset, made ONCE before any calibration (CLAUDE.md decision 13).
Calibration uses train only; test is not touched until Sprint 5 (evaluation).
- Mendeley (push-up, shoulder, squat): by subject number, one split shared by the three exercises.
- ALEX-GYM-1 (squat, lunges): by person. The dataset has no subject column, so persons were
  identified by visual inspection of the lateral frames (ALEX_PERSONS below). Look-alikes that
  could not be told apart were merged into one group: a coarser group can only reduce leakage.
  Stratified group split: some criteria fail in few reps of few persons (squat "lower back
  neutral": 20/295), so a plain random split can leave almost none in train. ALEX_TRIES seeded
  person splits are drawn and the one whose test share of failed reps is closest to 30% for every
  criterion is kept. Only the trainer labels are used, never the angles, so the test set stays blind.
- Deadlift (Grymyr & Lawal): only 2 performers, so by original video, stratified by class; the
  `_flipped` copy always goes with its original.
Run:  python split.py      -> splits.json
"""
import json
import random
import re
from collections import Counter

import pandas as pd

from config import DATASET_DIR, DEADLIFT_DIR, MENDELEY_DIR, PROJECT_DIR

SEED = 42
TEST_FRACTION = 0.30
ALEX_TRIES = 2000
ALEX_SHEETS = ("squat.xlsx", "lunges.xlsx")

# ALEX lateral video numbers ("Num Video Lateral") of the same person. Squat and lunges share the
# numbering (same person at the same number in both sheets). Checked on 2026-11-08 from contact
# sheets of the first frame of every lateral video; the same clothing is NOT assumed to be the same
# person (one camo shirt is worn by three different men: 96-100, 102-106, 114-118).
ALEX_PERSONS = [
    [2], [4], [6], [8], [10], [12], [14, 16], [18, 20], [22],
    [24, 26, 74],          # gradient shirt + shorts; face hidden in 26, merged to be safe
    [28, 30], [32], [34], [36], [38], [40], [42], [44], [46], [48],
    [50, 78],              # curly-haired boy, very likely the same person
    [52, 54, 56], [58], [60], [62], [64], [66], [68], [70], [72], [76], [80], [82], [84], [86], [88],
    [90, 92, 94], [96, 98, 100], [102, 104, 106], [108, 110, 112], [114, 116, 118], [120, 122, 124],
]


def split_groups(groups, rng, test_fraction=TEST_FRACTION):
    """Shuffle the groups and put whole groups into test until test_fraction of the groups is reached."""
    groups = sorted(groups)
    rng.shuffle(groups)
    n_test = round(test_fraction * len(groups))
    return sorted(groups[n_test:]), sorted(groups[:n_test])


def mendeley_split(rng):
    subjects = sorted({re.search(r"subject_(\d+)", p.name).group(1)
                       for p in MENDELEY_DIR.rglob("subject_*.mp4")})
    train, test = split_groups(subjects, rng)
    return {"train": train, "test": test}


def alex_criteria(sheet):
    """Trainer criteria columns of an ALEX sheet: binary columns whose name ends with F or L (view)."""
    return [c for c in sheet.columns if c.strip().endswith(("F", "L")) and sheet[c].nunique() == 2]


def alex_split(rng):
    sheets = [pd.read_excel(DATASET_DIR / f) for f in ALEX_SHEETS]
    lateral = {int(v) for x in sheets for v in x["Num Video Lateral"]}
    grouped = {v for g in ALEX_PERSONS for v in g}
    assert lateral <= grouped, f"videos without a person group: {sorted(lateral - grouped)}"

    def worst_deviation(test_videos):
        """Largest |test share - TEST_FRACTION| over all reps and all failed-rep sets of both sheets."""
        dev = 0.0
        for x in sheets:
            in_test = x["Num Video Lateral"].isin(test_videos)
            dev = max(dev, abs(in_test.mean() - TEST_FRACTION))
            for c in alex_criteria(x):
                failed = x[c] == x[c].min()
                dev = max(dev, abs(in_test[failed].mean() - TEST_FRACTION))
        return dev

    best = None
    for _ in range(ALEX_TRIES):
        train, test = split_groups([tuple(g) for g in ALEX_PERSONS], rng)
        dev = worst_deviation({v for g in test for v in g})
        if best is None or dev < best[0]:
            best = (dev, train, test)
    dev, train, test = best
    return {"max_deviation": round(dev, 3),
            "train_persons": [list(g) for g in train], "test_persons": [list(g) for g in test],
            "train": sorted(v for g in train for v in g), "test": sorted(v for g in test for v in g)}


def deadlift_split(rng):
    """Original video id (file name without _flipped); split per class so each class keeps ~70/30."""
    originals = sorted({p.stem.removesuffix("_flipped") for p in DEADLIFT_DIR.glob("*.mp4")})
    train, test = [], []
    for cls in sorted({o.rsplit("_", 1)[0] for o in originals}):
        tr, te = split_groups([o for o in originals if o.rsplit("_", 1)[0] == cls], rng)
        train += tr
        test += te
    return {"train": sorted(train), "test": sorted(test)}


if __name__ == "__main__":
    splits = {"seed": SEED, "test_fraction": TEST_FRACTION,
              "mendeley_subjects": mendeley_split(random.Random(SEED)),
              "alex_lateral_videos": alex_split(random.Random(SEED)),
              "deadlift_originals": deadlift_split(random.Random(SEED))}
    (PROJECT_DIR / "splits.json").write_text(json.dumps(splits, indent=1))

    m = splits["mendeley_subjects"]
    print(f"Mendeley subjects: train {len(m['train'])}, test {len(m['test'])}: {m['test']}")
    a = splits["alex_lateral_videos"]
    print(f"ALEX persons: train {len(a['train_persons'])}, test {len(a['test_persons'])},",
          f"worst deviation from {TEST_FRACTION}: {a['max_deviation']}")
    for f in ALEX_SHEETS:
        x = pd.read_excel(DATASET_DIR / f)
        x["part"] = x["Num Video Lateral"].map(lambda v: "test" if v in a["test"] else "train")
        print(f"  {f}: reps {x['part'].value_counts().to_dict()}")
        for c in alex_criteria(x):
            fails = x[x[c] == x[c].min()].groupby("part").size().to_dict()
            print(f"    fails of '{c[:45]}': {fails}")
    d = splits["deadlift_originals"]
    print(f"Deadlift originals: train {len(d['train'])}, test {len(d['test'])};",
          "test per class:", dict(Counter(o.rsplit("_", 1)[0] for o in d["test"])))
    print("Saved: splits.json")
