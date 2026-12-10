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


def alex_persons():
    table = pd.read_csv(PROJECT_DIR / "alex_persons.csv")
    return [sorted(g["lateral_video"].astype(int)) for _, g in table.groupby("person_id")]


def split_groups(groups, rng, test_fraction=TEST_FRACTION):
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
    return [c for c in sheet.columns if c.strip().endswith(("F", "L")) and sheet[c].nunique() == 2]


def alex_split(rng):
    sheets = [pd.read_excel(DATASET_DIR / f) for f in ALEX_SHEETS]
    lateral = {int(v) for x in sheets for v in x["Num Video Lateral"]}
    persons = alex_persons()
    grouped = {v for g in persons for v in g}
    assert lateral <= grouped, f"videos without a person group: {sorted(lateral - grouped)}"

    def worst_deviation(test_videos):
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
        train, test = split_groups([tuple(g) for g in persons], rng)
        dev = worst_deviation({v for g in test for v in g})
        if best is None or dev < best[0]:
            best = (dev, train, test)
    dev, train, test = best
    return {"max_deviation": round(dev, 3),
            "train_persons": [list(g) for g in train], "test_persons": [list(g) for g in test],
            "train": sorted(v for g in train for v in g), "test": sorted(v for g in test for v in g)}


def deadlift_split(rng):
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
