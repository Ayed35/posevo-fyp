"""Mendeley files excluded because they are byte-identical (md5) to another file: the same video
labelled both good and bad, or filed under two different subjects. Every copy is excluded,
because we cannot know which label or subject is the true one.
The list is regenerated from the files (not typed by hand), so it is reproducible:
    python exclusions.py      # prints every duplicate group
"""
import hashlib
from collections import defaultdict
from functools import lru_cache

from config import MENDELEY_DIR

MENDELEY_EXERCISES = ("push_up", "shoulder", "squat")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=None)
def duplicate_groups(exercise):
    """Groups (tuples of paths) of byte-identical files, checked across all views and labels."""
    by_hash = defaultdict(list)
    for p in sorted((MENDELEY_DIR / exercise).rglob("*.mp4")):
        by_hash[md5(p)].append(p)
    return tuple(tuple(g) for g in by_hash.values() if len(g) > 1)


def excluded_files(exercise):
    """Set of paths to skip for this exercise (all copies of every duplicate group)."""
    return {p for group in duplicate_groups(exercise) for p in group}


if __name__ == "__main__":
    for ex in MENDELEY_EXERCISES:
        for group in duplicate_groups(ex):
            print(ex, " = ".join(str(p.relative_to(MENDELEY_DIR / ex)) for p in group))
