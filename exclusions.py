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
    by_hash = defaultdict(list)
    for p in sorted((MENDELEY_DIR / exercise).rglob("*.mp4")):
        by_hash[md5(p)].append(p)
    return tuple(tuple(g) for g in by_hash.values() if len(g) > 1)


def excluded_files(exercise):
    return {p for group in duplicate_groups(exercise) for p in group}


if __name__ == "__main__":
    for ex in MENDELEY_EXERCISES:
        for group in duplicate_groups(ex):
            print(ex, " = ".join(str(p.relative_to(MENDELEY_DIR / ex)) for p in group))
