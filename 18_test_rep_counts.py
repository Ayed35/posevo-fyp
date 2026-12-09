"""Step 18: repetition counter on the 12 Mendeley TEST videos vs Ayed's manual counts (report 5.3, Table 5.3-D).

Method fixed in advance (CLAUDE.md "Next session", 9 Dec 2026), run ONCE after data/manual_counts_test.csv was
filled in and committed (047d795); nothing is changed afterwards:
- each video goes through live_engine.LiveEngine exactly as 17_final_evaluation.live_replay (offline references =
  video medians, frames scaled to REF_HEIGHT 720, sensitivity "standard"); counted = eng.counter.count;
- per exercise: exact matches, MAE, count accuracy = 1 - sum|counted - manual| / sum manual (as 07).
Comparison columns: (a) the train figures of 07 (outputs/rep_count_results.csv: 07 runs count_reps on the
offline signal, not LiveEngine); (b) supplementary, decided before this run: the same LiveEngine replay on the
16 train videos of data/manual_rep_counts.csv, so train and test are compared with the same code path.
Outputs: outputs/final_eval/test_rep_counts.csv, train_liveengine_rep_counts.csv, rep_counts_summary.csv"""
import importlib.util

import pandas as pd

from config import MENDELEY_DIR, OUTPUT_DIR, PROJECT_DIR

spec = importlib.util.spec_from_file_location("final_eval", PROJECT_DIR / "17_final_evaluation.py")
fe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fe)          # only definitions run on import (main() is behind __name__ == "__main__")


def replay_counts(truth):
    rows = []
    for t in truth.itertuples():
        view = fe.MENDELEY_VIEW[t.exercise]
        eng = fe.live_replay(t.exercise, MENDELEY_DIR / t.exercise / t.quality / view / t.file)
        rows.append({"exercise": t.exercise, "quality": t.quality, "file": t.file, "manual": int(t.manual_count),
                     "confidence": t.confidence, "counted": eng.counter.count,
                     "error": eng.counter.count - int(t.manual_count), "incomplete": eng.incomplete_count})
    return pd.DataFrame(rows)


def summarise(d, label):
    out = []
    for ex, g in d.groupby("exercise", sort=False):
        out.append({"set": label, "exercise": ex, "videos": len(g), "exact": int((g.error == 0).sum()),
                    "mae": g.error.abs().mean(), "true": int(g.manual.sum()), "counted": int(g.counted.sum()),
                    "count_accuracy_%": 100 * (1 - g.error.abs().sum() / g.manual.sum())})
    return out


test = replay_counts(pd.read_csv(PROJECT_DIR / "data" / "manual_counts_test.csv"))
train_live = replay_counts(pd.read_csv(PROJECT_DIR / "data" / "manual_rep_counts.csv").dropna(subset=["manual_count"]))
train07 = pd.read_csv(OUTPUT_DIR / "rep_count_results.csv").dropna(subset=["manual"])

fe.OUT.mkdir(exist_ok=True)
test.to_csv(fe.OUT / "test_rep_counts.csv", index=False)
train_live.to_csv(fe.OUT / "train_liveengine_rep_counts.csv", index=False)
summary = pd.DataFrame(summarise(test, "test LiveEngine") + summarise(train_live, "train LiveEngine")
                       + summarise(train07, "train 07 (count_reps)"))
summary.to_csv(fe.OUT / "rep_counts_summary.csv", index=False)

print("Test videos (LiveEngine replay):")
print(test.to_string(index=False))
print("\nTrain videos (same LiveEngine replay, supplementary):")
print(train_live.to_string(index=False))
print("\nSummary:")
print(summary.round(2).to_string(index=False))
print("\nSaved: outputs/final_eval/test_rep_counts.csv, train_liveengine_rep_counts.csv, rep_counts_summary.csv")
