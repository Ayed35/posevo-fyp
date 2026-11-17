"""Audio rules of decision 32: one thread, no overlap, latest cue wins, no repeat within REPEAT_S;
every message has a readable clip name.  Run:  pytest -v"""
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import feedback_messages as fm  # noqa: E402
from audio import AudioPlayer, _write_wav, all_messages, beep, clip_path, read_wav  # noqa: E402


def wait_until(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end and not cond():
        time.sleep(0.01)


def test_same_cue_not_repeated_within_repeat_time():
    played = []
    p = AudioPlayer(repeat_s=0.5, play_fn=played.append)
    p.say("Go lower")
    wait_until(lambda: played)
    p.say("Go lower")
    time.sleep(0.1)
    assert played == ["Go lower"]
    time.sleep(0.5)
    p.say("Go lower")
    wait_until(lambda: len(played) == 2)
    assert played == ["Go lower", "Go lower"]


def test_latest_cue_wins_and_no_overlap():
    played, busy, overlap = [], threading.Lock(), []

    def slow(text):
        if not busy.acquire(blocking=False):
            overlap.append(text)
            return
        played.append(text)
        time.sleep(0.3)
        busy.release()

    p = AudioPlayer(play_fn=slow)
    p.say("first")
    wait_until(lambda: played)
    for t in ("a", "b", "latest"):        # queued while 'first' is still playing
        p.say(t)
    wait_until(lambda: len(played) == 2, 1.5)
    assert played == ["first", "latest"] and not overlap


def test_muted_player_is_silent():
    played = []
    p = AudioPlayer(play_fn=played.append)
    p.muted = True
    p.say("Go lower")
    time.sleep(0.1)
    assert played == []


def test_every_correction_is_a_clip_and_names_change_with_the_text():
    texts = all_messages()
    for items in fm.CORRECTIONS.values():
        assert all(t in texts for t, _ in items.values())
    assert clip_path("Go lower") != clip_path("Go lower!")      # admin edit -> new clip
    assert clip_path("Go lower") == clip_path("Go lower")


def test_beep_fallback_is_a_valid_wav(tmp_path):
    path = tmp_path / "b.wav"
    _write_wav(path, beep(), 22050)
    x, rate = read_wav(path)
    assert rate == 22050 and len(x) > 1000 and np.abs(x).max() <= 1
    assert read_wav(tmp_path / "missing.wav") is None


def test_tips_and_labels_cover_every_check():
    for ex, items in fm.CORRECTIONS.items():
        assert set(fm.TIPS[ex]) == set(items) == set(fm.CHECK_LABELS[ex])
        assert len(fm.CAMERA_PLACEMENT[ex]) == 3 and ex in fm.EXERCISE_NAMES


def test_perf_row_has_numbers_only(tmp_path):
    from perf_log import FIELDS, append_perf, perf_row
    row = perf_row("squat", [10.0] * 90 + [40.0] * 10, active_s=4.0)
    assert set(row) == set(FIELDS) and row["frames"] == 100 and row["mean_fps"] == 25.0
    assert row["proc_ms_p50"] == 10.0 and row["proc_ms_p95"] == 40.0
    path = tmp_path / "perf.csv"
    append_perf(row, path)
    append_perf(row, path)
    lines = path.read_text().splitlines()
    assert lines[0].split(",") == FIELDS and len(lines) == 3
