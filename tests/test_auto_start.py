"""Auto start and "Another set" (bug of 6 Dec 2026, REPORT_NOTES).
Bug: the first squat set counted 11 reps; after "Another set" the second set counted 0. live_diag.csv
showed a FRESH engine, but the knee angle was measured in only 9 of 2703 frames (bone_length 1355,
low_visibility 1211): the references (bone lengths + body side) were measured where the body check
passed, and the set was done somewhere else (the user walked to the laptop to press "Start workout").
Fix: the person must stand still during the body check; a 3-2-1 countdown then starts the set by itself
(no walk to the laptop), and the references are measured again at "Go" over every hold + countdown frame.
Run:  pytest -v tests/test_auto_start.py"""
import sys
from pathlib import Path

import av
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera  # noqa: E402
import feedback_messages as fm  # noqa: E402
from live_engine import CHECK_HOLD_S, COUNTDOWN_S, LiveEngine  # noqa: E402
from test_live_engine import FPS, H, W, side_frame, wave  # noqa: E402

HOLD = int(round(CHECK_HOLD_S * FPS))
COUNT = int(round(COUNTDOWN_S * FPS))


def feed(eng, frames):
    """Frames through the engine; returns (all events, last result)."""
    events, res = [], None
    for f in frames:
        res = eng.update(f, W, H)
        events += res.events
    return events, res


def kinds(events):
    return [e.kind for e in events]


# ---------------------------------------------------------------- (b) countdown

def test_countdown_starts_when_checks_pass_and_set_starts_by_itself():
    eng = LiveEngine("squat", FPS)
    ev, res = feed(eng, [side_frame()] * HOLD)
    assert res.phase == "ready" and eng.countdown == pytest.approx(COUNTDOWN_S)
    assert [e.text for e in ev if e.kind == "countdown"] == [fm.COUNTDOWN[3]]
    ev2, res = feed(eng, [side_frame()] * (COUNT - 1))
    assert res.phase == "ready" and 0 < eng.countdown < 1
    assert [e.text for e in ev2 if e.kind == "countdown"] == [fm.COUNTDOWN[2], fm.COUNTDOWN[1]]
    ev3, res = feed(eng, [side_frame()])
    assert res.phase == "live" and kinds(ev3) == ["go"] and ev3[0].text == fm.COUNTDOWN["go"]
    assert eng.countdown is None and eng.counter.count == 0
    # counting works straight after the auto start
    feed(eng, [side_frame(k) for k in wave(3, 60)])
    assert eng.counter.count == 3


@pytest.mark.parametrize("failure", ["nobody", "bent", "two_people", "walks_away"])
def test_countdown_cancelled_when_a_check_fails_or_the_person_moves(failure):
    eng = LiveEngine("squat", FPS)
    feed(eng, [side_frame()] * (HOLD + FPS))           # 1 s into the countdown
    assert eng.phase == "ready"
    frame, n = side_frame(), 1
    if failure == "nobody":
        frame = None
    elif failure == "bent":
        frame = side_frame(knee=100)
    elif failure == "two_people":
        n = 2
    elif failure == "walks_away":
        frame = side_frame(x0=640 + 120)              # same pose, but 120 px (0.6 torso) to the side
    res = eng.update(frame, W, H, n)
    assert res.phase == "check" and eng.countdown is None
    assert "countdown_cancel" in kinds(res.events)
    # it waits again: the whole hold + countdown is needed before the set starts
    _, res = feed(eng, [side_frame()] * (HOLD + COUNT - 2))
    assert res.phase == "ready"
    _, res = feed(eng, [side_frame()] * 3)
    assert res.phase == "live"


def test_walking_never_passes_the_hold():
    """Side-on walking passes every body check item, but the person is not still: no countdown."""
    eng = LiveEngine("squat", FPS)
    _, res = feed(eng, [side_frame(x0=300 + 4 * i) for i in range(3 * FPS)])   # 4 px per frame = 120 px/s
    assert res.phase == "check" and res.hint == fm.SETUP["hold_still"]


def test_manual_start_still_works_during_the_countdown():
    eng = LiveEngine("squat", FPS)
    feed(eng, [side_frame()] * (HOLD + 5))
    eng.start()                                    # "Start workout" button
    assert eng.phase == "live" and eng.countdown is None


def test_auto_start_off_waits_for_start():
    eng = LiveEngine("squat", FPS, auto_start=False)
    _, res = feed(eng, [side_frame()] * (HOLD + COUNT + 30))
    assert res.phase == "ready" and res.hint == fm.SETUP["ready"]


def test_references_are_measured_again_at_go():
    """The references come from where the person stands when the set starts, not where the check began."""
    eng = LiveEngine("squat", FPS)
    feed(eng, [side_frame(bone=150)] * HOLD)       # check passes at one distance ...
    assert eng.an.refs[("hip", "knee", "ankle")][0] == pytest.approx(150, abs=1)
    feed(eng, [side_frame(bone=140)] * (COUNT + 1))    # ... the countdown frames are a little closer/farther
    assert eng.phase == "live"
    thigh = eng.an.refs[("hip", "knee", "ankle")][0]
    assert thigh == pytest.approx(140, abs=1)      # median over hold + countdown (mostly at 140)


# ---------------------------------------------------------------- (a) set -> Another set -> set

class FakePose:
    """Stands in for MediaPipe: returns the next synthetic skeleton."""

    def __init__(self, frames):
        self.frames = iter(frames)

    def detect(self, img):
        return next(self.frames), 1

    def close(self):
        pass


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class FakePlayer:
    def __init__(self):
        self.said = []

    def say(self, text):
        self.said.append(text)


def run_set(frames, monkeypatch, player):
    """One set through the app's real per-frame path (PosevoProcessor.recv), as after a Start camera /
    Another set: a NEW processor (streamlit-webrtc key = new set id), body check, countdown, auto start."""
    pose = FakePose(frames)
    monkeypatch.setattr(camera, "LivePose", lambda: pose)      # no model file needed
    proc = camera.PosevoProcessor("squat", "standard", player)
    clock = camera.time.monotonic
    img = av.VideoFrame.from_ndarray(np.zeros((H, W, 3), np.uint8), format="bgr24")
    for _ in frames:
        clock.t += 1 / FPS
        proc.recv(img)
    return proc


@pytest.fixture
def app_clock(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(camera.time, "monotonic", clock)
    return monkeypatch


def squat_set(n_reps, bone, x0=640):
    """Walk in (moving), stand still for the check + countdown, then n_reps squats; bone = body size in px."""
    walk = [side_frame(x0=300 + 4 * i, bone=bone) for i in range(FPS)]
    still = [side_frame(bone=bone, x0=x0)] * (HOLD + COUNT + 15)
    return walk + still + [side_frame(k, bone=bone, x0=x0) for k in wave(n_reps, 60)]


def test_first_set_then_another_set_both_count(app_clock):
    player = FakePlayer()
    first = run_set(squat_set(5, bone=150), app_clock, player)
    assert first.engine.phase == "live" and first.engine.counter.count == 5
    s1 = first.finish()
    assert s1["reps"] == 5 and s1["duration_s"] > 0
    # "Another set" (new processor), the 6 Dec bug scenario: the body check passes at one spot (bones
    # 150 px), the countdown starts, then the person walks to the spot where they squat, where the body
    # looks 1/3 smaller (100 px: outside the +-30% bone-length tolerance of the first spot). Before the
    # fix the references stayed at 150 px and the knee angle was rejected (bone_length): 0 reps.
    at_check = [side_frame(bone=150)] * (HOLD + FPS)                # 1 s into the countdown
    walk = [side_frame(x0=640 - 6 * i, bone=150 - i) for i in range(1, 51)]
    second = run_set(at_check + walk + squat_set(4, bone=100, x0=340)[FPS:], app_clock, player)
    assert second.engine is not first.engine
    assert second.engine.phase == "live" and second.engine.counter.count == 4
    assert second.engine.an.refs[("hip", "knee", "ankle")][0] == pytest.approx(100, abs=1)
    s2 = second.finish()
    assert s2["reps"] == 4
    # countdown spoken in both sets through the same audio queue; set 2's first countdown was cancelled
    seq = [fm.COUNTDOWN[k] for k in (3, 2, 1, "go")]
    assert player.said[:4] == seq and player.said[-4:] == seq
    assert player.said.count(fm.COUNTDOWN["go"]) == 2


def test_old_references_would_reject_the_second_spot():
    """Evidence for the cause: with the references of the check spot (150 px), every knee angle at the
    squat spot (100 px) is rejected as bone_length, and nothing is counted."""
    eng = LiveEngine("squat", FPS, auto_start=False)
    feed(eng, [side_frame(bone=150)] * (HOLD + 5))
    eng.start()
    eng.an.refs[("hip", "knee", "ankle")] = (150.0, 150.0)       # as before the fix: no new measurement
    feed(eng, [side_frame(k, bone=100, x0=340) for k in wave(4, 60)])
    d = eng.diagnostics()
    assert eng.counter.count == 0 and d["reasons"].get("bone_length", 0) > 0.9 * d["frames"]
    assert d["ref_lengths"] == [150, 150] and d["live_lengths_median"] == [100, 100]


def test_snapshot_carries_the_countdown_for_the_overlay(app_clock):
    frames = [side_frame()] * (HOLD + 10)
    proc = run_set(frames, app_clock, FakePlayer())
    assert proc.snapshot["phase"] == "ready" and 0 < proc.snapshot["countdown"] <= COUNTDOWN_S
