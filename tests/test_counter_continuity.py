"""Counter continuity (bug of 24 Nov 2026: on the webcam the squat counter stopped after 2 reps).
The counter must keep counting over a whole set, the state must go back to 'up' after every rep, and
a failure in the rep evaluation (form checks) or in the frame processing must NEVER stop the counting.
Run:  pytest -v tests/test_counter_continuity.py"""
import sys
from pathlib import Path

import av
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera  # noqa: E402
import perf_log  # noqa: E402
from live_engine import CHECK_HOLD_S, LiveEngine  # noqa: E402
from test_live_engine import H, W, side_frame, wave  # noqa: E402


def engine_after_body_check(fps):
    """As in the app: body check on a standing person -> ready -> 'Start workout'."""
    eng = LiveEngine("squat", fps)
    for _ in range(int(CHECK_HOLD_S * fps) + 1):
        res = eng.update(side_frame(), W, H)
    assert res.phase == "ready"
    eng.fps = fps
    eng.start()
    return eng


def one_rep(fps, low=60, period_s=2.4, pause_s=0.5):
    """Knee angles of ONE squat (standing pause, down, up)."""
    return wave(1, low, period_s=period_s, fps=fps, pause_s=pause_s)[:-int(fps)]


@pytest.mark.parametrize("fps", [30.0, 15.0])
def test_ten_reps_in_a_row_all_counted_and_state_back_to_up(fps):
    eng = engine_after_body_check(fps)
    for i in range(10):
        for k in one_rep(fps):
            eng.update(side_frame(k), W, H)
        for _ in range(int(0.5 * fps)):            # standing between reps
            eng.update(side_frame(175), W, H)
        assert eng.counter.count == i + 1, f"rep {i + 1} not counted"
        assert eng.counter.state == "up", f"state after rep {i + 1}: {eng.counter.state}"
        assert not eng.pending, "rep evaluation still waiting"
        assert len(eng.rep_quality) == i + 1        # every rep was evaluated
    assert eng.eval_errors == []
    s = eng.summary()
    assert s["reps"] == 10 and s["clean_reps"] + s["correction_reps"] == 10 and s["unchecked_reps"] == 0


def test_ten_reps_with_tracking_gaps_and_jitter():
    """Webcam-like signal: +-2 deg jitter, one frame in 8 without a person."""
    rng = np.random.default_rng(1)
    eng = engine_after_body_check(30.0)
    knees = wave(10, 60) + [175] * 30
    for i, k in enumerate(knees):
        eng.update(None if i % 8 == 7 else side_frame(k + rng.normal(0, 2)), W, H)
    assert eng.counter.count == 10
    assert eng.counter.state == "up"
    assert len(eng.rep_quality) == 10 and eng.eval_errors == []
    d = eng.diagnostics()
    assert d["reasons"]["no_person"] == sum(1 for i in range(len(knees)) if i % 8 == 7)
    assert d["reps"] == 10 and len(d["rep_end_frames"]) == 10


def test_failing_rep_evaluation_never_stops_the_counter():
    eng = engine_after_body_check(30.0)

    def broken(*args, **kwargs):
        raise ValueError("simulated failure in the rep evaluation")

    eng.an.rep_checks = broken
    for k in wave(10, 60) + [175] * 30:
        eng.update(side_frame(k), W, H)
    assert eng.counter.count == 10
    assert eng.counter.state == "up"
    assert eng.rep_quality == ["unchecked"] * 10
    assert len(eng.eval_errors) == 10
    s = eng.summary()
    assert (s["reps"], s["clean_reps"], s["correction_reps"], s["unchecked_reps"]) == (10, 0, 0, 10)


def test_recv_exception_is_logged_and_stream_continues(caplog):
    """An exception in the video callback used to stop streamlit-webrtc's worker silently."""
    proc = camera.PosevoProcessor.__new__(camera.PosevoProcessor)   # no camera, no model
    proc.exercise, proc.frame_errors = "squat", 0
    proc.log = camera.get_logger()
    calls = []

    def process(frame):
        calls.append(frame)
        if len(calls) == 1:
            raise RuntimeError("simulated failure in frame processing")
        return "processed"

    proc._process = process
    frame = av.VideoFrame.from_ndarray(np.zeros((8, 8, 3), np.uint8), format="bgr24")
    proc.log.addHandler(caplog.handler)
    try:
        assert proc.recv(frame) is frame            # failed frame: shown unchanged, no exception
        assert proc.recv(frame) == "processed"      # the next frame is processed normally
    finally:
        proc.log.removeHandler(caplog.handler)
    assert proc.frame_errors == 1
    assert "simulated failure in frame processing" in caplog.text


def test_live_diag_row_is_numbers_only(tmp_path):
    eng = engine_after_body_check(30.0)
    for k in wave(2, 60):
        eng.update(side_frame(k), W, H)
    row = perf_log.append_diag("squat", {**eng.diagnostics(), "frame_errors": 0}, path=tmp_path / "d.csv")
    assert set(row) == set(perf_log.DIAG_FIELDS)
    assert row["reps"] == 2 and '"ok"' in row["reasons"]
