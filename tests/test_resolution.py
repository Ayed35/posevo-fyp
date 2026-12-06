"""Finding 6 (6 Dec 2026): the browser's WebRTC encoder chooses the frame size that reaches Python and can
change it during a set (webcam sets 22:46 / 22:47: reference thigh/shin 68-72 px, set median 107 px,
~1.5x = e.g. 640x360 -> 960x540). The bone-length check (+-30%, decision 8) in pixels then rejected every
angle and the counter stopped. Fix: landmarks scaled to a fixed frame height (live_engine.REF_HEIGHT)
before the engine. Run:  pytest -v tests/test_resolution.py"""
import sys
from pathlib import Path

import av
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera  # noqa: E402
from live_engine import CHECK_HOLD_S, COUNTDOWN_S, LiveEngine, to_ref_height  # noqa: E402
from signal_utils import check_angle  # noqa: E402
from test_auto_start import FakePlayer, FakePose  # noqa: E402
from test_live_engine import FPS, H, W, side_frame, wave  # noqa: E402

HOLD = int(round(CHECK_HOLD_S * FPS))
COUNT = int(round(COUNTDOWN_S * FPS))
KNEE = ("hip", "knee", "ankle")


def at_size(frame, width, height):
    """The same body as side_frame() (drawn for 1280x720), seen in a width x height video."""
    s = height / H
    return {k: (x * s, y * s, v) for k, (x, y, v) in frame.items()}


def test_pixel_lengths_change_with_resolution_and_old_check_rejects():
    """The cause: same person, same place; only the resolution changes -> pixel lengths x1.5 -> bone_length."""
    small, big = at_size(side_frame(), 640, 360), at_size(side_frame(), 960, 540)
    ref = (75.0, 75.0)                                   # thigh/shin measured at 640x360 (150 px at 720p / 2)
    assert check_angle(small, "l", KNEE, ref, "ankle")[1] == "ok"
    assert check_angle(big, "l", KNEE, ref, "ankle")[1] == "bone_length"      # 112.5 px: +50%


def test_scaling_to_ref_height_keeps_angles_and_lengths():
    f = side_frame(knee=100)
    for w, h in ((640, 360), (960, 540), (1920, 1080)):
        g, gw, gh = to_ref_height(at_size(f, w, h), w, h)
        assert gh == 720 and gw == pytest.approx(1280)
        for name in f:
            assert g[name][:2] == pytest.approx(f[name][:2])
        assert check_angle(g, "l", KNEE)[0] == pytest.approx(check_angle(f, "l", KNEE)[0])


def test_resolution_change_mid_set_counting_continues():
    """Body check + countdown + first reps at 640x360, then the stream switches to 960x540."""
    eng = LiveEngine("squat", FPS)
    for _ in range(HOLD + COUNT + 5):
        eng.update(at_size(side_frame(), 640, 360), 640, 360)
    assert eng.phase == "live"
    for k in wave(3, 60):
        eng.update(at_size(side_frame(k), 640, 360), 640, 360)
    assert eng.counter.count == 3
    for k in wave(4, 60):
        eng.update(at_size(side_frame(k), 960, 540), 960, 540)
    assert eng.counter.count == 7
    d = eng.diagnostics()
    assert d["reasons"].get("bone_length", 0) == 0
    assert d["check_frame_size"] == "640x360"
    assert "640x360>960x540" in d["frame_size_per_block"] and d["frame_size_per_block"][-1] == "960x540"
    assert d["ref_lengths"] == [150, 150] and d["live_lengths_median"] == [150, 150]   # REF_HEIGHT units


def test_resolution_change_through_the_app_frame_path(monkeypatch):
    """Same, through PosevoProcessor.recv (real image sizes, fake pose)."""
    sizes = [(640, 360)] * (HOLD + COUNT + 5 + len(wave(3, 60))) + [(960, 540)] * len(wave(4, 60))
    knees = [175] * (HOLD + COUNT + 5) + wave(3, 60) + wave(4, 60)
    frames = [at_size(side_frame(k), w, h) for k, (w, h) in zip(knees, sizes)]
    pose = FakePose(frames)
    monkeypatch.setattr(camera, "LivePose", lambda: pose)
    t = [1000.0]
    monkeypatch.setattr(camera.time, "monotonic", lambda: t[0])
    proc = camera.PosevoProcessor("squat", "standard", FakePlayer())
    for w, h in sizes:
        t[0] += 1 / FPS
        proc.recv(av.VideoFrame.from_ndarray(np.zeros((h, w, 3), np.uint8), format="bgr24"))
    assert proc.engine.counter.count == 7 and proc.frame_errors == 0
    s = proc.finish()
    assert s["reps"] == 7
