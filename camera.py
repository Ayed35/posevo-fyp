"""Per-frame processing of the webcam stream (decision 31), used by app.py through streamlit-webrtc.
Each frame: mirror -> PoseLandmarker (VIDEO mode) -> LiveEngine (body check / live analysis) ->
audio cue for new corrections -> skeleton + HUD drawn with OpenCV/PIL -> frame returned to the browser.
No frame is stored anywhere: the image only lives in memory for the duration of recv().
The Streamlit script reads `snapshot` (a dict replaced atomically every frame) and sets the control
flags (start_requested, paused, muted, end_requested); the engine itself is only touched here."""
import threading
import time
from collections import deque

import av
import numpy as np
from streamlit_webrtc import VideoProcessorBase

import feedback_messages as fm
from app_log import get_logger
from live_engine import LiveEngine
from live_pose import LivePose
from overlay import draw_hud, draw_skeleton
from perf_log import append_diag, append_perf, perf_row

BANNER_S = 2.5     # a feedback banner stays this long
PULSE_S = 0.35     # rep counter "pop" after a counted rep (drawing only)
FLASH_S = 0.5      # lime frame border after a clean rep (drawing only)
GO_S = 0.8         # "GO" stays on the video this long after the countdown (drawing only)
RTC_CONFIGURATION = {"iceServers": []}   # localhost only, no external STUN/TURN server (decision 31)
# One requested camera resolution (ideal = never fails on a camera that cannot do it). This fixes the CAPTURE
# only: the browser's WebRTC encoder still chooses the size it sends (a 1280x720 source arrived as 640x360 in
# Chromium) and may change it during a set (finding 6). The engine does not depend on it: live_engine scales
# every frame's landmarks to a fixed height (REF_HEIGHT) before the bone-length check.
MEDIA_CONSTRAINTS = {"video": {"width": {"ideal": 1280}, "height": {"ideal": 720}, "aspectRatio": {"ideal": 16 / 9},
                               "frameRate": {"ideal": 30}},
                     "audio": False}


class PosevoProcessor(VideoProcessorBase):
    def __init__(self, exercise, sensitivity="standard", player=None):
        self.exercise = exercise
        self.engine = LiveEngine(exercise, fps=30.0, sensitivity=sensitivity)
        self.pose = LivePose()
        self.player = player
        self.lock = threading.Lock()
        self.paused = False
        self.muted = False
        self.start_requested = False
        self.started_at = None
        self.paused_s = 0.0
        self._pause_t0 = None
        self._times = deque(maxlen=30)
        self._banner = None       # (text, severity, reason, until)
        self._banner_t0 = 0.0     # when the current banner appeared (slide-in)
        self._count_t = -1e9      # when the counter last went up (pulse)
        self._flash_t = -1e9      # when the last clean rep was evaluated (frame flash)
        self._go_t = -1e9         # when the countdown reached "Go" (auto start)
        self.latency_ms = deque(maxlen=300)     # processing time per frame, recent (display)
        self.live_ms = []         # processing time of every frame of the set (live, not paused): perf_log
        self._logged = False
        self.frame_errors = 0     # frames whose processing raised (logged; the stream keeps running)
        self.log = get_logger()
        self.snapshot = {"phase": "check", "count": 0, "checks": {}, "hint": None, "fps": 0.0,
                         "check_state": {}, "rep_quality": [], "progress": 0.0}

    # ----- controls (called from the Streamlit script thread)

    def set_paused(self, paused):
        with self.lock:
            if paused and not self.paused:
                self._pause_t0 = time.monotonic()
            elif not paused and self.paused and self._pause_t0 is not None:
                self.paused_s += time.monotonic() - self._pause_t0
            self.paused = paused

    def finish(self):
        """Statistics of the set (decision 29: numbers only)."""
        with self.lock:
            duration = 0.0
            if self.started_at is not None:
                end = self._pause_t0 if self.paused and self._pause_t0 else time.monotonic()
                duration = end - self.started_at - self.paused_s
            s = self.engine.summary(round(duration, 1)) if self.engine.phase == "live" else None
            live_ms = list(self.live_ms)
            log = s is not None and not self._logged
            self._logged = self._logged or log
        if log:   # one row per set in outputs/perf_log.csv and outputs/live_diag.csv (numbers only)
            row = perf_row(self.exercise, live_ms, duration)
            append_perf(row)
            s["perf"] = row
            with self.lock:
                diag = self.engine.diagnostics()
            append_diag(self.exercise, {**diag, "frame_errors": self.frame_errors})
        return s

    # ----- per frame (webrtc worker thread)

    def _fps(self):
        now = time.monotonic()
        self._times.append(now)
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])

    def _speak(self, text):
        if self.player is not None and not self.muted:
            self.player.say(text)

    def recv(self, frame):
        """Safety net: an exception here used to stop streamlit-webrtc's worker thread SILENTLY (its logger
        has only a NullHandler): the video froze and the counter stopped. Now it is logged with the full
        traceback (terminal + outputs/posevo_errors.log) and the next frame is processed normally."""
        try:
            return self._process(frame)
        except Exception:
            self.frame_errors += 1
            if self.frame_errors <= 5 or self.frame_errors % 100 == 0:
                self.log.exception("frame processing failed (%s, error %d); the stream keeps running",
                                   self.exercise, self.frame_errors)
            return frame

    def _process(self, frame):
        t0 = time.perf_counter()
        img = np.ascontiguousarray(frame.to_ndarray(format="bgr24")[:, ::-1])   # mirror, like a mirror
        h, w = img.shape[:2]
        fps = self._fps()
        lm, n_people = self.pose.detect(img)
        with self.lock:
            eng = self.engine
            if eng.phase in ("check", "ready") and fps > 5:
                eng.fps = fps     # hold time, countdown, filters and min rep time use the real camera rate
            if self.start_requested and eng.phase == "ready":
                eng.start()       # manual "Start workout": no countdown
            self.start_requested = False
            res = None
            n_before, q_before = eng.counter.count, len(eng.rep_quality)
            if not (self.paused and eng.phase == "live"):
                res = eng.update(lm, w, h, n_people)
            now = time.monotonic()
            if eng.phase == "live" and self.started_at is None:
                self.started_at = now        # set started (countdown "Go" or manual start)
            # drawing effects only: read the engine's results, never change them
            if eng.phase == "live" and eng.counter.count > n_before:
                self._count_t = now
            if eng.phase == "live" and len(eng.rep_quality) > q_before and eng.rep_quality[-1] in ("good", "advice"):
                self._flash_t = now       # clean rep (decision 35: no correction)
            if res is not None:
                for ev in res.events:
                    if ev.kind in ("countdown", "go"):
                        self._speak(ev.text)          # "3", "2", "1", "Go" (same audio queue)
                        if ev.kind == "go":
                            self._go_t = now
                    elif ev.kind in ("correction", "incomplete"):
                        label = fm.CHECK_LABELS[self.exercise].get(ev.criterion, "")
                        reason = f"{fm.SEVERITY_LABELS[ev.severity]} · {label}"
                        self._banner = (ev.text, ev.severity, reason, now + BANNER_S)
                        self._banner_t0 = now
                        self._speak(ev.text)
                    elif ev.kind == "rep" and (self._banner is None or self._banner[3] < now):
                        self._banner = (ev.text, "good", None, now + 1.2)
                        self._banner_t0 = now
            banner = self._banner if self._banner and self._banner[3] >= now else None
            live = eng.phase == "live"
            highlight = res.highlight if (res is not None and live) else []
            angle = res.angle if res is not None else None
            hint = None if live else (res.hint if res is not None else None)
            countdown = eng.countdown if eng.phase == "ready" else None
            self.snapshot = {"phase": eng.phase, "count": eng.counter.count if live else 0,
                             "checks": dict(res.checks) if res is not None and not live else {},
                             "hint": hint, "fps": fps, "progress": eng.check_progress,
                             "check_state": dict(eng.check_state) if live else {},
                             "rep_quality": list(eng.rep_quality) if live else [],
                             "banner": banner[:3] if banner else None, "paused": self.paused,
                             "countdown": countdown}
        draw_skeleton(img, lm, highlight)
        draw_hud(img, exercise=self.exercise, fps=fps, count=eng.counter.count if live else None,
                 banner=banner[:3] if banner else None, angle=angle, lm=lm, hint=hint, paused=self.paused,
                 phase=eng.phase, pulse=max(0.0, 1 - (now - self._count_t) / PULSE_S),
                 flash=max(0.0, 1 - (now - self._flash_t) / FLASH_S) if live else 0.0,
                 banner_age=now - self._banner_t0 if banner else None, countdown=countdown,
                 go=max(0.0, 1 - (now - self._go_t) / GO_S) if live else 0.0)
        ms = 1000 * (time.perf_counter() - t0)
        self.latency_ms.append(ms)
        if live and not self.paused:
            self.live_ms.append(ms)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def on_ended(self):
        try:
            self.pose.close()
        except Exception:
            pass
