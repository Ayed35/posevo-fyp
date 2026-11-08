"""Repetition counter: a state machine on one filtered signal per exercise, with two thresholds
(hysteresis) so jitter around one value cannot count twice. The signal goes DOWN during the
effort phase: knee angle for the squat; for the push-up the shoulder height above the wrist
(features.shoulder_height), because the elbow landmark is lost at the bottom (decision 11).
The code below says "angle" for the signal value.

States:  waiting -> up -> down -> up (count +1) -> down -> ...
- waiting: counting has not started; becomes 'up' the first time the angle is above up_thr
  (the start position, e.g. standing / arms straight). A movement already under way when the
  camera starts is therefore not counted (it would be a partial rep).
- up -> down: angle drops below down_thr.
- down -> up: angle rises above up_thr; the rep is counted if it lasted at least min_rep_s.
A missing angle (None) leaves the state unchanged: the OnlineAngleFilter already holds the last
value for short gaps, and a longer gap simply pauses the counter.

Incomplete tops: next to the state machine, a turning-point detector (a turn needs a change of at
least `amplitude`) watches for a real descent (below down_thr) followed by a rise that turns back
down BEFORE reaching up_thr. That is a repetition without the top (push-up: arms never straightened,
squat: never stood up). It is not counted, but update() returns "incomplete_top" so the app can
say e.g. "Straighten your arms" instead of looking broken (decision 17; push-up 021 bad).
"""
from dataclasses import dataclass, field


@dataclass
class Rep:
    start: int          # frame where the angle went below down_thr
    bottom: int         # frame of the smallest angle in the rep
    end: int            # frame where the angle went back above up_thr
    min_angle: float


@dataclass
class RepCounter:
    down_thr: float
    up_thr: float
    fps: float
    min_rep_s: float = 0.4
    amplitude: float = 0.0   # smallest rise/fall that counts as a turning point; 0 = no incomplete-top check
    state: str = "waiting"
    count: int = 0
    reps: list = field(default_factory=list)
    incomplete: list = field(default_factory=list)  # frames of the tops that stayed below up_thr
    _frame: int = -1
    _start: int = 0
    _bottom: int = 0
    _min: float = float("inf")
    _rising: bool = False
    _ext: float = None       # running extreme since the last turning point
    _ext_frame: int = 0
    _went_down: bool = False  # a real descent (below down_thr) since the last top

    def _turning_point(self, value):
        """Track turns of the signal; returns 'incomplete_top' at a top that stayed below up_thr."""
        if self._ext is None:
            self._ext, self._ext_frame = value, self._frame
            return None
        if value < self.down_thr:
            self._went_down = True
        if self._rising:
            if value > self._ext:
                self._ext, self._ext_frame = value, self._frame
            elif value < self._ext - self.amplitude:          # turned down: the top was at _ext
                top, top_frame = self._ext, self._ext_frame
                self._rising, self._ext, self._ext_frame = False, value, self._frame
                if self._went_down and top < self.up_thr:
                    self._went_down = False
                    self.incomplete.append(top_frame)
                    return "incomplete_top"
                self._went_down = False
        else:
            if value < self._ext:
                self._ext, self._ext_frame = value, self._frame
            elif value > self._ext + self.amplitude:          # turned up: the bottom was at _ext
                self._rising, self._ext, self._ext_frame = True, value, self._frame
        return None

    def update(self, angle):
        """Feed one frame's filtered angle (or None). Returns "rep" when a rep was completed,
        "incomplete_top" when a repetition turned back down without reaching the top, else None."""
        self._frame += 1
        if angle is None:
            return None
        if self.amplitude > 0 and self._turning_point(angle) == "incomplete_top":
            return "incomplete_top"
        if self.state == "waiting":
            if angle > self.up_thr:
                self.state = "up"
        elif self.state == "up":
            if angle < self.down_thr:
                self.state = "down"
                self._start, self._bottom, self._min = self._frame, self._frame, angle
        elif self.state == "down":
            if angle < self._min:
                self._bottom, self._min = self._frame, angle
            if angle > self.up_thr:
                self.state = "up"
                if (self._frame - self._start) / self.fps >= self.min_rep_s:
                    self.count += 1
                    self.reps.append(Rep(self._start, self._bottom, self._frame, self._min))
                    return "rep"
        return None


def counter_signal(frames, fps, cfg):
    """Filtered counter signal per frame for one recorded video (None where the filter has nothing),
    as the live app would see it. cfg = exercise_config.EXERCISES[exercise]. Offline references:
    bone lengths = video median, straight arm = 90th percentile (live: the pre-exercise check)."""
    from features import shoulder_height, straight_arm_length
    from pose_utils import best_side
    from signal_utils import OnlineAngleFilter, check_angle, reference_lengths

    side = best_side(frames, cfg["joints"])
    flt = OnlineAngleFilter(fps)
    if cfg["rep_signal"] == "shoulder_height":
        arm = straight_arm_length(frames, side)
        return [flt.update(None if f is None else shoulder_height(f, side, arm)) for f in frames]
    ref = reference_lengths(frames, side, cfg["joints"])
    return [flt.update(check_angle(f, side, cfg["joints"], ref, cfg["lowest"], bone_tol=cfg["bone_tol"])[0])
            for f in frames]


def count_reps(signal, fps, down, up, amplitude=0.0):
    """Run a RepCounter over a whole recorded signal; returns the counter (count, reps, incomplete)."""
    c = RepCounter(down, up, fps, amplitude=amplitude)
    for value in signal:
        c.update(value)
    return c
