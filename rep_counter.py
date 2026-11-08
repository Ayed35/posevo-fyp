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
    state: str = "waiting"
    count: int = 0
    reps: list = field(default_factory=list)
    _frame: int = -1
    _start: int = 0
    _bottom: int = 0
    _min: float = float("inf")

    def update(self, angle):
        """Feed one frame's filtered angle (or None). Returns True when a rep was completed."""
        self._frame += 1
        if angle is None:
            return False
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
                    return True
        return False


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


def count_reps(signal, fps, down, up):
    """Run a RepCounter over a whole recorded signal; returns the counter (count, reps)."""
    c = RepCounter(down, up, fps)
    for value in signal:
        c.update(value)
    return c
