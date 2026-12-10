from dataclasses import dataclass, field


@dataclass
class Rep:
    start: int
    bottom: int
    end: int
    min_angle: float


@dataclass
class RepCounter:
    down_thr: float
    up_thr: float
    fps: float
    min_rep_s: float = 0.4
    amplitude: float = 0.0
    state: str = "waiting"
    count: int = 0
    reps: list = field(default_factory=list)
    incomplete: list = field(default_factory=list)
    shallow: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    _frame: int = -1
    _start: int = 0
    _bottom: int = 0
    _min: float = float("inf")
    _rising: bool = False
    _ext: float = None
    _ext_frame: int = 0
    _went_down: bool = False
    _went_up: bool = False
    _rep_pose: list = field(default_factory=lambda: [0, 0])
    _seg_pose: list = field(default_factory=lambda: [0, 0])

    def _turning_point(self, value):
        if self._ext is None:
            self._ext, self._ext_frame = value, self._frame
            return None
        if value < self.down_thr:
            self._went_down = True
        if value > self.up_thr:
            self._went_up = True
        if self._rising:
            if value > self._ext:
                self._ext, self._ext_frame = value, self._frame
            elif value < self._ext - self.amplitude:
                top, top_frame = self._ext, self._ext_frame
                self._rising, self._ext, self._ext_frame = False, value, self._frame
                if self._went_down and top < self.up_thr:
                    self._went_down = False
                    rejected = self._seg_pose[0] > self._seg_pose[1]
                    self._seg_pose = [0, 0]
                    if rejected:
                        return None
                    self.incomplete.append(top_frame)
                    return "incomplete_top"
                self._went_down = False
                self._seg_pose = [0, 0]
        else:
            if value < self._ext:
                self._ext, self._ext_frame = value, self._frame
            elif value > self._ext + self.amplitude:
                bottom, bottom_frame = self._ext, self._ext_frame
                self._rising, self._ext, self._ext_frame = True, value, self._frame
                if self._went_up and bottom > self.down_thr:
                    self._went_up = False
                    rejected = self._seg_pose[0] > self._seg_pose[1]
                    self._seg_pose = [0, 0]
                    if rejected:
                        return None
                    self.shallow.append(bottom_frame)
                    return "incomplete_bottom"
                self._went_up = False
        return None

    def update(self, angle, pose_ok=None):
        self._frame += 1
        if pose_ok is not None:
            for tally in (self._rep_pose, self._seg_pose):
                tally[0 if pose_ok is False else 1] += 1
        if angle is None:
            return None
        event = self._turning_point(angle) if self.amplitude > 0 else None
        return self._step(angle, pose_ok) or event

    def _step(self, angle, pose_ok):
        if self.state == "waiting":
            if angle > self.up_thr:
                self.state = "up"
        elif self.state == "up":
            if angle < self.down_thr:
                self.state = "down"
                self._start, self._bottom, self._min = self._frame, self._frame, angle
                self._rep_pose = [int(pose_ok is False), int(pose_ok is True)]
        elif self.state == "down":
            if angle < self._min:
                self._bottom, self._min = self._frame, angle
            if angle > self.up_thr:
                self.state = "up"
                if self._rep_pose[0] > self._rep_pose[1]:
                    self.rejected.append(Rep(self._start, self._bottom, self._frame, self._min))
                elif (self._frame - self._start) / self.fps >= self.min_rep_s:
                    self.count += 1
                    self.reps.append(Rep(self._start, self._bottom, self._frame, self._min))
                    return "rep"
        return None


def counter_signal(frames, fps, cfg):
    from features import shoulder_height, straight_arm_length
    from pose_utils import best_side
    from signal_utils import OnlineAngleFilter, check_angle, reference_lengths

    side = best_side(frames, cfg["joints"])
    flt = OnlineAngleFilter(fps)
    if cfg["rep_signal"] == "hip_flexion":
        ref = reference_lengths(frames, side, cfg["joints"])
        out = []
        for f in frames:
            a = check_angle(f, side, cfg["joints"], ref, None, bone_tol=cfg["bone_tol"])[0]
            out.append(flt.update(None if a is None else 180 - a))
        return out
    if cfg["rep_signal"] == "shoulder_height":
        arm = straight_arm_length(frames, side)
        return [flt.update(None if f is None else shoulder_height(f, side, arm)) for f in frames]
    ref = reference_lengths(frames, side, cfg["joints"])
    return [flt.update(check_angle(f, side, cfg["joints"], ref, cfg["lowest"], bone_tol=cfg["bone_tol"])[0])
            for f in frames]


def pose_gate(frames, cfg):
    if "plank_knee_min" not in cfg:
        return [None] * len(frames)
    from pose_utils import best_side
    from signal_utils import check_angle
    side = best_side(frames, ("hip", "knee", "ankle"))
    out = []
    for f in frames:
        knee = check_angle(f, side, ("hip", "knee", "ankle"), None, None)[0]
        out.append(None if knee is None else knee > cfg["plank_knee_min"])
    return out


def count_reps(signal, fps, down, up, amplitude=0.0, gate=None):
    c = RepCounter(down, up, fps, amplitude=amplitude)
    for i, value in enumerate(signal):
        c.update(value, None if gate is None else gate[i])
    return c
