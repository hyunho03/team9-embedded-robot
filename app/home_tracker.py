"""Feedback-paced, synchronized joint interpolation for standalone HOME."""

import math


PERIOD_S = 0.05
SPEED_FRACTION = 0.20
MAX_LEAD_RAD = 0.035
TRACKING_LIMIT_RAD = 0.073
SETTLE_RAD = 0.020
GRIP_DRIFT_RAD = 0.012
SETTLE_SAMPLES = 3
STALL_NS = 750_000_000
STALL_LAG_RAD = 0.010
MOTION_RAD = 0.003
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def _vector(values, name):
    values = tuple(float(value) for value in values)
    if len(values) != len(JOINTS) or any(not math.isfinite(value) for value in values):
        raise ValueError(f"{name}: 유한한 관절값 6개가 필요합니다")
    return values


class HomeTracker:
    """Compute one synchronized target from the latest encoder feedback."""

    def __init__(self, start, goal, speeds, steps):
        self.start = _vector(start, "HOME 시작")
        self.goal = _vector(goal, "HOME 목표")
        if self.start[-1] != self.goal[-1]:
            raise ValueError("HOME 복귀 중 집게 목표 변경 금지")
        self._delta = tuple(goal - start for start, goal in zip(self.start, self.goal))
        self._active = tuple(i for i, delta in enumerate(self._delta) if delta)
        self._distance = tuple(abs(delta) for delta in self._delta)
        self._direction = tuple(math.copysign(1., delta) for delta in self._delta)
        speeds = _vector(speeds, "관절 속도")
        steps = _vector(steps, "관절 증분")
        if min(*speeds, *steps) <= 0:
            raise ValueError("관절 속도 및 증분은 양수여야 합니다")
        self._progress_step = min(
            (min(speeds[i] * SPEED_FRACTION * PERIOD_S, steps[i]) / self._distance[i]
             for i in self._active),
            default=1.,
        )
        self._progress = 0.
        self._last = self.start
        self._stamp = None
        self._settled = 0
        self._stall_watch = [None] * len(JOINTS)

    @property
    def last(self):
        return list(self._last)

    @property
    def done(self):
        return self._settled >= SETTLE_SAMPLES

    def _check_stall(self, q, stamp_ns):
        at_goal = self._progress == 1.
        for i, (measured, command) in enumerate(zip(q[:-1], self._last[:-1])):
            # During travel count movement toward the goal. Once the target is
            # fixed, count decreasing error from either side of the target.
            direction = self._direction[i]
            lag = abs(command - measured) if at_goal else (command - measured) * direction
            threshold = SETTLE_RAD if at_goal else STALL_LAG_RAD
            if lag <= threshold or abs(self.goal[i] - measured) <= SETTLE_RAD:
                self._stall_watch[i] = None
                continue
            progress = -lag if at_goal else (measured - self.start[i]) * direction
            anchor = self._stall_watch[i]
            if anchor is None or anchor[0] != at_goal or progress - anchor[1] >= MOTION_RAD:
                self._stall_watch[i] = (at_goal, progress, stamp_ns)
            elif stamp_ns - anchor[2] >= STALL_NS:
                raise TimeoutError(f"HOME 추종 정체: {JOINTS[i]} 명령 {command:+.6f}, 실측 {measured:+.6f} rad")

    def step(self, q, stamp_ns):
        q = _vector(q, "HOME 실측")
        if type(stamp_ns) is not int or stamp_ns <= 0:
            raise ValueError("HOME 피드백 시각 오류")
        if self._stamp is not None and stamp_ns < self._stamp:
            raise ValueError("HOME 피드백 시각 역전")
        if abs(q[-1] - self.start[-1]) > GRIP_DRIFT_RAD:
            raise RuntimeError("HOME 복귀 중 집게 위치 변동")
        for i, (measured, command) in enumerate(zip(q[:-1], self._last[:-1])):
            if abs(measured - command) > TRACKING_LIMIT_RAD:
                raise RuntimeError(f"HOME 추종 한계 초과: {JOINTS[i]} 편차 {measured-command:+.6f} rad")
        if stamp_ns == self._stamp:
            return self.last
        self._stamp = stamp_ns
        self._check_stall(q, stamp_ns)

        # All joints share the same fraction. The slowest encoder caps the
        # next target and allows a bounded error to develop at startup.
        if self._progress < 1.:
            reachable = min(
                ((self._direction[i] * (q[i] - self.start[i]) + MAX_LEAD_RAD) / self._distance[i]
                 for i in self._active),
                default=1.,
            )
            self._progress = max(self._progress, min(1., self._progress + self._progress_step, reachable))
            self._last = (
                self.goal if self._progress == 1. else
                tuple(start + self._progress * delta for start, delta in zip(self.start, self._delta))
            )
        elif all(abs(actual - target) <= SETTLE_RAD for actual, target in zip(q, self.goal)):
            self._settled += 1
        else:
            self._settled = 0
        return self.last
