"""One-shot elbow trim computed from open-hover feedback."""
from collections import deque
import math
from statistics import median

from robot_io import JOINTS, PREPARED_RAD, _numbers


PERIOD = .05
SETTLE_SECONDS = 2
SETTLE_TOLERANCE = .025
SPEED_FRACTION = .5
ELBOW = JOINTS.index("elbow_flex")
TICK = math.tau / 4096
WINDOW = 5
MAX_TRIM = .040
TRIM_SPEED = .060


class ElbowSettle:
    """Estimate a single persistent error from fresh stationary samples.

    The original reference is immutable. Compensation is not accumulated
    between goals, or integrated repeatedly against a stalled actuator.
    """
    def __init__(self, start, goal, bounds, speed, max_age, *, enabled=False):
        self.nominal = _numbers(list(goal), 6, "Nominal hover")
        self.command = self.nominal
        self.low, self.high, self.steps = [_numbers(list(x), 6, "Limits") for x in bounds]
        start = _numbers(list(start), 6, "Start")
        if not (0 < speed < math.inf and 0 < max_age < math.inf):
            raise ValueError("Invalid speed or feedback age")
        self.rate = min(TRIM_SPEED, speed*SPEED_FRACTION)
        self.max_age = max_age
        if type(enabled) is not bool:
            raise ValueError("Explicit boolean required for elbow correction")
        if enabled and (abs(self.nominal[-1]-PREPARED_RAD[-1]) > 1e-6 or start[-1] > self.nominal[-1]+1e-6):
            raise ValueError("Correction requires an open gripper approach")
        self.enabled = enabled and start[ELBOW] > self.nominal[ELBOW]
        self._validate(start)
        self._validate(self.nominal)
        self.window = deque(maxlen=WINDOW)
        self.stamp = None
        self.last_fresh = self.last_update = 0.
        self.trigger = None
        self.trim = 0.
        self.initial_error = None
        self.matches = 0
        self.settled = False

    def _validate(self, q):
        for i, angle in enumerate(q):
            if not (self.low[i] <= angle <= self.high[i] and self.steps[i] > 0):
                raise ValueError(f"{JOINTS[i]} outside calibrated limits")

    def update(self, measured, stamp_ns, elapsed, age):
        """Consume feedback sampled before the next command, within the original deadline."""
        q = _numbers(list(measured), 6, "Measured joints")
        self._validate(q)
        if not self.last_update < elapsed < SETTLE_SECONDS:
            raise ValueError("Invalid or expired settlement clock")
        if (not 0 <= age <= self.max_age or elapsed-self.last_fresh > self.max_age
                or type(stamp_ns) is not int or stamp_ns < 0
                or (self.stamp is not None and stamp_ns < self.stamp)):
            raise ValueError("Stale or out-of-order feedback")
        dt = min(PERIOD, elapsed-self.last_update)
        self.last_update = elapsed
        if self.stamp == stamp_ns:
            return self.command
        self.stamp, self.last_fresh = stamp_ns, elapsed
        errors = [a-b for a, b in zip(q, self.nominal, strict=True)]
        other_ok = all(abs(err) <= SETTLE_TOLERANCE for i, err in enumerate(errors) if i != ELBOW)
        error = errors[ELBOW]
        if not other_ok:
            self.window.clear()
        else:
            self.window.append(error)
        stable = len(self.window) == WINDOW and max(self.window)-min(self.window) <= 2*TICK+1e-12
        if self.enabled and self.trigger is None and stable and min(self.window) > SETTLE_TOLERANCE:
            self.initial_error = median(self.window)
            self.trim = min(.8*self.initial_error, MAX_TRIM, self.steps[ELBOW]/2)
            self.trigger = elapsed
            self.window.clear()

        new = list(self.command)
        if self.trigger is not None:
            if not other_ok or error < -SETTLE_TOLERANCE or error > self.initial_error + 3*TICK:
                raise ValueError("Unexpected response during elbow correction")
            if elapsed-self.trigger >= .50 and self.initial_error-error < 2*TICK:
                raise ValueError("No measurable elbow response")
            if error > 0:
                new[ELBOW] = max(self.nominal[ELBOW]-self.trim, self.command[ELBOW]-self.rate*dt)
        self._validate(new)
        for i, angle in enumerate(new):
            if max(abs(angle-q[i]), abs(angle-self.command[i])) > self.steps[i]:
                raise ValueError(f"{JOINTS[i]} step or tracking guard")

        # A pass always compares all six measurements to the original goal.
        # For a correction, also wait for the command and response to level off.
        ready = self.trigger is None or (stable and new[ELBOW] == self.command[ELBOW])
        ok = ready and other_ok and abs(error) <= SETTLE_TOLERANCE
        self.matches = self.matches+1 if ok else 0
        self.settled = self.matches >= 3
        self.command = tuple(new)
        return self.command
