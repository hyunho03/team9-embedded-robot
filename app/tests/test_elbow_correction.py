"""Offline settlement guards. Never instantiate a robot or a publisher."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from elbow_correction import ELBOW, ElbowSettle, MAX_TRIM, PERIOD, TICK, TRIM_SPEED


GOAL = (0., -.5, .7, .5, 1.5, .43)
BOUNDS = ([-2.]*6, [2.]*6, [.08]*6)


def sample(error):
    q = list(GOAL)
    q[ELBOW] += error
    return q


def controller(**kwargs):
    return ElbowSettle(sample(.6), GOAL, BOUNDS, .35, .25, **kwargs)


class TestElbow(unittest.TestCase):
    def test_default_off_and_no_unnecessary_trim(self):
        for servo, error in ((controller(), .045), (controller(enabled=True), -.043),
                             (controller(enabled=True), .01),
                             (ElbowSettle(sample(-.3), GOAL, BOUNDS, .35, .25, enabled=True), .045)):
            for i in range(1, 40):
                self.assertEqual(servo.update(sample(error), i, i*PERIOD, 0.), GOAL)
            self.assertEqual(servo.settled, abs(error) < .025)

    def test_unique_fresh_stamps(self):
        servo = controller(enabled=True)
        for i, stamp in enumerate([1, 1, 2, 2, 3], 1):
            servo.update(GOAL, stamp, i*PERIOD, 0.)
            self.assertEqual(servo.settled, stamp == 3)
        with self.assertRaises(ValueError):
            servo.update(GOAL, 2, .30, 0.)

    def test_only_stable_positive_error_and_other_axes_ready(self):
        servo = controller(enabled=True)
        for i in range(1, 16):
            q = sample(.045 + (.01 if i < 10 and i%2 else 0.))
            if i == 11:
                q[1] += .026
            self.assertEqual(servo.update(q, i, i*PERIOD, .02), GOAL)
        self.assertLess(servo.update(sample(.045), 16, .8, .02)[ELBOW], GOAL[ELBOW])

    def test_delayed_response_quantized_and_bounded(self):
        for bias in (.04201, .04592, .060):
            for delay in (1, 2, 3):
                servo = controller(enabled=True)
                history = [GOAL]*delay
                for i in range(1, 40):
                    q = list(history[-delay])
                    q[ELBOW] = round((q[ELBOW]+bias)/TICK)*TICK
                    cmd = servo.update(q, i, i*PERIOD, (delay-1)*PERIOD)
                    self.assertEqual(cmd[:2]+cmd[3:], GOAL[:2]+GOAL[3:])
                    self.assertLessEqual(abs(cmd[ELBOW]-history[-1][ELBOW]), TRIM_SPEED*PERIOD+1e-12)
                    self.assertLessEqual(GOAL[ELBOW]-cmd[ELBOW], MAX_TRIM+1e-12)
                    history.append(cmd)
                self.assertTrue(servo.settled)
                self.assertEqual(servo.nominal, GOAL)
                self.assertLessEqual(abs(q[ELBOW]-GOAL[ELBOW]), .025)

    def test_unresponsive_feedback_stops(self):
        servo = controller(enabled=True)
        with self.assertRaisesRegex(ValueError, "No measurable"):
            for i in range(1, 40):
                servo.update(sample(.046), i, i*PERIOD, 0.)
        self.assertFalse(servo.settled)

    def test_overshoot_worsening_or_other_axis_drift_stops(self):
        other = sample(.035)
        other[0] += .03
        for q in (sample(-.03), sample(.051), other):
            servo = controller(enabled=True)
            for i in range(1, 6):
                servo.update(sample(.045), i, i*PERIOD, 0.)
            with self.assertRaisesRegex(ValueError, "Unexpected response"):
                servo.update(q, 6, .30, 0.)

    def test_reject_invalid_input_and_expired_data(self):
        for q, stamp, when, age in ((sample(float("nan")), 1, .05, 0.), (GOAL, None, .05, 0.),
                                    (GOAL, 1, 2., 0.), (GOAL, 1, .05, .251),
                                    (GOAL, 1, .26, 0.), (sample(.081), 1, .05, 0.),
                                    (sample(1.4), 1, .05, 0.)):
            with self.assertRaises(ValueError):
                controller(enabled=True).update(q, stamp, when, age)
        with self.assertRaises(ValueError):
            controller(enabled="false")
        with self.assertRaises(ValueError):
            ElbowSettle(sample(.6), GOAL[:-1]+(.1,), BOUNDS, .35, .25, enabled=True)

    def test_correction_cannot_cross_lower_limit(self):
        lo = list(BOUNDS[0])
        lo[ELBOW] = GOAL[ELBOW]-.001
        servo = ElbowSettle(sample(.6), GOAL, (lo, *BOUNDS[1:]), .35, .25, enabled=True)
        with self.assertRaisesRegex(ValueError, "outside calibrated"):
            for i in range(1, 6):
                servo.update(sample(.045), i, i*PERIOD, 0.)
