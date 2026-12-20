"""Physics-step scoring adapted from term_project/advanced/task.py."""

from itertools import product
from math import cos, isfinite, radians

import numpy as np


TARGET_XY = np.array([0.390, 0.0])
TARGET_HALF_SIZE = 0.025
HOLD_SECONDS = 2.0
DEADLINE_SECONDS = 30.0

# Tolerances for floating-point arithmetic and MuJoCo's compliant table contact.
TIME_EPSILON = 1e-9
GEOMETRY_EPSILON = 1e-9
SURFACE_TOLERANCE = 0.002
MIN_FLAT_ALIGNMENT = cos(radians(5.0))

GRASP_DWELL = 0.15
CONTACT_GAP = 0.02
MAX_GRASP_OFFSET = 0.025
MAX_GRASP_SLIP = 0.008
LIFT_CLEARANCE = 0.004
TRANSPORT_DISTANCE = 0.020
MAX_SETDOWN_DRIFT = 0.004
MAX_HOLD_SPEED = 0.020
MAX_HOLD_ANGULAR_SPEED = 0.50

_FACE_SIGNS = np.array(list(product((-1.0, 1.0), repeat=2)))


def bottom_corners(position, rotation, half_size):
    """Return the four corners of the face that most directly faces the table."""
    down_axis = int(np.argmax(np.abs(rotation[2])))
    local = np.empty((4, 3))
    local[:, down_axis] = -np.copysign(half_size, rotation[2, down_axis])
    local[:, [axis for axis in range(3) if axis != down_axis]] = half_size * _FACE_SIGNS
    return position + local @ rotation.T


def footprint_inside(position, rotation, half_size, *, inset=0.0):
    corners_xy = bottom_corners(position, rotation, half_size)[:, :2]
    limit = TARGET_HALF_SIZE - inset + GEOMETRY_EPSILON
    return bool(np.all(np.abs(corners_xy - TARGET_XY) <= limit))


def bottom_height(position, rotation, half_size):
    return float(position[2] - half_size * np.sum(np.abs(rotation[2])))


class TaskTracker:
    """Separate current physical evidence, completed stages, and paid events."""

    def __init__(self, *, surface_z, cube_half_size=0.0125):
        self.surface_z = float(surface_z)
        self.cube_half_size = float(cube_half_size)
        self.reset()

    def reset(self):
        self.phase = "approach"
        self.reason = ""
        self.failure_stage = ""
        self.success = False
        self.terminated = False
        self.hold_time = 0.0
        self.event_times = {}
        self._last_time = None
        self._paid = set()
        self._clear_attempt()

    def _clear_attempt(self):
        self._grasp_offset = None
        self._grasp_start = None
        self._grasp_hand_z = None
        self._last_contact = None
        self._grasp_acquired = False
        self._lift_origin = None
        self._transported = False
        self._setdown_position = None
        self._last_setdown_support = None
        self._release_valid = False
        self._hold_start = None
        self.hold_time = 0.0

    def _once(self, event, events):
        if event not in self._paid:
            events.append(event)
            self._paid.add(event)
            self.event_times[event] = self._last_time

    def _finish(self, reason, events, *, success=False):
        self.reason = reason
        self.success = success
        if not success:
            self.failure_stage = self.phase
        self.phase = "success" if success else "failure"
        self.terminated = True
        events.append(reason)
        self.event_times[reason] = self._last_time

    def _info(self, events, *, grasp_valid=False, lift_valid=False, inside=False,
              supported=False, stable=False):
        return {
            "phase": self.phase,
            "success": self.success,
            "terminated": self.terminated,
            # The 30 s limit is part of the task, and remaining time is observed.
            "truncated": False,
            "reason": self.reason,
            "failure_stage": self.failure_stage,
            "hold_time": self.hold_time,
            "events": events,
            "event_times": self.event_times.copy(),
            "grasp_valid": grasp_valid,
            "lift_valid": lift_valid,
            "transport_valid": self._transported,
            "footprint_inside": inside,
            "supported": supported,
            "stable_on_surface": stable,
            "release_valid": self._release_valid,
            "surface_z": self.surface_z,
            "cube_half_size": self.cube_half_size,
        }

    def observation_state(self, sim_time):
        """History values for the simulation policy, with meters and seconds."""
        dwell = 0.0 if self._grasp_start is None else min(GRASP_DWELL, sim_time - self._grasp_start)
        gap = 0.0 if self._last_contact is None else sim_time - self._last_contact
        offset = np.zeros(3) if self._grasp_offset is None else self._grasp_offset
        lift = np.zeros(4) if self._lift_origin is None else [1.0, *self._lift_origin]
        setdown = np.zeros(4) if self._setdown_position is None else [1.0, *self._setdown_position]
        paid = [event in self._paid for event in ("grasp", "lift", "transport", "release")]
        return np.array(
            [dwell, *offset, gap, self._grasp_hand_z or 0.0, *lift, *setdown, *paid],
            dtype=np.float64,
        )

    def _measure_grasp(self, sample, position, hand, now):
        offset = position - hand
        hand_rotation = sample.get("hand_rot")
        relative = offset if hand_rotation is None else np.asarray(hand_rotation).T @ offset
        gripper_open = sample.get("gripper_open", sample["released"])
        paired = (
            sample["bilateral_contact"]
            and sample["opposed_contact"]
            and sample["between_jaws"]
            and not gripper_open
            and np.linalg.norm(offset) <= MAX_GRASP_OFFSET
        )
        same_offset = (
            self._grasp_offset is not None
            and np.linalg.norm(relative - self._grasp_offset) <= MAX_GRASP_SLIP
        )
        if self._grasp_acquired:
            if paired and same_offset:
                self._last_contact = now
                return True, True
            # A brief solver contact gap is allowed only while the relative pose
            # still agrees. Progress is suspended while contact is absent.
            in_gap = (
                not gripper_open
                and same_offset
                and now - self._last_contact <= CONTACT_GAP + TIME_EPSILON
            )
            return False, in_gap

        if not paired:
            self._grasp_start = None
            self._grasp_offset = None
            return False, False
        if not same_offset:
            self._grasp_start = now
            self._grasp_offset = relative.copy()
            self._grasp_hand_z = float(hand[2])
        if now - self._grasp_start + TIME_EPSILON >= GRASP_DWELL:
            self._grasp_acquired = True
            self._last_contact = now
        return self._grasp_acquired, self._grasp_acquired

    def update(self, sample, dt):
        """Consume exactly one synchronized physics sample; use dt=0 at reset."""
        events = []
        if self.terminated:
            return self._info(events)

        now = float(sample["sim_time"])
        position = np.asarray(sample["cube_pos"])
        rotation = np.asarray(sample["cube_rot"])
        hand = np.asarray(sample["hand_pos"])
        velocity = np.asarray(sample["cube_linvel"])
        angular_velocity = np.asarray(sample["cube_angvel"])
        hand_rotation = sample.get("hand_rot")
        vectors = (position, rotation, hand, velocity, angular_velocity)
        if hand_rotation is not None:
            vectors = (*vectors, hand_rotation)
        if (
            not isfinite(now)
            or not isfinite(dt)
            or now < 0.0
            or dt < 0.0
            or (self._last_time is not None and abs(now - self._last_time - dt) > TIME_EPSILON)
            or not all(np.isfinite(value).all() for value in vectors)
        ):
            self._finish("invalid_state", events)
            return self._info(events)
        self._last_time = now
        if now > DEADLINE_SECONDS + TIME_EPSILON:
            self._finish("timeout", events)
            return self._info(events)
        if sample["out_of_bounds"] or sample["unsafe_collision"]:
            self._finish("out_of_bounds" if sample["out_of_bounds"] else "collision", events)
            return self._info(events)

        half_size = self.cube_half_size
        height = bottom_height(position, rotation, half_size) - self.surface_z
        flat = float(np.max(np.abs(rotation[2]))) >= MIN_FLAT_ALIGNMENT
        near_table = abs(height) <= SURFACE_TOLERANCE
        touching_surface = bool(sample["floor_contact"] and near_table)
        supported = touching_surface and flat
        stable = supported and (
            np.linalg.norm(velocity) <= MAX_HOLD_SPEED
            and np.linalg.norm(angular_velocity) <= MAX_HOLD_ANGULAR_SPEED
        )
        inside = footprint_inside(position, rotation, half_size)
        robot_contact = sample.get("robot_cube_contact", sample["bilateral_contact"])
        if self._release_valid:
            drift = np.linalg.norm(position[:2] - self._setdown_position[:2])
            regripped = sample["bilateral_contact"] and sample["opposed_contact"] and sample["between_jaws"]
            # A brush interrupts the hold, but an unmoved set-down remains valid.
            # Measure drift from the original placement through every contact.
            displaced = drift > MAX_SETDOWN_DRIFT
            disturbed_by_robot = robot_contact and (not stable or not inside or regripped or displaced)
            if disturbed_by_robot or (not inside and displaced) or height >= LIFT_CLEARANCE:
                self._clear_attempt()

        setdown_displaced = False
        if self._setdown_position is not None and not self._release_valid:
            # A tilted cube can lower its center as it settles on a face.
            # Keep the original touchdown XY so dragging cannot reanchor it.
            drift = np.linalg.norm(position[:2] - self._setdown_position[:2])
            setdown_displaced = drift > MAX_SETDOWN_DRIFT or not inside
            # The work surface can lose a contact for one solver sample while
            # a jaw still touches the cube. Preserve touchdown evidence only
            # while geometry agrees and the support gap is still brief.
            support_gap = (
                not sample["floor_contact"] and robot_contact
                and now - self._last_setdown_support <= CONTACT_GAP + TIME_EPSILON
            )
            if setdown_displaced or not (touching_surface or (near_table and support_gap)):
                self._setdown_position = None
                self._last_setdown_support = None
            elif touching_surface:
                self._last_setdown_support = now

        grasp_valid, still_grasped = self._measure_grasp(sample, position, hand, now)
        if grasp_valid:
            self._once("grasp", events)
        clear_of_table = not sample["floor_contact"] and height >= LIFT_CLEARANCE
        if self._lift_origin is None and grasp_valid and clear_of_table:
            if hand[2] - self._grasp_hand_z >= LIFT_CLEARANCE:
                self._lift_origin = position.copy()
                self._once("lift", events)
        lift_valid = bool(grasp_valid and clear_of_table and self._lift_origin is not None)
        if lift_valid and np.linalg.norm(position[:2] - self._lift_origin[:2]) >= TRANSPORT_DISTANCE:
            self._transported = True
            self._once("transport", events)

        if self._lift_origin is not None and self._setdown_position is None:
            # Record work-surface contact while the grasp still carries the
            # cube. It can settle onto a face before the stable hold begins.
            if robot_contact and still_grasped and self._transported and touching_surface and inside and not setdown_displaced:
                self._setdown_position = position.copy()
                self._last_setdown_support = now
                self.event_times.setdefault("setdown", now)
            elif setdown_displaced or not still_grasped or (
                sample["floor_contact"] and not inside
            ):
                events.append("drop")
                self.event_times.setdefault("drop", now)
                self._clear_attempt()
                grasp_valid = lift_valid = False
        elif self._grasp_acquired and not still_grasped and self._setdown_position is None:
            # A missed grasp before takeoff may be retried without a drop penalty.
            self._clear_attempt()

        if self._setdown_position is not None and supported and sample["released"] and not robot_contact:
            self._release_valid = True
            self._once("release", events)

        if self._release_valid:
            self.phase = "hold"
            if sample["released"] and not robot_contact and stable and inside:
                if self._hold_start is None:
                    self._hold_start = now
                self.hold_time = now - self._hold_start
                if self.hold_time + TIME_EPSILON >= HOLD_SECONDS:
                    self._finish("success", events, success=True)
            else:
                self._hold_start = None
                self.hold_time = 0.0
        elif self._setdown_position is not None:
            self.phase = "release"
        elif self._lift_origin is not None:
            self.phase = "lower" if self._transported and inside else "transport"
        elif self._grasp_acquired:
            self.phase = "lift"
        else:
            self.phase = "approach"

        if not self.terminated and now + TIME_EPSILON >= DEADLINE_SECONDS:
            self._finish("timeout", events)
        return self._info(
            events, grasp_valid=grasp_valid, lift_valid=lift_valid,
            inside=inside, supported=supported, stable=stable,
        )
