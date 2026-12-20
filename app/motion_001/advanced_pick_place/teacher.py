"""Training-only contact demonstrations for the supplied course robot.

The waypoint search and contact feedback are adapted from the workspace's
term_project/advanced/scripted.py. Successful episodes are re-executed using
the new environment and saved as new demonstrations. The learned policy
does not import or call this module.
"""

from __future__ import annotations


import mujoco
import numpy as np

from .success import bottom_height, footprint_inside


GOAL_XY = np.array([0.390, 0.0])
CUBE_HALF_SIZE = 0.0125
LIFT_HEIGHT = 0.023


class GraspIK:
    """Find arm targets in scratch data, leaving live simulator state untouched."""

    def __init__(self, env):
        self.model = env.model
        self.data = mujoco.MjData(self.model)
        self.site = env.grasp_site_id
        self.arm_qpos = np.asarray(env.joint_qpos_addresses[:5])
        self.arm_dofs = np.asarray(env.joint_dof_addresses[:5])
        self.lower = env.joint_ranges[:5, 0] + 0.002
        self.upper = env.joint_ranges[:5, 1] - 0.002
        self.base_rotation = env.data.site_xmat[env.base_site_id].reshape(3, 3).copy()
        self.base_position = env.data.site_xpos[env.base_site_id].copy()
        self.pan_origin = self.base_rotation.T @ (
            env.data.xanchor[env.joint_ids[0]] - self.base_position
        )
        self.data.qpos[:] = env.data.qpos
        self.position_jacobian = np.zeros((3, self.model.nv))
        self.rotation_jacobian = np.zeros((3, self.model.nv))

    def pose(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.arm_qpos] = joints
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        site_rotation = self.data.site_xmat[self.site].reshape(3, 3)
        return (
            self.base_rotation.T @ (self.data.site_xpos[self.site] - self.base_position),
            self.base_rotation.T @ site_rotation,
        )

    def solve(
        self,
        position: np.ndarray,
        fixed_normal: np.ndarray,
        distal: np.ndarray,
        seed: np.ndarray,
        *,
        tilt_weight: float = 0.022,
    ) -> tuple[np.ndarray, float, float, float]:
        joints = np.clip(seed, self.lower, self.upper)
        best_joints = joints.copy()
        best_score = np.inf
        normal_weight = 0.040
        for _ in range(55):
            achieved, rotation = self.pose(joints)
            normal, down = rotation[:, 0], -rotation[:, 2]
            position_error = position - achieved
            error = np.concatenate(
                (position_error, normal_weight * (fixed_normal - normal),
                 tilt_weight * (distal - down))
            )
            score = float(error @ error)
            if score < best_score:
                best_score, best_joints = score, joints.copy()
            mujoco.mj_jacSite(
                self.model, self.data, self.position_jacobian, self.rotation_jacobian, self.site
            )
            cartesian = self.base_rotation.T @ self.position_jacobian[:, self.arm_dofs]
            angular = (self.base_rotation.T @ self.rotation_jacobian[:, self.arm_dofs]).T
            jacobian = np.vstack(
                (cartesian, normal_weight * np.cross(angular, normal).T,
                 tilt_weight * np.cross(angular, down).T)
            )
            change = np.linalg.solve(
                jacobian.T @ jacobian + 0.000025 * np.eye(5), jacobian.T @ error
            )
            next_joints = np.clip(joints + np.clip(change, -0.18, 0.18), self.lower, self.upper)
            if np.max(np.abs(next_joints - joints)) < 1e-5:
                break
            joints = next_joints
        achieved, rotation = self.pose(best_joints)
        return (
            best_joints,
            float(np.linalg.norm(position - achieved)),
            float(rotation[:, 0] @ fixed_normal),
            float(-rotation[:, 2] @ distal),
        )

    def rotate_about_shoulder(self, source, target, rotation):
        """Keep the held cube upright while the shoulder changes azimuth."""
        from_shoulder = source[:2] - self.pan_origin[:2]
        to_shoulder = target[:2] - self.pan_origin[:2]
        angle = np.arctan2(to_shoulder[1], to_shoulder[0]) - np.arctan2(
            from_shoulder[1], from_shoulder[0]
        )
        sine, cosine = np.sin(angle), np.cos(angle)
        yaw = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
        return yaw @ rotation

    def solve_upright(self, position, hand_offset, up_local, seed):
        """Constrain the held cube's point and upward normal with five joints."""
        joints = np.clip(seed, self.lower, self.upper)
        up = np.array([0.0, 0.0, 1.0])
        weight = 0.065
        best_cost = np.inf
        best = joints.copy(), np.inf, -1.0
        for _ in range(50):
            hand, rotation = self.pose(joints)
            offset = rotation @ hand_offset
            normal = rotation @ up_local
            position_error = position - hand - offset
            error = np.r_[position_error, weight * (up - normal)]
            cost = float(error @ error)
            if cost < best_cost:
                best_cost = cost
                best = (joints.copy(), float(np.linalg.norm(position_error)), float(normal[2]))
            if cost < 1e-9:
                break
            mujoco.mj_jacSite(self.model, self.data, self.position_jacobian, self.rotation_jacobian, self.site)
            angular = (self.base_rotation.T @ self.rotation_jacobian[:, self.arm_dofs]).T
            jacobian = np.vstack((
                self.base_rotation.T @ self.position_jacobian[:, self.arm_dofs] + np.cross(angular, offset).T,
                weight * np.cross(angular, normal).T,
            ))
            delta = np.linalg.solve(jacobian.T @ jacobian + 1e-5 * np.eye(5), jacobian.T @ error)
            next_joints = np.clip(joints + np.clip(delta, -0.14, 0.14), self.lower, self.upper)
            if np.max(np.abs(next_joints - joints)) < 1e-6:
                break
            joints = next_joints
        return best


class ScriptedController:
    """Run closed-loop waypoint motion using the same actions as a policy."""

    def __init__(self, env, on_step=None):
        self.env = env
        self.ik = GraspIK(env)
        self.on_step = on_step
        self.reward = 0.0
        self.control_steps = 0
        self.failure = ""
        self.events: list[str] = []
        self.preload = 0.012
        self.grasp_rank = 0
        self.grasp_depth = -0.003
        self.lift_height = LIFT_HEIGHT
        self.lift_speed = 0.65
        self.attempts: list[str] = []
        self.segment = 'approach'
        self.attempt_index = 0
        self.max_attempts = 3

    @property
    def finished(self) -> bool:
        info = self.env.last_info
        return bool(info["terminated"] or info["truncated"])

    def step(self, action: np.ndarray) -> None:
        _, reward, _, _, info = self.env.step(action.astype(np.float32))
        self.reward += reward
        self.control_steps += 1
        self.events.extend(info["events"])
        if self.on_step is not None:
            self.on_step()

    def move(self, joints: np.ndarray, gripper: float, settle: int = 4,
             *, speed: float = 0.55) -> bool:
        targets = np.append(joints, gripper)
        for _ in range(135):
            if self.finished:
                return False
            delta = (targets - self.env.control_targets) / self.env.action_scale
            if np.max(np.abs(delta)) < 1e-4:
                break
            # Keep posture changes synchronized when joint channel limits differ.
            self.step(delta / max(1.0, np.max(np.abs(delta)) / speed))
        else:
            self.failure = "joint_motion_timeout"
            return False
        return self.wait(settle)

    def wait(self, count: int) -> bool:
        for _ in range(count):
            if self.finished:
                return False
            self.step(np.zeros(6, dtype=np.float32))
        return not self.finished

    def close_until_grasp(self) -> float | None:
        for _ in range(52):
            if self.finished:
                return None
            sample = self.env.last_sample
            target = float(self.env.control_targets[-1])
            if self.env.last_info["grasp_valid"]:
                # Maintain a small preload on the rotary jaw after finding contact.
                pressed = max(self.env.gripper_closed_angle, target - self.preload)
                if self.move(self.env.control_targets[:5], pressed, settle=3):
                    if self.env.last_info["grasp_valid"]:
                        return pressed
                    self.failure = "grasp_lost_on_preload"
                return None
            action = np.zeros(6, dtype=np.float32)
            if not (sample["opposed_contact"] and sample["between_jaws"]):
                change = max(self.env.gripper_closed_angle - target, -0.015)
                action[-1] = change / self.env.action_scale[-1]
            self.step(action)
        self.failure = "contact_failed_to_confirm_grasp"
        return None

    def grasp_waypoints(self):
        sample = self.env.last_sample
        center = sample["cube_pos"]
        cube_axes = np.asarray(sample["cube_rot"])[:, :2]
        seed = self.env.joint_positions[:5]
        candidates = []
        # The rotary jaw needs clearance around its sweep. Consider both signs of
        # both cube axes and choose an arm posture compatible with reaching the goal.
        for normal in (cube_axes[:, 0], -cube_axes[:, 0], cube_axes[:, 1], -cube_axes[:, 1]):
            normal = normal.copy()
            normal[2] = 0.0
            normal /= np.linalg.norm(normal)
            for tilt in (0.0, 20.0, 40.0, 60.0):
                radians = np.deg2rad(tilt)
                distal = np.array([np.sin(radians), 0.0, -np.cos(radians)])
                grasp = center + np.array([0.0, 0.0, self.grasp_depth])
                approach = grasp + np.array([0.0, 0.0, 0.040])
                pre_joints, pre_error, _, _ = self.ik.solve(approach, normal, distal, seed)
                grasp_joints, position_error, normal_fit, tilt_fit = self.ik.solve(
                    grasp, normal, distal, pre_joints
                )
                if pre_error > 0.010 or position_error > 0.006 or normal_fit < 0.92:
                    continue
                source, rotation = self.ik.pose(grasp_joints)
                goal_low = np.r_[GOAL_XY, source[2]]
                goal_high = goal_low + [0.0, 0.0, self.lift_height]
                goal_rotation = self.ik.rotate_about_shoulder(source, goal_low, rotation)
                goal_normal, goal_distal = goal_rotation[:, 0], -goal_rotation[:, 2]
                carry_joints, reach_error, _, _ = self.ik.solve(
                    goal_high, goal_normal, goal_distal, grasp_joints
                )
                _, place_error, place_alignment, place_tilt = self.ik.solve(
                    goal_low, goal_normal, goal_distal, carry_joints
                )
                score = (
                    pre_error + 2 * position_error + reach_error + place_error
                    + 0.035 * (1 - normal_fit) + 0.010 * (1 - tilt_fit)
                    + 0.050 * (2 - place_alignment - place_tilt)
                    + 0.0008 * np.linalg.norm(grasp_joints - seed)
                )
                candidates.append((score, grasp_joints, pre_joints, normal, distal))
        candidates.sort(key=lambda c: c[0])
        if len(candidates) <= self.grasp_rank:
            return None
        return candidates[self.grasp_rank]

    def waypoint(
        self, position: np.ndarray, normal: np.ndarray, distal: np.ndarray,
        gripper: float, *, tilt_weight: float = 0.022, tolerance: float = 0.009,
        settle: int = 4, speed: float = 0.35,
    ) -> bool:
        joints, error, _, _ = self.ik.solve(
            position, normal, distal, self.env.joint_positions[:5], tilt_weight=tilt_weight
        )
        if error > tolerance:
            self.failure = f"ik_unreachable_{error * 1000:.1f}mm"
            return False
        return self.move(joints, gripper, settle, speed=speed)

    def run(self) -> dict:
        self.execute()
        state = self.env.last_sample
        info = self.env.last_info
        return {
            "success": bool(info["success"]),
            "reason": info["reason"] or self.failure or "controller_stopped",
            "phase": info["phase"],
            "elapsed_s": float(state["sim_time"]),
            "hold_time_s": float(info["hold_time"]),
            "final_cube_m": np.asarray(state["cube_pos"]).tolist(),
            "steps": self.control_steps,
            "events": self.events,
            "return": self.reward,
            "final_grasp_valid": bool(info["grasp_valid"]),
            "final_support": bool(info["supported"]),
            "final_inside": bool(info["footprint_inside"]),
            "attempts": self.attempts,
        }

    def execute(self) -> None:
        for attempt in range(self.max_attempts):
            self.attempt_index = attempt
            self.failure = ""
            self.try_pick_and_place()
            if self.finished:
                return
            self.attempts.append(self.failure or "incomplete_attempt")
            if attempt + 1 == self.max_attempts or self.env.last_sample["sim_time"] > 23.0:
                return
            self.segment = 'retry'
            if not self.prepare_retry():
                return
            # Closing more firmly compensates for a preceding lost grasp. A
            # shallower alternate approach reduces jaw/floor interference.
            if self.failure == "cube_failed_to_lift":
                self.preload = 0.035
                self.lift_speed = 0.52
            else:
                self.grasp_rank = attempt + 1
                self.grasp_depth = -0.002
                self.lift_height = 0.034
                self.lift_speed = 0.55
                self.preload = 0.025

    def prepare_retry(self) -> bool:
        """Retreat and observe the new cube pose in the current episode."""
        sample = self.env.last_sample
        if not sample["floor_contact"] and self.env.last_info["grasp_valid"]:
            self.failure = "retry_requires_safe_setdown"
            return False
        opened = self.env.gripper_open_angle
        if not self.move(self.env.control_targets[:5], opened, settle=5, speed=0.35):
            return False
        sample = self.env.last_sample
        retreat = sample["hand_pos"] + [0.0, 0.0, 0.037]
        if not self.waypoint(retreat, sample["fixed_jaw_normal"], sample["hand_approach_axis"],
                             opened, settle=4, speed=0.38, tolerance=0.011):
            return False
        return self.wait(6)

    def try_pick_and_place(self) -> None:
        candidate = self.grasp_waypoints()
        if candidate is None:
            self.failure = "no_feasible_grasp"
            return
        _, grasp, approach, _, _ = candidate
        opened = self.env.gripper_open_angle
        self.segment = 'approach'
        if not self.move(approach, opened):
            return
        self.segment = 'descend'
        if not self.move(grasp, opened, settle=6):
            return
        self.segment = 'close'
        closed = self.close_until_grasp()
        if closed is None:
            return

        self.segment = 'lift'
        held = self.env.last_sample
        hand = held["hand_pos"].copy()
        hold_rotation = held["hand_rot"].copy()
        normal, distal = hold_rotation[:, 0], -hold_rotation[:, 2]
        if not self.waypoint(
            hand + [0.0, 0.0, self.lift_height], normal, distal, closed, settle=1, speed=self.lift_speed
        ):
            return
        if not self.env.last_info["lift_valid"]:
            self.failure = "cube_failed_to_lift"
            return
        sample = self.env.last_sample
        # After a recovery next to the target, use a short shoulder arc to
        # transport the new grasp without changing the pitch of the fingers.
        if (not self.env.last_info["transport_valid"]
                and np.linalg.norm(sample["cube_pos"][:2] - GOAL_XY) < 0.025):
            origin = self.env.control_targets[:5]
            away = origin.copy()
            away[0] += 0.090 if origin[0] <= 0.0 else -0.090
            if not self.move(away, closed, settle=3, speed=0.30):
                return
            if not self.env.last_info["grasp_valid"] or not self.env.last_info["transport_valid"]:
                self.failure = "grasp_lost_in_recovery_transport"
                return
            if not self.move(origin, closed, settle=3, speed=0.30):
                return
            sample = self.env.last_sample
        self.segment = 'carry'
        displacement = np.r_[GOAL_XY - sample["cube_pos"][:2], 0.0]
        goal = sample["hand_pos"] + displacement
        rotation = self.ik.rotate_about_shoulder(hand, goal, hold_rotation)
        normal, distal = rotation[:, 0], -rotation[:, 2]
        carry_speed = 0.45 if np.linalg.norm(displacement[:2]) > 0.100 else 0.65
        if not self.waypoint(goal, normal, distal, closed, settle=1, speed=carry_speed):
            return
        if not self.env.last_info["grasp_valid"]:
            self.failure = "grasp_lost_in_transport"
            return

        # Lower toward the actual bottom corners. Once the tracker confirms a
        # supported and stable setdown, keep that pose while backing off the jaw.
        self.segment = 'lower'
        for step in range(16):
            if self.env.last_info["phase"] == "release":
                break
            sample = self.env.last_sample
            if not self.env.last_info["grasp_valid"]:
                self.failure = "grasp_lost_before_setdown"
                return
            if sample["floor_contact"] and not self.env.last_info["transport_valid"]:
                self.failure = "lost_transport_history_at_setdown"
                return
            clear = bottom_height(sample["cube_pos"], sample["cube_rot"], CUBE_HALF_SIZE)
            tilt = float(np.max(np.abs(sample["cube_rot"][2])))
            if step >= 4 and tilt < np.cos(np.deg2rad(5.0)) and self.env.last_info["transport_valid"]:
                correction = self.level_at_goal()
                if correction is not None:
                    if not self.move(correction, closed, settle=4, speed=0.20):
                        return
                    continue
            lower_by = np.clip(clear - self.env.surface_z + 0.001, 0.0005, 0.014)
            displacement = np.r_[GOAL_XY - sample["cube_pos"][:2], -lower_by]
            if not self.waypoint(
                sample["hand_pos"] + displacement, normal, distal, closed,
                tilt_weight=0.028, tolerance=0.009, settle=4, speed=0.30,
            ):
                return
        if self.env.last_info["phase"] != "release":
            self.failure = "failed_to_confirm_stable_setdown"
            return

        # Back the fixed pad away as the hinged pad opens. A vertical retreat
        # alone can scrape the cube when the hand is tilted.
        sample = self.env.last_sample
        self.segment = 'withdraw'
        withdraw = sample["hand_pos"] - 0.004 * sample["fixed_jaw_normal"] + [0.0, 0.0, 0.006]
        if not self.waypoint(withdraw, sample["fixed_jaw_normal"], sample["hand_approach_axis"],
                             opened, speed=0.27, tolerance=0.006, settle=4):
            return
        self.segment = 'hold'
        self.wait(50)
        if not self.env.last_info["success"]:
            self.failure = "could_not_keep_cube_released"

    def level_at_goal(self):
        """Find a level touchdown pose strictly inside the official target."""
        sample = self.env.last_sample
        cube_position = sample["cube_pos"]
        cube_rotation = sample["cube_rot"]
        hand_rotation = sample["hand_rot"]
        relative_point = hand_rotation.T @ (cube_position - sample["hand_pos"])
        relative_rotation = hand_rotation.T @ cube_rotation
        index = int(np.argmax(np.abs(cube_rotation[2])))
        up_local = np.sign(cube_rotation[2, index]) * relative_rotation[:, index]
        seed = self.env.joint_positions[:5]
        height = self.env.surface_z + CUBE_HALF_SIZE - 0.0006
        best = None
        for offset_x in (0.0, -0.003, -0.005, -0.0065):
            xy = GOAL_XY + [offset_x, 0.0]
            joints, error, alignment = self.ik.solve_upright(np.r_[xy, height], relative_point, up_local, seed)
            if error > 0.004:
                continue
            hand, rotation = self.ik.pose(joints)
            predicted = hand + rotation @ relative_point
            if not footprint_inside(predicted, rotation @ relative_rotation, CUBE_HALF_SIZE, inset=0.0005):
                continue
            cost = error + 0.14 * (1.0 - alignment)
            if best is None or cost < best[0]:
                best = cost, joints
        return None if best is None else best[1]


class DirectTeacher(ScriptedController):
    """Record direct joint targets and their resulting physical transitions."""

    def __init__(self, env, observation, rng, *, learner=None, rollin_probability=0.0):
        super().__init__(env)
        self.observation = observation
        self.rng = rng
        self.learner = learner
        self.rollin_probability = rollin_probability
        self.transitions = {name: [] for name in (
            "observations", "actions", "expert_actions", "next_observations",
            "rewards", "terminated", "truncated", "elapsed", "phase", "segment", "attempt_index",
        )}

    def target_step(self, targets, rate):
        expert = self.env.encode_targets(targets, rate)
        action = expert
        if self.learner is not None and self.rng.random() < self.rollin_probability:
            action = self.learner(self.observation)
        previous = self.env.last_info
        elapsed = float(self.env.last_sample["sim_time"])
        observation, reward, terminated, truncated, info = self.env.step(action)
        values = (
            self.observation.copy(), np.array(action), expert, observation.copy(),
            reward, terminated, truncated, elapsed, previous["phase"], self.segment,
            self.attempt_index,
        )
        for name, value in zip(self.transitions, values, strict=True):
            self.transitions[name].append(value)
        self.observation = observation
        self.reward += reward
        self.control_steps += 1
        self.events.extend(info["events"])

    def step(self, action):
        current = self.env.control_targets
        if not np.any(action):
            # An intentional wait has a stable absolute angle label.
            self.target_step(current, 0.0)
        elif not np.any(action[:-1]) and action[-1] < 0.0:
            targets = current.copy()
            targets[-1] = self.env.gripper_closed_angle
            self.target_step(targets, abs(float(action[-1])))
        else:
            self.target_step(current + self.env.action_scale * action, 1.0)

    def move(self, joints, gripper, settle=4, *, speed=0.55):
        targets = np.clip(np.r_[joints, gripper], *self.env.joint_ranges.T)
        for _ in range(135):
            if self.finished:
                return False
            difference = (targets - self.env.control_targets) / self.env.action_scale
            if np.max(np.abs(difference)) < 1e-4:
                return self.wait(settle)
            self.target_step(targets, speed)
        self.failure = "joint_motion_timeout"
        return False


def collect_episode(
    env, seed, *, learner=None, rollin_probability=0.0, options=None,
    depth_offset=0.0, preload_offset=0.0, grasp_rank=0, max_attempts=3,
):
    """Return a freshly executed teacher trace and its physical outcome."""
    if seed < 10:
        raise ValueError("Teacher seeds must exclude the official evaluation range.")
    if not 0.0 <= rollin_probability < 1.0:
        raise ValueError("Learner roll-in probability must be in [0, 1).")
    if learner is None and rollin_probability != 0.0:
        raise ValueError("A learner must be supplied for roll-in.")
    if not 1 <= max_attempts <= 3:
        raise ValueError("Use between one and three teacher attempts.")
    observation, info = env.reset(seed=seed, options=options)
    teacher = DirectTeacher(
        env, observation, np.random.default_rng(seed),
        learner=learner, rollin_probability=rollin_probability,
    )
    teacher.grasp_depth += depth_offset
    teacher.preload += preload_offset
    teacher.grasp_rank = grasp_rank
    teacher.max_attempts = max_attempts
    result = teacher.run()
    result["seed"] = seed
    result["initial_pose"] = info["initial_cube_pose"]
    result["teacher_parameters"] = {
        "depth_offset": depth_offset, "preload_offset": preload_offset,
        "grasp_rank": grasp_rank, "max_attempts": max_attempts,
    }
    return {name: np.asarray(rows) for name, rows in teacher.transitions.items()}, result
