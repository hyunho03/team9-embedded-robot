"""Course robot and free-cube MuJoCo environment for direct policy control."""

import json
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from .control import ACTION_MODE, ACTION_SIZE, encode_targets, joint_command
from .observation import OBSERVATION_SPACE, observe
from .reward import reward
from .success import TaskTracker


PROJECT_ROOT = Path(__file__).resolve().parent
ENVIRONMENT_VERSION = "advanced_direct_pose_v1"
ROBOT_JOINT_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
)
SPAWN_LOW = np.array([0.270, -0.060, -np.pi])
SPAWN_HIGH = np.array([0.330, 0.060, np.pi])
GOAL_XY = (0.390, 0.0)
CUBE_HALF_SIZE = 0.0125
PHYSICS_TIMESTEP = 0.002


def object_id(model, kind, name):
    result = mujoco.mj_name2id(model, kind, name)
    if result < 0:
        raise ValueError(f"Scene is missing {name!r}")
    return result


class AdvancedEnv(gym.Env):
    """Advance actual position actuators and score contacts at physics rate."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}
    environment_version = ENVIRONMENT_VERSION
    action_mode = ACTION_MODE
    joint_names = ROBOT_JOINT_NAMES
    gripper_closed_angle = -0.10
    cube_half_size = CUBE_HALF_SIZE
    goal_xy = GOAL_XY

    def __init__(self, *, render_mode=None, servo_mode=None, servo_fraction=None):
        super().__init__()
        if servo_mode is None:
            config_path = PROJECT_ROOT / "contracts" / "servo.json"
            config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
            servo_mode = config.get("mode", "hold")
            if servo_fraction is None:
                servo_fraction = config.get("linear_fraction")
        if servo_mode not in ("hold", "linear", "policy"):
            raise ValueError("Servo mode must be hold, linear or policy")
        if servo_fraction is None:
            servo_fraction = float(servo_mode == "linear")
        if not np.isfinite(servo_fraction) or not 0.0 <= servo_fraction <= 1.0:
            raise ValueError("Servo linear fraction must be in [0, 1]")
        if servo_mode != "linear" and servo_fraction != 0.0:
            raise ValueError("Only linear servo mode accepts a fixed interpolation fraction")
        self.servo_mode = servo_mode
        self.servo_fraction = float(servo_fraction)
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or rgb_array")
        self.render_mode = render_mode
        self.model_path = PROJECT_ROOT / "models" / "advanced_scene.xml"
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.physics_dt = float(self.model.opt.timestep)
        if not np.isclose(self.physics_dt, PHYSICS_TIMESTEP, rtol=0.0, atol=1e-12):
            raise ValueError("Advanced scene must use a 2 ms physics timestep")
        if self.model.opt.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST:
            raise ValueError("Advanced scene must use the implicitfast integrator")
        self.frame_skip = 25
        self.control_dt = self.frame_skip * self.physics_dt
        self.metadata = dict(self.metadata, render_fps=round(1.0 / self.control_dt))
        self._width, self._height = 640, 480
        self._renderer = None

        self.base_site_id = object_id(self.model, mujoco.mjtObj.mjOBJ_SITE, "baseframe")
        self.grasp_site_id = object_id(self.model, mujoco.mjtObj.mjOBJ_SITE, "grasp_center")
        self.fixed_pad_site_id = object_id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.moving_tip_site_id = object_id(self.model, mujoco.mjtObj.mjOBJ_SITE, "moving_fingertip")
        self.moving_pad_site_id = object_id(self.model, mujoco.mjtObj.mjOBJ_SITE, "moving_jaw_pad")
        self._cube_body_id = object_id(self.model, mujoco.mjtObj.mjOBJ_BODY, "object_cube")
        self._cube_geom_id = object_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "object_cube_geom")
        self._floor_geom_id = object_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        goal_geom = object_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "goal_area")
        if not np.allclose(self.model.geom_size[self._cube_geom_id], CUBE_HALF_SIZE):
            raise ValueError("Advanced object must be a 25 mm cube")
        if (
            not np.allclose(self.model.geom_size[goal_geom, :2], 0.025)
            or not np.allclose(self.model.geom_pos[goal_geom, :2], GOAL_XY)
            or self.model.geom_contype[goal_geom] != 0
            or self.model.geom_conaffinity[goal_geom] != 0
        ):
            raise ValueError("Advanced goal must be a 50 mm noncolliding square at (0.390, 0)")
        self._cube_qpos_address = int(
            self.model.jnt_qposadr[object_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "object_cube_free")]
        )
        self.joint_ids = np.array([
            object_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in self.joint_names
        ])
        self.actuator_ids = np.array([
            object_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in self.joint_names
        ])
        self.joint_qpos_addresses = self.model.jnt_qposadr[self.joint_ids].copy()
        self.joint_dof_addresses = self.model.jnt_dofadr[self.joint_ids].copy()
        self.joint_ranges = self.model.jnt_range[self.joint_ids].copy()
        actuator_ranges = self.model.actuator_ctrlrange[self.actuator_ids]
        self.joint_ranges[:, 0] = np.maximum(self.joint_ranges[:, 0], actuator_ranges[:, 0])
        self.joint_ranges[:, 1] = np.minimum(self.joint_ranges[:, 1], actuator_ranges[:, 1])
        self.initial_joint_positions = np.array([0.0, -1.0, 1.25, 0.35, 0.0, 0.43], dtype=float)
        self.action_scale = np.array([0.065, 0.065, 0.065, 0.075, 0.100, 0.060], dtype=float)
        if (
            self.initial_joint_positions.shape != (6,) or self.action_scale.shape != (6,)
            or not np.all(np.isfinite(self.action_scale)) or np.any(self.action_scale <= 0)
            or not np.all(np.isfinite(self.initial_joint_positions))
            or np.any(self.initial_joint_positions < self.joint_ranges[:, 0])
            or np.any(self.initial_joint_positions > self.joint_ranges[:, 1])
        ):
            raise ValueError("Invalid initial joint positions or action scale")
        self.gripper_open_angle = float(self.initial_joint_positions[5])
        self._released_angle = 0.31
        self.surface_z = -0.0048495945
        self._cube_bounds = np.array([[0.14, 0.47], [-0.16, 0.16]], dtype=float)
        self._unsafe_penetration = 0.002

        self._robot_geoms, self._fixed_geoms, self._moving_geoms = self._contact_groups()
        self._cube_twist = np.zeros(6)
        self._tracker = TaskTracker(surface_z=self.surface_z, cube_half_size=CUBE_HALF_SIZE)
        self.observation_space = OBSERVATION_SPACE
        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_SIZE,), np.float32)
        self._previous_action = np.zeros(ACTION_SIZE, dtype=np.float32)
        self._physics_steps = 0
        self._joint_limit = False
        self._done = True
        self._last_finite_observation = None
        self.last_sample = None
        self.last_info = None

    def _contact_groups(self):
        robot_root = object_id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        robot_bodies = {robot_root}
        for body in range(robot_root + 1, self.model.nbody):
            if self.model.body_parentid[body] in robot_bodies:
                robot_bodies.add(body)
        robot, fixed, moving = set(), set(), set()
        for geom_id, body in enumerate(self.model.geom_bodyid):
            if body not in robot_bodies:
                continue
            robot.add(geom_id)
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            if name and name.startswith("fixed_jaw_collision_"):
                fixed.add(geom_id)
            elif name and name.startswith("moving_jaw_collision_"):
                moving.add(geom_id)
        if not fixed or not moving:
            raise ValueError("Both articulated jaw collision groups are required")
        return robot, fixed, moving

    @property
    def joint_positions(self):
        return self.data.qpos[self.joint_qpos_addresses].copy()

    @property
    def control_targets(self):
        return self.data.ctrl[self.actuator_ids].copy()

    @property
    def base_origin(self):
        return self.data.site_xpos[self.base_site_id].copy()

    @property
    def base_rotation(self):
        return self.data.site_xmat[self.base_site_id].reshape(3, 3).copy()

    def _measure_contacts(self, cube_pos, cube_rot):
        fixed_faces, moving_faces = set(), set()
        fixed_contact = moving_contact = floor_contact = robot_cube_contact = False
        unsafe_collision = False
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.dist > 1e-5:
                continue
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if self._cube_geom_id in (geom1, geom2):
                cube_is_first = geom1 == self._cube_geom_id
                other = geom2 if cube_is_first else geom1
                floor_contact |= other == self._floor_geom_id
                robot_cube_contact |= other in self._robot_geoms
                if other in self._fixed_geoms or other in self._moving_geoms:
                    on_fixed = other in self._fixed_geoms
                    fixed_contact |= on_fixed
                    moving_contact |= not on_fixed
                    point = cube_rot.T @ (contact.pos - cube_pos)
                    # A face contact points from the cube toward the other geom.
                    normal = cube_rot.T @ (contact.frame[:3] if cube_is_first else -contact.frame[:3])
                    axis = int(np.argmax(np.abs(normal)))
                    sign = 1 if normal[axis] > 0.0 else -1
                    if abs(normal[axis]) >= 0.65 and point[axis] * sign >= 0.007:
                        (fixed_faces if on_fixed else moving_faces).add((axis, sign))
            elif contact.dist < -self._unsafe_penetration:
                has_robot = geom1 in self._robot_geoms or geom2 in self._robot_geoms
                closed_jaw_contact = (
                    (geom1 in self._fixed_geoms and geom2 in self._moving_geoms)
                    or (geom2 in self._fixed_geoms and geom1 in self._moving_geoms)
                )
                unsafe_collision |= has_robot and not closed_jaw_contact
        opposed_contact = any((axis, -sign) in moving_faces for axis, sign in fixed_faces)
        return fixed_contact, moving_contact, opposed_contact, floor_contact, robot_cube_contact, unsafe_collision

    def measure(self):
        """Read current geometry and velocities after the MuJoCo position stage."""
        base_origin, base_rot = self.base_origin, self.base_rotation
        cube_world = self.data.xpos[self._cube_body_id]
        cube_rot_world = self.data.xmat[self._cube_body_id].reshape(3, 3)
        cube_pos = base_rot.T @ (cube_world - base_origin)
        cube_rot = base_rot.T @ cube_rot_world
        hand_rot = base_rot.T @ self.data.site_xmat[self.grasp_site_id].reshape(3, 3)
        hand_pos = base_rot.T @ (self.data.site_xpos[self.grasp_site_id] - base_origin)
        inward_normal = hand_rot[:, 0].copy()
        advance_axis = -hand_rot[:, 2].copy()
        fixed_pad = self.data.site_xpos[self.fixed_pad_site_id]
        moving_pad = self.data.site_xpos[self.moving_pad_site_id]
        inward_world = base_rot @ inward_normal
        width = float((moving_pad - fixed_pad) @ inward_world)
        cube_offset = float((cube_world - fixed_pad) @ inward_world)
        between = (
            0.002 < cube_offset < width + 0.004
            and np.linalg.norm(cube_pos - hand_pos) <= 0.027
        )
        fixed, moving, opposed, floor, robot_contact, unsafe = self._measure_contacts(cube_world, cube_rot_world)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self._cube_body_id, self._cube_twist, 0,
        )
        gripper_angle = float(self.data.qpos[self.joint_qpos_addresses[5]])
        outside = (
            np.any(cube_pos[:2] < self._cube_bounds[:, 0])
            or np.any(cube_pos[:2] > self._cube_bounds[:, 1])
            or cube_pos[2] < self.surface_z - 0.006
        )
        return {
            "cube_pos": cube_pos,
            "cube_rot": cube_rot,
            "hand_pos": hand_pos,
            "hand_rot": hand_rot,
            "fixed_jaw_normal": inward_normal,
            "closure_axis": inward_normal,
            "hand_approach_axis": advance_axis,
            "cube_linvel": base_rot.T @ self._cube_twist[3:],
            "cube_angvel": base_rot.T @ self._cube_twist[:3],
            "fixed_contact": fixed,
            "moving_contact": moving,
            "bilateral_contact": fixed and moving,
            "opposed_contact": opposed,
            "between_jaws": bool(between),
            "gripper_open": gripper_angle >= self._released_angle,
            "released": gripper_angle >= self._released_angle and not robot_contact,
            "gripper_angle": gripper_angle,
            "gripper_width_m": width,
            "floor_contact": floor,
            "robot_cube_contact": robot_contact,
            "unsafe_collision": unsafe,
            "out_of_bounds": bool(outside),
            "joint_limit": self._joint_limit,
            "surface_z": self.surface_z,
            "sim_time": self._physics_steps * self.physics_dt,
        }

    @property
    def elapsed(self):
        return self._physics_steps * self.physics_dt

    def encode_targets(self, targets, speed):
        return encode_targets(targets, speed, self.joint_ranges)

    def _observation(self):
        return observe(
            self.last_sample, self.initial_pose, self.joint_positions,
            self.data.qvel[self.joint_dof_addresses], self.control_targets,
            self._previous_action, np.asarray(self.goal_xy),
        )

    def _finite_physics(self):
        return np.isfinite(self.data.time) and all(
            np.isfinite(values).all() for values in (self.data.qpos, self.data.qvel, self.data.ctrl)
        )

    def _abort_invalid_state(self, last_sample, last_info):
        # Preserve the last observation sent to the policy. The current state
        # cannot be put in replay, and cannot be used to resume this episode.
        info = dict(
            last_info, phase="failure", success=False, terminated=True, truncated=False,
            reason="invalid_state", events=["invalid_state"], hold_time=0.0,
            grasp_valid=False, lift_valid=False, transport_valid=False, release_valid=False,
            supported=False, stable_on_surface=False, footprint_inside=False,
            sim_time=self._physics_steps * self.physics_dt,
        )
        value, terms = reward(
            last_sample, last_sample, last_info, info, self._previous_action,
            self._previous_action, 0.0,
        )
        self.last_sample = last_sample
        self.last_info = dict(info, reward_terms=terms)
        self._done = True
        return self._last_finite_observation.copy(), float(value), True, False, dict(self.last_info)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._done = True
        options = options or {}
        pose = np.asarray(
            options["cube_pose"] if "cube_pose" in options else self.np_random.uniform(SPAWN_LOW, SPAWN_HIGH),
            dtype=float,
        )
        if pose.shape != (3,) or not np.all(np.isfinite(pose)) or np.any(pose < SPAWN_LOW) or np.any(pose > SPAWN_HIGH):
            raise ValueError("cube_pose must be [x, y, yaw] within the official spawn range")

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.joint_qpos_addresses] = self.initial_joint_positions
        self.data.ctrl[self.actuator_ids] = self.initial_joint_positions
        mujoco.mj_kinematics(self.model, self.data)
        self.initial_pose = pose.copy()
        x, y, yaw = pose
        position = self.base_origin + self.base_rotation @ np.array([x, y, self.surface_z + CUBE_HALF_SIZE])
        # The supplied base frame is aligned to world, up to calibration rounding.
        if not np.allclose(self.base_rotation, np.eye(3), rtol=0.0, atol=1e-6):
            raise ValueError("This scene requires a world-aligned base frame")
        qpos_start = self._cube_qpos_address
        self.data.qpos[qpos_start:qpos_start + 3] = position
        self.data.qpos[qpos_start + 3:qpos_start + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_step1(self.model, self.data)
        self._previous_action.fill(0)
        self._physics_steps = 0
        self._joint_limit = False
        self._tracker.reset()
        self.last_sample = self.measure()
        if self.last_sample["robot_cube_contact"] or self.last_sample["unsafe_collision"]:
            raise RuntimeError(f"Preparation pose is in collision for cube pose {pose.tolist()}")
        self.last_info = self._tracker.update(self.last_sample, 0.0)
        self.last_info = dict(self.last_info, initial_cube_pose=pose.tolist(), sim_time=0.0)
        observation = self._observation()
        if self.last_info["terminated"] or not self._finite_physics() or not self.observation_space.contains(observation):
            raise RuntimeError("Invalid simulator state during reset")
        self._last_finite_observation = observation.copy()
        self._done = False
        return observation, dict(self.last_info)

    def step(self, action, *, servo_fraction=None):
        if self._done:
            raise gym.error.ResetNeeded("Call reset() before step()")
        if self.servo_mode == "policy":
            if servo_fraction is None or not np.isfinite(servo_fraction) or not 0.0 <= servo_fraction <= 1.0:
                raise ValueError("Policy servo requires a finite interpolation fraction in [0, 1]")
            mix_fraction = float(servo_fraction)
        else:
            if servo_fraction is not None:
                raise ValueError("Per-action servo interpolation requires policy mode")
            mix_fraction = self.servo_fraction
        before_sample, before_info = self.last_sample, self.last_info
        if not self._finite_physics():
            return self._abort_invalid_state(before_sample, before_info)
        previous_targets = self.control_targets
        controls, action = joint_command(
            action, previous_targets, self.joint_ranges, self.action_scale,
        )
        self.data.ctrl[self.actuator_ids] = controls

        events, elapsed = [], 0.0
        sample, info = before_sample, before_info
        for step in range(1, self.frame_skip + 1):
            if mix_fraction:
                mix = mix_fraction * (1.0 - step / self.frame_skip)
                self.data.ctrl[self.actuator_ids] = controls + mix * (previous_targets - controls)
            # Starting with the current position/velocity stages, advance dynamics
            # then refresh contacts and geometry at the new physical time.
            prior_time = self.data.time
            mujoco.mj_step2(self.model, self.data)
            mujoco.mj_step1(self.model, self.data)
            if self.data.time <= prior_time or not self._finite_physics():
                return self._abort_invalid_state(before_sample, before_info)
            self._physics_steps += 1
            elapsed += self.physics_dt
            sample = self.measure()
            info = self._tracker.update(sample, self.physics_dt)
            if info["reason"] == "invalid_state":
                return self._abort_invalid_state(before_sample, before_info)
            events.extend(info["events"])
            if info["terminated"] or info["truncated"]:
                break

        self.last_sample = sample
        self.last_info = dict(
            info, events=events, sim_time=sample["sim_time"],
            initial_cube_pose=self.initial_pose.tolist(),
            action=action.tolist(), joint_command_rad=controls.tolist(),
        )
        if self.servo_mode == "policy":
            self.last_info["servo_fraction"] = mix_fraction
        value, terms = reward(
            before_sample, sample, before_info, self.last_info, action, self._previous_action, elapsed,
        )
        self.last_info["reward_terms"] = terms
        self._previous_action = action.copy()
        observation = self._observation()
        if not np.isfinite(observation).all() or not np.isfinite(value):
            return self._abort_invalid_state(before_sample, before_info)
        self._last_finite_observation = observation.copy()
        self._done = self.last_info["terminated"] or self.last_info["truncated"]
        return (
            observation, float(value), bool(self.last_info["terminated"]),
            bool(self.last_info["truncated"]), dict(self.last_info),
        )

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self._height, width=self._width)
        self._renderer.update_scene(self.data, camera="evaluation_view")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
