"""Reward-tuned observed-cube feedback for the aligned direct-joint actor."""

from pathlib import Path

import mujoco
import numpy as np

from .aligned import AlignedPolicy
from .control import encode_targets
from .env import CUBE_HALF_SIZE, GOAL_XY, ROBOT_JOINT_NAMES


FORMAT = "aligned_feedback_abs_joints_v1"
BASE_FIELDS = ("poses", "targets", "offsets", "durations", "theta")
GAIN_NAMES = ("level", "center_xy", "touchdown_z", "withdrawal")
EXTENDED_GAIN_NAMES = (*GAIN_NAMES, "level_lead_s", "carry_inset_mm", "gripper_preload", "lowering_rate")


class FeedbackPolicy:
    def __init__(self, gains, *, model=None, **base):
        self.gains = np.asarray(gains, dtype=float)
        if self.gains.shape not in ((4,), (8,)) or not np.isfinite(self.gains).all():
            raise ValueError("Expected four or eight finite feedback gains")
        self.extended = len(self.gains) == 8
        theta = np.asarray(base["theta"], dtype=float).copy()
        theta[1] += self.gains[3]
        if self.extended:
            theta[2] -= self.gains[6]
            theta[4] += self.gains[7]
        self.base = AlignedPolicy(**{**base, "theta": theta})
        self.model = model or mujoco.MjModel.from_xml_path(
            str(Path(__file__).resolve().parent / "models" / "advanced_scene.xml"),
        )
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site("grasp_center").id
        self.qpos_addresses = np.array([self.model.joint(name).qposadr.item() for name in ROBOT_JOINT_NAMES])
        self.dof_addresses = np.array([self.model.joint(name).dofadr.item() for name in ROBOT_JOINT_NAMES])
        self.limits = np.array([
            (max(self.model.joint(name).range[0], self.model.actuator(name).ctrlrange[0]),
             min(self.model.joint(name).range[1], self.model.actuator(name).ctrlrange[1]))
            for name in ROBOT_JOINT_NAMES
        ])
        self.dx = np.zeros((3, self.model.nv))
        self.dw = np.zeros((3, self.model.nv))

    @classmethod
    def from_file(cls, path):
        with np.load(path, allow_pickle=False) as state:
            return cls(state["gains"], **{key: state[key] for key in BASE_FIELDS})

    def predict(self, observation):
        action = self.base.predict(observation)
        seconds = observation[0]
        carry_end = self.base.ends[4]
        lead = self.gains[4] if self.extended else 0.9
        if not np.any(self.gains[:3]) or not carry_end - lead < seconds <= self.base.ends[5]:
            return action
        cube = observation[23:26]
        hand = observation[38:41]
        if np.linalg.norm(hand - cube) > 0.025:
            return action
        current_cube_axes = self._rotation(observation[26:32])
        current_hand_rot = self._rotation(observation[41:47])
        up = int(np.argmax(np.abs(current_cube_axes[2])))
        cube_up = current_cube_axes[:, up] * np.sign(current_cube_axes[2, up])
        held_center = current_hand_rot.T @ (cube - hand)
        held_up = current_hand_rot.T @ cube_up

        low, high = self.limits.T
        joints = low + 0.5 * (action[:6] + 1.0) * (high - low)
        self.data.qpos[self.qpos_addresses] = joints
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        reference_rot = self.data.site_xmat[self.site].reshape(3, 3)
        center_offset = reference_rot @ held_center
        reference_cube = self.data.site_xpos[self.site] + center_offset
        reference_up = reference_rot @ held_up
        mujoco.mj_jacSite(self.model, self.data, self.dx, self.dw, self.site)
        angular = self.dw[:, self.dof_addresses[:5]].T
        orientation_scale = 0.064 if self.extended else 0.032
        jacobian = np.vstack((
            self.dx[:, self.dof_addresses[:5]] + np.cross(angular, center_offset).T,
            orientation_scale * np.cross(angular, reference_up).T,
        ))
        progress = np.clip((seconds - carry_end + lead) / lead, 0.0, 1.0)
        level, center, touchdown = self.gains[:3] * progress
        target_xy = np.asarray(GOAL_XY, dtype=float).copy()
        if self.extended:
            tilt_weight = np.clip((1.0 - reference_up[2] - 0.0015) / 0.012, 0.0, 1.0)
            level *= tilt_weight
            center *= tilt_weight
            target_xy[0] -= self.gains[5] * 0.001 * tilt_weight
        residual = np.r_[
            center * np.clip(target_xy - reference_cube[:2], -0.007, 0.007),
            0.0,
            orientation_scale * level * (np.array([0.0, 0.0, 1.0]) - reference_up),
        ]
        if seconds > carry_end:
            level_center = -0.0048495945 + CUBE_HALF_SIZE - (0.00015 if self.extended else 0.0005)
            residual[2] = touchdown * np.clip(level_center - reference_cube[2], -0.004, 0.004)
        damping = 0.000012 if self.extended else 0.000055
        correction = np.linalg.solve(jacobian.T @ jacobian + damping * np.eye(5), jacobian.T @ residual)
        max_step = 0.20 if self.extended else 0.14
        joints[:5] += np.clip(correction, -max_step, max_step)
        adjusted = encode_targets(joints, 0.5 * (action[-1] + 1.0), self.limits)
        action[:5] = adjusted[:5]
        return action

    @staticmethod
    def _rotation(columns):
        axis_x, axis_y = columns.reshape(2, 3)
        return np.stack((axis_x, axis_y, np.cross(axis_x, axis_y)), axis=1)
