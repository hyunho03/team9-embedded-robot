"""An observation-conditioned EE actor and task-independent inverse kinematics."""

from pathlib import Path

import mujoco
import numpy as np


FORMAT = "advanced_ee_local_regression_v1"
POSITION = slice(0, 3)
NORMAL = slice(3, 6)
DISTAL = slice(6, 9)
JAW = 9
RATE = 10
DURATION = 11


class PoseKinematics:
    """Convert a requested pose to five joint angles in the course model."""

    def __init__(self, env):
        self.model = env.model
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = env.data.qpos
        self.site = env.grasp_site_id
        self.qpos = env.joint_qpos_addresses[:5]
        self.dofs = env.joint_dof_addresses[:5]
        self.limits = env.joint_ranges[:5].T
        self.origin = env.data.site_xpos[env.base_site_id].copy()
        self.base = env.data.site_xmat[env.base_site_id].reshape(3, 3).T.copy()
        self.jac_pos = np.zeros((3, self.model.nv))
        self.jac_rot = np.zeros((3, self.model.nv))

    def forward(self, joints):
        self.data.qpos[self.qpos] = joints
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        position = self.base @ (self.data.site_xpos[self.site] - self.origin)
        rotation = self.base @ self.data.site_xmat[self.site].reshape(3, 3)
        return position, rotation[:, 0], -rotation[:, 2]

    def solve(self, target_pose, seed):
        joints = np.clip(seed, *self.limits)
        best_joints, best_loss = joints.copy(), np.inf
        position, normal, distal = target_pose.reshape(3, 3)
        for _ in range(60):
            current, jaw_axis, approach_axis = self.forward(joints)
            residual = np.r_[
                position - current, 0.040 * (normal - jaw_axis),
                0.030 * (distal - approach_axis),
            ]
            loss = float(residual @ residual)
            if loss < best_loss:
                best_joints, best_loss = joints.copy(), loss
            if loss < 1e-13:
                break
            mujoco.mj_jacSite(self.model, self.data, self.jac_pos, self.jac_rot, self.site)
            angular = (self.base @ self.jac_rot[:, self.dofs]).T
            jacobian = np.vstack((
                self.base @ self.jac_pos[:, self.dofs],
                0.040 * np.cross(angular, jaw_axis).T,
                0.030 * np.cross(angular, approach_axis).T,
            ))
            step = np.linalg.solve(jacobian.T @ jacobian + 2.5e-6 * np.eye(5),
                                   jacobian.T @ residual)
            update = np.clip(joints + np.clip(step, -0.19, 0.19), *self.limits)
            if np.max(np.abs(update - joints)) < 1e-6:
                break
            joints = update
        return best_joints


def yaw_matrix(angle):
    angle = np.asarray(angle)
    rotation = np.zeros((*angle.shape, 3, 3))
    rotation[..., 0, 0] = rotation[..., 1, 1] = np.cos(angle)
    rotation[..., 1, 0] = np.sin(angle)
    rotation[..., 0, 1] = -rotation[..., 1, 0]
    rotation[..., 2, 2] = 1.0
    return rotation


class EEPolicy:
    """Predict EE poses, jaw angles, rates and gate timing from fitted data."""

    def __init__(self, contexts, trajectories, pose_frames, offsets, bandwidth, env=None, *,
                 servo_profile=None):
        self.contexts = np.asarray(contexts)
        self.trajectories = np.asarray(trajectories)
        self.pose_frames = np.asarray(pose_frames, dtype=bool)
        self.offsets = np.asarray(offsets)
        self.bandwidth = np.asarray(bandwidth)
        self.servo_profile = None if servo_profile is None else np.asarray(servo_profile, dtype=float)
        if self.servo_profile is not None and (
            self.servo_profile.shape != (self.trajectories.shape[1],)
            or not np.isfinite(self.servo_profile).all()
            or np.any((self.servo_profile < 0) | (self.servo_profile > 1))
        ):
            raise ValueError("Learned servo profile must contain one interpolation fraction in [0, 1] per landmark.")
        self.last_context = None
        self.last_segment = None
        self.env = None
        if env is not None:
            self.bind(env)

    def bind(self, env):
        self.env = env
        self.kinematics = None
        self.last_segment = None
        return self

    def targets_for(self, observation):
        x, y, sine, cosine = observation[1:5]
        yaw = np.arctan2(sine, cosine) / 4
        relative = self.contexts - [x, y, yaw]
        relative[:, 2] = np.angle(np.exp(4j * relative[:, 2])) / 4
        scaled = relative / self.bandwidth
        distance = np.sum(scaled**2, axis=1)
        anchor = int(np.argmin(distance))
        mapped = self.trajectories.copy()
        # Express pickup poses as a transform of the observed initial cube.
        # Carry and release targets use the fixed workboard coordinate frame.
        rotate = yaw_matrix(-relative[:, 2])
        delta_xy = np.c_[relative[:, :2], np.zeros(len(relative))]
        centers = np.c_[self.contexts[:, :2], np.zeros(len(relative))]
        for segment in np.flatnonzero(self.pose_frames):
            mapped[:, segment, POSITION] = (
                rotate @ (mapped[:, segment, POSITION] - centers)[..., None]
            )[..., 0] + centers - delta_xy
            for axis in (NORMAL, DISTAL):
                mapped[:, segment, axis] = (rotate @ mapped[:, segment, axis, None])[..., 0]
        # A 5-DOF arm can reach multiple separated wrist branches. Mixing
        # opposing grasp axes would create a target no demonstration used.
        axes = mapped[:, 1, NORMAL]
        branches = np.sum((axes - axes[anchor])**2, axis=-1)
        distals = mapped[:, 1, DISTAL]
        pitch = np.sum((distals - distals[anchor])**2, axis=-1)
        weights = np.exp(-distance + distance.min() - 8.0 * branches - 4.0 * pitch)
        linear = np.c_[np.ones(len(weights)), scaled]
        lhs = linear.T @ (weights[:, None] * linear) + np.diag([1e-5, 0.015, 0.015, 0.015])
        centered = (mapped - mapped[anchor]).reshape(len(weights), -1)
        rhs = linear.T @ (weights[:, None] * centered)
        fitted = mapped[anchor] + np.linalg.solve(lhs, rhs)[0].reshape(mapped[anchor].shape)
        fitted += self.offsets
        for axis in (NORMAL, DISTAL):
            fitted[:, axis] /= np.maximum(np.linalg.norm(fitted[:, axis], axis=1, keepdims=True), 1e-12)
        fitted[:, DURATION] = np.clip(fitted[:, DURATION], 0.05, 30.0)
        return fitted

    def ee_action(self, observation):
        context = np.asarray(observation[1:5])
        if not np.array_equal(context, self.last_context):
            self.targets = self.targets_for(observation)
            self.ends = np.cumsum(self.targets[:, DURATION])
            self.last_context = context.copy()
            self.last_segment = None
        stage = int(np.clip(np.searchsorted(self.ends, observation[0], side="right"), 0, len(self.ends) - 1))
        return stage, self.targets[stage]

    def predict(self, observation):
        if self.env is None:
            raise RuntimeError("Bind the EE actor to a course-model environment.")
        if self.kinematics is None or observation[0] == 0:
            self.kinematics = PoseKinematics(self.env)
            self.last_segment = None
        stage, action = self.ee_action(observation)
        if stage != self.last_segment:
            joints = self.kinematics.solve(action[:9], observation[5:10])
            self.command = self.env.encode_targets(np.r_[joints, action[JAW]], np.clip(action[RATE], 0, 1))
            position, normal, distal = self.kinematics.forward(joints)
            self.last_control_info = {
                "ee_policy_segment": stage,
                "ee_policy_output": action.tolist(),
                "ee_projected_position_m": position.tolist(),
                "ee_projected_jaw_axis": normal.tolist(),
                "ee_projected_approach_axis": distal.tolist(),
                "ee_position_error_m": float(np.linalg.norm(position - action[POSITION])),
                "ee_jaw_axis_error_rad": float(np.arccos(np.clip(normal @ action[NORMAL], -1, 1))),
                "ee_approach_error_rad": float(np.arccos(np.clip(distal @ action[DISTAL], -1, 1))),
            }
            if self.servo_profile is not None:
                self.last_control_info["policy_servo_fraction"] = float(self.servo_profile[stage])
            self.last_segment = stage
        return self.command.copy()

    def with_offsets(self, offsets):
        return EEPolicy(
            self.contexts, self.trajectories, self.pose_frames, offsets, self.bandwidth, self.env,
            servo_profile=self.servo_profile,
        )

    def with_servo_profile(self, profile):
        return EEPolicy(
            self.contexts, self.trajectories, self.pose_frames, self.offsets, self.bandwidth, self.env,
            servo_profile=profile,
        )

    def save(self, path):
        extra = {} if self.servo_profile is None else {"servo_profile": self.servo_profile}
        with Path(path).open("xb") as stream:
            np.savez_compressed(
                stream, format=FORMAT, contexts=self.contexts, trajectories=self.trajectories,
                pose_frames=self.pose_frames, offsets=self.offsets, bandwidth=self.bandwidth, **extra,
            )


def load_ee_policy(path, env=None):
    with np.load(path, allow_pickle=False) as archive:
        if archive["format"].item() != FORMAT:
            raise ValueError("Unsupported direct EE actor format.")
        profile = archive["servo_profile"] if "servo_profile" in archive.files else None
        inputs = tuple(archive[name] for name in (
            "contexts", "trajectories", "pose_frames", "offsets", "bandwidth",
        ))
        if "ik_priority_profile" in archive.files:
            from .ik_priority_policy import ReachableEE

            return ReachableEE(*inputs, env=env, servo_profile=profile,
                               priorities=archive["ik_priority_profile"])
        return EEPolicy(*inputs, env=env, servo_profile=profile)
