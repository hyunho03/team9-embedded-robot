"""Learned inverse kinematics priorities for the direct EE actor."""

import mujoco
import numpy as np

from .ee_policy import EEPolicy, FORMAT, PoseKinematics


class PriorityKinematics(PoseKinematics):
    """Damped IK with policy-selected task-space priorities."""

    def solve(self, target_pose, seed):
        if self.priority is None:
            return super().solve(target_pose, seed)
        vertical, jaw, approach, restart = self.priority
        weight = np.r_[1.0, 1.0, vertical, [0.040 * jaw] * 3, [0.030 * approach] * 3]
        starts = [np.clip(seed, *self.limits)]
        if restart:
            baseline = super().solve(target_pose, seed)
            elbow_wrist = np.array([0, 0, 0.22, -0.18, 0])
            starts.extend((baseline, np.clip(baseline + elbow_wrist, *self.limits),
                           np.clip(baseline - elbow_wrist, *self.limits)))
        position, desired_jaw, desired_approach = target_pose.reshape(3, 3)
        best = starts[0].copy()
        best_loss = np.inf
        for initial in starts:
            joints = initial.copy()
            for _ in range(65):
                current, jaw_axis, approach_axis = self.forward(joints)
                residual = weight * np.r_[position - current, desired_jaw - jaw_axis,
                                          desired_approach - approach_axis]
                loss = float(residual @ residual)
                if loss < best_loss:
                    best, best_loss = joints.copy(), loss
                if loss < 1e-13:
                    break
                mujoco.mj_jacSite(self.model, self.data, self.jac_pos, self.jac_rot, self.site)
                angular = (self.base @ self.jac_rot[:, self.dofs]).T
                jacobian = weight[:, None] * np.vstack((
                    self.base @ self.jac_pos[:, self.dofs], np.cross(angular, jaw_axis).T,
                    np.cross(angular, approach_axis).T,
                ))
                delta = np.linalg.solve(jacobian.T @ jacobian + 2.5e-6 * np.eye(5),
                                        jacobian.T @ residual)
                next_joints = np.clip(joints + np.clip(delta, -0.19, 0.19), *self.limits)
                if np.max(np.abs(next_joints - joints)) < 1e-6:
                    break
                joints = next_joints
        return best


class ReachableEE(EEPolicy):
    """Keep the trained planner and jaw outputs, with learned IK setting rows."""

    def __init__(self, *args, priorities, **kwargs):
        super().__init__(*args, **kwargs)
        self.priorities = np.asarray(priorities, dtype=float)
        if (self.priorities.shape != (self.trajectories.shape[1], 4)
                or not np.isfinite(self.priorities).all()
                or np.any((self.priorities[:, 0] < 1) | (self.priorities[:, 0] > 5))
                or np.any((self.priorities[:, 1:3] < 0.1) | (self.priorities[:, 1:3] > 1))
                or not np.isin(self.priorities[:, 3], (0, 1)).all()):
            raise ValueError("Invalid per-landmark IK priorities")

    def predict(self, observation):
        if observation[0] == 0:
            return super().predict(observation)
        index, _ = self.ee_action(observation)
        priority = self.priorities[index]
        default = np.array_equal(priority, [1, 1, 1, 0])
        if not default and not isinstance(self.kinematics, PriorityKinematics):
            self.kinematics = PriorityKinematics(self.env)
        if isinstance(self.kinematics, PriorityKinematics):
            self.kinematics.priority = None if default else priority
        result = super().predict(observation)
        if not default:
            self.last_control_info["policy_ik_priority"] = priority.tolist()
        return result

    def save(self, path):
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, format=FORMAT, contexts=self.contexts, trajectories=self.trajectories,
                                pose_frames=self.pose_frames, offsets=self.offsets, bandwidth=self.bandwidth,
                                servo_profile=self.servo_profile, ik_priority_profile=self.priorities)
