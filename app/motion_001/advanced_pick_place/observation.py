"""Policy input from simulator pose, joint encoders and command history."""

import numpy as np
from gymnasium import spaces


OBSERVATION_GROUPS = (
    ("elapsed_s", 1),
    ("initial_cube_xy_base_m", 2),
    ("initial_cube_yaw_sin_cos_fourfold", 2),
    ("joint_position_rad", 6),
    ("joint_velocity_rad_s", 6),
    ("joint_command_rad", 6),
    ("cube_center_base_m", 3),
    ("cube_rotation_axes_base", 6),
    ("cube_velocity_base_m_s", 3),
    ("cube_spin_base_rad_s", 3),
    ("grasp_center_base_m", 3),
    ("grasp_axes_base", 6),
    ("gripper_pad_gap_m", 1),
    ("goal_offset_xy_base_m", 2),
    ("last_normalized_policy_action", 7),
)
OBSERVATION_SIZE = sum(size for _, size in OBSERVATION_GROUPS)
OBSERVATION_SPACE = spaces.Box(-np.inf, np.inf, (OBSERVATION_SIZE,), np.float32)


def observe(sample, pose, joints, joint_velocity, command, previous_action, goal_xy):
    """Build the observation in declared order without solver or judge flags."""
    return np.concatenate((
        [sample["sim_time"], pose[0], pose[1], np.sin(4 * pose[2]), np.cos(4 * pose[2])],
        joints, joint_velocity, command, sample["cube_pos"],
        sample["cube_rot"][:, :2].T.reshape(-1), sample["cube_linvel"], sample["cube_angvel"],
        sample["hand_pos"], sample["hand_rot"][:, :2].T.reshape(-1),
        [sample["gripper_width_m"]], goal_xy - sample["cube_pos"][:2], previous_action,
    )).astype(np.float32)
