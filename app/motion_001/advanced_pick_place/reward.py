"""Physics-based progress feedback shared by training and evaluation."""

import numpy as np


GOAL_XY = np.array([0.390, 0.0])


def reward(before, after, previous_info, info, action, previous_action, elapsed):
    """Reward measured progress, with the terminal bonus gated by the judge."""
    approach = np.linalg.norm(before["cube_pos"] - before["hand_pos"])
    current_approach = np.linalg.norm(after["cube_pos"] - after["hand_pos"])
    goal_distance = np.linalg.norm(before["cube_pos"][:2] - GOAL_XY)
    current_goal_distance = np.linalg.norm(after["cube_pos"][:2] - GOAL_XY)
    retained = previous_info["grasp_valid"] and info["grasp_valid"]
    lifted = not before["floor_contact"] and not after["floor_contact"]
    terms = {
        "approach": float(4.0 * (approach - current_approach) if not previous_info["grasp_valid"] else 0.0),
        "lift": float(8.0 * (after["cube_pos"][2] - before["cube_pos"][2])
                      if retained and not previous_info["lift_valid"] else 0.0),
        "carry": float(8.0 * (goal_distance - current_goal_distance) if retained and lifted else 0.0),
        "hold": float(0.5 * (info["hold_time"] - previous_info["hold_time"])),
        "success": 15.0 if info["success"] and not previous_info["success"] else 0.0,
        "unsafe": -1.0 if after["unsafe_collision"] else 0.0,
        "time": -0.05 * elapsed,
        "smoothness": float(-0.001 * np.sum(np.square(action - previous_action))),
    }
    return float(sum(terms.values())), terms
