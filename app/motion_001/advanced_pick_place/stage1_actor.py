"""Learn approach and closing targets in the frozen EE policy representation."""

import numpy as np

from .ee_policy import DISTAL, NORMAL, POSITION, RATE, EEPolicy


PARAMETER_NAMES = (
    "descent_fixed_jaw_axis_mm",
    "descent_horizontal_approach_axis_mm",
    "descent_height_mm",
    "descent_tool_pitch_deg",
    "descent_rate_delta",
    "closing_fixed_jaw_axis_mm",
    "closing_height_mm",
)


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def approach_actor(parent, parameters, env=None):
    """Fit pose changes in each exemplar frame and reuse the original actor."""
    params = np.asarray(parameters, dtype=float)
    if params.shape != (len(PARAMETER_NAMES),) or not np.isfinite(params).all():
        raise ValueError("Expected seven finite approach parameters")
    side, fore, height, pitch, speed, close_side, close_height = params
    samples = parent.trajectories.copy()
    if np.any(params):
        for index, lateral, forward, vertical in ((1, side, fore, height), (2, close_side, 0.0, close_height)):
            normal = _unit(samples[:, index, NORMAL])
            distal = _unit(samples[:, index, DISTAL])
            normal_xy = _unit(normal * [1, 1, 0])
            approach_xy = _unit(np.cross(normal_xy, [0, 0, 1]))
            approach_xy *= np.where(np.sum(approach_xy * distal, axis=1, keepdims=True) >= 0, 1, -1)
            samples[:, index, POSITION] += 0.001 * (
                lateral * normal_xy + forward * approach_xy + np.array((0., 0., vertical))
            )
        angle = np.deg2rad(pitch)
        normal = _unit(samples[:, 1, NORMAL])
        distal = _unit(samples[:, 1, DISTAL])
        samples[:, 1, DISTAL] = (
            distal * np.cos(angle) + np.cross(normal, distal) * np.sin(angle)
            + normal * np.sum(normal * distal, axis=1, keepdims=True) * (1 - np.cos(angle))
        )
        samples[:, 1, RATE] = np.clip(samples[:, 1, RATE] + speed, 0.15, 0.95)
    return EEPolicy(parent.contexts, samples, parent.pose_frames, parent.offsets, parent.bandwidth, env)
