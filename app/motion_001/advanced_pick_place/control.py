"""Direct six-actuator target tracking with synchronized joint-rate bounds."""

import numpy as np


ACTION_MODE = "absolute_joint_targets_and_rate"
ACTION_SIZE = 7


def encode_targets(targets, rate, limits):
    """Normalize six target angles (rad) and a rate fraction in [0, 1]."""
    targets = np.asarray(targets, dtype=np.float64)
    if targets.shape != (6,) or not np.isfinite(targets).all():
        raise ValueError("Joint targets must contain six finite angles in radians")
    if not np.isfinite(rate) or not 0.0 <= rate <= 1.0:
        raise ValueError("Rate fraction must be in [0, 1]")
    low, high = limits.T
    normalized = 2.0 * (np.clip(targets, low, high) - low) / (high - low) - 1.0
    return np.append(normalized, 2.0 * rate - 1.0).astype(np.float32)


def joint_command(action, current, limits, rate_caps):
    """Decode an action and bound the per-tick movement toward all targets."""
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (ACTION_SIZE,) or not np.isfinite(action).all():
        raise ValueError("Policy action must contain seven finite values")
    action = np.clip(action, -1.0, 1.0)
    low, high = limits.T
    target = low + 0.5 * (action[:6] + 1.0) * (high - low)
    rate = 0.5 * (action[-1] + 1.0)
    delta = target - current
    peak = np.max(np.abs(delta) / rate_caps)
    if peak > rate:
        delta *= rate / peak
    return np.clip(current + delta, low, high), action.astype(np.float32)
