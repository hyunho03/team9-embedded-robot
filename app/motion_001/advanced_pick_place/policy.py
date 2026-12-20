"""Contextual radial-basis actor for direct joint and gripper targets."""

from pathlib import Path

import numpy as np


POLICY_FORMAT = "contextual_trajectory_rbf_v1"
ALIGNED_FORMAT = "contextual_aligned_trajectory_v1"
CONTEXT_SCALE = np.array([0.018, 0.023, 0.85, 0.85])


def context_kernel(context, centers, scale):
    residual = (np.asarray(context)[..., None, :] - centers) / scale
    return np.exp(-0.5 * np.sum(residual * residual, axis=-1))


class Policy:
    """The first five observations supply elapsed time and episode context.

    Context coefficients and time knots are learned from physical rollouts.
    Every output channel, including the gripper, comes from the same model.
    """

    def __init__(self, centers, knots, coefficients, bias, correction, scale=CONTEXT_SCALE):
        self.centers = np.asarray(centers, dtype=np.float64)
        self.knots = np.asarray(knots, dtype=np.float64)
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        self.bias = np.asarray(bias, dtype=np.float64)
        self.correction = np.asarray(correction, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        size = len(self.knots)
        if (
            self.centers.ndim != 2 or self.centers.shape[1] != 4
            or self.coefficients.shape != (len(self.centers), size, 7)
            or self.bias.shape != (size, 7) or self.correction.shape != (size, 7)
            or self.scale.shape != (4,) or np.any(self.scale <= 0)
            or self.knots.ndim != 1 or size < 2 or np.any(np.diff(self.knots) <= 0)
        ):
            raise ValueError("Invalid trajectory actor shapes")
        if not all(np.isfinite(value).all() for value in (
            self.centers, self.knots, self.coefficients, self.bias, self.correction, self.scale,
        )):
            raise ValueError("Non-finite trajectory actor weights")
        self._previous_context = None
        self._trajectory = None

    def predict(self, observation):
        state = np.asarray(observation)
        if state.ndim != 1 or len(state) < 5 or not np.isfinite(state[:5]).all():
            raise ValueError("Expected finite elapsed seconds and initial cube context")
        timestamp = float(state[0])
        context = state[1:5]
        if not np.array_equal(self._previous_context, context):
            weights = context_kernel(context, self.centers, self.scale)
            self._trajectory = self.bias + self.correction + np.sum(
                weights[:, None, None] * self.coefficients, axis=0,
            )
            self._previous_context = context.copy()
        upper = np.searchsorted(self.knots, timestamp, side="right")
        upper = int(np.clip(upper, 1, len(self.knots) - 1))
        lower = upper - 1
        weight = np.clip(
            (timestamp - self.knots[lower]) / (self.knots[upper] - self.knots[lower]), 0.0, 1.0,
        )
        action = (1.0 - weight) * self._trajectory[lower] + weight * self._trajectory[upper]
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def with_correction(self, correction):
        return Policy(self.centers, self.knots, self.coefficients, self.bias, correction, self.scale)

    def save(self, path):
        with Path(path).open("xb") as stream:
            np.savez_compressed(
                stream, format=POLICY_FORMAT, centers=self.centers, knots=self.knots,
                coefficients=self.coefficients, bias=self.bias, correction=self.correction,
                scale=self.scale,
            )


def load_policy(path):
    with np.load(path, allow_pickle=False) as data:
        fmt = data["format"].item()
        if fmt == "aligned_abs_joints_v1":
            from .aligned import AlignedPolicy as HistoricalAlignedPolicy

            return HistoricalAlignedPolicy.from_file(path)
        if fmt == "aligned_feedback_abs_joints_v1":
            from .feedback_policy import FeedbackPolicy

            return FeedbackPolicy.from_file(path)
        if fmt == ALIGNED_FORMAT:
            return AlignedPolicy(**{name: data[name] for name in (
                "centers", "labels", "durations", "trajectories", "offsets", "scale", "dt",
            )})
        if fmt != POLICY_FORMAT:
            raise ValueError("Unsupported actor format")
        return Policy(**{name: data[name] for name in (
            "centers", "knots", "coefficients", "bias", "correction", "scale",
        )})


def load_actor(path, env):
    """Load either actuator targets or EE targets with generic pose IK."""
    from .ee_policy import FORMAT as EE_FORMAT, load_ee_policy

    with np.load(path, allow_pickle=False) as data:
        policy_format = data["format"].item()
    if policy_format == EE_FORMAT:
        return load_ee_policy(path, env)
    return load_policy(path)


class AlignedPolicy:
    """Learn a time warp and action curves conditioned on initial pose."""

    def __init__(self, centers, labels, durations, trajectories, offsets, scale, dt):
        self.centers = np.asarray(centers, dtype=np.float64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.durations = np.asarray(durations, dtype=np.float64)
        self.trajectories = np.asarray(trajectories, dtype=np.float64)
        self.correction = np.asarray(offsets, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.dt = float(dt)
        self.knots = np.arange(len(self.correction)) * self.dt
        count = len(self.centers)
        if (
            self.centers.shape != (count, 3) or self.labels.shape != (count,)
            or self.durations.ndim != 2 or self.durations.shape[0] != count
            or self.trajectories.ndim != 4 or self.trajectories.shape[:2] != self.durations.shape
            or self.trajectories.shape[-1] != 7
            or self.correction.ndim != 2 or self.correction.shape[1] != 7
            or self.scale.shape != (3,) or not np.all(self.scale > 0)
            or count == 0 or self.dt <= 0 or not np.isfinite(self.dt)
            or not all(np.isfinite(array).all() for array in (
                self.centers, self.durations, self.trajectories, self.correction,
            ))
        ):
            raise ValueError("Invalid phase-aligned policy weights")
        self._context = None
        self._moves = None
        self._boundaries = None

    def _prepare(self, context):
        residual = (self.centers - context) / self.scale
        distance = np.linalg.norm(residual, axis=1)
        branch = self.labels[np.argmin(distance)]
        members = np.flatnonzero(self.labels == branch)
        members = members[np.argsort(distance[members])[:12]]
        cells = residual[members]
        weights = np.exp(-0.5 * (distance[members] ** 2 - distance[members[0]] ** 2))
        design = np.c_[np.ones(len(cells)), cells]
        gram = design.T @ (weights[:, None] * design) + np.diag([0, 0.08, 0.08, 0.08])
        basis = np.linalg.solve(gram, [1.0, 0.0, 0.0, 0.0]) @ design.T * weights
        timings = np.maximum(1, np.rint(basis @ self.durations[members])) * self.dt
        self._boundaries = np.r_[0.0, np.cumsum(timings)]
        self._moves = np.sum(basis[:, None, None, None] * self.trajectories[members], axis=0)
        self._context = context

    def predict(self, observation):
        obs = np.asarray(observation)
        if obs.ndim != 1 or len(obs) < 5 or not np.isfinite(obs[:5]).all():
            raise ValueError("Expected finite elapsed seconds and initial cube context")
        context = np.array([obs[1], obs[2], np.arctan2(obs[3], obs[4]) / 4.0])
        if not np.array_equal(self._context, context):
            self._prepare(context)
        timestamp = float(obs[0]) + 1e-7
        segment = min(np.searchsorted(self._boundaries, timestamp, side="right") - 1, len(self._moves) - 1)
        start, end = self._boundaries[segment:segment + 2]
        steps = max(round((end - start) / self.dt) - 1, 1)
        phase = np.clip((timestamp - start) / (steps * self.dt), 0.0, 1.0)
        maximum = self._moves.shape[1] - 1
        pos = phase * maximum
        index = max(0, min(int(pos), maximum - 1))
        weight = pos - index
        action = (1 - weight) * self._moves[segment, index] + weight * self._moves[segment, index + 1]
        correction_index = int(np.clip(round(timestamp / self.dt), 0, len(self.correction) - 1))
        return np.clip(action + self.correction[correction_index], -1.0, 1.0).astype(np.float32)

    def with_correction(self, correction):
        return AlignedPolicy(
            self.centers, self.labels, self.durations, self.trajectories, correction, self.scale, self.dt,
        )

    def save(self, path):
        with Path(path).open("xb") as stream:
            np.savez_compressed(
                stream, format=ALIGNED_FORMAT, centers=self.centers, labels=self.labels,
                durations=self.durations, trajectories=self.trajectories,
                offsets=self.correction, scale=self.scale, dt=self.dt,
            )
