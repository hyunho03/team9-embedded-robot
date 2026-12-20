"""Check each live HOME command with the calibrated static geometry."""

import json
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from check_driver import calibrated_limits
from pick_clearance import MIN_BOARD_M, Scene
from pose_cycle import CUBE_THRESHOLD_MM, FLOOR_THRESHOLD_MM
from random_path import targets
from random_screen import _geometry, _poses
from ruler import CONFIG


class _LiveScene(Scene):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.geom_ids = np.array([geom for geom, _ in self.meshes])
        bounds = [(vertices.min(axis=0), vertices.max(axis=0)) for _, vertices in self.meshes]
        lo, hi = np.asarray(bounds).transpose(1, 0, 2)
        self.centers = (lo + hi) / 2
        self.radii = (hi - lo) / 2
        self.cube_extent = self.half * np.array([np.sqrt(2.), np.sqrt(2.), 1.])
        # Reuse the collision state when the fast bound needs a vertex check.
        self._position = None

    def forward(self, q):
        q = np.asarray(q, dtype=float)
        if (q.shape != (6,) or not np.isfinite(q).all()
                or np.any(q < self.low) or np.any(q > self.high)):
            raise ValueError("HOME 경로 관절 한계 초과")
        key = q.tobytes()
        if key == self._position:
            return
        d = self.data
        d.qpos[self.env.joint_qpos_addresses] = q
        address = self.cube_address
        d.qpos[address:address+3] = self.cube_center
        d.qpos[address+3:address+7] = self.cube_quat
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        mujoco.mj_collision(self.model, d)
        self._position = key

    def measure(self, q, stage):
        self.forward(q)
        d = self.data
        rotations = d.geom_xmat[self.geom_ids].reshape(-1, 3, 3)
        positions = d.geom_xpos[self.geom_ids]
        if self.empty:
            # Empty-board clearance uses only the world-Z mesh support.
            z_axis = rotations[:, 2, :]
            bottoms = (np.einsum("ij,ij->i", z_axis, self.centers) + positions[:, 2]
                       - np.einsum("ij,ij->i", abs(z_axis), self.radii))
            cube = None
        else:
            centers = (rotations @ self.centers[..., None])[..., 0] + positions
            radii = (abs(rotations) @ self.radii[..., None])[..., 0]
            bottoms = centers[:, 2] - radii[:, 2]
            relative = abs(centers - d.geom_xpos[self.cube_geom])
            gaps = np.maximum(0., relative - radii - self.cube_extent)
            cube = 1000 * float(np.linalg.norm(gaps, axis=1).min())
        floor_z = d.geom_xpos[self.floor_geom, 2] + self.model.geom_size[self.floor_geom, 2]
        floor = 1000 * (float(bottoms.min()) - floor_z)
        effective = floor - self.height_error_mm
        if (floor < FLOOR_THRESHOLD_MM or effective < MIN_BOARD_M * 1000
                or (cube is not None and cube < CUBE_THRESHOLD_MM)):
            # Rotated boxes enclose each full mesh. Near a threshold, recover
            # the original vertex-based result to avoid extra false rejections.
            return super().measure(q, stage)
        # mj_collision has already refreshed ncon. Avoid constructing Python
        # contact views for the common case of an empty contact list.
        if d.ncon:
            self.contacts(stage, allow_pad=False)
        return {"effective_floor_mm": effective, "cube_mm": cube}


class HomeGeometry:
    def __init__(self, pose, settings):
        release = Path(__file__).resolve().parent / "motion_001"
        # The overlay may be tested locally against a separate Sync1 app.
        if not (release / "advanced_pick_place").is_dir():
            from direct_plan import APP

            release = APP / "motion_001"
        sys.path.insert(0, str(release))
        try:
            from advanced_pick_place.env import AdvancedEnv
        finally:
            sys.path.pop(0)

        # The constructor loads the robot geometry and calibrated sites.
        # Scene owns its own MjData and sets all joint and cube positions.
        self.env = AdvancedEnv()
        try:
            low, high, _ = calibrated_limits(json.loads((CONFIG / "robot.v1.json").read_bytes()))
            engine = SimpleNamespace(runner=SimpleNamespace(env=self.env),
                                     low=np.maximum(low, self.env.joint_ranges[:, 0]),
                                     high=np.minimum(high, self.env.joint_ranges[:, 1]))
            empty = pose is None
            cube, _ = targets((.280, 0., 0.) if empty else pose, settings["offset_mm"])
            self.scene = _LiveScene(engine, cube, height_error_mm=settings["height_error_mm"],
                                    empty=empty, board_workspace=True)
        except BaseException:
            self.env.close()
            raise
        self._sample = lru_cache(maxsize=512)(self._measure_sample)

    def close(self):
        self._sample.cache_clear()
        self.env.close()

    def _measure_sample(self, sample, exact):
        row = np.frombuffer(sample, dtype=np.float64)
        if exact:
            return Scene.measure(self.scene, row, "HOME")
        return self.scene.measure(row, "HOME")

    def check(self, q, command, previous=None):
        """Check the actual pose, the next target, and their quantized transitions."""
        path = _poses([q, command])
        traces = [_geometry(path)]
        if previous is not None:
            traces.extend((_geometry(_poses([q, previous])),
                           _geometry(_poses([previous, command]))))
        samples = np.unique(np.vstack([sample for trace in traces for sample in trace]), axis=0)
        # Full mesh distances are useful for the stopped pose report. Keep
        # exact and conservative measurements separate in the cache.
        exact = previous is None and np.array_equal(path[0], path[1])
        floor, cube = float("inf"), float("inf")
        for row in samples:
            try:
                result = self._sample(row.tobytes(), exact)
            except ValueError as error:
                if "HOME 여유 부족:" not in str(error):
                    raise
                raise ValueError(f"{error} (작업판 높이 보정 {self.scene.height_error_mm:.3f} mm)") from error
            floor = min(floor, result["effective_floor_mm"])
            if result["cube_mm"] is not None:
                cube = min(cube, result["cube_mm"])
        return {"effective_floor_mm": floor, "cube_mm": None if self.scene.empty else cube}
