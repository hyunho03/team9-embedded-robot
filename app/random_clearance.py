"""Open-jaw approach clearance using conservative bounds and exact fallback."""

import math

import mujoco
import numpy as np

from pick_clearance import MIN_BOARD_M, PICK_ZONE_XY_M, PICK_ZONE_Z_M, Scene
from pose_cycle import CUBE_THRESHOLD_MM, FLOOR_THRESHOLD_MM, require_clearance


# Near the threshold, evaluate with the reference implementation so changes
# in floating-point operation order cannot change an acceptance decision.
ROUND_OFF_MM = 1e-7
VALID_STAGES = ("READY", "PREGRASP")


class ApproachScene(Scene):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.exact_count = 0
        self.fast_count = 0
        self.geom_ids = np.array([geom for geom, _ in self.meshes])
        low = np.array([pts.min(axis=0) for _, pts in self.meshes])
        high = np.array([pts.max(axis=0) for _, pts in self.meshes])
        self.centers = (low + high) * .5
        self.radii = (high - low) * .5
        self.far_extent = self.half * np.array([math.sqrt(2.), math.sqrt(2.), 1.])
        self.pad_ids = [self.env.fixed_pad_site_id, self.env.moving_pad_site_id]
        rigid_vertices = {}
        for geom, vertices in self.meshes:
            body = int(self.model.geom_bodyid[geom])
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, self.model.geom_quat[geom])
            points = vertices @ rotation.reshape(3, 3).T + self.model.geom_pos[geom]
            rigid_vertices.setdefault(body, []).append(points)
        self.body_ids = np.array(list(rigid_vertices))
        points = [np.concatenate(rigid_vertices[body]) for body in self.body_ids]
        body_low = np.array([vertices.min(axis=0) for vertices in points])
        body_high = np.array([vertices.max(axis=0) for vertices in points])
        self.body_centers = (body_low + body_high)*.5
        self.body_radii = (body_high - body_low)*.5


    def _eligible(self, stage):
        return stage in VALID_STAGES and self.field_grip is None and self.cube_local is None and not self.empty

    def _prepare(self, q, stage):
        """Run position and all contact computations for each sampled pose."""
        q = np.asarray(q, dtype=float)
        if (q.shape != (6,) or not np.isfinite(q).all()
                or np.any(q < self.low) or np.any(q > self.high)):
            raise ValueError("파지 경로 관절 한계 초과")
        d = self.data
        d.qpos[self.env.joint_qpos_addresses] = q
        address = self.cube_address
        d.qpos[address:address+3] = self.cube_center
        d.qpos[address+3:address+7] = self.cube_quat
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        mujoco.mj_collision(self.model, d)
        if d.ncon:
            self.contacts(stage, allow_pad=False)
        center = d.geom_xpos[self.cube_geom]
        tool_z = d.site_xpos[self.env.grasp_site_id, 2]
        floor_z = d.geom_xpos[self.floor_geom, 2] + self.model.geom_size[self.floor_geom, 2]
        return d, center, tool_z, floor_z

    def _result(self, d, floor_z, tool_z, floor_mm, cube_mm):
        error = self.height_error_mm
        return dict(floor_mm=floor_mm, cube_mm=cube_mm, moving_gap_mm=None,
                    opposed=False, effective_floor_mm=floor_mm - error,
                    model_tool_z_mm=float((tool_z-floor_z)*1000),
                    tool_z_mm=float((tool_z-floor_z)*1000) - error,
                    pad_z_mm=((d.site_xpos[self.pad_ids, 2]-floor_z)*1000-error).tolist())

    def _terminal(self, stage, d, center, tool_z):
        if stage != "PREGRASP":
            return False
        delta_xy = d.site_xpos[self.env.grasp_site_id, :2] - center[:2]
        return np.linalg.norm(delta_xy) <= PICK_ZONE_XY_M and abs(tool_z-center[2]) <= PICK_ZONE_Z_M

    def _bounds(self, d, center, terminal):
        rotations = d.geom_xmat[self.geom_ids].reshape(-1, 3, 3)
        offsets = d.geom_xpos[self.geom_ids] - center
        frame = d.geom_xmat[self.cube_geom].reshape(3, 3) if terminal else np.eye(3)
        extent = self.half if terminal else self.far_extent
        transforms = rotations.transpose(0, 2, 1) @ frame
        translations = offsets @ frame
        centers = np.einsum("ni,nij->nj", self.centers, transforms) + translations
        radii = np.einsum("ni,nij->nj", self.radii, abs(transforms))
        cube_gaps = np.maximum(0., abs(centers) - radii - extent)
        return (transforms, translations, extent, centers[:, 2] - radii[:, 2],
                np.linalg.norm(cube_gaps, axis=1))

    def _body_clearance(self, d, center, floor_z):
        rotations = d.xmat[self.body_ids].reshape(-1, 3, 3)
        centers = np.einsum("nij,nj->ni", rotations, self.body_centers) + d.xpos[self.body_ids]
        radii = np.einsum("nij,nj->ni", abs(rotations), self.body_radii)
        floor_mm = (float((centers[:, 2] - radii[:, 2]).min()) - floor_z)*1000
        gaps = np.maximum(0., abs(centers-center) - radii - self.far_extent)
        cube_mm = math.sqrt(float(np.einsum("ij,ij->i", gaps, gaps).min()))*1000
        return floor_mm, cube_mm

    def _far_enough(self, floor_mm, cube_mm):
        return (floor_mm >= FLOOR_THRESHOLD_MM + ROUND_OFF_MM
                and floor_mm - self.height_error_mm >= MIN_BOARD_M*1000 + ROUND_OFF_MM
                and cube_mm >= CUBE_THRESHOLD_MM + ROUND_OFF_MM)

    def _exact_minima(self, bounds):
        transforms, offsets, extent, bottoms, gaps = bounds
        # A box encloses all vertices of its mesh, so its floor and cube
        # distances provide lower bounds on the corresponding mesh values.
        # Evaluate the most promising meshes first to obtain upper bounds.
        cached = {}

        def evaluate(index):
            if index not in cached:
                local = self.meshes[index][1] @ transforms[index] + offsets[index]
                low = local.min(axis=0)
                high = local.max(axis=0)
                gap = np.maximum(0., np.maximum(low - extent, -extent - high))
                cached[index] = float(low[2]), math.sqrt(float(gap @ gap))
            return cached[index]

        floor = evaluate(int(bottoms.argmin()))[0]
        cube = evaluate(int(gaps.argmin()))[1]
        slack_m = ROUND_OFF_MM / 1000
        contenders = np.flatnonzero((bottoms <= floor + slack_m) | (gaps <= cube + slack_m))
        for index in contenders:
            exact_floor, exact_cube = evaluate(int(index))
            floor, cube = min(floor, exact_floor), min(cube, exact_cube)
        return floor, cube

    def _measure_prepared(self, q, stage, prepared, terminal, bounds=None):
        self.exact_count += 1
        d, center, tool_z, floor_z = prepared
        frame = d.geom_xmat[self.cube_geom].reshape(3, 3) if terminal else np.eye(3)
        # The original geometry uses the world Z for board clearance. The
        # upright cube makes that the same Z as in the cube's local frame.
        vertical_scale = float(frame[2, 2])
        if np.any(frame[:2, 2]) or vertical_scale <= 0.:
            return super().measure(q, stage)
        floor, cube = self._exact_minima(bounds if bounds is not None else self._bounds(d, center, terminal))
        floor_mm = (floor/vertical_scale + center[2] - floor_z)*1000
        cube_mm = cube*1000
        effective = floor_mm - self.height_error_mm
        if (abs(effective - MIN_BOARD_M*1000) <= ROUND_OFF_MM
                or (not terminal and (abs(floor_mm - FLOOR_THRESHOLD_MM) <= ROUND_OFF_MM
                                      or abs(cube_mm - CUBE_THRESHOLD_MM) <= ROUND_OFF_MM))):
            return super().measure(q, stage)
        if effective < MIN_BOARD_M*1000:
            raise ValueError(f"{stage}: 높이 편차 반영 작업판 여유 {effective:.2f} mm, "
                             f"최소 {MIN_BOARD_M*1000:g} mm")
        if not terminal:
            require_clearance(floor_mm, cube_mm, stage)
        return self._result(d, floor_z, tool_z, floor_mm, cube_mm)

    def exact(self, q, stage):
        """Use the complete mesh data in the final approach."""
        if not self._eligible(stage):
            self.exact_count += 1
            return super().measure(q, stage)
        prepared = self._prepare(q, stage)
        return self._measure_prepared(q, stage, prepared, self._terminal(stage, *prepared[:3]))

    def measure(self, q, stage):
        if not self._eligible(stage):
            return self.exact(q, stage)
        prepared = self._prepare(q, stage)
        d, center, tool_z, floor_z = prepared
        if self._terminal(stage, d, center, tool_z):
            return self._measure_prepared(q, stage, prepared, True)
        floor_mm, cube_mm = self._body_clearance(d, center, floor_z)
        if self._far_enough(floor_mm, cube_mm):
            self.fast_count += 1
            return self._result(d, floor_z, tool_z, floor_mm, cube_mm)
        bounds = self._bounds(d, center, False)
        floor_mm = (float(bounds[3].min()) + center[2] - floor_z)*1000
        cube_mm = float(bounds[4].min())*1000
        if self._far_enough(floor_mm, cube_mm):
            self.fast_count += 1
            return self._result(d, floor_z, tool_z, floor_mm, cube_mm)
        return self._measure_prepared(q, stage, prepared, False, bounds=bounds)
