"""Development-only physical sweep of single-branch approach demonstrations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path

import numpy as np

from .env import AdvancedEnv
from .success import footprint_inside
from .teacher import CUBE_HALF_SIZE, DirectTeacher, GOAL_XY


class FixedOrientationTeacher(DirectTeacher):
    """Choose a cube face nearest a fixed world direction and one arm pitch."""

    def __init__(self, env, observation, rng, *, face_angle, tilt, depth=-0.003, preload=0.012,
                 upright=False):
        super().__init__(env, observation, rng)
        self.face_angle = face_angle
        self.tilt = tilt
        self.grasp_depth = depth
        self.preload = preload
        self.upright = upright
        self._placement_xy = GOAL_XY

    def grasp_waypoints(self):
        sample = self.env.last_sample
        axes = sample["cube_rot"][:, :2].T
        normals = np.concatenate((axes, -axes), axis=0)
        face = np.deg2rad(self.face_angle)
        reference = np.array([np.cos(face), np.sin(face), 0.0])
        normal = normals[np.argmax(normals @ reference)].copy()
        normal[2] = 0.0
        normal /= np.linalg.norm(normal)
        pitch = np.deg2rad(self.tilt)
        distal = np.array([np.sin(pitch), 0.0, -np.cos(pitch)])
        grasp = sample["cube_pos"] + np.array([0.0, 0.0, self.grasp_depth])
        pre = grasp + np.array([0.0, 0.0, 0.040])
        initial = self.env.initial_joint_positions[:5]
        approach, approach_error, _, _ = self.ik.solve(pre, normal, distal, initial)
        target, target_error, normal_fit, _ = self.ik.solve(grasp, normal, distal, approach)
        self.errors = (approach_error, target_error, normal_fit)
        if approach_error > 0.010 or target_error > 0.006 or normal_fit < 0.92:
            return None
        return 0.0, target, approach, normal, distal

    def execute(self):
        self.try_pick_and_place()

    def waypoint(self, position, normal, distal, gripper, **options):
        if not self.upright or self.segment not in ("carry", "lower"):
            return super().waypoint(position, normal, distal, gripper, **options)
        sample = self.env.last_sample
        rotation = sample["hand_rot"]
        cube_position = sample["cube_pos"]
        cube_rotation = sample["cube_rot"]
        relative_center = rotation.T @ (cube_position - sample["hand_pos"])
        relative_rotation = rotation.T @ cube_rotation
        up_axis = int(np.argmax(np.abs(cube_rotation[2])))
        up_local = np.sign(cube_rotation[2, up_axis]) * relative_rotation[:, up_axis]
        current = self.env.joint_positions[:5]
        if self.segment == "carry":
            height = self.env.surface_z + CUBE_HALF_SIZE + 0.012
            locations = [GOAL_XY + [offset, 0.0] for offset in (-0.006, -0.003, 0.0)]
        else:
            height = max(
                self.env.surface_z + CUBE_HALF_SIZE - 0.0008,
                cube_position[2] + float(position[2] - sample["hand_pos"][2]),
            )
            locations = [self._placement_xy]
        candidates = []
        for xy in locations:
            joints, error, alignment = self.ik.solve_upright(
                np.r_[xy, height], relative_center, up_local, current,
            )
            if error > 0.0035 or alignment < 0.994:
                continue
            hand, hand_rotation = self.ik.pose(joints)
            if not footprint_inside(
                hand + hand_rotation @ relative_center, hand_rotation @ relative_rotation,
                CUBE_HALF_SIZE, inset=0.0005,
            ):
                continue
            score = error + 0.065 * (1.0 - alignment)
            candidates.append((score, joints, xy))
        if not candidates:
            self.failure = "no_upright_placement_pose"
            return False
        _, joints, self._placement_xy = min(candidates, key=lambda candidate: candidate[0])
        return self.move(joints, gripper, options.get("settle", 4), speed=min(options.get("speed", 0.35), 0.45))


def run_case(case):
    pose, face, tilt, depth, preload, upright = case
    env = AdvancedEnv()
    try:
        obs, _ = env.reset(seed=87300, options={"cube_pose": pose})
        teacher = FixedOrientationTeacher(
            env, obs, np.random.default_rng(87300),
            face_angle=face, tilt=tilt, depth=depth, preload=preload, upright=upright,
        )
        report = teacher.run()
        return {
            "pose": pose, "face": face, "tilt": tilt, "depth": depth, "preload": preload, "upright": upright,
            "ik": teacher.errors, "segment": teacher.segment, **report,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--faces", type=int, nargs="+", default=[90, -90, 0, 180])
    parser.add_argument("--tilts", type=int, nargs="+", default=[0, 20, 40, 60])
    parser.add_argument("--depth", type=float, nargs="+", default=[-0.003])
    parser.add_argument("--preload", type=float, nargs="+", default=[0.012])
    parser.add_argument("--upright", action="store_true")
    args = parser.parse_args()
    poses = [
        (0.30, 0.00, yaw) for yaw in (-0.72, -0.38, 0.0, 0.38, 0.72)
    ] + [
        (x, y, yaw) for x, y in itertools.product((0.270, 0.330), (-0.060, 0.060))
        for yaw in (-0.60, 0.0, 0.60)
    ]
    cases = itertools.product(poses, args.faces, args.tilts, args.depth, args.preload, [args.upright])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool, args.output.open("x") as output:
        for report in pool.map(run_case, cases, chunksize=2):
            print(json.dumps(report), file=output, flush=True)


if __name__ == "__main__":
    main()
