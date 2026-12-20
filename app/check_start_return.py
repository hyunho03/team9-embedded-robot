"""Read the arm once and inspect a joint-linear path to the frozen start in MuJoCo."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def inspect(angles, config):
    import numpy as np
    import mujoco
    from check_driver import calibrated_limits
    from robot_io import JOINTS

    sys.path.insert(0, str(ROOT / "motion_001"))
    from advanced_pick_place.env import AdvancedEnv

    q = np.asarray(angles, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Expected six finite model-convention joint angles")
    env = AdvancedEnv()
    try:
        env.reset(seed=0)
        m, d = env.model, env.data
        home = env.initial_joint_positions
        lo, hi, step = calibrated_limits(config)
        lo = np.maximum(lo, env.joint_ranges[:, 0])
        hi = np.minimum(hi, env.joint_ranges[:, 1])
        if np.any((home < lo) | (home > hi)):
            raise ValueError("Model ready pose is outside configured limits")
        outside = {}
        entry = 0.
        for i, name in enumerate(JOINTS):
            if q[i] < lo[i] or q[i] > hi[i]:
                boundary = lo[i] if q[i] < lo[i] else hi[i]
                outside[name] = float(q[i] - boundary)
                entry = max(entry, (boundary - q[i]) / (home[i] - q[i]))

        floor = d.geom_xpos[env._floor_geom_id, 2] + m.geom_size[env._floor_geom_id, 2]
        jaws = []
        for i in env._fixed_geoms | env._moving_geoms:
            mesh = m.geom_dataid[i]
            start = m.mesh_vertadr[mesh]
            jaws.append((i, m.mesh_vert[start:start + m.mesh_vertnum[mesh]]))
        heights = []
        collision_fractions = []
        for fraction in np.unique(np.r_[np.linspace(0., 1., 201), entry]):
            d.qpos[env.joint_qpos_addresses] = q + fraction * (home - q)
            mujoco.mj_forward(m, d)
            lowest = min((vertices @ d.geom_xmat[i].reshape(3, 3)[2]).min() + d.geom_xpos[i, 2]
                         for i, vertices in jaws)
            heights.append(float((lowest - floor) * 1000))
            if env.measure()["unsafe_collision"]:
                collision_fractions.append(round(float(fraction), 5))
        return dict(measured_rad=q.tolist(), outside_by_rad=outside,
                    simulated_samples=len(heights), start_tip_mm=round(heights[0], 2),
                    lowest_tip_mm=round(min(heights), 2), ready_tip_mm=round(heights[-1], 2),
                    first_in_range_path_fraction=round(float(entry), 5),
                    entry_within_configured_step=bool(np.all(np.abs(entry*(home-q)) <= step)),
                    model_collision_path_fractions=collision_fractions, mapping_marked_calibrated=config["calibrated"],
                    motor_output=False, scope="Sampled joint geometry only; no physical clearance, cube, timing or torque validation")
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--joints", nargs=6, type=float, help="Replay measured model-space angles offline")
    p.add_argument("--robot-config", type=Path, default=ROOT/"robot.example.json")
    args = p.parse_args()
    if args.joints is not None:
        result = inspect(args.joints, json.loads(args.robot_config.read_text(encoding="utf-8")))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0

    from robot_io import RobotIO
    default_python = Path.home()/"jetson_motion_001"/".venv-policy"/"bin"/"python"
    interpreter = os.environ.get("POLICY_PYTHON") or str(default_python)
    robot = RobotIO(config_path=args.robot_config, enable_motion=False)
    try:
        measured = robot.read(timeout=5)
    finally:
        robot.close()
    return subprocess.run([interpreter, "-B", str(Path(__file__).resolve()),
                           "--robot-config", str(args.robot_config), "--joints", *map(str, measured)],
                          env=dict(os.environ, MUJOCO_GL="disable", OPENBLAS_NUM_THREADS="1")).returncode


if __name__ == "__main__":
    sys.exit(main())
