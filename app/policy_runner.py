"""Read JSONL observations and evaluate the frozen motion_001 policy locally."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from motion_stage import MAX_DIAGNOSTIC_POLICY_S


ROOT = Path(__file__).resolve().parent
POLICY_SHA256 = "e1e08b0c7d5014885fea30c11b44019023904470351071d0d282efd778e64128"
_reply_fd = os.environ.pop("JETSON_JSON_REPLY_FD", None)
_reply_stream = os.fdopen(int(_reply_fd), "w", encoding="utf-8") if _reply_fd is not None else None


class PolicyRunner:
    def __init__(self, release, *, preview=False, diagnostic=False):
        sys.path.insert(0, str(release))
        from advanced_pick_place.control import joint_command
        from advanced_pick_place.env import AdvancedEnv, ROBOT_JOINT_NAMES, SPAWN_HIGH, SPAWN_LOW
        from advanced_pick_place.observation import OBSERVATION_SIZE
        from advanced_pick_place.policy import load_actor
        from advanced_pick_place.release import verify

        manifest = verify(release)
        if manifest["release_id"] != "motion_001" or manifest["policy_sha256"] != POLICY_SHA256:
            raise ValueError("Expected the frozen motion_001 policy")
        self.joint_command = joint_command
        self.joint_names = ROBOT_JOINT_NAMES
        self.spawn_low = SPAWN_LOW
        self.spawn_high = SPAWN_HIGH
        self.env = AdvancedEnv()
        try:
            # Initialize the frozen base frame and model data used by inverse kinematics.
            self.env.reset(seed=0)
            self.actor = load_actor(release / manifest["policy_file"], self.env)
        except BaseException:
            self.env.close()
            raise
        self.observation = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        self.initial_pose = None
        self.elapsed_s = None
        self.previous = None
        self.preview = preview
        self.time_limit = MAX_DIAGNOSTIC_POLICY_S if diagnostic else 30.0

    def tick(self, request):
        if not isinstance(request, dict):
            raise ValueError("Each request must be a JSON object")
        elapsed = float(request["elapsed_s"])
        pose = np.asarray(request["initial_cube_pose"], dtype=float)
        joints = np.asarray(request["joints_rad"], dtype=float)
        if not np.isfinite(elapsed) or not 0 <= elapsed < self.time_limit:
            raise ValueError(f"elapsed_s must be finite and within [0, {self.time_limit:g})")
        if (pose.shape != (3,) or not np.isfinite(pose).all()
                or np.any(pose < self.spawn_low) or np.any(pose > self.spawn_high)):
            raise ValueError("initial_cube_pose must contain in-range X/Y metres and yaw radians")
        lower, upper = self.env.joint_ranges.T
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("joints_rad must contain six finite joint angles")
        outside = (joints < lower) | (joints > upper)
        shoulder = self.joint_names.index("shoulder_lift")
        # The lab resting pose reads -101.34 degrees. Only the first
        # motor-free preview may observe up to 2 degrees below this model limit.
        preview_rest = (self.preview and elapsed == 0 and joints[shoulder] < lower[shoulder]
                        and joints[shoulder] >= lower[shoulder] - np.deg2rad(2))
        if preview_rest:
            outside[shoulder] = False
        out_of_range = np.flatnonzero(outside)
        if out_of_range.size:
            index = out_of_range[0]
            raise ValueError(
                f"{self.joint_names[index]} measured {joints[index]:.6f} rad outside the model range "
                f"[{lower[index]:.6f}, {upper[index]:.6f}] rad. Verify the encoder mapping and pose."
            )

        if elapsed == 0:
            self.initial_pose = pose
            self.previous = joints
            x_m, y_m, yaw_rad = pose
            self.observation[1:5] = [x_m, y_m, np.sin(4 * yaw_rad), np.cos(4 * yaw_rad)]
        else:
            if self.elapsed_s is None or not np.isclose(
                elapsed - self.elapsed_s, self.env.control_dt, rtol=0, atol=2e-6,
            ):
                raise ValueError("Start each episode at elapsed_s=0, then advance by 0.05 s per tick")
            if not np.array_equal(pose, self.initial_pose):
                raise ValueError("Initial cube pose changed during an episode")

        self.observation[0] = elapsed
        self.observation[5:11] = joints
        self.observation[17:23] = self.previous
        previous = self.previous
        action = self.actor.predict(self.observation)
        command, normalized = self.joint_command(action, previous, self.env.joint_ranges, self.env.action_scale)
        goal_joints = lower + 0.5 * (normalized[:6].astype(float) + 1.0) * (upper - lower)
        control = self.actor.last_control_info
        self.observation[50:57] = normalized
        self.previous = command
        self.elapsed_s = elapsed
        return {
            **({"preview_shoulder_measured_rad": float(joints[shoulder]),
                "preview_shoulder_model_min_rad": float(lower[shoulder])} if preview_rest else {}),
            "elapsed_s": elapsed,
            "cmd_rad": command.tolist(),
            "previous_cmd_rad": previous.tolist(),
            "servo_fraction": control["policy_servo_fraction"],
            "segment": control["ee_policy_segment"],
            "policy_action": normalized.tolist(),
            "goal_joints_rad": goal_joints.tolist(),
            "target_ee_xyz_m": control["ee_policy_output"][:3],
            "ik_position_error_m": control["ee_position_error_m"],
            "planned_duration_s": float(self.actor.ends[-1]),
            "is_final_segment": control["ee_policy_segment"] == len(self.actor.ends) - 1,
        }


def emit(message):
    print(json.dumps(message, allow_nan=False), file=_reply_stream, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=ROOT / "motion_001")
    parser.add_argument("--preview", action="store_true", help="Preview initial observation without motor output")
    parser.add_argument("--diagnostic", action="store_true", help="Allow the extended clock for a half-speed field trial")
    args = parser.parse_args()
    try:
        runner = PolicyRunner(args.release.resolve(), preview=args.preview, diagnostic=args.diagnostic)
        try:
            emit({
                "ready": True,
                "release": "motion_001",
                "policy_sha256": POLICY_SHA256,
                "joint_names": runner.joint_names,
                "control_period_s": runner.env.control_dt,
            })
            for line in sys.stdin:
                emit(runner.tick(json.loads(line)))
        finally:
            runner.env.close()
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError, ArithmeticError) as error:
        emit({"error": str(error)})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
