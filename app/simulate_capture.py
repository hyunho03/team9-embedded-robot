"""Replay a captured initial cube pose in the frozen MuJoCo scene."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
DEFAULT_CAPTURE = ROOT / "examples" / "team_capture.csv"


def read_capture(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream), None)
    if row is None:
        raise ValueError(f"Capture file has no samples: {path}")
    try:
        return [float(row["X_m"]), float(row["Y_m"]), math.radians(float(row["yaw_deg"]))]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Expected numeric X_m, Y_m and yaw_deg in {path}") from exc


def simulate(pose):
    release = ROOT / "motion_001"
    sys.path.insert(0, str(release))
    from advanced_pick_place.env import AdvancedEnv
    from advanced_pick_place.evaluate import Episode
    from advanced_pick_place.policy import load_actor
    from advanced_pick_place.release import verify

    manifest = verify(release)

    class CapturedPoseEnv(AdvancedEnv):
        def reset(self, *, seed=None, options=None):
            return super().reset(seed=seed, options={**(options or {}), "cube_pose": pose})

    env = CapturedPoseEnv()
    try:
        policy = load_actor(release / manifest["policy_file"], env)
        episode = Episode(env, policy, seed=0)
        while not episode.done:
            episode.step()
        outcome = episode.outcome()
        outcome.pop("seed")
        for name in ("initial_joints_rad", "events_seconds", "last_drop"):
            outcome[name] = json.loads(outcome[name])
        return {
            "scope": "mujoco_capture_replay",
            "release_id": manifest["release_id"],
            "policy_sha256": manifest["policy_sha256"],
            **outcome,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--pose", nargs=3, type=float, metavar=("X_M", "Y_M", "YAW_RAD"))
    source.add_argument("--csv", type=Path, help="Read the first observation from a team's capture CSV")
    args = parser.parse_args()
    try:
        capture = args.csv or DEFAULT_CAPTURE
        pose = args.pose if args.pose is not None else read_capture(capture)
        if not all(map(math.isfinite, pose)):
            raise ValueError("Expected a finite cube pose")
        outcome = simulate(pose)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    outcome["pose_source"] = "command_line" if args.pose is not None else str(capture)
    print(json.dumps(outcome, indent=2, allow_nan=False))
    return 0 if outcome["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
