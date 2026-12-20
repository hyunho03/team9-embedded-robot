"""Check a frozen policy against a recorded simulation without sending motor commands."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
ACTION_ATOL = 1e-5
ACTION_RTOL = 1e-5
COMMAND_ATOL_RAD = 1e-5
SERVO_ATOL = 1e-7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=ROOT / "motion_001")
    parser.add_argument("--reference", type=Path, default=ROOT / "reference" / "inference_samples.npz")
    args = parser.parse_args()
    release = args.release.resolve()
    sys.path.insert(0, str(release))

    from advanced_pick_place.control import joint_command
    from advanced_pick_place.env import AdvancedEnv
    from advanced_pick_place.policy import load_actor
    from advanced_pick_place.release import verify

    manifest = verify(release)
    with np.load(args.reference, allow_pickle=False) as archive:
        data = dict(archive.items())
    if data["policy_sha256"].item() != manifest["policy_sha256"]:
        parser.error("Reference belongs to a different policy")
    seed = int(data["seed"].item())
    observations = data["observations"]
    if observations.ndim != 2 or not len(observations) or observations[0, 0] != 0:
        parser.error("Reference must contain all ticks starting at reset")

    env = AdvancedEnv()
    actions, commands, servo_fractions, segments = [], [], [], []
    try:
        env.reset(seed=seed)
        actor = load_actor(release / manifest["policy_file"], env)
        for observation, previous in zip(observations, data["previous_commands"], strict=True):
            action = actor.predict(observation)
            command, _ = joint_command(action, previous, env.joint_ranges, env.action_scale)
            actions.append(action)
            commands.append(command)
            servo_fractions.append(actor.last_control_info["policy_servo_fraction"])
            segments.append(actor.last_control_info["ee_policy_segment"])
    finally:
        env.close()

    print(f"{manifest['release_id']} seed {seed}, {len(observations)} recorded ticks")
    failed = False
    checks = (
        ("policy output", actions, data["actions"], ACTION_ATOL, ACTION_RTOL),
        ("joint command (rad)", commands, data["commands"], COMMAND_ATOL_RAD, 0),
        ("servo interpolation fraction", servo_fractions, data["servo_fractions"], SERVO_ATOL, 0),
        ("policy segment", segments, data["segments"], 0, 0),
    )
    for name, actual, expected, atol, rtol in checks:
        actual = np.asarray(actual)
        if actual.shape != expected.shape:
            print(f"FAIL {name} shape {actual.shape}, expected {expected.shape}")
            failed = True
            continue
        mismatches = ~(
            np.isfinite(actual) & np.isfinite(expected) & np.isclose(actual, expected, atol=atol, rtol=rtol)
        )
        error = np.abs(actual - expected)
        if mismatches.any():
            first = np.argwhere(mismatches)[0]
            tick = first[0]
            print(
                f"FAIL {name} max abs error {error.max():.3g}. First mismatch at tick {tick}, "
                f"{observations[tick, 0]:.3f} s ({data['phases'][tick]})"
            )
            failed = True
        else:
            print(f"PASS {name} max abs error {error.max():.3g}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
