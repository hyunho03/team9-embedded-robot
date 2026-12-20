"""Audit the fitted EE outputs and plot actual episodic search history."""

import argparse
import csv
import json
from pathlib import Path


def audit(run, policy_name="rl"):
    import numpy as np

    from .ee_policy import load_ee_policy
    from .env import AdvancedEnv

    actors = [load_ee_policy(run / f"{name}.npz") for name in ("imitation", policy_name)]
    env = AdvancedEnv()
    fixture, _ = env.reset(seed=41998, options={"cube_pose": [0.300, 0.0, 0.0]})
    outputs = [actor.targets_for(fixture) for actor in actors]
    np.testing.assert_array_equal(outputs[0][:4], outputs[1][:4])
    assert not np.array_equal(*outputs)
    fields = ["x_m", "y_m", "z_m", "jaw_axis_x", "jaw_axis_y", "jaw_axis_z",
              "approach_axis_x", "approach_axis_y", "approach_axis_z", "gripper_rad",
              "rate_fraction", "duration_s"]
    with (run / "action_differences.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["landmark", "component", "imitation", policy_name, "delta"])
        for stage, (before, after) in enumerate(zip(*outputs, strict=True)):
            for name, old, new in zip(fields, before, after, strict=True):
                writer.writerow([stage, name, old, new, new - old])
    env.close()


def history(run):
    if (run / "updates.jsonl").is_file():
        generations = [json.loads(line) for line in (run / "updates.jsonl").read_text().splitlines()]
    else:
        candidates = [json.loads(line) for line in (run / "search.jsonl").read_text().splitlines()]
        generations = []
        for index in sorted({candidate["generation"] for candidate in candidates}):
            cohort = [candidate for candidate in candidates if candidate["generation"] == index]
            eligible = [candidate for candidate in candidates if candidate["generation"] <= index]
            best = max(eligible, key=lambda candidate: (candidate["successes"], candidate["score"]))
            rollouts = [candidate["rollouts"] for candidate in cohort]
            # Keep the counter exact if a previous elite is retained.
            retained = best["rollouts"]
            generations.append(dict(rollouts=rollouts, best_reward=best["score"], active=retained))
    count = 0
    control = 0
    physics = 0
    rows = []
    for generation in generations:
        flat = [row for cohort in generation["rollouts"] for row in cohort]
        count += len(flat)
        # A terminal control interval can end early on a physics step.
        physics_steps = [round(row["time"] / 0.002) for row in flat]
        physics += sum(physics_steps)
        control += sum((steps + 24) // 25 for steps in physics_steps)
        active = generation.get("active")
        if active is None:
            active = generation["rollouts"][generation["selected"]]
        rows.append(dict(
            completed_episodes=count, control_steps=control, physics_steps=physics,
            search_score=generation["best_reward"],
            mean_simulator_return=sum(row["reward"] for row in active) / len(active),
            selected_successes=sum(row["success"] for row in active),
            selected_episodes=len(active),
        ))
    return rows


def plot(run):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rows = history(run)
    (run / "learning_curve.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    counts = [row["completed_episodes"] for row in rows]
    figure, (score_axis, success_axis) = plt.subplots(1, 2, figsize=(8.8, 3.3), layout="constrained")
    score_axis.plot(counts, [row["mean_simulator_return"] for row in rows],
                    marker="o", color="#176b71", label="Simulator return")
    score_axis.plot(counts, [row["search_score"] for row in rows],
                    marker="s", color="#985137", label="Search score")
    score_axis.set_ylabel("Mean return")
    score_axis.legend(frameon=False, loc="lower right")
    success_axis.plot(counts, [row["selected_successes"] for row in rows],
                      marker="o", color="#176b71")
    success_axis.set(ylim=(0, rows[-1]["selected_episodes"] + 0.4),
                     ylabel=f"Full successes / {rows[-1]['selected_episodes']} training seeds")
    for axis in (score_axis, success_axis):
        axis.set(xlabel="Cumulative training episodes", xticks=counts)
        axis.grid(axis="y", alpha=0.3)
    figure.suptitle("Direct EE policy reward search")
    figure.savefig(run / "learning_curve.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--policy", default="rl")
    parser.add_argument("task", choices=["audit", "plot"])
    args = parser.parse_args()
    if args.task == "audit":
        audit(args.run, args.policy)
    else:
        plot(args.run)


if __name__ == "__main__":
    main()
