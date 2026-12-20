"""Summarize paired approach, transport and deposition results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


FIELDS = (
    "preclose_xy_max_mm", "preclose_yaw_max_deg", "carry_ee_rms_mm",
    "carry_ee_max_mm", "carry_wrist_rms_deg", "carry_relative_drift_mm",
    "carry_bilateral_pct", "touchdown_tilt_deg", "touchdown_to_hold_start_s",
    "final_center_error_mm", "elapsed_s",
)
RELEASE_FIELDS = ("touchdown_tilt_deg", "touchdown_to_hold_start_s", "final_center_error_mm")


def distribution(values):
    values = list(values)
    return (
        {"n": len(values), "mean": mean(values), "median": median(values),
         "min": min(values), "max": max(values)}
        if values else None
    )


def audit(run):
    selection = json.loads((run / "selection.json").read_text())
    selected = selection["selected"]
    names = ("baseline", "stage1", selected)
    rows = {name: {} for name in names}
    for line in (run / "development.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["name"] in rows:
            if row["seed"] in rows[row["name"]]:
                raise ValueError(f"Duplicate development seed {row['seed']} for {row['name']}")
            rows[row["name"]][row["seed"]] = row
    order = (*range(41000, 41020), *range(48000, 48010))
    if any(tuple(values) != order for values in rows.values()):
        raise ValueError("Expected one paired trial per development seed and model.")
    for seed in order:
        poses = {
            tuple(rows[name][seed][key] for key in ("initial_x_m", "initial_y_m", "initial_yaw_rad"))
            for name in names
        }
        if len(poses) != 1:
            raise ValueError(f"Development seed {seed} has unequal initialization.")

    def values(model, key):
        return (
            row[key] for row in rows[model].values()
            if row[key] is not None and (row["success"] or key not in RELEASE_FIELDS)
        )

    def paired(before, after, key):
        diffs = []
        for seed in order:
            first, second = rows[before][seed], rows[after][seed]
            if key in RELEASE_FIELDS and not (first["success"] and second["success"]):
                continue
            if first[key] is not None and second[key] is not None:
                diffs.append(second[key] - first[key])
        return distribution(diffs)

    report = {
        "paired_seed_order": order, "selected": selected, "model_sha256": selection["policy_sha256"],
        "metrics": {
            name: {
                "successes": sum(row["success"] for row in rows[name].values()),
                "preclose_contacts": sum(row["preclose_robot_contact"] for row in rows[name].values()),
                "failures": [dict(seed=seed, reason=row["reason"], events=row["events_s"])
                             for seed, row in rows[name].items() if not row["success"]],
                **{key: distribution(values(name, key)) for key in FIELDS},
            } for name in names
        },
        "paired_differences": {
            f"{before}_to_{after}": {key: paired(before, after, key) for key in FIELDS}
            for before, after in (("baseline", "stage1"), ("stage1", selected), ("baseline", selected))
        },
    }
    with (run / "paired_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    with (run / "paired_development.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "name", "seed", "initial_x_m", "initial_y_m", "initial_yaw_rad", "success",
            "reason", "preclose_robot_contact", *FIELDS,
        ], extrasaction="ignore")
        writer.writeheader()
        for seed in order:
            writer.writerows(rows[name][seed] for name in names)
    return report


def plot(run, report):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    models = tuple(report["metrics"])
    labels = ["Frozen baseline", "Stage 1", "Stage 2"]
    measures = (
        ("preclose_xy_max_mm", "Preclose cube motion [mm]"),
        ("carry_ee_rms_mm", "Carry EE residual [mm RMS]"),
        ("final_center_error_mm", "Final center error [mm]"),
        ("touchdown_tilt_deg", "Touchdown tilt [deg]"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for axis, (field, title) in zip(axes.flat, measures, strict=True):
        metric = [report["metrics"][name][field] for name in models]
        averages = [value["mean"] for value in metric]
        median_values = [value["median"] for value in metric]
        max_values = [value["max"] for value in metric]
        x = range(len(labels))
        axis.bar(x, averages, color=["#747d88", "#307c82", "#5365a4"], alpha=0.72)
        axis.scatter(x, median_values, marker="d", facecolor="white", edgecolor="#182733",
                     linewidth=1.2, zorder=3, label="Median")
        axis.scatter(x, max_values, marker="_", color="#182733", s=140,
                     linewidth=1.8, zorder=3, label="Worst")
        axis.set(xticks=list(x), xticklabels=labels, title=title)
        axis.grid(axis="y", alpha=0.18)
    axes.flat[0].legend(frameon=False, title="Bars show mean")
    figure.suptitle("Paired motion quality on 30 development seeds")
    figure.savefig(run / "paired_motion_quality.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    report = audit(args.run)
    if args.plot:
        plot(args.run, report)


if __name__ == "__main__":
    main()
