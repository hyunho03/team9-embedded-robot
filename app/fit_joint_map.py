"""Fit a ROS-to-model joint map from independently measured stationary poses."""

import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np

from analyze_field import finite_vector, read_capture, stationary_reference
from robot_io import JOINTS, ordered_positions


@dataclass
class Pose:
    driver: np.ndarray
    reference: np.ndarray
    metadata: dict
    provenance: dict


def read_pose(path):
    md, summary, events = read_capture(path)
    if (md.get("schema") != "field_log_v1" or tuple(md["joint_names"]) != JOINTS
            or md.get("static_reference") is not True or summary.get("status") != "completed"):
        raise ValueError(f"{path}: expected a completed stationary field_log_v1 recording")
    annotations = md["annotations"]
    source = annotations.get("reference_source")
    if not isinstance(source, str) or not source.strip() or annotations.get("reference_model_joints_rad") is None:
        raise ValueError(f"{path}: independently measured reference_model_joints_rad and reference_source required")
    reference = finite_vector(annotations["reference_model_joints_rad"])
    if (not md.get("session_id") or not (md.get("driver_config") or {}).get("sha256")
            or not isinstance(md.get("rig_id"), str) or not md["rig_id"].strip()):
        raise ValueError(f"{path}: session ID, --rig-id and installed driver configuration fingerprint required")
    max_age = float(md["robot_config"]["max_feedback_age_s"])
    if not 0 < max_age <= .5:
        raise ValueError(f"{path}: invalid feedback age limit")
    age_ns = round(max_age * 1e9)
    rows, stamps = [], []
    for event in events:
        if event["stream"] != "feedback":
            continue
        stamp, receipt = event["source_stamp_ns"], event["receipt_ros_ns"]
        if (event.get("valid") is not True or event.get("issues") or type(stamp) is not int
                or type(receipt) is not int or stamp <= 0 or not 0 <= receipt - stamp <= age_ns):
            raise ValueError(f"{path}: invalid or stale feedback in reference recording")
        q = finite_vector(event["driver_rad"])
        raw = ordered_positions(SimpleNamespace(name=event["raw_names"], position=event["raw_position_rad"]))
        if not np.array_equal(q, raw):
            raise ValueError(f"{path}: reordered ROS readings disagree with driver_rad")
        rows.append(q)
        stamps.append(stamp)
    if not rows or not stationary_reference(stamps, np.ptp(rows, axis=0), age_ns, True):
        raise ValueError(f"{path}: inadequate stationary feedback")
    driver = np.median(rows, axis=0)
    fingerprint = hashlib.sha256(np.asarray(stamps, dtype="<i8").tobytes() +
                                 np.asarray(rows, dtype="<f8").tobytes()).hexdigest()
    provenance = dict(session_id=md["session_id"], feedback_sha256=fingerprint, source=source,
                      stamp_interval_ns=[stamps[0], stamps[-1]], feedback_count=len(rows),
                      median_driver_rad=driver.tolist(), reference_model_rad=reference.tolist())
    return Pose(driver, reference, md, provenance)


def fit(train, holdout, tolerance):
    if len(train) < 2 or not holdout or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Need at least two training poses, one holdout, and a positive finite angular tolerance")
    poses = [*train, *holdout]
    for key in ("robot_config", "policy_sha256", "rig_id"):
        if any(p.metadata[key] != poses[0].metadata[key] for p in poses[1:]):
            raise ValueError(f"Captures have different {key} settings")
    driver_sha = poses[0].metadata["driver_config"]["sha256"]
    if any(p.metadata["driver_config"]["sha256"] != driver_sha for p in poses[1:]):
        raise ValueError("Captures have different installed driver configurations")
    for key in ("session_id", "feedback_sha256"):
        if len({p.provenance[key] for p in poses}) != len(poses):
            raise ValueError("Repeated recording across training or validation sets")
    intervals = sorted(p.provenance["stamp_interval_ns"] for p in poses)
    if any(b[0] <= a[1] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("Reference captures overlap in ROS time")
    x, y = np.array([p.driver for p in train]), np.array([p.reference for p in train])
    vx, vy = np.array([p.driver for p in holdout]), np.array([p.reference for p in holdout])
    report = dict(schema="field_joint_fit_v1", tolerance_rad=tolerance, driver_config_sha256=driver_sha,
                  policy_sha256=poses[0].metadata["policy_sha256"], rig_id=poses[0].metadata["rig_id"],
                  training=[p.provenance for p in train], holdout=[p.provenance for p in holdout], joints={})
    for i, name in enumerate(JOINTS):
        # Fit training only: the robust translation and direction never use holdout labels.
        candidates = []
        for sign in (1, -1):
            offset = float(np.median(y[:, i] - sign * x[:, i]))
            peak = float(np.max(np.abs(sign * x[:, i] + offset - y[:, i])))
            candidates.append((peak, sign, offset))
        (error, sign, offset), (other, _, _) = sorted(candidates)
        residual = sign * vx[:, i] + offset - vy[:, i]
        distinct = (np.min(abs(vx[:, i, None] - x[:, i]), axis=1) > 2 * tolerance) & (
            np.min(abs(vy[:, i, None] - y[:, i]), axis=1) > 2 * tolerance)
        reasons = []
        if min(np.ptp(x[:, i]), np.ptp(y[:, i])) <= 2 * tolerance or other <= tolerance:
            reasons.append("insufficient_direction_evidence")
        if error > tolerance:
            reasons.append("training_error")
        if not np.any(distinct):
            reasons.append("no_distinct_heldout_joint_pose")
        if np.max(np.abs(residual)) > tolerance:
            reasons.append("holdout_error")
        report["joints"][name] = dict(sign=sign, offset_rad=offset, accepted=not reasons, reasons=reasons,
                                      training_peak_abs_rad=error, opposite_sign_training_peak_abs_rad=other,
                                      holdout_residual_rad=residual.tolist(),
                                      holdout_peak_abs_rad=float(np.max(np.abs(residual))))
    report["all_joints_accepted"] = all(row["accepted"] for row in report["joints"].values())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", nargs="+", type=Path, required=True)
    p.add_argument("--holdout", nargs="+", type=Path, required=True)
    p.add_argument("--tolerance-rad", type=float, required=True,
                   help="Predeclared maximum acceptable error for independent joint references")
    p.add_argument("--draft", type=Path, help="New uncalibrated map, written only if all joints pass")
    args = p.parse_args()
    train = [read_pose(path) for path in args.train]
    result = fit(train, [read_pose(path) for path in args.holdout], args.tolerance_rad)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    if not result["all_joints_accepted"]:
        return 1
    if args.draft:
        draft = copy.deepcopy(train[0].metadata["robot_config"])
        draft["calibrated"] = False
        for joint, row in result["joints"].items():
            draft["joints"][joint].update(sign=row["sign"], offset_rad=row["offset_rad"])
        draft["joint_fit"] = result
        output = json.dumps(draft, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        with args.draft.open("x", encoding="utf-8") as stream:
            stream.write(output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, TypeError, BadZipFile) as error:
        raise SystemExit(f"Joint fit failed: {error}")
