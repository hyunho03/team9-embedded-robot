"""Compare a Jetson field_log_v1 recording against motion_001 offline."""

import argparse
import base64
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np

from robot_io import JOINTS


ROOT = Path(__file__).resolve().parent
STATIC_SPAN_RAD = 0.02
STATIC_MIN_SECONDS = 0.5
SAMPLES_HEADER = ["source_stamp_ns", "receipt_monotonic_ns", "fk_lowest_jaw_mm"] + [
    f"{name}_mapped_rad" for name in JOINTS
] + [f"{name}_target_minus_feedback_rad" for name in JOINTS] + [
    "phase", "elapsed_s", "feedback_gap_s",
] + [f"{name}_target_rad" for name in JOINTS] + [f"{name}_velocity_rad_s" for name in JOINTS]
POLICY_PHASES = ("approach", "descend", "close", "lift", "carry")


def read_capture(path, *, allow_partial=False):
    with ExitStack() as stack:
        if path.is_dir():
            def reader(name):
                return stack.enter_context((path / name).open(encoding="utf-8"))
        else:
            archive = stack.enter_context(ZipFile(path))
            metas = [PurePosixPath(n) for n in archive.namelist() if PurePosixPath(n).name == "metadata.json"]
            if len(metas) != 1:
                raise ValueError("Expected a single metadata.json in capture ZIP")

            def reader(name):
                member = str(metas[0].parent / name)
                if archive.namelist().count(member) != 1:
                    raise ValueError(f"Expected exactly one {name}")
                return stack.enter_context(io.TextIOWrapper(archive.open(member), encoding="utf-8"))
        metadata = json.load(reader("metadata.json"))
        if allow_partial and path.is_dir():
            summary = json.load(reader("summary.json")) if (path / "summary.json").is_file() else {"status": "incomplete"}
            events, skipped = read_rows(reader("events.jsonl")) if (path / "events.jsonl").is_file() else ([], 0)
            summary["unreadable_event_lines"] = skipped
        else:
            summary = json.load(reader("summary.json"))
            events = [json.loads(line) for line in reader("events.jsonl") if line.strip()]
        return metadata, summary, events


class FrozenGeometry:
    def __init__(self):
        os.environ.setdefault("MUJOCO_GL", "disable")
        import mujoco
        release = ROOT / "motion_001"
        sys.path.insert(0, str(release))
        from advanced_pick_place.env import AdvancedEnv
        from advanced_pick_place.release import verify
        manifest = verify(release)
        if manifest["release_id"] != "motion_001":
            raise ValueError("Unexpected release")
        self.policy_sha256 = manifest["policy_sha256"]
        self.mujoco = mujoco
        self.env = AdvancedEnv()
        self.env.reset(seed=0)
        m, d = self.env.model, self.env.data
        floor = self.env._floor_geom_id
        self.board_z = d.geom_xpos[floor, 2] + m.geom_size[floor, 2]
        self.limits = self.env.joint_ranges
        self.jaws = []
        for geom in self.env._fixed_geoms | self.env._moving_geoms:
            mesh = m.geom_dataid[geom]
            start = m.mesh_vertadr[mesh]
            self.jaws.append((geom, m.mesh_vert[start:start + m.mesh_vertnum[mesh]]))

    def height(self, q):
        env = self.env
        env.data.qpos[env.joint_qpos_addresses] = q
        self.mujoco.mj_kinematics(env.model, env.data)
        lowest = min((v @ env.data.geom_xmat[i].reshape(3, 3)[2]).min() + env.data.geom_xpos[i, 2]
                     for i, v in self.jaws)
        return float((lowest - self.board_z) * 1000)

    def close(self):
        self.env.close()


def finite_vector(values):
    q = np.asarray(values, dtype=float)
    if q.shape != (len(JOINTS),) or not np.isfinite(q).all():
        raise ValueError("Expected six finite joint values")
    return q


def stationary_reference(stamps, q_span, max_age_ns, all_feedback_valid):
    if not all_feedback_valid or len(stamps) < 3 or stamps[-1] - stamps[0] < STATIC_MIN_SECONDS * 1e9:
        return False
    gaps = np.diff(stamps)
    return bool(gaps.min() > 0 and gaps.max() <= max_age_ns and np.max(q_span) <= STATIC_SPAN_RAD)


class Tracking:
    def __init__(self, trial, config, max_age_ns):
        trial = trial or {}
        self.zero = trial.get("origin_monotonic_s")
        self.phase_edges = trial.get("phases", [])
        self.edge_times = [phase["start_s"] for phase in self.phase_edges]
        self.guard = finite_vector([config["joints"][name]["max_step_rad"] for name in JOINTS])
        self.max_age_ns = max_age_ns
        self.last_stamp = self.last_q = self.velocity_stamp = self.first_stamp = None
        self.gaps = []
        self.segments = defaultdict(list)
        self.first_exceedance = None

    def break_velocity(self):
        self.velocity_stamp = None

    def add(self, stamp, receipt, q, residual):
        if self.first_stamp is None:
            self.first_stamp = stamp
        elapsed = receipt / 1e9 - self.zero if self.zero is not None else (stamp - self.first_stamp) / 1e9
        position = bisect_right(self.edge_times, elapsed) - 1
        phase = self.phase_edges[position]["phase"] if position >= 0 else (
            "before_start" if self.zero is not None else "unknown")
        gap_ns = None if self.last_stamp is None else stamp - self.last_stamp
        velocity = None
        if gap_ns is not None:
            self.gaps.append(gap_ns / 1e9)
            if self.velocity_stamp == self.last_stamp and 0 < gap_ns <= self.max_age_ns:
                velocity = (q - self.last_q) / (gap_ns / 1e9)
        self.last_stamp = self.velocity_stamp = stamp
        self.last_q = q
        gap_s = None if gap_ns is None else gap_ns / 1e9
        self.segments[phase].append((gap_s, residual, velocity))
        if residual is not None and self.first_exceedance is None:
            indices = np.flatnonzero(np.abs(residual) > self.guard)
            if len(indices):
                self.first_exceedance = dict(phase=phase, elapsed_s=elapsed, joints=[
                    dict(name=JOINTS[i], error_rad=float(residual[i]), threshold_rad=float(self.guard[i]))
                    for i in indices
                ])
        return phase, elapsed, gap_s, velocity

    def report(self):
        def median_or_none(values):
            return float(np.median(values)) if values else None

        phases = {}
        for phase, rows in self.segments.items():
            gaps = [gap for gap, _, _ in rows if gap is not None]
            residuals = [error for _, error, _ in rows if error is not None]
            velocities = [velocity for _, _, velocity in rows if velocity is not None]
            phases[phase] = dict(
                feedback_rows=len(rows), paired_feedback_rows=len(residuals),
                median_feedback_gap_s=median_or_none(gaps),
                max_feedback_gap_s=max(gaps, default=None),
                feedback_gaps_over_max_age=sum(gap > self.max_age_ns / 1e9 for gap in gaps),
                velocity_samples=len(velocities),
                peak_abs_velocity_rad_s=np.max(np.abs(velocities), axis=0).tolist() if velocities else None,
                peak_abs_error_rad=np.max(np.abs(residuals), axis=0).tolist() if residuals else None,
                rmse_rad=np.sqrt(np.mean(np.square(residuals), axis=0)).tolist() if residuals else None,
            )
        return dict(
            phases=phases, median_feedback_gap_s=median_or_none(self.gaps),
            largest_feedback_gap_s=max(self.gaps, default=None),
            first_observed_error_over_command_guard=self.first_exceedance,
            phase_time_basis="recorder_monotonic" if self.zero is not None else "relative_ros_feedback",
            velocity_time_basis="ROS feedback header stamp; gaps over max age excluded",
        )


def read_rows(lines):
    rows, skipped = [], 0
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Expected an object")
        except ValueError:
            skipped += 1
        else:
            rows.append(row)
    return rows, skipped


def analyze(metadata, events, geometry, samples=None, *, trial=None, plot_rows=None):
    if metadata.get("schema") != "field_log_v1" or list(metadata["joint_names"]) != list(JOINTS):
        raise ValueError("Unrecognized field recording or joint order")
    policy_sha256 = geometry.policy_sha256 if geometry else hashlib.sha256(
        (ROOT / "motion_001" / "policy.npz").read_bytes()).hexdigest()
    if metadata.get("policy_sha256") != policy_sha256:
        raise ValueError("Recording policy SHA differs from local frozen release")
    config = metadata["robot_config"]
    signs = finite_vector([config["joints"][k]["sign"] for k in JOINTS])
    offsets = finite_vector([config["joints"][k]["offset_rad"] for k in JOINTS])
    if not np.isin(signs, [-1, 1]).all():
        raise ValueError("Invalid joint signs in recording")
    max_age_s = float(config["max_feedback_age_s"])
    if not 0 < max_age_s <= 0.5:
        raise ValueError("Invalid max_feedback_age_s")
    max_age_ns = round(max_age_s * 1e9)
    counts = Counter()
    excluded = Counter()
    q_series, heights, errors, stamps = [], [], [], []
    last_target = None
    last_stamp = {}
    tracking = Tracking(trial, config, max_age_ns)
    if samples is not None:
        samples.writerow(SAMPLES_HEADER)
    for event in events:
        stream = event["stream"]
        if stream not in ("feedback", "target"):
            raise ValueError(f"Unknown stream {stream!r}")
        counts[f"{stream}_rows"] += 1
        if stream == "target":
            last_target = None
        if event.get("valid") is not True or event.get("issues"):
            issues = event.get("issues") or ["invalid"]
            for issue in issues:
                excluded[f"{stream}:{issue}"] += 1
            if stream == "feedback":
                tracking.break_velocity()
            continue
        stamp = event["source_stamp_ns"]
        receipt = event["receipt_monotonic_ns"]
        if (not all(isinstance(n, int) and not isinstance(n, bool) for n in
                    (stamp, receipt, event["receipt_ros_ns"])) or
                stamp <= last_stamp.get(stream, 0) or not 0 <= event["receipt_ros_ns"] - stamp <= max_age_ns):
            excluded[f"{stream}:unusable_time"] += 1
            if stream == "feedback":
                tracking.break_velocity()
            continue
        last_stamp[stream] = stamp
        driver = finite_vector(event["driver_rad"])
        q = finite_vector(event["model_rad"])
        if not np.allclose(q, signs * driver + offsets, rtol=0, atol=1e-9):
            raise ValueError("Logged model_rad disagrees with mapped driver_rad")
        counts[f"{stream}_usable"] += 1
        if stream == "target":
            last_target = stamp, receipt, q
            continue
        height = geometry.height(q) if geometry else None
        q_series.append(q)
        heights.append(height)
        stamps.append(stamp)
        residual = target = None
        if last_target is not None:
            target_stamp, target_receipt, target_q = last_target
            if 0 <= stamp - target_stamp <= max_age_ns and 0 <= receipt - target_receipt <= max_age_ns:
                target = target_q
                residual = target - q
                errors.append(residual)
        phase, elapsed, gap, velocity = tracking.add(stamp, receipt, q, residual)
        if plot_rows is not None:
            plot_rows.append((elapsed, residual, velocity))
        if samples is not None:
            empty = [""] * len(JOINTS)
            samples.writerow([stamp, receipt, height, *q,
                              *(residual if residual is not None else empty), phase, elapsed, gap,
                              *(target if target is not None else empty),
                              *(velocity if velocity is not None else empty)])

    report = dict(schema="field_analysis_v1", policy_sha256=policy_sha256,
                  joint_names=list(JOINTS), mapping_marked_calibrated=config.get("calibrated") is True,
                  rows=dict(counts), excluded_rows_by_issue=dict(excluded),
                  max_pair_age_s=max_age_s, paired_feedback_rows=len(errors),
                  target_minus_feedback_rad=None, geometry=None, physical_comparison=None,
                  static_min_span_s=STATIC_MIN_SECONDS, static_max_joint_range_rad=STATIC_SPAN_RAD,
                  scope="Forward kinematics from recorded angles; target tracking measures topic setpoints, not actuator acceptance",
                  operator_annotations=metadata.get("annotations", {}), tracking=tracking.report())
    if errors:
        report["target_minus_feedback_rad"] = dict(
            rmse=np.sqrt(np.mean(np.square(errors), axis=0)).tolist(),
            peak_abs=np.max(np.abs(errors), axis=0).tolist())
    if not q_series:
        report["physical_comparison"] = dict(status="no_usable_feedback")
        return report
    if geometry is None:
        report["physical_comparison"] = dict(status="mujoco_unavailable")
        return report
    qs = np.asarray(q_series)
    rounded = lambda values: np.round(values, 6).tolist()
    spans = np.ptp(qs, axis=0)
    lower, upper = geometry.limits.T
    excess = np.maximum(np.maximum(lower - qs, qs - upper), 0)
    report["geometry"] = dict(feedback_span_s=(stamps[-1] - stamps[0]) * 1e-9,
                              largest_sample_gap_s=float(np.diff(stamps).max()) * 1e-9 if len(stamps) > 1 else None,
                              first_mapped_rad=qs[0].tolist(), median_mapped_rad=rounded(np.median(qs, axis=0)),
                              joint_span_rad=rounded(spans), rows_outside_limits=int(np.any(excess > 0, axis=1).sum()),
                              peak_limit_excess_rad=rounded(excess.max(axis=0)),
                              lowest_jaw_mm=dict(first=heights[0], min=min(heights), max=max(heights),
                                                 median=float(np.median(heights))))
    steady = stationary_reference(stamps, spans, max_age_ns, counts["feedback_rows"] == len(stamps))
    annotations = metadata.get("annotations", {})
    physical = {}
    if metadata.get("static_reference") is not True:
        physical["status"] = "no_declared_stationary_reference"
    elif not steady:
        physical["status"] = "insufficient_stationary_feedback"
    else:
        gap = annotations.get("tip_gap_mm")
        if gap is not None:
            if not np.isfinite(gap) or gap < 0:
                raise ValueError("Invalid measured tip gap")
            physical["model_minus_measured_tip_gap_mm"] = float(np.median(heights) - gap)
        reference = annotations.get("reference_model_joints_rad")
        if reference is not None:
            physical["mapped_minus_reference_rad"] = rounded(np.median(qs, axis=0) - finite_vector(reference))
        physical["status"] = "operator_stationary_observation" if physical else "missing_independent_measurement"
    report["physical_comparison"] = physical
    return report


def trial_summary(lines, images=None):
    rows, skipped = read_rows(lines)
    start = next((row for row in rows if row.get("event") == "trial_start"), None)
    if start is None:
        start = next((row for row in rows if row.get("event") == "episode_start"), {})
    zero = start.get("start_monotonic_s", start.get("monotonic_s"))
    timeline = []
    counts = Counter()
    previous_segment = None
    snapshot = None
    phases = []
    latencies = []
    screen = None
    camera_recheck = None
    first_guard = None
    initial_joints = None

    def phase_at(phase, elapsed):
        if elapsed is not None and (not phases or phases[-1]["phase"] != phase):
            phases.append(dict(phase=phase, start_s=elapsed))

    for row in rows:
        kind = row.get("event")
        counts[kind] += 1
        if kind == "camera_snapshot":
            snapshot = {k: row.get(k) for k in ("x_m", "y_m", "yaw_rad", "frame_id", "calibration_status")}
            if images is not None and row.get("image_jpeg_b64") is not None:
                images.append(row["image_jpeg_b64"])
        stamp = row.get("monotonic_s")
        elapsed = round(stamp - zero, 6) if stamp is not None and zero is not None and stamp >= zero else None
        phase = {"trial_start": "start", "prepare_start": "preparation",
                 "prepare_finished": "camera_and_preflight", "episode_start": "policy",
                 "finished": "after_trial", "aborted": "after_trial"}.get(kind)
        if phase:
            phase_at(phase, elapsed)
        if kind == "driver_feasibility":
            screen = row.get("report")
        if kind == "prepare_start":
            initial_joints = row.get("joints_rad")
        if kind == "camera_recheck":
            camera_recheck = {k: row.get(k) for k in ("x_m", "y_m", "yaw_rad", "reason")}
        if kind == "hold_start":
            phase_at("hold", elapsed)
        if kind == "post_motion_hold":
            hold_start = row.get("hold_started_monotonic_s")
            if hold_start is not None and zero is not None and hold_start >= zero:
                phase_at("hold", round(hold_start - zero, 6))
        if kind == "command_interrupted" and first_guard is None:
            first_guard = dict(elapsed_s=elapsed, step=row.get("step"), segment=row.get("segment"),
                               policy_elapsed_s=row.get("policy_elapsed_s"), reason=row.get("reason"))
        if kind == "tick":
            segment = row.get("policy", {}).get("segment")
            latency = row.get("policy_response_s")
            if type(latency) in (int, float) and math.isfinite(latency) and latency >= 0:
                latencies.append(latency)
            if segment != previous_segment:
                timeline.append(dict(event="policy_segment", segment=segment, elapsed_s=elapsed))
                previous_segment = segment
        if kind == "sent":
            segment = row.get("segment", previous_segment)
            if type(segment) is int and segment >= 0:
                phase = POLICY_PHASES[segment] if segment < len(POLICY_PHASES) else f"policy_segment_{segment}"
                phase_at(phase, elapsed)
        if (kind in {"trial_start", "prepare_start", "prepare_waypoint", "prepare_finished",
                     "camera_snapshot", "episode_start", "post_motion_hold", "finished", "aborted"} or
                kind in {"prepare_command", "sent"} and counts[kind] == 1):
            entry = dict(event=kind, elapsed_s=elapsed, reason=row.get("reason"),
                         physical_success=row.get("physical_success"))
            if kind == "aborted":
                entry.update((key, row[key]) for key in (
                    "last_event", "error_type", "last_measured_joints_rad", "last_published_command_rad",
                    "initial_cube_pose", "trial_elapsed_s", "post_motion_recording_complete",
                ) if key in row)
            if kind in ("finished", "post_motion_hold"):
                entry.update((key, row[key]) for key in (
                    "hold_acknowledged", "post_motion_recording_complete", "trial_elapsed_s", "hold_elapsed_s",
                ) if key in row)
            timeline.append(entry)
    for current, following in zip(phases, phases[1:]):
        current["duration_s"] = round(following["start_s"] - current["start_s"], 6)
    terminal = next((entry for entry in reversed(timeline) if entry["event"] in ("finished", "aborted")), None)
    return dict(time_origin=start.get("event"), origin_monotonic_s=zero,
                initial_camera_snapshot=snapshot, initial_joints_rad=initial_joints, camera_recheck=camera_recheck,
                driver_feasibility=screen, first_interrupted_command=first_guard,
                event_counts=dict(counts), timeline=timeline, phases=phases, terminal=terminal,
                unreadable_log_lines=skipped,
                policy_response_s=dict(samples=len(latencies), median=float(np.median(latencies)) if latencies else None,
                                       max=max(latencies, default=None)))


def read_trials(path, summary, external, images=None):
    if external:
        with external.open(encoding="utf-8") as stream:
            return {external.name: trial_summary(stream, images)}
    paths = [entry["path"] for entry in summary.get("trial_logs", [])]
    if not paths:
        return {}
    trials = {}
    with ExitStack() as stack:
        archive = None if path.is_dir() else stack.enter_context(ZipFile(path))
        if archive:
            parent = next(PurePosixPath(name).parent for name in archive.namelist()
                          if PurePosixPath(name).name == "metadata.json")
        for relative in paths:
            member = PurePosixPath(relative)
            if len(member.parts) != 2 or member.parts[0] != "trial_logs" or member.suffix != ".jsonl":
                raise ValueError(f"Unexpected coordinator log path {relative!r}")
            if archive:
                stream = stack.enter_context(io.TextIOWrapper(archive.open(str(parent / member)), encoding="utf-8"))
            else:
                stream = stack.enter_context((path / relative).open(encoding="utf-8"))
            trials[member.name] = trial_summary(stream, images)
    return trials


def capture_provenance(metadata):
    def fingerprint(value):
        if value is None:
            return None
        canonical = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    return dict(session_id=metadata.get("session_id"), rig_id=metadata.get("rig_id"),
                joint_map_sha256=fingerprint(metadata.get("robot_config")),
                camera_calibration_sha256=fingerprint(metadata.get("camera_calibration")),
                driver_config_sha256=(metadata.get("driver_config") or {}).get("sha256"))


def read_attempt(capture, explicit=None):
    """Associate the optional field-trial record by ZIP content, including renamed copies."""
    path = explicit or capture.parent / "attempt.json"
    if explicit is None and (capture.is_dir() or not path.is_file()):
        return None
    if capture.is_dir():
        raise ValueError("--attempt requires the original field capture ZIP")
    attempt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(attempt, dict) or not isinstance(attempt.get("field_archive_sha256", {}), dict):
        raise ValueError("Invalid field attempt archive hashes")
    archive_hashes = attempt.get("field_archive_sha256", {})
    digest = hashlib.sha256()
    with capture.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() not in archive_hashes.values():
        if explicit is not None or capture.name in archive_hashes:
            raise ValueError("Attempt report does not match the field capture ZIP SHA-256")
        return None
    return attempt


def add_attempt(report, attempt):
    observation = attempt.get("observation", {})
    if not isinstance(observation, dict):
        raise ValueError("Invalid field attempt observation")
    outcome = observation.get("outcome", "unscored")
    miss = observation.get("miss_base_mm")
    if outcome not in ("success", "failure", "unscored"):
        raise ValueError("Invalid operator outcome in attempt report")
    if miss is not None and (outcome != "failure" or not isinstance(miss, dict)
                             or set(miss) != {"dx", "dy"} or not all(
                                 type(value) in (int, float) and math.isfinite(value) for value in miss.values())):
        raise ValueError("Expected finite signed dx/dy millimetres for an observed miss")
    report["operator_annotations"] = dict(
        report["operator_annotations"], outcome=outcome,
        outcome_source="field_trial_observer" if outcome != "unscored" else None,
        failure_stage=observation.get("failure_stage"), miss_base_mm=miss, note=observation.get("note"),
    )
    report["field_attempt"] = {key: attempt.get(key) for key in (
        "stage", "status", "drive_exit", "recorder_exit", "coordinator_result", "error",
        "speed", "hardware_time_scale", "evaluation", "configuration", "signal",
    )}


def select_capture(path, explicit_attempt):
    if not path.is_dir() or not (path / "attempt.json").is_file():
        return path, read_attempt(path, explicit_attempt), None, None
    if explicit_attempt is not None:
        raise ValueError("A trial directory already supplies attempt.json")
    attempt_path = path / "attempt.json"
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    if not isinstance(attempt, dict):
        raise ValueError("Invalid attempt.json")
    archives = sorted(path.glob("field_*.zip"))
    if len(archives) > 1:
        raise ValueError("Multiple field ZIPs in this trial. Select the matching ZIP explicitly.")
    artifact_issue = None
    if archives:
        try:
            read_attempt(archives[0], attempt_path)
            with ZipFile(archives[0]):
                pass
        except (OSError, BadZipFile, ValueError) as exc:
            artifact_issue = f"{archives[0].name}: {exc}"
        else:
            return archives[0], attempt, path, None
    captures = [folder for folder in path.glob("field_*") if folder.is_dir() and (folder / "metadata.json").is_file()]
    if len(captures) > 1:
        raise ValueError("Multiple incomplete recordings in this trial. Select a specific recording.")
    return next(iter(captures), None), attempt, path, artifact_issue


def capture_report(path, stack, *, explicit_attempt=None, trial_log=None, images=None, samples=None, plot_rows=None):
    capture, attempt, attempt_dir, artifact_issue = select_capture(path, explicit_attempt)
    if trial_log is None and attempt_dir is not None:
        coordinator_logs = sorted((attempt_dir / "motion").glob("*.jsonl"))
        if len(coordinator_logs) > 1:
            raise ValueError("Multiple motion JSONLs in this trial. Supply the matching --trial-log.")
        trial_log = next(iter(coordinator_logs), None)
    if capture is not None:
        metadata, summary, events = read_capture(capture, allow_partial=attempt_dir is not None)
        trials = read_trials(capture, summary, trial_log, images)
        trial = next(iter(trials.values())) if len(trials) == 1 else None
        try:
            geom = FrozenGeometry()
        except ModuleNotFoundError as exc:
            if exc.name not in ("mujoco", "gymnasium"):
                raise
            geom = None
        if geom is not None:
            stack.callback(geom.close)
        report = analyze(metadata, events, geom, samples, trial=trial, plot_rows=plot_rows)
        report["capture"] = capture_provenance(metadata)
        report["capture_status"] = "partial_recording" if summary.get("status") == "incomplete" else "recording_available"
        report["recorder_summary"] = summary
    else:
        trials = read_trials(attempt_dir, {}, trial_log, images)
        if samples is not None:
            samples.writerow(SAMPLES_HEADER)
        report = dict(schema="field_analysis_v1", joint_names=list(JOINTS), policy_sha256=None,
                      operator_annotations={}, paired_feedback_rows=0, capture_status="recording_missing",
                      target_minus_feedback_rad=None, geometry=None,
                      physical_comparison={"status": "no_usable_feedback"})
    if attempt is not None:
        add_attempt(report, attempt)
    if artifact_issue is not None:
        report["artifact_issue"] = artifact_issue
    report["coordinator_trials"] = trials
    diagnose(report)
    return report


def diagnose(report):
    notes = []
    attempt = report.get("field_attempt", {})
    for trial in report["coordinator_trials"].values():
        screen = trial.get("driver_feasibility") or {}
        terminal = trial.get("terminal") or {}
        reason = str(terminal.get("reason") or "").lower()
        if screen.get("feasible") is False:
            notes.append("driver_screen_blocked")
        if any(term in reason for term in ("camera", "cube pose", "cube moved", "cuda")):
            notes.append("camera_or_vision_failure")
        if "stale" in reason or "feedback" in reason and "timeout" in reason:
            notes.append("feedback_failure")
        if trial.get("first_interrupted_command") or "tracking error" in reason:
            notes.append("command_interrupted")
        if ("late control" in reason or "missed hardware command interval" in reason
                or "policy" in reason and "timeout" in reason):
            notes.append("control_timing_failure")
        if "physical trial deadline" in reason:
            notes.append("evaluation_deadline_exceeded")
    if report.get("capture_status") == "recording_missing":
        notes.append("recording_missing")
    if attempt.get("status") == "interrupted":
        notes.append("attempt_interrupted")
    if report["operator_annotations"].get("outcome") == "failure":
        notes.append("operator_observed_failure")
    report["diagnostic_flags"] = list(dict.fromkeys(notes))


def compare_reports(baseline, current):
    if baseline["joint_names"] != current["joint_names"]:
        raise ValueError("Baseline report uses a different joint order")
    cases = {}
    for label, report in (("baseline", baseline), ("current", current)):
        trials = report.get("coordinator_trials", {})
        trial = next(iter(trials.values())) if len(trials) == 1 else {}
        annotations = report.get("operator_annotations", {})
        cases[label] = dict(provenance=report.get("capture"), policy_sha256=report["policy_sha256"],
                            outcome=annotations.get("outcome"), miss_base_mm=annotations.get("miss_base_mm"),
                            initial_camera_snapshot=trial.get("initial_camera_snapshot"),
                            initial_joints_rad=trial.get("initial_joints_rad"),
                            paired_feedback_rows=report["paired_feedback_rows"],
                            field_attempt=report.get("field_attempt"), tracking=report.get("tracking"))
    before = baseline["target_minus_feedback_rad"]
    after = current["target_minus_feedback_rad"]
    a, b = cases["baseline"], cases["current"]
    a_pose, b_pose = a["initial_camera_snapshot"], b["initial_camera_snapshot"]
    position_delta = yaw_delta = None
    if a_pose and b_pose and all(type(p.get(key)) in (int, float) and math.isfinite(p[key])
                                for p in (a_pose, b_pose) for key in ("x_m", "y_m", "yaw_rad")):
        position_delta = math.hypot(a_pose["x_m"] - b_pose["x_m"], a_pose["y_m"] - b_pose["y_m"]) * 1000
        yaw_delta = abs(math.degrees((a_pose["yaw_rad"] - b_pose["yaw_rad"] + math.pi/4)
                                    % (math.pi/2) - math.pi/4))
    same = {}
    for key in ("rig_id", "camera_calibration_sha256"):
        first, second = [(case["provenance"] or {}).get(key) for case in (a, b)]
        same[key] = first == second if first is not None and second is not None else None
    for key in ("stage", "hardware_time_scale", "evaluation"):
        first, second = [(case["field_attempt"] or {}).get(key) for case in (a, b)]
        same[key] = first == second if first is not None and second is not None else None
    same["policy_sha256"] = a["policy_sha256"] == b["policy_sha256"] if a["policy_sha256"] and b["policy_sha256"] else None
    start_delta = None
    if a["initial_joints_rad"] is not None and b["initial_joints_rad"] is not None:
        start_delta = float(np.max(np.abs(finite_vector(a["initial_joints_rad"]) - finite_vector(b["initial_joints_rad"]))))
    same["start_joints_within_0_02_rad"] = start_delta <= 0.02 if start_delta is not None else None
    pose_matches = position_delta <= 2.5 and yaw_delta <= 3 if position_delta is not None else None
    equivalent = all(value is True for value in (*same.values(), pose_matches))
    return dict(cases=cases, matched_fields=same, camera_position_delta_mm=position_delta,
                camera_yaw_delta_deg=yaw_delta, camera_pose_within_tolerance=pose_matches,
                start_joint_peak_delta_rad=start_delta,
                comparable_for_tracking_delta=equivalent,
                rmse_delta_rad=(finite_vector(after["rmse"]) -
                                finite_vector(before["rmse"])).tolist() if before and after and equivalent else None,
                scope="Compare only equivalent physical trials. Cube pose above is the camera estimate.")


def write_plots(path, rows):
    if not rows:
        return {"status": "no_usable_feedback"}
    try:
        import matplotlib
    except ModuleNotFoundError:
        return {"status": "matplotlib_unavailable"}
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.mkdir(parents=True, exist_ok=True)
    written = []
    times = [row[0] for row in rows]
    for index, name, title in ((1, "joint_tracking.png", "Target minus feedback (rad)"),
                               (2, "joint_velocity.png", "Feedback velocity (rad/s)")):
        if not any(row[index] is not None for row in rows):
            continue
        plot, grid = plt.subplots(3, 2, sharex=True, figsize=(10, 7), layout="constrained")
        try:
            for joint, axis in enumerate(grid.flat):
                axis.plot(times, [row[index][joint] if row[index] is not None else np.nan for row in rows])
                axis.set_title(JOINTS[joint])
                axis.grid(alpha=0.25)
            plot.suptitle(title)
            plot.supxlabel("Elapsed time (s)")
            with (path / name).open("xb") as stream:
                plot.savefig(stream, format="png", dpi=120)
            written.append(name)
        finally:
            plt.close(plot)
    return {"status": "saved" if written else "no_paired_or_velocity_samples", "files": written}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="A field ZIP, unpacked recording, or trial directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples-csv", type=Path)
    parser.add_argument("--trial-log", type=Path, help="Explicit coordinator JSONL for this capture")
    parser.add_argument("--attempt", type=Path, help="Observer report for this capture ZIP (defaults to sibling attempt.json)")
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--baseline-report", type=Path, help="Earlier report for a matched physical trial")
    baseline.add_argument("--baseline", type=Path, help="Earlier trial directory or field ZIP")
    parser.add_argument("--initial-image", type=Path, help="Extract the single accepted initial camera frame as a JPEG")
    parser.add_argument("--plot-dir", type=Path, help="Write tracking and velocity PNGs when matplotlib is available")
    args = parser.parse_args()
    with ExitStack() as stack:
        samples = None
        if args.samples_csv:
            samples = csv.writer(stack.enter_context(args.samples_csv.open("x", encoding="utf-8", newline="")))
        images = [] if args.initial_image else None
        plot_rows = [] if args.plot_dir else None
        report = capture_report(args.capture, stack, explicit_attempt=args.attempt,
                                trial_log=args.trial_log, images=images, samples=samples, plot_rows=plot_rows)
        if args.initial_image:
            if not images or len(images) != 1:
                raise ValueError("Expected one accepted initial JPEG. Use the matching --trial-log if available.")
            jpeg = base64.b64decode(images[0], validate=True)
            if not (jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")):
                raise ValueError("The recorded image is not a complete JPEG")
            with args.initial_image.open("xb") as stream:
                stream.write(jpeg)
        if args.baseline_report:
            with args.baseline_report.open(encoding="utf-8") as stream:
                report["baseline_comparison"] = compare_reports(json.load(stream), report)
        elif args.baseline:
            report["baseline_comparison"] = compare_reports(capture_report(args.baseline, stack), report)
        if args.plot_dir:
            report["plots"] = write_plots(args.plot_dir, plot_rows)
        output = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output + "\n")
        print(output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError, BadZipFile) as exc:
        raise SystemExit(f"Field analysis failed: {exc}")
