"""Post-hold evidence only. No actuator calls or changes to motion deadlines."""
import base64
import hashlib
import json
import math
from pathlib import Path
import time

from elbow_correction import SETTLE_TOLERANCE
from robot_io import JOINTS, _numbers


class StaleSample(ValueError):
    """Only stale data and timeouts may be retried. Malformed joints still fail."""


def sample(robot, clock, timeout=.1):
    q = _numbers(robot.read(timeout=timeout), 6, "Post-hold joints")
    stamp = robot.feedback_stamp()
    age = robot.feedback_age()
    if type(stamp) is not int or stamp <= 0 or not 0 <= age <= min(.15, robot.max_age):
        raise StaleSample("No fresh feedback for post-hold photo")
    now = clock.monotonic()
    return dict(joints_rad=list(q), source_stamp_ns=stamp, read_monotonic_s=now,
                age_s=age, estimated_monotonic_s=now-age)


def await_sample(robot, clock, info, *, photo=None, previous=None):
    # read() can still return a 150-250 ms cached ROS sample. Poll only the
    # diagnostic subscriber, never retry an actuator command or the camera.
    side = "before" if photo is None else "after"
    deadline = clock.monotonic() + (.15 if photo is None else .35)
    attempts = info.setdefault("sync_attempts", {})
    attempts[side] = 0
    reason = "No feedback"
    while clock.monotonic() < deadline:
        attempts[side] += 1
        try:
            row = sample(robot, clock, max(0., min(.1, deadline-clock.monotonic())))
            if clock.monotonic() > deadline:
                raise TimeoutError("Sample arrived after deadline")
            if previous is not None and row["source_stamp_ns"] <= previous["source_stamp_ns"]:
                raise StaleSample("Repeated or out-of-order feedback")
            if photo is not None and row["estimated_monotonic_s"] < photo:
                raise StaleSample("Feedback predates photo")
            return row
        except (StaleSample, TimeoutError) as exc:
            reason = str(exc)
            info["last_retry_"+side] = reason
            clock.sleep(max(0., min(.01, deadline-clock.monotonic())))
    raise TimeoutError(f"{side} feedback timeout: {reason}")


def save_jpeg(folder, name, frame, size):
    raw = base64.b64decode(frame["image_jpeg_b64"], validate=True)
    if (not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9")
            or frame.get("image_size") != size):
        raise ValueError("Incomplete camera image or calibration size mismatch")
    with (folder/name).open("xb") as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def write_metadata(folder, data):
    staging = folder/"fix7.json.tmp"
    with staging.open("w", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
    staging.replace(folder/"fix7.json")


def capture(rig, record, folder, before, goal, camera, clock=time):
    """Obtain a new read after handoff. Save the JPEG even if synchronization fails."""
    folder = Path(folder)
    start = clock.monotonic()
    info = dict(schema="fix7_hover_v1", trial_id=record.trial_id, capture_start_s=start,
                status="failed", joint_names=list(JOINTS), goal_rad=goal,
                cube_reference_mm=[before["x_m"]*1000, before["y_m"]*1000],
                cube_reference_yaw_rad=before["yaw_rad"], before_stamp_s=before["stamp_monotonic_s"])
    stage = "feedback_before"
    try:
        try:
            first = await_sample(rig.robot, clock, info)
            info["feedback_before"] = first
        except (ValueError, TimeoutError, RuntimeError) as exc:
            first = None
            info["feedback_before_error"] = str(exc)
        stage = "camera"
        earliest = clock.monotonic()+.08
        after = rig.vision.after_hold(record.trial_id, earliest, 2.)
        stamp = after["stamp_monotonic_s"]
        if (before["trial_id"] != record.trial_id or after["trial_id"] != record.trial_id
                or not before["stamp_monotonic_s"] < earliest <= after["read_started_monotonic_s"]
                <= stamp <= clock.monotonic() or clock.monotonic()-stamp > .25):
            raise ValueError("Wrong trial or stale post-hold image")
        info["after_stamp_s"] = stamp
        info["after_read_started_s"] = after["read_started_monotonic_s"]
        info["after_detection"] = after.get("reason")
        # Never treat a sliding window spanning movement as a new cube measurement.
        info["cube_reference_source"] = "pre_motion_fixed_cube"
        stage = "feedback_after"
        try:
            second = await_sample(rig.robot, clock, info, photo=stamp, previous=first)
            info["feedback_after"] = second
        except (ValueError, TimeoutError, RuntimeError) as exc:
            second = None
            info["feedback_after_error"] = str(exc)
        stage = "images"
        info["after_sha256"] = save_jpeg(folder, "after.jpg", after, [640,480])
        record("fix7_post_frame", frame=after, capture_start_s=start)
        info["before_sha256"] = save_jpeg(folder, "before.jpg", before, [640,480])
        stage = "synchronization"
        if first is None or second is None or first["source_stamp_ns"] >= second["source_stamp_ns"]:
            raise ValueError("Missing bracketing feedback")
        offsets = [row["estimated_monotonic_s"]-stamp for row in (first,second)]
        info["sample_offsets_ms"] = [round(x*1000,3) for x in offsets]
        if not -.25 <= offsets[0] <= 0 <= offsets[1] <= .25:
            raise ValueError("Photo outside the feedback time window")
        drift = max(abs(a-b) for a,b in zip(first["joints_rad"], second["joints_rad"], strict=True))
        info["max_joint_drift_rad"] = drift
        if drift > .005 or any(abs(q-g)>SETTLE_TOLERANCE for row in (first,second)
                               for q,g in zip(row["joints_rad"],goal,strict=True)):
            raise ValueError("Unstable post-hold pose, photo retained")
        nearest = min((first,second), key=lambda row: abs(row["estimated_monotonic_s"]-stamp))
        info["joints_rad"] = nearest["joints_rad"]
        info["feedback_stamp_ns"] = nearest["source_stamp_ns"]
        stage = "calibration"
        raw = camera.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if rig.hashes[camera] != sha:
            raise ValueError("Camera calibration changed")
        cal = json.loads(raw)
        if cal["size"] != [640,480] or cal.get("lens") is not None:
            raise ValueError("Unsupported calibration for planar preview")
        info["camera_sha256"] = sha
        info["cube_plane_H"] = cal["H"]
        info["image_size"] = cal["size"]
        info["plane_only"] = True
        stage = "geometry"
        points = rig.planner.geometry(record.trial_id, goal, nearest["joints_rad"])
        info["model_xyz_mm"] = points
        info["model_minus_cube_xy_mm"] = {
            name: [round(x-y,4) for x,y in zip(p[:2],info["cube_reference_mm"],strict=True)]
            for name,p in points["measured"].items()}
        stage = "report"
        info["status"] = "saved"
        from fix7_view import build
        build(folder, info)
    except Exception as exc:
        info.update(status="partial" if "after_sha256" in info else "failed",
                    failed_stage=stage, reason=str(exc) or type(exc).__name__)
    info["diagnostic_s"] = round(clock.monotonic()-start,5)
    write_metadata(folder, info)
    record("fix7_evidence", evidence=info)
    return info
