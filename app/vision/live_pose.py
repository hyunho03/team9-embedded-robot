#!/usr/bin/env python3
"""Read the team camera and emit timestamped base-frame poses as JSON lines."""

import argparse
import base64
from collections import deque
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import cv2
import numpy as np

import cube_calib as calibration
import cube_v2_redfix as detector


ROOT = Path(__file__).resolve().parent
WINDOW_SIZE = 15
_reply_fd = os.environ.pop("JETSON_JSON_REPLY_FD", None)
_reply_stream = os.fdopen(int(_reply_fd), "w", encoding="utf-8") if _reply_fd is not None else None


def inside_spawn(x_mm, y_mm):
    return 270 <= round(float(x_mm), 9) <= 330 and -60 <= round(float(y_mm), 9) <= 60


def load_calibration(path):
    try:
        data = calibration.read(path)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid camera calibration JSON in {path}: {exc}") from exc
    if data.get("frame") not in {"base_link", "robot"}:
        raise ValueError("Use a base-frame calibration, not grid_240.json")
    matrix = np.asarray(data["H"], dtype=float)
    pixels = np.asarray(data["uv"], dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("Invalid homography")
    if pixels.shape != (9, 2) or not np.isfinite(pixels).all():
        raise ValueError("Expected nine finite calibration pixel points")
    hull = cv2.convexHull(pixels[calibration.CORNERS].astype(np.float32))
    if len(hull) != 4 or cv2.contourArea(hull) < 1:
        raise ValueError("Calibration corners are degenerate")
    # Registration with G/I/A yields frame 'robot'. Downloaded snapshots use
    # frame 'base_link' with an explicit, unverified axis assumption.
    status = "assumed"
    if data["frame"] == "robot" and not data.get("axis_assumption"):
        refs = np.asarray(data.get("refs_GIA_mm"), dtype=float)
        errors = np.asarray(data.get("reference_residual_mm"), dtype=float)
        if refs.shape == (3, 2) and errors.shape == (3,) and np.isfinite(refs).all() and np.isfinite(errors).all():
            status = "registered"
    return data, hull, status


class StablePose:
    """Reuse the team's 15-frame stability thresholds and square yaw median."""

    def __init__(self, data, hull, status, filter_spawn=False, *, require_spawn=True):
        self.data = data
        self.hull = hull
        self.status = status
        self.filter_spawn = filter_spawn
        self.require_spawn = require_spawn
        self.history = deque(maxlen=WINDOW_SIZE)
        self.stamps = deque(maxlen=WINDOW_SIZE)
        self.last_stamp = None

    def cube_in_workspace(self, result):
        if not self.filter_spawn or self.status != "registered":
            box, reason = detector.cube_box(result)
            if box is None:
                return None, reason.lower().replace(" ", "_")
            if cv2.pointPolygonTest(self.hull, (float(box[0]), float(box[1])), False) < 0:
                return None, "outside_calibrated_grid"
            return box, ""

        boxes = result.boxes
        if boxes is None:
            return None, "no_cube"
        ids = np.flatnonzero(boxes.cls.cpu().numpy() == 0)
        if not len(ids):
            return None, "no_cube"
        xywh = boxes.xywh.cpu().numpy()[ids]
        scores = boxes.conf.cpu().numpy()[ids]
        if not np.isfinite(xywh).all() or not np.isfinite(scores).all() or (xywh[:, 2:] < 2).any():
            return None, "invalid_box"

        in_grid = [i for i, (u, v, _, _) in enumerate(xywh)
                   if cv2.pointPolygonTest(self.hull, (float(u), float(v)), False) >= 0]
        if not in_grid:
            return None, "outside_calibrated_grid"
        coordinates = calibration.world(self.data, xywh[in_grid, :2])
        if not np.isfinite(coordinates).all():
            raise ValueError("Invalid projection into the registered workspace")
        eligible = [i for i, point in zip(in_grid, coordinates) if inside_spawn(*point)]
        if not eligible:
            return None, "outside_spawn_range"
        if len(eligible) != 1:
            return None, "multiple_cubes"
        i = eligible[0]
        return (*map(float, xywh[i]), float(scores[i])), ""

    def from_result(self, result, stamp):
        image = result.orig_img
        if list(image.shape[1::-1]) != self.data["size"]:
            raise ValueError("Inference image size differs from calibration")
        box, reason = self.cube_in_workspace(result)
        if box is None:
            row = self.measure(stamp, None, reason)
        else:
            u, v, width, height, _ = box
            roi, left, top = detector.crop(image, box[:4], 2.0)
            angle = calibration.angle_mm(self.data, roi, (u - left, v - top, width, height), left, top, detector)
            row = self.measure(stamp, (u, v, angle))
        row["retried_no_cube"] = getattr(result, "retried_no_cube", False)
        row["cube_accepted"] = box is not None
        return row

    def measure(self, stamp, sample, reason=None):
        if self.last_stamp is not None and (stamp <= self.last_stamp or stamp - self.last_stamp > 0.5):
            self.history.clear()
            self.stamps.clear()
        self.last_stamp = stamp
        row = {
            "stamp_monotonic_s": stamp,
            "frame_id": "base_link",
            "calibration_status": self.status,
            "valid": False,
        }
        if sample is None:
            self.history.clear()
            self.stamps.clear()
            return dict(row, reason=reason)
        self.history.append(sample)
        self.stamps.append(stamp)
        if len(self.history) < WINDOW_SIZE:
            return dict(row, reason="waiting_for_stable_pose")

        centers = np.array([sample[:2] for sample in self.history])
        center = np.median(centers, axis=0)
        if np.max(np.linalg.norm(centers - center, axis=1)) > 2.5:
            return dict(row, reason="cube_moving_in_image")
        x_mm, y_mm = calibration.world(self.data, [center])[0]
        if self.require_spawn and not inside_spawn(x_mm, y_mm):
            return dict(row, reason="outside_spawn_range")

        angles = np.asarray([item[2] for item in self.history if item[2] is not None], dtype=float)
        if len(angles) < 9 or sample[2] is None or not np.isfinite(angles).all():
            return dict(row, reason="yaw_uncertain")
        yaw_deg = calibration.square_median(angles)
        deviations = np.abs((angles - yaw_deg + 45) % 90 - 45)
        if deviations[-1] > 7 or np.percentile(deviations, 80) > 6:
            return dict(row, reason="yaw_uncertain")
        return dict(
            row,
            valid=True,
            reason="ok",
            window_start_monotonic_s=self.stamps[0],
            x_m=float(x_mm) / 1000,
            y_m=float(y_mm) / 1000,
            yaw_rad=math.radians(yaw_deg),
        )


def emit(row):
    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=_reply_stream, flush=True)


def predict_frame(model, image, options, retry_scanlines):
    def predict(pixels):
        results = model.predict(source=pixels, **options)
        if len(results) != 1:
            raise RuntimeError("Expected one YOLO result per frame")
        return results[0]

    result = predict(image)
    result.retried_no_cube = False
    if not retry_scanlines or (result.boxes is not None and (result.boxes.cls.cpu().numpy() == 0).any()):
        return result
    # Three-row median per color channel. Duplicated edge rows keep the borders unchanged.
    filtered = image.copy()
    above, below = image[:-2], image[2:]
    np.clip(image[1:-1], np.minimum(above, below), np.maximum(above, below), out=filtered[1:-1])
    result = predict(filtered)
    result.retried_no_cube = True
    # Only detection uses filtered pixels. Yaw and saved diagnostic input use the captured pixels.
    result.orig_img = image
    return result


def pose_frames(args, estimator):
    from vision_common import (effective_inference_device, inference_environment,
                               load_config, load_model, open_source, sample_frame)

    config = load_config(ROOT / "advanced_new.yaml", ROOT)
    if list(config.size) != estimator.data["size"]:
        raise ValueError("Camera output size differs from calibration")
    settings = config.data["inference"]
    device = args.device if args.device is not None else settings["device"]
    inference_environment(device)
    options = dict(imgsz=config.data["training"]["imgsz"], conf=settings["confidence"],
                   iou=settings["iou"], device=device, max_det=settings["max_detections"], verbose=False)
    with redirect_stdout(sys.stderr):
        model = load_model(config.path_for("model"), config)
    capture = open_source(config, args.source, args.sensor_id)
    source = str(args.source if args.source is not None else config.data["camera"]["source"])
    video_file = Path(source).is_file()
    frames = 0
    actual_device = None
    try:
        while not args.max_frames or frames < args.max_frames:
            read_started = time.monotonic()
            success, frame = capture.read()
            stamp = time.monotonic()
            if not success:
                yield estimator.measure(stamp, None, "camera_disconnected" if not video_file else "end_of_video")
                if frames and video_file:
                    break
                raise RuntimeError("Cannot read a camera frame")
            with redirect_stdout(sys.stderr):
                inference_started = time.monotonic()
                result = predict_frame(model, sample_frame(frame, config), options,
                                       getattr(args, "retry_scanlines", False))
            result.inference_s = time.monotonic() - inference_started
            if actual_device is None:
                actual_device = effective_inference_device(model, device)
            result.inference_device = actual_device
            row = estimator.from_result(result, stamp)
            row.update(inference_s=result.inference_s, inference_device=actual_device,
                       pose_ready_monotonic_s=time.monotonic())
            if getattr(args, "evidence_frames", False):
                row.update(read_started_monotonic_s=read_started, image_size=list(result.orig_img.shape[1::-1]))
            if getattr(args, "include_frame", False) and (row["valid"] or getattr(args, "evidence_frames", False)):
                # Keep the pixels that produced this pose, including the same crop/resize.
                ok, encoded = cv2.imencode(".jpg", result.orig_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise OSError("Cannot encode initial camera evidence")
                row["image_jpeg_b64"] = base64.b64encode(encoded).decode("ascii")
            yield row
            frames += 1
    finally:
        capture.release()


def stream(args, estimator):
    for row in pose_frames(args, estimator):
        emit(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=ROOT / "assumed_base.json")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", help="Camera index, CSI, or recorded video path")
    source.add_argument("--sensor-id", type=int)
    parser.add_argument("--device", help="YOLO inference device, e.g. 0 or cpu")
    parser.add_argument("--retry-scanlines", action="store_true",
                        help="Trial: select within the registered spawn area and recheck raw misses with a vertical median")
    parser.add_argument("--max-frames", type=int, default=0, help="0 streams continuously")
    parser.add_argument("--include-frame", action="store_true",
                        help="Attach the corresponding camera JPEG to each stable pose")
    parser.add_argument("--evidence-frames", action="store_true",
                        help="Include diagnostic images even if the cube is hidden")
    parser.add_argument("--check-calibration", action="store_true", help="Report calibration without opening a camera")
    args = parser.parse_args()
    if args.max_frames < 0:
        parser.error("--max-frames must be nonnegative")
    try:
        data, hull, status = load_calibration(args.calibration)
        if args.check_calibration:
            emit({
                "calibration_status": status,
                "image_size": data["size"],
                "calibration_path": str(args.calibration.resolve()),
                "check_mm": data.get("check_mm"),
                "reference_residual_mm": data.get("reference_residual_mm"),
                "axis_assumption": data.get("axis_assumption"),
            })
        else:
            stream(args, StablePose(data, hull, status, filter_spawn=args.retry_scanlines))
    except (ValueError, OSError, ImportError, RuntimeError, KeyError, TypeError) as exc:
        print(f"Vision error: {exc}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    def stop_stream(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_stream)
    sys.exit(main())
