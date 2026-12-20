"""Save one stationary teaching frame and its YOLO observations on the Jetson."""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

import cube_calib
from live_pose import load_calibration, predict_frame
from vision_common import (
    as_numpy,
    draw_detections,
    extract_detections,
    inference_environment,
    load_config,
    load_model,
    open_source,
    sample_frame,
    validate_model,
)


VISION = Path(__file__).resolve().parent
CAMERA_CALIBRATION = VISION.parents[1] / "config" / "camera.json"
STAGES = ("mark", "hover", "lower", "open", "contact")


def save_json(path, row):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(row, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                       encoding="utf-8")
    pending.replace(path)


def save_frame(path, frame):
    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"Cannot save {path}")


def collect_frame(config):
    capture = open_source(config)
    try:
        # Skip the first two camera startup frames.
        for _ in range(3):
            ok, frame = capture.read()
            stamp = time.monotonic_ns()
            if not ok or frame is None:
                raise RuntimeError("Cannot read a camera frame")
        return frame, stamp
    finally:
        capture.release()


def review_cube(row, detections, cube_count, calibration_path, image_size):
    """Project a single cube center when registered geometry is available."""
    if cube_count > 1:
        row.update(status="ambiguous", reason="multiple_cubes")
        return
    cube = detections.get("cube")
    if cube is None:
        row.update(status="no_detection", reason="cube_missing_or_occluded")
        return
    row["status"] = "ok"
    tip = detections.get("tip")
    if tip is not None:
        left, top = np.maximum(cube["bbox"][:2], tip["bbox"][:2])
        right, bottom = np.minimum(cube["bbox"][2:], tip["bbox"][2:])
        if left < right and top < bottom:
            row.update(status="ambiguous", reason="cube_and_tip_boxes_overlap")
            return
    try:
        data, hull, status = load_calibration(calibration_path)
        row["calibration_status"] = status
        if status != "registered" or list(image_size) != data["size"]:
            row["reason"] = "unregistered_or_mismatched_calibration"
            return
        pixel = tuple(map(float, cube["point"]))
        if cv2.pointPolygonTest(hull, pixel, False) < 0:
            row["reason"] = "outside_calibrated_grid"
            return
        xy = cube_calib.world(data, [pixel])[0]
        if not np.isfinite(xy).all():
            raise ValueError("Nonfinite projection")
        row.update(board_xy_mm=xy.tolist(), coordinate_frame=data["frame"],
                   board_xy_method="registered_planar_projection_of_cube_box_center")
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        row["reason"] = "calibration_error"
        row["calibration_error"] = str(exc)


def load_detector(config):
    settings = config.data["inference"]
    device = settings["device"]
    inference_environment(device)
    return load_model(config.path_for("model"), config), dict(
        imgsz=config.data["training"]["imgsz"], conf=settings["confidence"],
        iou=settings["iou"], device=device, max_det=settings["max_detections"],
        verbose=False,
    )


def annotate(out, row, frame, config, model, options):
    sampled = sample_frame(frame, config)
    result = predict_frame(model, sampled, options, retry_scanlines=False)
    validate_model(model, config)
    classes = as_numpy(result.boxes.cls) if result.boxes is not None else []
    detections = extract_detections(result, config)
    row.update(detection_image_size=list(sampled.shape[1::-1]),
               cube_count=int(np.count_nonzero(np.asarray(classes) == 0)),
               detections={
                   name: dict(bbox_xyxy_px=value["bbox"].tolist(),
                              point_xy_px=value["point"].tolist(),
                              confidence=value["confidence"],
                              keypoint_confidence=value["keypoint_confidence"])
                   for name, value in detections.items()
               })
    review_cube(row, detections, row["cube_count"], CAMERA_CALIBRATION,
                row["detection_image_size"])
    overlay = out / f"{row['stage']}_detections.jpg"
    save_frame(overlay, draw_detections(sampled, detections, config))
    row["overlay"] = overlay.name


def run(out, stage, *, capture_only=False):
    report = out / f"{stage}.json"
    row = dict(schema="grasp_teach_frame_v1", stage=stage, status="error",
               image=None, frame_monotonic_ns=None, detections={})
    try:
        config = load_config(VISION / "advanced_new.yaml", VISION)
        frame, stamp = collect_frame(config)
        original = out / f"{stage}.jpg"
        save_frame(original, frame)
        row.update(status="captured", image=original.name, frame_monotonic_ns=stamp,
                   image_size=list(frame.shape[1::-1]))
        # Preserve the frame receipt time even if inference is interrupted.
        save_json(report, row)
        if capture_only:
            return row
        annotate(out, row, frame, config, *load_detector(config))
    except Exception as exc:
        row.update(status="error", reason="capture_or_inference_error", error=str(exc))
    save_json(report, row)
    return row


def analyze_saved(out):
    """Process saved camera frames with one model load and no camera access."""
    saved = []
    for stage in STAGES:
        report = out / f"{stage}.json"
        if not report.is_file():
            continue
        try:
            row = json.loads(report.read_text(encoding="utf-8"))
            if (row.get("stage") == stage and row.get("image") == f"{stage}.jpg"
                    and type(row.get("frame_monotonic_ns")) is int):
                saved.append((report, row))
        except (OSError, ValueError, AttributeError) as exc:
            print(f"{report.name}: {exc}", file=sys.stderr)
    if not saved:
        raise ValueError("No saved camera frames were found.")

    load_error = None
    try:
        config = load_config(VISION / "advanced_new.yaml", VISION)
        model, options = load_detector(config)
    except Exception as exc:
        load_error = str(exc)
    rows = []
    for report, original in saved:
        row = {key: original[key] for key in (
            "schema", "stage", "image", "frame_monotonic_ns", "image_size"
        ) if key in original}
        row["detections"] = {}
        try:
            if load_error is not None:
                raise RuntimeError(load_error)
            frame = cv2.imread(str(out / row["image"]), cv2.IMREAD_COLOR)
            if frame is None:
                raise OSError(f"Cannot read {row['image']}")
            annotate(out, row, frame, config, model, options)
        except Exception as exc:
            row.update(status="error", reason="inference_error", error=str(exc))
        save_json(report, row)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture-only", action="store_true")
    mode.add_argument("--analyze-saved", action="store_true")
    args = parser.parse_args()
    if not args.out.is_absolute() or not args.out.is_dir():
        parser.error("--out requires an existing absolute directory")
    if bool(args.stage) == args.analyze_saved:
        parser.error("Use either --stage or --analyze-saved")
    try:
        rows = (analyze_saved(args.out) if args.analyze_saved
                else [run(args.out, args.stage, capture_only=args.capture_only)])
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    failed = [row for row in rows if row["status"] == "error"]
    for row in failed:
        print(f"{row['stage']}: {row.get('error', row['reason'])}", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
