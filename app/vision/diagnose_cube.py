#!/usr/bin/env python3
"""Record exactly what the cube pose estimator saw. This tool opens only the camera."""

import argparse
from collections import Counter
from pathlib import Path
import json
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np

import live_pose


def cube_candidates(result, hull, data=None):
    boxes = result.boxes
    candidates = []
    if boxes is None:
        return candidates
    for xyxy, class_id, score in zip(boxes.xyxy.cpu().tolist(),
                                     boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist()):
        if class_id != 0:
            continue
        values = np.asarray(xyxy + [score], dtype=float)
        if not np.isfinite(values).all():
            candidates.append(dict(xyxy=None, confidence=None, center_in_grid=None))
            continue
        x1, y1, x2, y2 = xyxy
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        inside = cv2.pointPolygonTest(hull, center, False) >= 0
        candidate = dict(xyxy=xyxy, confidence=score, center_in_grid=inside)
        if data is not None and inside:
            xy = live_pose.calibration.world(data, [center])[0]
            if np.isfinite(xy).all():
                candidate.update(xy_mm=xy.tolist(), center_in_spawn=live_pose.inside_spawn(*xy))
        candidates.append(candidate)
    return candidates


def annotated(image, hull, candidates, number, reason):
    picture = image.copy()
    cv2.polylines(picture, [np.rint(hull).astype(np.int32)], True, (255, 220, 0), 1)
    for box in candidates:
        if box["xyxy"] is None:
            continue
        x1, y1, x2, y2 = map(round, box["xyxy"])
        tag = 'GRID' if box['center_in_grid'] else 'OUT'
        if 'center_in_spawn' in box:
            tag = 'SPAWN' if box['center_in_spawn'] else 'OUT-SPAWN'
        color = (30, 240, 40) if tag in ('SPAWN', 'GRID') else (20, 130, 255)
        label = 'cube {:.2f} {}'.format(box['confidence'], tag)
        cv2.rectangle(picture, (x1, y1), (x2, y2), color, 2)
        cv2.putText(picture, label, (max(1, x1), max(38, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.rectangle(picture, (0, 0), (picture.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(picture, f'{number:04d} {reason}   cube boxes: {len(candidates)}',
                (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return picture


def inspect_saved_misses(directory, hull, device):
    """Recheck saved no_cube pixels offline. These results never enter StablePose."""
    from vision_common import effective_inference_device, load_config, load_model

    paths = sorted(directory.glob('*_no_cube_input.png'))
    if not paths:
        return
    config = load_config(live_pose.ROOT / 'advanced_new.yaml', live_pose.ROOT)
    settings = config.data['inference']
    model = load_model(config.path_for('model'), config)
    comparisons = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f'Cannot reopen {path}')
        result = model.predict(source=image, imgsz=config.data['training']['imgsz'],
                               conf=0.10, iou=settings['iou'],
                               device=device,
                               max_det=settings['max_detections'], verbose=False)[0]
        effective_inference_device(model, device)
        boxes = cube_candidates(result, hull)
        number = int(path.name.split('_')[0])
        overlay = annotated(image, hull, boxes, number, 'OFFLINE conf=0.10')
        name = f'{number:04d}_no_cube_offline_010.png'
        if not cv2.imwrite(str(directory / name), overlay):
            raise OSError(f'Failed writing {name}')
        comparisons.append(dict(frame=number, input=path.name, overlay=name, cube_boxes=boxes))
    report = dict(production_conf=settings['confidence'], replay_conf=0.10, frames=comparisons)
    (directory / 'misses_replay.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


class Recorder:
    """Pass each result to the production estimator before adding diagnostic fields."""

    def __init__(self, estimator, directory, log, show):
        self.estimator = estimator
        self.data = estimator.data
        self.directory = directory
        self.log = log
        self.show = show
        self.counts = Counter()
        self.multiple_by_grid_count = Counter()
        self.malformed_boxes = 0
        self.retry_count = 0
        self.retries_with_spawn_box = 0
        self.count = 0
        self.last_stamp = None
        self.stream_event = None

    def measure(self, stamp, sample, reason):
        # live_pose.stream reports end of file / camera read failures without an image.
        self.stream_event = reason
        return self.estimator.measure(stamp, sample, reason)

    def from_result(self, result, stamp):
        pose = self.estimator.from_result(result, stamp)
        self.count += 1
        reason = pose["reason"]
        self.counts[reason] += 1
        candidates = cube_candidates(result, self.estimator.hull,
                                     self.data if self.estimator.status == 'registered' else None)
        self.malformed_boxes += sum(box["xyxy"] is None or box["xyxy"][2] - box["xyxy"][0] < 2
                                    or box["xyxy"][3] - box["xyxy"][1] < 2 for box in candidates)
        if reason == "multiple_cubes":
            inside = sum(box["center_in_grid"] is True for box in candidates)
            self.multiple_by_grid_count[str(inside)] += 1
        evidence = dict(frame=self.count, **pose, cube_boxes=candidates,
                        gap_s=None if self.last_stamp is None else stamp - self.last_stamp,
                        inference_s=result.inference_s, inference_device=result.inference_device)
        evidence["retried_no_cube"] = bool(getattr(result, "retried_no_cube", False))
        if evidence["retried_no_cube"]:
            self.retry_count += 1
            self.retries_with_spawn_box += any(box.get("center_in_spawn") for box in candidates)
        self.last_stamp = stamp
        save = self.counts[reason] <= 3
        if save or self.show:
            picture = annotated(result.orig_img, self.estimator.hull, candidates, self.count, reason)
        if save:
            stem = f'{self.count:04d}_{reason}'
            for key, image in (('input', result.orig_img), ('overlay', picture)):
                filename = f'{stem}_{key}.png'
                if not cv2.imwrite(str(self.directory / filename), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f'Failed writing {filename}')
                evidence[key] = filename
        self.log.write(json.dumps(evidence, allow_nan=False) + '\n')
        self.log.flush()
        if self.show:
            cv2.imshow('Cube diagnostic | Q / Esc to finish', picture)
            if cv2.waitKey(1) & 255 in (27, ord('q'), ord('Q')):
                raise KeyboardInterrupt
        return pose


def run_capture(args, directory):
    from vision_common import inference_environment

    print(f'Capture directory: {directory}', file=sys.stderr, flush=True)
    started = time.monotonic()
    summary = dict(status='running', calibration=str(args.calibration.resolve()),
                   requested_device=args.device)
    recorder = None
    try:
        summary["environment"] = inference_environment(args.device)
        estimator = live_pose.StablePose(*live_pose.load_calibration(args.calibration),
                                         filter_spawn=args.retry_scanlines)
        (directory / 'calibration_used.json').write_text(json.dumps(estimator.data, indent=2), encoding='utf-8')
        from contextlib import closing
        with (directory / 'frames.jsonl').open('w', encoding='utf-8') as log:
            recorder = Recorder(estimator, directory, log, args.show)
            with closing(live_pose.pose_frames(args, recorder)) as frames:
                for row in frames:
                    if row["reason"] == "camera_disconnected":
                        raise RuntimeError("Camera disconnected during diagnostic capture")
                    if row.get("inference_device"):
                        summary["inference_device"] = row["inference_device"]
                    if time.monotonic() - started >= args.timeout:
                        raise TimeoutError("Diagnostic capture reached the time limit")
        if args.inspect_misses:
            inspect_saved_misses(directory, estimator.hull, args.device)
        summary["status"] = "completed"
    except KeyboardInterrupt:
        summary["status"] = "stopped_by_user"
    except Exception as error:
        summary.update(status="error", error=f"{type(error).__name__}: {error}")
    finally:
        if recorder is not None:
            summary.update(frames=recorder.count, reasons=dict(recorder.counts),
                           retry_scanlines_enabled=args.retry_scanlines,
                           raw_zero_cube_retries=recorder.retry_count,
                           retries_with_spawn_box=recorder.retries_with_spawn_box,
                           multiple_frames_by_cube_centers_in_grid=dict(recorder.multiple_by_grid_count),
                           malformed_cube_box_count=recorder.malformed_boxes,
                           stream_event=recorder.stream_event)
        (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(summary), file=sys.stderr, flush=True)
        if args.show and recorder is not None and recorder.count:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        if args.zip:
            archive = shutil.make_archive(str(directory), 'zip', directory.parent, directory.name)
            print(f'Capture ZIP: {archive}', file=sys.stderr, flush=True)
    return {"completed": 0, "stopped_by_user": 130, "error": 2}[summary["status"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--source', help='Camera index, CSI, or recorded video')
    source.add_argument('--sensor-id', type=int)
    parser.add_argument('--device', choices=('0', 'cpu'), default='0')
    parser.add_argument('--max-frames', type=int, default=180)
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--output', type=Path, default=Path('runs/cube-diagnostic'),
                        help='Parent directory for a new, unique capture')
    parser.add_argument('--show', action='store_true', help='Display detections on the Jetson desktop')
    parser.add_argument('--zip', action='store_true', help='Also archive the completed capture for sharing')
    parser.add_argument('--inspect-misses', action='store_true',
                        help='After capture, recheck saved no_cube images at confidence 0.10')
    parser.add_argument('--retry-scanlines', action='store_true',
                        help='Retry raw zero-cube frames with vertical median before pose validation')
    args = parser.parse_args()
    if not 1 <= args.max_frames <= 3600:
        parser.error('--max-frames must be between 1 and 3600')
    args.output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='capture_', dir=args.output)).resolve()
    return run_capture(args, directory)


if __name__ == '__main__':
    sys.exit(main())
