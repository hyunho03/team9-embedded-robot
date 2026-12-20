"""Run the deployed detector against two recorded camera frames without motors or ROS."""

import argparse
import json
import time

import cv2

from live_pose import ROOT, WINDOW_SIZE, StablePose, load_calibration, predict_frame
from vision_common import effective_inference_device, inference_environment, load_config, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("0", "cpu"), default="0")
    args = parser.parse_args()
    inference_environment(args.device)
    config = load_config(ROOT / "advanced_new.yaml", ROOT)
    model = load_model(config.path_for("model"), config)
    settings = config.data["inference"]
    options = dict(device=args.device, imgsz=config.data["training"]["imgsz"],
                   conf=settings["confidence"], iou=settings["iou"],
                   max_det=settings["max_detections"], verbose=False)
    for name, expected in (("camera_cube.png", "ok"), ("camera_no_cube.png", "no_cube")):
        path = ROOT.parent / "examples" / name
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read recorded frame: {path}")
        result = predict_frame(model, image, options, False)
        device = effective_inference_device(model, args.device)
        estimator = StablePose(*load_calibration(ROOT / "camera.lab.recorded.json"))
        # Replay a static image to exercise the coordinate/filter contract, not camera timing.
        stamp = time.monotonic()
        for tick in range(WINDOW_SIZE):
            row = estimator.from_result(result, stamp + tick * 0.05)
        if row["reason"] != expected:
            raise RuntimeError(f"{name}: expected {expected}, got {row}")
        print(json.dumps({"recorded_image": name, "inference_device": device, **row}, allow_nan=False))


if __name__ == "__main__":
    main()
