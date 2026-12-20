"""Use the registered camera with the raw spawn bound deferred to the controller."""

import argparse
from pathlib import Path
import select
import signal
import sys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "vision"))
    import live_pose

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    data, hull, status = live_pose.load_calibration(args.calibration)
    estimator = live_pose.StablePose(data, hull, status, require_spawn=False)
    options = argparse.Namespace(source=None, sensor_id=None, device="0", max_frames=0,
                                 include_frame=True, evidence_frames=True)
    # Keep the calibrated CSI pipeline and model resident. The CSI appsink
    # drops old frames. Discard the buffered frame on every restart as well.
    frames = live_pose.pose_frames(options, estimator)
    paused = False
    try:
        while True:
            if paused or select.select([sys.stdin], [], [], 0)[0]:
                command = sys.stdin.readline()
                if not command:
                    break
                if command == "PAUSE\n" and not paused:
                    paused = True
                    live_pose.emit(dict(paused=True))
                    continue
                if not paused or command not in ("RESUME\n", "PHOTO\n"):
                    raise ValueError("Unexpected camera session command")
                next(frames)
                estimator.history.clear()
                estimator.stamps.clear()
                if command == "PHOTO\n":
                    live_pose.emit(dict(next(frames), stopped_frame=True))
                    continue
                paused = False
            live_pose.emit(next(frames))
    finally:
        frames.close()


if __name__ == "__main__":
    def stop_stream(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_stream)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, OSError, ImportError, RuntimeError, KeyError, TypeError) as exc:
        sys.exit(f"Vision error: {exc}")
