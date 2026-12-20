"""Validate the verified GPU artifacts without loading Torch in the ROS process."""

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def check(root):
    vision = root / "app" / "vision"
    marker = root / ".runtime" / "vision" / "gpu-verified.json"
    receipt = json.loads(marker.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or receipt.get("device") != "0" or any(
        receipt.get(key) is not True for key in ("cuda_tensor", "cuda_nms", "yolo_cuda_inference")
    ):
        raise ValueError("Incomplete CUDA verification")
    for key, path in (
        ("model_sha256", vision / "week07_vision_control/models/advanced_new.pt"),
        ("vision_config_sha256", vision / "advanced_new.yaml"),
    ):
        if receipt.get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"{path.name} changed since verification")


if __name__ == "__main__":
    try:
        check(ROOT)
    except (ValueError, OSError) as exc:
        sys.exit(f"{exc}. Run bash jetson.sh verify-gpu and camera-check.")
