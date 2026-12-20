"""Install a Jetson GPU vision environment and verify CUDA using the shipped model."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import site
import subprocess
import sys
import sysconfig
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
VISION = ROOT / "app" / "vision"
TORCH_PACKAGES = ("torch", "torchvision")
PLATFORM_WHEELS = {"torch", "torchvision", "opencv-python"}
MODEL = VISION / "week07_vision_control" / "models" / "advanced_new.pt"


def system_details():
    def read(path):
        try:
            return Path(path).read_text(encoding="utf-8", errors="replace").strip("\x00\n")
        except OSError:
            return None

    return {
        "device_model": read("/proc/device-tree/model"),
        "l4t": read("/etc/nv_tegra_release"),
        "os_release": read("/etc/os-release"),
        "system": platform.system(),
        "architecture": platform.machine(),
        "python_abi": sysconfig.get_config_var("SOABI"),
        "python": sys.executable,
        "nvcc": shutil.which("nvcc") or (
            "/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").is_file() else None
        ),
        "cuda_version_json": read("/usr/local/cuda/version.json"),
    }


def require_platform():
    if platform.system() != "Linux" or platform.machine() != "aarch64" or sys.version_info[:2] != (3, 10):
        raise RuntimeError("This offline bundle requires a Jetson ARM64 host with Python 3.10")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(value)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def wheel_package(path):
    return path.name.split("-", 1)[0].lower().replace("_", "-")


def gpu_wheels(directory):
    selected = {}
    for path in sorted(directory.glob("*.whl")):
        name = wheel_package(path)
        if name not in TORCH_PACKAGES:
            raise RuntimeError(f"Unexpected GPU wheel {path.name}. Use this directory only for torch and torchvision.")
        if name in selected:
            raise RuntimeError(f"Keep only one JetPack-compatible {name} wheel in {directory}")
        if name == "torch":
            with ZipFile(path) as wheel:
                if "torch/lib/libtorch_cuda.so" not in wheel.namelist():
                    raise RuntimeError(f"{path.name} has no torch CUDA library")
        selected[name] = path
    return selected


def inspect_host():
    result = system_details()
    try:
        import torch

        result["torch"] = {"version": torch.__version__, "file": torch.__file__,
                           "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    except (ImportError, OSError, RuntimeError) as error:
        result["torch_error"] = str(error)
    try:
        import torchvision

        result["torchvision"] = {"version": torchvision.__version__, "file": torchvision.__file__}
    except (ImportError, OSError, RuntimeError, AttributeError) as error:
        result["torchvision_error"] = str(error)
    result["gpu_wheels"] = sorted(path.name for path in (ROOT / "bootstrap/vendor/wheels/gpu").glob("*.whl"))
    print(json.dumps(result, indent=2))


# Donor Python is executed explicitly once. Collect only the named packages and
# their metadata. Files are copied so subsequent runs keep no donor path.
DONOR_INFO = """
import importlib.metadata as metadata
import importlib.util as util
import json
from pathlib import Path
import sys
import sysconfig

locations = {}
for name in sys.argv[1:]:
    spec = util.find_spec(name)
    if spec is None or not spec.origin or not spec.submodule_search_locations:
        continue
    package = Path(spec.origin).resolve().parent
    locations[name] = [str(package)]
    for suffix in (".libs", "_libs"):
        sibling = package.with_name(package.name + suffix)
        if sibling.is_dir():
            locations[name].append(str(sibling))
    if name in ("torch", "torchvision"):
        dist = metadata.distribution(name)
        for item in dist.files or ():
            if len(item.parts) == 2 and item.name in ("METADATA", "PKG-INFO"):
                parent = Path(dist.locate_file(item)).resolve().parent
                if parent.name.endswith((".dist-info", ".egg-info")):
                    locations[name].append(str(parent))
print(json.dumps({"abi": sysconfig.get_config_var("SOABI"), "locations": locations}))
"""


def copy_gpu_packages(donor, selected_wheels):
    requested = [
        name for name in ("torch", "torchvision", "functorch", "torchgen")
        if (name if name == "torchvision" else "torch") not in selected_wheels
    ]
    if not requested:
        return
    result = subprocess.run([donor, "-s", "-B", "-c", DONOR_INFO, *requested],
                            check=True, capture_output=True, text=True)
    info = json.loads(result.stdout)
    if info["abi"] != sysconfig.get_config_var("SOABI"):
        raise RuntimeError("The donor environment and this Jetson Python have different ABI tags")
    locations = info["locations"]
    missing = [name for name in TORCH_PACKAGES if name in requested and name not in locations]
    if missing:
        raise RuntimeError(f"GPU packages missing from donor: {', '.join(missing)}")
    destination = Path(site.getsitepackages()[0])
    for sources in locations.values():
        for value in sources:
            source = Path(value)
            shutil.copytree(source, destination / source.name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            print(f"Copied GPU package directory {source}", flush=True)


def pip_install(wheels, *, prefer_local=False):
    if not wheels:
        return
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                    "--only-binary=:all:", *(["--ignore-installed"] if prefer_local else []), *map(str, wheels)], check=True)


def install(donor):
    require_platform()
    if Path(sys.prefix).resolve() != (ROOT / ".runtime" / "vision").resolve():
        raise RuntimeError("GPU dependencies can only be installed in this project's vision environment")
    vendor = ROOT / "bootstrap" / "vendor" / "wheels"
    selected = gpu_wheels(vendor / "gpu")
    base = [path for path in sorted((vendor / "vision").glob("*.whl")) if wheel_package(path) not in PLATFORM_WHEELS]
    pip_install(base)
    # Retain the Jetson system OpenCV when usable. The bundled wheel executes
    # capture through gst-launch on Jetson when its OpenCV lacks GStreamer.
    if subprocess.run([sys.executable, "-s", "-B", "-c", "import cv2; print(cv2.__file__)"]).returncode:
        pip_install([path for path in sorted((vendor / "vision").glob("*.whl")) if wheel_package(path) == "opencv-python"])
    if donor is not None:
        if not donor.is_absolute() or not donor.is_file():
            raise RuntimeError("Provide the donor's absolute bin/python path")
        copy_gpu_packages(str(donor), selected)
    if selected:
        for name, path in selected.items():
            print(f"{name}: {path.name} sha256={sha256(path)}", flush=True)
        pip_install(list(selected.values()), prefer_local=True)


def verify_cuda():
    import torch

    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable in Torch {torch.__version__} at {torch.__file__}")
    import torchvision

    device = torch.device("cuda:0")
    data = torch.ones(2, device=device)
    if (data + 1).sum().item() != 4:
        raise RuntimeError("CUDA tensor operation produced an unexpected result")
    boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]], device=device)
    selected = torchvision.ops.nms(boxes, torch.tensor([1., 0.9], device=device), 0.5)
    if selected.device != device or selected.tolist() != [0]:
        raise RuntimeError("TorchVision CUDA NMS did not return the expected CUDA result")
    return torch, torchvision


def verify():
    runtime = ROOT / ".runtime" / "vision"
    if Path(sys.prefix).resolve() != runtime.resolve():
        raise RuntimeError("Verify using this project's vision Python")
    marker = runtime / "gpu-verified.json"
    device_file = runtime / "device"
    device_file.unlink(missing_ok=True)
    marker.unlink(missing_ok=True)
    require_platform()
    torch, torchvision = verify_cuda()
    import cv2
    import ultralytics

    sys.path.insert(0, str(VISION))
    from vision_common import load_config, load_model

    config = load_config(VISION / "advanced_new.yaml", VISION)
    image = cv2.imread(str(ROOT / "app" / "examples" / "camera_cube.png"))
    if image is None:
        raise RuntimeError("Packaged camera_cube.png is unreadable")
    model = load_model(MODEL, config)
    results = model.predict(source=image, imgsz=config.data["training"]["imgsz"],
                            device="0", verbose=False)
    torch.cuda.synchronize(0)
    if len(results) != 1 or model.predictor.device != torch.device("cuda:0"):
        raise RuntimeError("The bundled YOLO model did not run on cuda:0")
    report = {
        **system_details(),
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "device": "0",
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_tensor": True,
        "cuda_nms": True,
        "yolo_cuda_inference": True,
        "torch": {"version": torch.__version__, "file": torch.__file__, "cuda": torch.version.cuda},
        "torchvision": {"version": torchvision.__version__, "file": torchvision.__file__},
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
        "opencv_file": cv2.__file__,
        "gstreamer": next((line.strip() for line in cv2.getBuildInformation().splitlines()
                           if "GStreamer:" in line), None),
        "model_sha256": sha256(MODEL),
        "vision_config_sha256": sha256(VISION / "advanced_new.yaml"),
    }
    payload = json.dumps(report, indent=2) + "\n"
    atomic_write(marker, payload)
    atomic_write(device_file, "0\n")
    print(payload, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "platform", "install", "verify"))
    parser.add_argument("--import-from", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            inspect_host()
        elif args.command == "platform":
            require_platform()
        elif args.command == "install":
            install(args.import_from)
        else:
            verify()
    except (ImportError, OSError, RuntimeError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        print(f"GPU {args.command} failed: {error}", file=sys.stderr)
        print("Check JetPack, Python ABI and matching CUDA torch/torchvision in bootstrap/README.md.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
