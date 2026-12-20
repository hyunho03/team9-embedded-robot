"""Prepend only the OpenCV module from the system Python to the vision venv."""

from pathlib import Path
import site
import sys


def main() -> None:
    if sys.argv[1] == "--detect":
        import cv2

        build_info = cv2.getBuildInformation().splitlines()
        if not any("GStreamer:" in line and "YES" in line for line in build_info):
            raise SystemExit("System OpenCV lacks GStreamer.")
        module = Path(cv2.__file__).resolve()
        print(module.parent if module.name == "__init__.py" else module)
        return

    source = Path(sys.argv[1]).resolve(strict=True)
    local = Path(sys.prefix) / "platform-opencv"
    local.mkdir(exist_ok=True)
    link = local / source.name
    if not link.is_symlink():
        link.symlink_to(source, target_is_directory=source.is_dir())
    elif link.resolve() != source:
        raise ValueError(f"OpenCV link already points to {link.resolve()}. Recreate the vision environment.")
    pth = Path(site.getsitepackages()[0]) / "jetson_platform_opencv.pth"
    pth.write_text(f"import sys; sys.path.insert(0, {str(local)!r})\n", encoding="utf-8")


if __name__ == "__main__":
    main()
