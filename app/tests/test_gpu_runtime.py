"""Exercise GPU bootstrap selection and its failure gate without Jetson hardware."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile


PATH = Path(__file__).resolve().parents[2] / "bootstrap" / "gpu_runtime.py"
SPEC = importlib.util.spec_from_file_location("gpu_runtime", PATH)
gpu = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gpu)


class GpuRuntimeTests(unittest.TestCase):
    def test_torchvision_only_wheel_can_use_system_torch(self):
        with TemporaryDirectory() as tmp:
            vision = Path(tmp) / "torchvision-0.19.0-cp310-cp310-linux_aarch64.whl"
            vision.touch()
            self.assertEqual(gpu.gpu_wheels(Path(tmp)), {"torchvision": vision})

    def test_given_torch_wheel_needs_a_cuda_library(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            wheel = directory / "torch-2.4.1-cp310-cp310-linux_aarch64.whl"
            with ZipFile(wheel, "w") as archive:
                archive.writestr("torch/lib/libtorch_cpu.so", b"placeholder")
            with self.assertRaisesRegex(RuntimeError, "no torch CUDA library"):
                gpu.gpu_wheels(directory)
            with ZipFile(wheel, "a") as archive:
                archive.writestr("torch/lib/libtorch_cuda.so", b"placeholder")
            self.assertEqual(gpu.gpu_wheels(directory), {"torch": wheel})

    def test_offline_dependencies_never_install_bundled_cpu_torch(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            vision = directory / ".runtime" / "vision"
            vendor = directory / "bootstrap" / "vendor" / "wheels"
            dependencies = vendor / "vision"
            supplied = vendor / "gpu"
            dependencies.mkdir(parents=True)
            supplied.mkdir()
            ultralytics = dependencies / "ultralytics-8.3.253-py3-none-any.whl"
            for name in ("torch", "torchvision", "opencv_python"):
                (dependencies / f"{name}-0-py3-none-any.whl").touch()
            ultralytics.touch()
            vision_wheel = supplied / "torchvision-0.19.0-cp310-cp310-linux_aarch64.whl"
            vision_wheel.touch()

            with patch.object(gpu, "ROOT", directory), patch.object(gpu.sys, "prefix", str(vision)), \
                    patch.object(gpu, "require_platform"), patch.object(gpu, "pip_install") as install, \
                    patch.object(gpu.subprocess, "run") as run:
                run.return_value.returncode = 0
                gpu.install(None)

            self.assertEqual([args[0][0] for args in install.call_args_list], [[ultralytics], [vision_wheel]])

    def test_failed_cuda_recheck_removes_old_markers(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            vision = directory / ".runtime" / "vision"
            vision.mkdir(parents=True)
            marker = vision / "gpu-verified.json"
            device = vision / "device"
            marker.write_text("{}", encoding="utf-8")
            device.write_text("0\n", encoding="utf-8")
            with patch.object(gpu, "ROOT", directory), patch.object(gpu.sys, "prefix", str(vision)), \
                    patch.object(gpu, "require_platform"), \
                    patch.object(gpu, "verify_cuda", side_effect=RuntimeError("CUDA unavailable")):
                with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                    gpu.verify()
            self.assertFalse(marker.exists())
            self.assertFalse(device.exists())

    def test_donor_packages_are_copied_to_local_site_packages(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / "donor"
            destination = directory / "local"
            destination.mkdir()
            for name in ("torch", "torchvision"):
                (source / name).mkdir(parents=True)
                (source / name / "__init__.py").write_text("installed = True\n", encoding="utf-8")
            locations = {name: [str(source / name)] for name in ("torch", "torchvision")}
            response = {"abi": gpu.sysconfig.get_config_var("SOABI"), "locations": locations}
            with patch.object(gpu.site, "getsitepackages", return_value=[str(destination)]), \
                    patch.object(gpu.subprocess, "run") as run:
                run.return_value.stdout = json.dumps(response)
                gpu.copy_gpu_packages("/donor/bin/python", {})

            for name in locations:
                copied = destination / name
                self.assertFalse(copied.is_symlink())
                self.assertEqual((copied / "__init__.py").read_text(encoding="utf-8"), "installed = True\n")


if __name__ == "__main__":
    unittest.main()
