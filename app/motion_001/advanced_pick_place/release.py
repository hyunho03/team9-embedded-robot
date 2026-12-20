"""Freeze and verify the runnable policy, evaluator, settings and model assets."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys


PACKAGE = "advanced_pick_place"


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def dependencies():
    return {
        name: importlib.metadata.version(name)
        for name in ("numpy", "mujoco", "gymnasium")
    }


def freeze(policy, output, run_id, selection, action, observation):
    selection_data = json.loads(selection.read_text(encoding="utf-8-sig"))
    source = Path(__file__).resolve().parent
    policy_hash = sha256(policy)
    versions = dependencies()
    output.mkdir(parents=True, exist_ok=False)
    package = output / PACKAGE
    package.mkdir()
    for script in source.glob("*.py"):
        shutil.copy2(script, package / script.name)
    for directory in ("models", "configs", "contracts"):
        if (source / directory).is_dir():
            shutil.copytree(source / directory, package / directory)
    shutil.copy2(policy, output / "policy.npz")
    write_json(output / "selection.json", {
        **selection_data, "run_id": run_id, "policy_sha256": policy_hash,
    })
    files = {
        path.relative_to(output).as_posix(): sha256(path)
        for path in sorted(output.rglob("*")) if path.is_file()
    }
    write_json(output / "manifest.json", {
        "schema": 1, "release_id": output.name, "run_id": run_id,
        "policy_file": "policy.npz", "policy_sha256": policy_hash,
        "action": action, "observation": observation,
        "runtime": versions, "files": files,
    })
    verify(output)


def verify(release):
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 1 or manifest["runtime"] != dependencies():
        raise ValueError("Release schema or dependency version mismatch")
    files = manifest["files"]
    expected = {
        path.relative_to(release).as_posix() for path in release.rglob("*")
        if path.is_file() and path.name != "manifest.json" and "__pycache__" not in path.parts
    }
    if set(files) != expected:
        raise ValueError("Release file inventory mismatch")
    for relative, checksum in files.items():
        if sha256(release / relative) != checksum:
            raise ValueError(f"Release checksum mismatch: {relative}")
    if files[manifest["policy_file"]] != manifest["policy_sha256"]:
        raise ValueError("Policy checksum mismatch")
    return manifest


def enter_release(release, module):
    """Run the frozen entry point in a fresh isolated interpreter."""
    release = release.resolve()
    manifest = verify(release)
    if Path(__file__).resolve().parent != release / PACKAGE:
        bootstrap = "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module(sys.argv.pop(1),run_name='__main__')"
        args = [sys.executable, "-I", "-B", "-c", bootstrap, str(release),
                f"{PACKAGE}.{module}", *sys.argv[1:]]
        raise SystemExit(subprocess.call(args))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    frozen = commands.add_parser("freeze")
    frozen.add_argument("--policy", required=True, type=Path)
    frozen.add_argument("--output", required=True, type=Path)
    frozen.add_argument("--run-id", required=True)
    frozen.add_argument("--selection", required=True, type=Path)
    frozen.add_argument("--action", default="Learned continuous arm and gripper commands")
    frozen.add_argument("--observation", default="Exact simulator state")
    checked = commands.add_parser("verify")
    checked.add_argument("--release", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.policy, args.output, args.run_id, args.selection, args.action, args.observation)
        print(verify(args.output)["policy_sha256"])
    else:
        print(verify(args.release)["policy_sha256"])


if __name__ == "__main__":
    main()
