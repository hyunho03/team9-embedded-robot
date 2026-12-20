#!/usr/bin/env bash
set -e -o pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
app="$root/app"
runtime="$root/.runtime"
vendor="$root/bootstrap/vendor"
driver_config="$root/config/driver.joints.yaml"
platform_python=/usr/bin/python3
ros_archive="$vendor/ros2-humble-20260914-linux-jammy-arm64.tar.bz2"
ros_sha256=b2fa74ba3918db89e8762735cc0dd86198a04fbc2b3cdb87c29d2ddfcb68d2b8
export PYTHONNOUSERSITE=1 YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$runtime/ultralytics"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable

die() {
    echo "JetsonCube: $*" >&2
    exit 1
}

activate_ros() {
    local setup distro="${ROS_DISTRO:-humble}"
    if [[ -d "$vendor/ros" ]]; then
        setup="$vendor/ros/local_setup.bash"
    else
        setup="/opt/ros/$distro/setup.bash"
    fi
    [[ -r "$setup" ]] || die "ROS setup unavailable: $setup. See bootstrap/README.md."
    source "$setup"
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-9}"
    export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
}

require_python() {
    local role="$1"
    [[ -x "$runtime/$role/bin/python" ]] || die "Run bash jetson.sh setup $role first."
}

setup_policy() {
    local policy_base="${JETSON_POLICY_BASE_PYTHON:-$platform_python}"
    "$policy_base" -m venv "$runtime/policy"
    "$runtime/policy/bin/python" -m pip install --no-index --only-binary=:all: \
        --find-links "$vendor/wheels/policy" -r "$app/requirements-policy.txt"
    "$runtime/policy/bin/python" -m pip check
}

setup_driver() {
    if [[ ! -d "$vendor/ros" && -r "$ros_archive" ]]; then
        [[ "$(uname -m)" == aarch64 ]] || die "The bundled ROS archive requires ARM64."
        [[ -r /etc/os-release ]] || die "Cannot read the host release."
        local VERSION_CODENAME
        source /etc/os-release
        [[ "$VERSION_CODENAME" == jammy ]] || die "The bundled ROS archive requires Ubuntu 22.04 (Jammy)."
        echo "Verifying the ROS archive (this may take a moment)."
        echo "$ros_sha256  $ros_archive" | sha256sum -c --status - || die "ROS archive checksum mismatch."
        local staging
        staging="$(mktemp -d "$vendor/ros-import.XXXXXX")"
        tar -xjf "$ros_archive" --strip-components=1 -C "$staging" || die "ROS extraction failed. Incomplete copy: $staging"
        [[ -r "$staging/local_setup.bash" ]] || die "Extracted ROS has no local_setup.bash. See $staging."
        mv -T -- "$staging" "$vendor/ros"
    fi
    activate_ros
    "$platform_python" -m venv --system-site-packages "$runtime/driver"
    "$runtime/driver/bin/python" -m pip install --no-index --only-binary=:all: \
        --find-links "$vendor/wheels/driver" vassar-feetech-servo-sdk PyYAML
    "$runtime/driver/bin/python" -B "$root/bootstrap/check_ros.py"
}

setup_vision() {
    bash "$root/bootstrap/gpu.sh" setup "$@"
}

require_gpu() {
    require_python vision
    [[ -s "$runtime/vision/gpu-verified.json" && -f "$runtime/vision/device" &&
       "$(<"$runtime/vision/device")" == 0 ]] ||
        die "GPU verification missing or failed. Run bash jetson.sh verify-gpu."
    "$platform_python" -B "$root/bootstrap/check_gpu_receipt.py"
}

select_week6() {
    # A clean, separate installation only. Never replace a registered field route.
    require_python driver
    require_python policy
    [[ ! -e "$root/config-baseline" && ! -e "$root/config-week6" &&
       ! -e "$root/config/preparation.json" && ! -e "$root/config/camera.checked.json" ]] ||
        die "Use a new V2 installation for the week6 candidate. Existing captures and profiles stay intact."
    exec 8>"$runtime/profile.lock"
    flock -n 8 || die "Stop this installation's driver before selecting a profile."
    "$runtime/driver/bin/python" -B "$app/driver_profile.py" week6 --output "$root/config-week6"
    mv -T -- "$root/config" "$root/config-baseline"
    if ! mv -T -- "$root/config-week6" "$root/config"; then
        mv -T -- "$root/config-baseline" "$root/config"
        die "Could not switch to week6."
    fi
    echo "week6 candidate selected. Recheck camera and record a new start route."
}

usage() {
    cat <<'EOF'
Usage: bash jetson.sh COMMAND [ARGS]
  setup [policy|driver|vision|all]  Install local packages without network
  inspect-gpu | verify-gpu         Inspect Jetson or verify CUDA NMS and YOLO
  build-gpu                        Build local TorchVision on Jetson if needed
  camera-benchmark | camera-check | camera-debug
  profile status|feedback          Confirm running driver settings and measure feedback
  select-week6                     Create candidate in a fresh second installation
  capture-start | make-route       Record stationary pose / validate and register route
  import-ros INSTALL_DIR           Copy an existing ROS base install into the folder
  verify                           Compare policy replay and inspect dependency imports
  driver [--diagnostics-jsonl FILE] Start arm_io with optional new trace file
  trial direct-check|direct-hover [--elbow-correction]  Half speed, hover only
  session [direct-check|direct-hover] [--mode dev|demo] [--elbow-correction] [--fix6|--fix7]
                                      Fixed cube. Default dev, no motor output.
  sample | preview | prepare       Launch the policy runner
  drive                            Run the pick-and-place policy
  trial prepare|approach|lift|full [--speed half|normal] [--evaluation]
  record                           Capture joint feedback and commands
  ros                              Run ros2 in this distribution's ROS environment
  policy SCRIPT [ARGS]             Run an app script using the local policy Python
  vision SCRIPT [ARGS]             Run an app/vision script using local vision Python
  driver-python SCRIPT [ARGS]      Run an app script with local ROS and policy runtime
EOF
}

command="${1:-help}"
[[ $# -eq 0 ]] || shift
case "$command" in
    setup)
        case "${1:-all}" in
            policy) setup_policy ;;
            driver) setup_driver ;;
            vision) shift; setup_vision "$@" ;;
            all) setup_policy; setup_driver; setup_vision ;;
            *) die "Unknown runtime role $1" ;;
        esac
        ;;
    help|-h|--help) usage ;;
    inspect-gpu|verify-gpu) exec bash "$root/bootstrap/gpu.sh" "${command%-gpu}" "$@" ;;
    build-gpu) exec bash "$root/bootstrap/build_gpu.sh" "$@" ;;
    camera-benchmark|camera-check|camera-debug)
        if [[ "$command" != camera-check && " $* " == *" --device cpu "* ]]; then
            require_python vision
        else
            require_gpu
        fi
        exec "$runtime/vision/bin/python" -B "$app/vision/camera_tools.py" "${command#camera-}" "$@"
        ;;
    select-week6) [[ $# == 0 ]] || die "select-week6 takes no arguments"; select_week6 ;;
    profile)
        require_python driver
        activate_ros
        exec "$runtime/driver/bin/python" -B "$app/driver_profile.py" "$@"
        ;;
    capture-start|make-route)
        exec bash "$root/bootstrap/route.sh" "$command" "$@"
        ;;
    import-ros)
        [[ $# -eq 1 && -r "$1/local_setup.bash" ]] || die "Pass the ROS base install directory containing local_setup.bash."
        [[ ! -e "$vendor/ros" ]] || die "A local ROS prefix already exists. Move it aside before replacing it."
        staging="$(mktemp -d "$vendor/ros-import.XXXXXX")"
        cp -RL -- "$1/." "$staging/" || die "ROS copy failed. Incomplete copy: $staging"
        mv -T -- "$staging" "$vendor/ros"
        echo "Copied ROS prefix. Run bash jetson.sh setup driver to confirm relocatable imports."
        ;;
    verify)
        require_python policy
        require_python vision
        require_python driver
        activate_ros
        bash "$root/bootstrap/gpu.sh" verify
        "$runtime/policy/bin/python" -B "$app/reference_check.py"
        "$runtime/vision/bin/python" -B "$app/vision/check_images.py" --device "$(<"$runtime/vision/device")"
        "$runtime/vision/bin/python" -c 'import cv2, numpy, torch, torchvision, ultralytics, yaml; print("OpenCV", cv2.__version__); print(next((s.strip() for s in cv2.getBuildInformation().splitlines() if "GStreamer" in s), "GStreamer unavailable")); print("Torch", torch.__version__, "CUDA", torch.cuda.is_available()); print("Ultralytics", ultralytics.__version__)'
        "$runtime/driver/bin/python" -B "$root/bootstrap/check_ros.py"
        ;;
    driver)
        require_python driver
        exec 7<"$HOME/JetsonCubeFix5/JetsonCube_V2/.runtime/profile.lock"
        flock -n 7 || die "Stop the fix5 driver first."
        exec 6<"$HOME/JetsonCubeFix6/JetsonCube_V2/.runtime/profile.lock"
        flock -n 6 || die "Stop the fix6 driver first."
        activate_ros
        exec 8>"$runtime/profile.lock"
        flock -n 8 || die "A driver or profile operation is already running here."
        mkdir -p "$root/logs/driver"
        logfile="$(mktemp "$root/logs/driver/driver.XXXXXXXX.log")"
        echo "Driver log: $logfile"
        exec > >(tee -a "$logfile" 8>&-) 2>&1
        cd "$root/bootstrap"
        exec "$runtime/driver/bin/python" -B -m arm_driver.arm_io --config "$driver_config" "$@"
        ;;
    sample)
        require_python policy
        exec "$runtime/policy/bin/python" -B "$app/run_jetson.py" sample "$@"
        ;;
    trial)
        exec "$platform_python" -B "$app/field_trial.py" "$@"
        ;;
    session)
        require_python policy
        require_python vision
        require_python driver
        activate_ros
        export POLICY_PYTHON="$runtime/policy/bin/python"
        export VISION_PYTHON="$runtime/vision/bin/python"
        export JETSON_CUBE_DRIVER_CONFIG="$driver_config"
        exec "$runtime/driver/bin/python" -B "$app/direct_session.py" "$@"
        ;;
    preview|prepare|drive)
        require_python policy
        require_gpu
        require_python driver
        activate_ros
        export POLICY_PYTHON="$runtime/policy/bin/python"
        export VISION_PYTHON="$runtime/vision/bin/python"
        export JETSON_CUBE_DRIVER_CONFIG="$driver_config"
        if [[ "$command" != prepare ]]; then
            set -- "$@" --device 0
        fi
        exec "$runtime/driver/bin/python" -B "$app/run_jetson.py" "$command" "$@"
        ;;
    record)
        require_python driver
        activate_ros
        exec "$runtime/driver/bin/python" -B "$app/record_field.py" \
            --driver-config "$driver_config" --trial-log-dir "$app/runs" "$@"
        ;;
    ros)
        activate_ros
        exec ros2 "$@"
        ;;
    policy|vision|driver-python)
        script="${1:-}"
        [[ "$script" =~ ^[a-zA-Z0-9_]+\.py$ ]] || die "Pass a Python script filename."
        shift
        case "$command" in
            policy)
                require_python policy
                exec "$runtime/policy/bin/python" -B "$app/$script" "$@"
                ;;
            vision)
                require_python vision
                exec "$runtime/vision/bin/python" -B "$app/vision/$script" "$@"
                ;;
            driver-python)
                require_python driver
                activate_ros
                export POLICY_PYTHON="$runtime/policy/bin/python"
                exec "$runtime/driver/bin/python" -B "$app/$script" "$@"
                ;;
        esac
        ;;
    *) usage >&2; exit 2 ;;
esac
