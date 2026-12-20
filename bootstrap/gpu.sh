#!/usr/bin/env bash
# Prepare or check the Jetson vision environment without sourcing a course venv.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
runtime="$root/.runtime"
vision="$runtime/vision"
probe="$root/bootstrap/gpu_runtime.py"
runs="$root/logs/gpu"
operation="${1:-}"
[[ $# -eq 0 ]] || shift

case "$operation" in
    inspect|verify) [[ $# -eq 0 ]] || { echo "Unexpected $operation argument" >&2; exit 2; } ;;
    setup)
        [[ $# -eq 0 || ( $# -eq 2 && "$1" == --import-from && "$2" == /* ) ]] ||
            { echo "setup accepts --import-from /absolute/path/to/bin/python" >&2; exit 2; }
        ;;
    *) echo "Usage: bash bootstrap/gpu.sh {inspect|setup [--import-from /absolute/path/to/bin/python]|verify}" >&2; exit 2 ;;
esac

unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
export YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$runtime/ultralytics"
mkdir -p "$runtime" "$runs"
log="$(mktemp "$runs/$operation.XXXXXXXX.log")"
echo "GPU $operation log: $log"

run() {
    local py="$vision/bin/python"
    if [[ "$operation" == inspect ]]; then
        [[ -x "$py" ]] || py=/usr/bin/python3
        "$py" -s -B "$probe" inspect
        return
    fi

    # Serialize environment changes and the verification marker update.
    exec 9>"$runtime/.vision-setup.lock"
    flock -n 9 || { echo "A GPU setup or verification is already running" >&2; return 1; }
    if [[ "$operation" == setup ]]; then
        /usr/bin/python3 -s -B "$probe" platform || return
        if [[ $# -eq 0 && -x "$py" && -s "$vision/gpu-verified.json" ]] &&
            ! compgen -G "$root/bootstrap/vendor/wheels/gpu/*.whl" >/dev/null &&
            "$py" -s -B "$probe" verify; then
            return
        fi
        if [[ -e "$vision" ]]; then
            local backup
            backup="$vision.previous.$(date +%Y%m%dT%H%M%S).$$"
            mv -T -- "$vision" "$backup" || return
            echo "Previous vision environment kept at $backup"
        fi
        /usr/bin/python3 -m venv --system-site-packages "$vision" || return
        "$py" -s -B "$probe" install "$@" || return
    fi

    if [[ ! -x "$py" ]]; then
        echo "Vision environment missing. Run bash jetson.sh setup vision." >&2
        return 1
    fi
    "$py" -s -B "$probe" verify
}

run "$@" 2>&1 | tee -a "$log"
