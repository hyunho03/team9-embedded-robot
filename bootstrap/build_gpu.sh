#!/usr/bin/env bash
# Build the CUDA torchvision wheel locally on the target Jetson. No global installs.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
[[ $# == 0 ]] || { echo 'Usage: bash jetson.sh build-gpu' >&2; exit 2; }
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
mkdir -p logs/gpu .runtime
log="$(mktemp "$root/logs/gpu/build.XXXXXXXX.log")"
echo "Build log: $log"
exec > >(tee -a "$log") 2>&1
exec 9>".runtime/.vision-setup.lock"
flock -n 9 || { echo "Another GPU operation is running."; exit 1; }
/usr/bin/python3 -B bootstrap/gpu_runtime.py platform
[[ -x "$CUDA_HOME/bin/nvcc" ]] || { echo 'JetPack CUDA toolkit missing. Use a verified GPU donor or install the matching JetPack developer components.'; exit 1; }
command -v g++ >/dev/null
[[ -e /usr/include/python3.10/Python.h ]] || { echo 'Missing Jetson python3.10-dev'; exit 1; }
vendor="$root/bootstrap/vendor"
wheels="$vendor/wheels"
torch="$vendor/torch-2.4.0a0+07cecf4168.nv24.05.14710581-cp310-cp310-linux_aarch64.whl"
src="$vendor/torchvision-0.19.0.tar.gz"
echo "4c499d0a412b5a21d55ac3c0a37e80ecd7e1f002f2a7b6b3b38a2de2544acbb6  $src" | sha256sum -c -
work="$(mktemp -d "$root/.runtime/gpu-build.XXXXXXXX")"
echo "Build folder: $work"
/usr/bin/python3 -m venv --system-site-packages "$work/env"
py="$work/env/bin/python"
export PATH="$work/env/bin:$CUDA_HOME/bin:$PATH"
"$py" -m pip install --no-index --no-deps "$wheels"/build/*.whl \
    "$wheels"/vision/{numpy,pillow,packaging,typing_extensions,filelock,sympy,mpmath,networkx,jinja2,markupsafe,fsspec}-*.whl
check_torch='import torch; print(torch.__version__, torch.version.cuda); assert torch.__version__.startswith("2.4.") and torch.cuda.is_available(); print(torch.ones(1,device="cuda:0"))'
mkdir "$work/candidate"
if ! "$py" -B -c "$check_torch"; then
    if ! grep -Eq '^# R36 .*REVISION: 3([.,]|$)' /etc/nv_tegra_release || ! nvcc --version | grep -q 'release 12\.2,'; then
        echo 'Bundled NVIDIA Torch fallback targets L4T R36.3 and CUDA 12.2 only. Use a verified matching donor instead.'
        exit 1
    fi
    echo "3085ec8455b479bcb7b104adba90d9b57e51d8d464735f2b1b56cf4e5ded849f  $torch" | sha256sum -c -
    "$py" -m pip install --no-index --no-deps --ignore-installed "$torch"
    "$py" -B -c "$check_torch"
    ln "$torch" "$work/candidate/" || cp -- "$torch" "$work/candidate/"
fi
tar -xzf "$src" -C "$work"
export FORCE_CUDA=1 MAX_JOBS="${MAX_JOBS:-1}" BUILD_VERSION=0.19.0
export TORCHVISION_USE_FFMPEG=0 TORCHVISION_USE_VIDEO_CODEC=0
"$py" -m pip wheel --no-build-isolation --no-deps --no-index --wheel-dir "$work/candidate" "$work/vision-0.19.0"
"$py" -m pip install --no-index --ignore-installed --no-deps "$work"/candidate/torchvision-*.whl
"$py" -B -c 'import sys;sys.path.insert(0,"bootstrap");from gpu_runtime import verify_cuda;verify_cuda()'
if [[ -e "$wheels/gpu" ]]; then mv -T "$wheels/gpu" "$work/previous-wheels"; fi
mv -T "$work/candidate" "$wheels/gpu"
sha256sum "$wheels"/gpu/*.whl
echo 'CUDA NMS passed. Run bash jetson.sh setup vision, then bash jetson.sh verify.'
