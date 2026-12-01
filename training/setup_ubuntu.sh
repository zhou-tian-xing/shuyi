#!/usr/bin/env bash
# Prepare an Ubuntu 22.04/24.04 host with CUDA 12.4 for Shuyi training.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "== host =="
uname -a
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
else
    echo "WARNING: nvidia-smi not found; training needs an NVIDIA GPU" >&2
fi
if command -v nvcc >/dev/null 2>&1; then
    nvcc --version
else
    echo "WARNING: nvcc not found; PyTorch wheel still works, but install CUDA 12.4 toolkit for a standard setup" >&2
fi

for tool in python3 cmake ninja g++; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "missing required tool: $tool" >&2
        echo "on Ubuntu: sudo apt-get install -y python3 python3-venv cmake ninja-build g++ curl" >&2
        exit 1
    fi
done

if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
# PyTorch, two paths.  The official index is the normal one:
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
# but it is not usable from mainland China (measured 17.6 KB/s on the 3080 box,
# i.e. a couple of hours for the wheels), so a mirror wheel can be given instead:
#   TORCH_WHEEL_URL=<link to torch-<version>+cu124-cp3xx-cp3xx-linux_x86_64.whl>
# and it is fetched with parallel range requests (training/fetch_wheel.py) and
# installed with --no-deps.  --no-deps matters: the +cu124 wheel declares the
# nvidia-* packages as dependencies, and pip then pulls another ~1.7 GB that the
# host usually already has as a CUDA toolkit -- except for three libraries, which
# SHARED_LIB_SPECS installs below.
TORCH_VERSION="${TORCH_VERSION:-2.4.1}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
PIP_INDEX_URL_EXTRA="${PIP_INDEX_URL_EXTRA:-}"
# libcudnn.so.9 and libnccl.so.2 are linked by libtorch_cuda.so and are *not* part
# of the CUDA toolkit; libcupti.so.12 ships in the toolkit but only under
# extras/CUPTI/lib64, which the loader does not search.  Without all three,
# `import torch` fails with "cannot open shared object file" even though
# torch.cuda would have been fine.  Verify at the end of this script.
SHARED_LIB_SPECS="${SHARED_LIB_SPECS:-nvidia-cudnn-cu12==9.1.0.70 nvidia-nccl-cu12==2.20.5 nvidia-cuda-cupti-cu12==12.4.99}"
if [ -n "${TORCH_WHEEL_URL:-}" ]; then
    wheel="/tmp/$(basename "${TORCH_WHEEL_URL%%#*}")"
    python training/fetch_wheel.py "$TORCH_WHEEL_URL" "$wheel" "${TORCH_WHEEL_PARTS:-4}"
    python -m pip install --no-deps "$wheel"
else
    python -m pip install --index-url "$TORCH_INDEX_URL" "torch==$TORCH_VERSION"
fi
if [ -n "$PIP_INDEX_URL_EXTRA" ]; then
    python -m pip install --no-deps --index-url "$PIP_INDEX_URL_EXTRA" $SHARED_LIB_SPECS
else
    python -m pip install --no-deps $SHARED_LIB_SPECS
fi
python -m pip install "numpy>=1.26,<2" "tensorboard>=2.16"

python - <<'PY'
import sys
import torch
print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("ERROR: torch cannot see CUDA; check the NVIDIA driver / cu124 wheel", file=sys.stderr)
    sys.exit(1)
print("cuda runtime", torch.version.cuda)
print("device", torch.cuda.get_device_name(0))
print("capability", torch.cuda.get_device_capability(0))
# Importing torch only proves the loader found its libraries; a convolution proves
# cuDNN is really there, which is the failure this host hit (import ok, first
# conv raised).  Cheap enough to always run.
import torch.nn as nn
layer = nn.Conv2d(16, 16, 3, padding=1).cuda()
out = layer(torch.randn(8, 16, 9, 9, device="cuda"))
print("cudnn", torch.backends.cudnn.version(), "conv", tuple(out.shape))
PY

# The training server is a developer machine: it needs tools/ (self-play,
# tournaments, probes) as well as the two products, so tools are switched on
# here.  A release build leaves SHUYI_BUILD_TOOLS off and ships nothing from it.
# CUDA is not optional here: a self-play binary without it runs the network on
# the CPU, which turns a 3-hour run into a week-long one.  SHUYI_CUDA defaults
# to OFF in CMakeLists.txt, so it has to be asked for -- and if nvcc is missing
# the right answer is to stop, not to build the slow thing quietly.
if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc not found: install CUDA 12.4 or put it on PATH" >&2
    echo "(this host has one at /usr/local/cuda-12.4/bin/nvcc)" >&2
    exit 1
fi
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSHUYI_BUILD_TOOLS=ON -DSHUYI_CUDA=ON
cmake --build build -j "$(nproc)"
if [ ! -x build/shuyi_selfplay_gpu ]; then
    echo "build finished without shuyi_selfplay_gpu: SHUYI_CUDA did not take" >&2
    exit 1
fi

ctest --test-dir build --output-on-failure

echo
echo "== ready =="
echo "activate: source $ROOT/.venv/bin/activate"
echo "quick check: ./build/shuyi_selfplay_gpu --help"
echo "one generation run: bash training/run_generation.sh"
