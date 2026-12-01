#!/usr/bin/env bash
# Prepare a fresh GPU box for the vendored-KataGo trainer.
#
#   bash training/katago/bootstrap_server.sh [--no-cuda]
#
# Assumes the repository is already on the box (training/ssh.py put) and that the
# box has a working NVIDIA driver.  Idempotent: safe to re-run.
set -euo pipefail

CUDA=1
for arg in "$@"; do
  case "$arg" in
    --no-cuda) CUDA=0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

PY=${PYTHON:-python3}
echo "== python: $($PY -V)"

if [ "$CUDA" = "1" ]; then
  echo "== nvidia-smi"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  INDEX=${TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu124}
  echo "== torch from $INDEX"
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q torch --index-url "$INDEX"
  "$PY" -m pip install -q numpy psutil onnx
  "$PY" -m pip install -q onnxruntime-gpu
else
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  "$PY" -m pip install -q numpy psutil onnx onnxruntime
fi

echo "== verifying"
"$PY" - <<'EOF'
import torch, numpy, psutil, onnx
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("numpy", numpy.__version__, "psutil", psutil.__version__, "onnx", onnx.__version__)
try:
    import onnxruntime as ort
    print("onnxruntime", ort.__version__, ort.get_available_providers())
except Exception as exc:  # noqa: BLE001
    print("onnxruntime missing:", exc)
EOF

echo
echo "== smoke test (exports a b4c32-9num model and compares ONNX against torch)"
PYTHONPATH=training/katago "$PY" -m numerith.export_onnx \
    --model-kind b4c32-9num --out /tmp/katago_smoke.onnx --check

echo
echo "ready. next:"
echo "  PYTHONPATH=training/katago $PY -m numerith.run_loop \\"
echo "      --shards <shard>.dat --workdir <workdir> --batch-size 256 \\"
echo "      --samples-per-epoch <rows> --epochs 4"
