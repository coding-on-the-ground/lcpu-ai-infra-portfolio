#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --job-name=kda-split4-smoke
#SBATCH --output=experiments/split4_smoke_b300.log

set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$(dirname "$PYTHON"):$PATH"
export FLASH_KDA_CUDA_ARCHS=103a
export K2_VALUE_SPLIT=4
export NVCC_THREADS=8
export MAX_JOBS=2
MANAGED_PYTHON="$(uv python find --managed-python 3.12)"
PYTHON_HEADERS="$(dirname "$MANAGED_PYTHON")/../include/python3.12"
export CPATH="$PYTHON_HEADERS:$CUDA_HOME/include${CPATH:+:$CPATH}"
BUILD_ROOT="$ROOT/experiments/build_split4"

"$PYTHON" setup.py build_ext \
  --build-lib "$BUILD_ROOT/lib" \
  --build-temp "$BUILD_ROOT/temp"

export PYTHONPATH="$BUILD_ROOT/lib:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
"$PYTHON" - <<'PY'
import torch
import flash_kda

torch.manual_seed(20260910)
for T, H in [(16, 1), (17, 2), (64, 4)]:
    shape = (1, T, H, 128)
    q = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q); v = torch.randn_like(q); g = torch.randn_like(q)
    beta = torch.randn((1, T, H), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)
    state = torch.randn((1, H, 128, 128), device="cuda", dtype=torch.bfloat16)
    final = torch.empty_like(state)
    A_log = torch.rand(H, device="cuda")
    dt_bias = torch.rand((H, 128), device="cuda")
    flash_kda.fwd(q, k, v, g, beta, 128 ** -0.5, out,
                  A_log, dt_bias, -5.0, state, final)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    assert torch.isfinite(final.float()).all()
    print(f"smoke T={T} H={H} out_norm={out.float().norm().item():.6f} state_norm={final.float().norm().item():.6f}")
PY

"$PYTHON" -m pytest -q tests/test_fwd_full.py -x
