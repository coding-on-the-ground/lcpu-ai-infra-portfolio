#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --job-name=kda-split-sweep
#SBATCH --output=experiments/split2_8_sweep_b300.log

set -euo pipefail
ROOT="${FLASHKDA_ROOT:-$HOME/flashkda-repro-1ce47ea}"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$(dirname "$PYTHON"):$PATH"
export FLASH_KDA_CUDA_ARCHS=103a
export NVCC_THREADS=8
export MAX_JOBS=2
MANAGED_PYTHON="$(uv python find --managed-python 3.12)"
PYTHON_HEADERS="$(dirname "$MANAGED_PYTHON")/../include/python3.12"
export CPATH="$PYTHON_HEADERS:$CUDA_HOME/include${CPATH:+:$CPATH}"
cd "$ROOT"

(
  while true; do
    date --iso-8601=seconds
    nvidia-smi --query-gpu=clocks.current.sm,utilization.gpu,pstate --format=csv,noheader
    sleep 1
  done
) > experiments/split2_8_clock_samples.txt &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true' EXIT

for split in 2 8; do
  export K2_VALUE_SPLIT="$split"
  build_root="$ROOT/experiments/build_split${split}"
  "$PYTHON" setup.py build_ext \
    --build-lib "$build_root/lib" \
    --build-temp "$build_root/temp"

  echo "variant=prototype split=$split"
  PYTHONPATH="$build_root/lib:$ROOT" "$PYTHON" - <<'PY'
import torch
import flash_kda
torch.manual_seed(20260910)
for T, H in [(17, 2), (64, 4)]:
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
    assert torch.isfinite(out.float()).all() and torch.isfinite(final.float()).all()
    print(f"smoke T={T} H={H} out_norm={out.float().norm().item():.6f} state_norm={final.float().norm().item():.6f}")
PY
  PYTHONPATH="$build_root/lib:$ROOT" "$PYTHON" -u experiments/bench_underfill.py \
    --warmup 10 --iters 100 --repeats 5 --value-split "$split" \
    --output "experiments/underfill_split${split}_b300.csv"
done
