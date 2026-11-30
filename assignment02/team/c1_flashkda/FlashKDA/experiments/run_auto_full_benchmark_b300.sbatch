#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --job-name=kda-auto-full
#SBATCH --output=experiments/auto_full_benchmark_b300.log

set -euo pipefail
ROOT="${FLASHKDA_ROOT:-$HOME/flashkda-repro-1ce47ea}"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$(dirname "$PYTHON"):$PATH"
MANAGED_PYTHON="$(uv python find --managed-python 3.12)"
PYTHON_HEADERS="$(dirname "$MANAGED_PYTHON")/../include/python3.12"
export CPATH="$PYTHON_HEADERS:$CUDA_HOME/include${CPATH:+:$CPATH}"
export TORCH_EXTENSIONS_DIR="$ROOT/experiments/torch_extensions_auto"
export MPLBACKEND=Agg
mkdir -p "$TORCH_EXTENSIONS_DIR"
cd "$ROOT"

(
  while true; do
    date --iso-8601=seconds
    nvidia-smi --query-gpu=clocks.current.sm,utilization.gpu,pstate --format=csv,noheader
    sleep 1
  done
) > experiments/auto_full_clock_samples.txt &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true' EXIT

build_root="$ROOT/experiments/build_auto"
export PYTHONPATH="$build_root/lib:$ROOT"
"$PYTHON" -m pytest tests/test_fwd_full.py -q -x

"$PYTHON" benchmarks/generate_benchmark_md.py \
  -o experiments/BENCHMARK_GB200_AUTO.md \
  --device-label "Blackwell / GB200"
