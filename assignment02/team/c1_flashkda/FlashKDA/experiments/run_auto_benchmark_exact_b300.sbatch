#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --job-name=kda-auto-bench
#SBATCH --output=experiments/auto_benchmark_exact_b300.log

set -euo pipefail
ROOT="${FLASHKDA_ROOT:-$HOME/flashkda-repro-1ce47ea}"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$(dirname "$PYTHON"):$PATH"
MANAGED_PYTHON="$(uv python find --managed-python 3.12)"
PYTHON_HEADERS="$(dirname "$MANAGED_PYTHON")/../include/python3.12"
export CPATH="$PYTHON_HEADERS:$CUDA_HOME/include${CPATH:+:$CPATH}"
export MPLBACKEND=Agg
export PYTHONPATH="$ROOT/experiments/build_auto/lib:$ROOT"
cd "$ROOT"

(
  while true; do
    date --iso-8601=seconds
    nvidia-smi --query-gpu=clocks.current.sm,utilization.gpu,pstate --format=csv,noheader
    sleep 1
  done
) > experiments/auto_benchmark_exact_clock_samples.txt &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true' EXIT

"$PYTHON" benchmarks/generate_benchmark_md.py \
  -o BENCHMARK_GB200.md \
  --device-label "Blackwell / GB200"
