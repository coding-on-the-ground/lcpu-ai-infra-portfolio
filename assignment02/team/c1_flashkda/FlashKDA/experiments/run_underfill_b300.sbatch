#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=00:20:00
#SBATCH --job-name=kda-underfill
#SBATCH --output=underfill_b300.log

set -euo pipefail
ROOT="${FLASHKDA_ROOT:-$HOME/flashkda-repro-1ce47ea}"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
export PATH="$(dirname "$PYTHON"):$PATH"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
(
  while true; do
    date --iso-8601=seconds
    nvidia-smi --query-gpu=clocks.current.sm,utilization.gpu,pstate \
      --format=csv,noheader
    sleep 1
  done
) > experiments/underfill_clock_samples.txt &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true' EXIT
"$PYTHON" -u experiments/bench_underfill.py \
  --warmup 10 --iters 100 --repeats 5 --output experiments/underfill_b300.csv
