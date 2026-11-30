#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=00:20:00
#SBATCH --job-name=kda-split4-ab
#SBATCH --output=experiments/split4_ab_b300.log

set -euo pipefail
ROOT="${FLASHKDA_ROOT:-$HOME/flashkda-repro-1ce47ea}"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
SPLIT_LIB="$ROOT/experiments/build_split4/lib"
cd "$ROOT"
export PATH="$(dirname "$PYTHON"):$PATH"

(
  while true; do
    date --iso-8601=seconds
    nvidia-smi --query-gpu=clocks.current.sm,utilization.gpu,pstate --format=csv,noheader
    sleep 1
  done
) > experiments/split4_ab_clock_samples.txt &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true' EXIT

echo "variant=baseline split=1"
PYTHONPATH="$ROOT" "$PYTHON" -u experiments/bench_underfill.py \
  --warmup 10 --iters 100 --repeats 5 \
  --value-split 1 \
  --output experiments/underfill_split1_b300.csv

echo "variant=prototype split=4"
PYTHONPATH="$SPLIT_LIB:$ROOT" "$PYTHON" -u experiments/bench_underfill.py \
  --warmup 10 --iters 100 --repeats 5 \
  --value-split 4 \
  --output experiments/underfill_split4_b300.csv
