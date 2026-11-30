#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --job-name=kda-split-dense
#SBATCH --output=experiments/split_dense_scan_b300.log

set -euo pipefail
ROOT="${FLASHKDA_ROOT:-$HOME/flashkda-repro-1ce47ea}"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$(dirname "$PYTHON"):$PATH"
cd "$ROOT"

(
  while true; do
    date --iso-8601=seconds
    nvidia-smi --query-gpu=clocks.current.sm,utilization.gpu,pstate --format=csv,noheader
    sleep 1
  done
) > experiments/split_dense_clock_samples.txt &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true' EXIT

for split in 1 2 4 8; do
  build_root="$ROOT/experiments/build_split${split}"
  PYTHONPATH="$build_root/lib:$ROOT" "$PYTHON" -u experiments/bench_underfill.py \
    --warmup 10 --iters 100 --repeats 5 --value-split "$split" \
    --lengths 1024 8192 \
    --heads 1 2 4 8 12 16 24 32 40 48 56 64 72 80 88 96 112 128 144 148 160 176 192 224 256 \
    --sequences 1 \
    --output "experiments/underfill_dense_split${split}_b300.csv"
done
