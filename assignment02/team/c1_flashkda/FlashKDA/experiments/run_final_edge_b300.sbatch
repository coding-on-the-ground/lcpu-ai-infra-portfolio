#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --job-name=kda-edge-real
#SBATCH --output=experiments/edge_split2_8_real.log

set -euo pipefail

ROOT="${FLASHKDA_ROOT:-$HOME/flashkda-repro-1ce47ea}"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"

for split in 2 8; do
  build_root="$ROOT/experiments/build_split${split}"
  PYTHONPATH="$build_root/lib" "$PYTHON" -c \
    'import flash_kda; print("module", flash_kda.__file__)'
  PYTHONPATH="$build_root/lib" "$PYTHON" experiments/bench_stage_variant.py \
    --variant "split${split}_real" \
    --output "experiments/edge_split${split}_real.csv" \
    --heads 32 33 34 35 36 37 38 39 40 \
    --warmup 30 --iters 200 --repeats 5
done

nvidia-smi --query-gpu=name,clocks.current.sm,pstate --format=csv,noheader
