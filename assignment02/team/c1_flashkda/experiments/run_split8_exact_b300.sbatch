#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --job-name=kda-split8-exact
#SBATCH --output=experiments/split8_exact_b300.log

set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$(dirname "$PYTHON"):$PATH"
cd "$ROOT"

build_root="$ROOT/experiments/build_split8"
export PYTHONPATH="$build_root/lib:$ROOT"

# Exercise the split=8 one-compute-warp path with tails, all state I/O modes,
# both state dtypes, fixed/variable/batched layouts, and a long recurrence.
"$PYTHON" -m pytest tests/test_fwd_full.py -q -x \
  -k 'test_fwd_fixed and (T17 or T64) and (H1 or H4) or test_fwd_varlen and seqs17_33_65 and (H1 or H4) or test_fwd_batched and B2_T64 and (H1 or H4) or test_fwd_long and T131072'
