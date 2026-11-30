#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --job-name=kda-auto-dispatch
#SBATCH --output=experiments/auto_dispatch_b300.log

set -euo pipefail
ROOT="${FLASHKDA_ROOT:-$HOME/flashkda-repro-1ce47ea}"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$(dirname "$PYTHON"):$PATH"
export FLASH_KDA_CUDA_ARCHS=103a
export NVCC_THREADS=8
export MAX_JOBS=2
export K2_VALUE_SPLIT=0
MANAGED_PYTHON="$(uv python find --managed-python 3.12)"
PYTHON_HEADERS="$(dirname "$MANAGED_PYTHON")/../include/python3.12"
export CPATH="$PYTHON_HEADERS:$CUDA_HOME/include${CPATH:+:$CPATH}"
cd "$ROOT"

build_root="$ROOT/experiments/build_auto_stage3_final"
"$PYTHON" setup.py build_ext --force --build-lib "$build_root/lib" --build-temp "$build_root/temp"
export PYTHONPATH="$build_root/lib:$ROOT"

"$PYTHON" -m pytest tests/test_fwd_full.py -q -x \
  -k 'test_fwd_fixed and T17 and (H1 or H4 or H32 or H96) or test_fwd_varlen and seqs17_33_65 and (H1 or H4 or H96) or test_fwd_batched and B2_T64 and (H1 or H4 or H96)'

"$PYTHON" -u experiments/bench_underfill.py \
  --warmup 10 --iters 100 --repeats 5 --value-split 0 \
  --lengths 1024 8192 --heads 12 24 32 40 48 72 80 96 148 160 192 224 \
  --sequences 1 2 4 8 16 \
  --output experiments/underfill_auto_b300.csv
