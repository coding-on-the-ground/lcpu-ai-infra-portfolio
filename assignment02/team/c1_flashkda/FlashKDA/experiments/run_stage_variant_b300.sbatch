#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:45:00
#SBATCH --job-name=kda-c-stage

set -euo pipefail
: "${K2_VALUE_SPLIT:?set K2_VALUE_SPLIT}"
: "${K2_INPUT_STAGES:?set K2_INPUT_STAGES}"
: "${K2_OUTPUT_STAGES:?set K2_OUTPUT_STAGES}"

ROOT="${FLASHKDA_ROOT:-$HOME/flashkda-repro-1ce47ea}"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$(dirname "$PYTHON"):$PATH"
MANAGED_PYTHON="$(uv python find --managed-python 3.12)"
PYTHON_HEADERS="$(dirname "$MANAGED_PYTHON")/../include/python3.12"
export CPATH="$PYTHON_HEADERS:$CUDA_HOME/include${CPATH+:$CPATH}"
export FLASH_KDA_CUDA_ARCHS=103a
export KDA_CHUNK=16
export NVCC_THREADS=8
export MAX_JOBS=2

variant="s${K2_VALUE_SPLIT}_i${K2_INPUT_STAGES}_o${K2_OUTPUT_STAGES}"
build_root="$ROOT/experiments/stage_variants/$variant"
mkdir -p "$build_root/lib" "$build_root/temp"
cd "$ROOT"

"$PYTHON" setup.py build_ext --force \
  --build-lib "$build_root/lib" --build-temp "$build_root/temp"
export PYTHONPATH="$build_root/lib:$ROOT"
"$PYTHON" experiments/bench_stage_variant.py \
  --variant "$variant" --output "$build_root/results.csv"

nvidia-smi --query-gpu=name,clocks.current.sm,pstate --format=csv,noheader
