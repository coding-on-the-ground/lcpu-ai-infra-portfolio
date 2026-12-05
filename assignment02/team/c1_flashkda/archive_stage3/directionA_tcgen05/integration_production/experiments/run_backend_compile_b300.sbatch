#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --job-name=kda-a-compile
#SBATCH --output=experiments/tcgen05_backend_compile.log
set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PY="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/bin:/usr/local/cuda-13.0/bin:$PATH"
export CPATH="$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/include/python3.12${CPATH+:$CPATH}"
: "${FLASH_KDA_TCGEN05_PHASE6:=1}"
export FLASH_KDA_CUDA_ARCHS=103a FLASH_KDA_TCGEN05_PHASE6 MAX_JOBS=1
rm -f flash_kda_C*.so
rm -rf build
"$PY" setup.py build_ext --inplace
