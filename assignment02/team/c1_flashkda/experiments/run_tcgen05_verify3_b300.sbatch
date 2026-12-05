#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --job-name=kda-tcgen05-v4
#SBATCH --output=experiments/tcgen05_verify4_b300.log

# Verify the bit-exact backend (U fragment mapping fixed): test_fwd + bench on
# the fresh tcgen05 build, then decode the 16dp TMEM load thread mapping.
set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PY="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/bin:/usr/local/cuda-13.0/bin:$PATH"
export PYTHONPATH="$ROOT:$ROOT/tests${PYTHONPATH:+:$PYTHONPATH}"
export CPATH="$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"

nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
rm -f flash_kda_C*.so
cp experiments/flash_kda_C_tcgen05.so ./flash_kda_C.cpython-312-x86_64-linux-gnu.so

(cd tests && "$PY" test_fwd.py) && echo TEST_FWD_PASS || echo TEST_FWD_FAIL
"$PY" experiments/bench_tcgen05_ab.py --tag tcgen05_v4

echo EXIT_OK
