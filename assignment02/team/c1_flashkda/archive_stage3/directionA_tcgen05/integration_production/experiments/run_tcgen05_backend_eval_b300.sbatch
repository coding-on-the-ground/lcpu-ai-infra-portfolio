#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --job-name=kda-tcgen05-eval
#SBATCH --output=experiments/tcgen05_backend_eval.log

# Evaluate the already-built extension.  Keep build and evaluation separate so
# backend scheduling variants can reuse one stable HMMA comparison artifact.
set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PY="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/bin:/usr/local/cuda-13.0/bin:$PATH"
export PYTHONPATH="$ROOT:$ROOT/tests${PYTHONPATH+:$PYTHONPATH}"

: "${TAG:=tcgen05_backend}"
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate,power.draw \
    --format=csv,noheader

/usr/local/cuda-13.0/bin/cuobjdump --dump-sass flash_kda_C*.so \
    | grep -c UTCHMMA || true
(cd tests && "$PY" test_fwd.py) && echo TEST_FWD_PASS || echo TEST_FWD_FAIL
"$PY" experiments/diagnose_tcgen05_state.py --tag "$TAG" --length 16 \
    --save "experiments/short_state_${TAG}.pt"
"$PY" experiments/bench_tcgen05_ab.py --tag "$TAG"
echo EXIT_OK
