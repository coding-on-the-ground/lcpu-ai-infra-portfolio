#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:25:00
#SBATCH --job-name=fla-ver-ab-low
#SBATCH --output=/home/lcpu/74837798/flashkda-repro-1ce47ea/results/fla_ver_ab_lowclock.log

set -euo pipefail

REPRO_DIR="$HOME/flashkda-repro-1ce47ea"
MAIN_PY="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
FLA050_PY="$REPRO_DIR/venv-fla050/bin/python"

cd "$REPRO_DIR"
export MPLBACKEND=Agg
export CPATH="$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"

sample_gpu() {
    nvidia-smi \
        --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate,power.draw \
        --format=csv,noheader
}

run_bench() {
    local python_bin="$1"
    local tag="$2"

    echo "=== $tag ==="
    "$python_bin" -c 'import fla, torch, triton; print("fla", getattr(fla, "__version__", None), "torch", torch.__version__, "triton", triton.__version__)'
    PATH="$(dirname "$python_bin"):$PATH" \
    TORCH_EXTENSIONS_DIR="$REPRO_DIR/torch_extensions_$tag" \
        "$python_bin" -u bench_fla_only.py \
        --H 96 --D 128 --warmup 30 --iters 200 --repeats 5 --mode all
    sample_gpu
}

echo "These low-clock results are for relative version A/B only."
sample_gpu
run_bench "$FLA050_PY" fla050_A1
run_bench "$MAIN_PY" fla052_B
run_bench "$FLA050_PY" fla050_A2
echo "EXIT_OK"
