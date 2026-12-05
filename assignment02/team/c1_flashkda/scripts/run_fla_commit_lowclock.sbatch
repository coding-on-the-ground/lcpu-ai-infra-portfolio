#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:15:00
#SBATCH --job-name=fla-commit-low
#SBATCH --output=/home/lcpu/74837798/flashkda-repro-1ce47ea/results/fla_commit_lowclock.log

set -euo pipefail

REPRO_DIR="$HOME/flashkda-repro-1ce47ea"
MAIN_PY="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
FLA_SOURCE="$HOME/fla-a3edffc"

cd "$REPRO_DIR"
export PATH="$(dirname "$MAIN_PY"):$PATH"
export PYTHONPATH="$FLA_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$REPRO_DIR/torch_extensions_fla_a3edffc"
export MPLBACKEND=Agg
export CPATH="$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"

echo "These low-clock results are for relative source-version comparison only."
git -C "$FLA_SOURCE" show -s --format='%H %aI %s' HEAD
"$MAIN_PY" -c 'import fla, torch, triton; print("fla", fla.__file__, getattr(fla, "__version__", None)); print("torch", torch.__version__, "triton", triton.__version__)'
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate,power.draw --format=csv,noheader

"$MAIN_PY" -u bench_fla_only.py \
    --H 96 --D 128 --warmup 30 --iters 200 --repeats 5 --mode all

nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate,power.draw --format=csv,noheader
echo "EXIT_OK"
