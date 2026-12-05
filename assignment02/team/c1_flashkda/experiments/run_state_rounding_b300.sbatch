#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --job-name=kda-state-round
#SBATCH --output=state_rounding_b300.log

set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
export PATH="$(dirname "$PYTHON"):$PATH"
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
"$PYTHON" -u experiments/state_rounding_counterfactual.py \
  --output experiments/state_rounding_b300.csv
