#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --job-name=kda-affine-scan
#SBATCH --output=experiments/affine_scan_feasibility_b300.log
set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PY="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate,power.draw \
    --format=csv,noheader
"$PY" experiments/affine_scan_feasibility.py --heads 12 96 \
    --tokens 8192 --chunk 16 --d 128 --warmup 5 --iters 10
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate,power.draw \
    --format=csv,noheader
