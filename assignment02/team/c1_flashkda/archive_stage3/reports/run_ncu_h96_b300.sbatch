#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:45:00
#SBATCH --job-name=kda-ncu-h96
#SBATCH --output=experiments/ncu_h96_b300.log

set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
mkdir -p experiments/ncu_h96
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
PYTHONPATH="$ROOT" ncu --force-overwrite --clock-control none \
  --section LaunchStats --section Occupancy --section SpeedOfLight \
  --section SchedulerStats --section WarpStateStats \
  --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
  -o "experiments/ncu_h96/baseline_h96" \
  "$PYTHON" experiments/profile_one.py --length 8192 --heads 96
ncu --import "experiments/ncu_h96/baseline_h96.ncu-rep" --page details \
  --print-details all --csv > "experiments/ncu_h96/baseline_h96.csv"
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
