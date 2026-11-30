#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:45:00
#SBATCH --job-name=kda-roof-h12
#SBATCH --output=experiments/roofline_h12_b300.log

set -euo pipefail
ROOT="${FLASHKDA_ROOT:-$HOME/flashkda-repro-1ce47ea}"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
mkdir -p experiments/roofline
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader

profile() {
  label="$1"
  pythonpath="$2"
  echo "profile=$label"
  PYTHONPATH="$pythonpath" ncu --force-overwrite --clock-control none \
    --section LaunchStats --section Occupancy --section SpeedOfLight \
    --section SchedulerStats --section MemoryWorkloadAnalysis \
    -o "experiments/roofline/$label" \
    "$PYTHON" experiments/profile_one.py --length 8192 --heads 12
  ncu --import "experiments/roofline/$label.ncu-rep" --page details \
    --print-details all --csv > "experiments/roofline/$label.csv"
}

# Root extension is the reproduced one-CTA/head baseline.  build_auto is the
# value-column split dispatch selected by the stage-3 experiment.
profile baseline_h12 "$ROOT"
profile auto_h12 "$ROOT/experiments/build_auto/lib:$ROOT"
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
