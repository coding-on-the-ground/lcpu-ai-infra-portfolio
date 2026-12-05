#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:40:00
#SBATCH --job-name=kda-split-prof
#SBATCH --output=experiments/split_profiles_b300.log

set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$(dirname "$PYTHON"):$PATH"
cd "$ROOT"
mkdir -p experiments/profiles

profile_case() {
  split="$1"
  heads="$2"
  build_root="$ROOT/experiments/build_split${split}"
  PYTHONPATH="$build_root/lib:$ROOT" ncu --force-overwrite \
    --kernel-name regex:flash_kda_fwd_recurrence \
    --section LaunchStats --section Occupancy --section SpeedOfLight \
    -o "experiments/profiles/split${split}_h${heads}" \
    "$PYTHON" experiments/profile_one.py --length 8192 --heads "$heads"
}

# Immediately below/above each observed CTA-wave crossover.
profile_case 8 32
profile_case 8 40
profile_case 2 72
profile_case 2 80
profile_case 1 148
profile_case 1 160
profile_case 2 160
profile_case 2 224
