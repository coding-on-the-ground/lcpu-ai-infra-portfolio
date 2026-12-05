#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --job-name=kda-a-map
#SBATCH --output=experiments/tcgen05_mapping_b300.log
set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
cd "$ROOT"
/usr/local/cuda-13.0/bin/nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a \
  experiments/state_update_mapping.cu -o experiments/state_update_mapping
experiments/state_update_mapping
/usr/local/cuda-13.0/bin/cuobjdump --dump-sass experiments/state_update_mapping | \
  grep -E 'UTCHMMA|UTMEMLD|UTMEMST|tcgen' || true
