#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --job-name=kda-tmem-map
#SBATCH --output=experiments/tcgen05_warp_partition_probe.log
set -euo pipefail
cd "$HOME/flashkda-repro-1ce47ea"
/usr/local/cuda-13.0/bin/nvcc -O3 -std=c++17 \
  -gencode arch=compute_103a,code=sm_103a \
  experiments/tcgen05_warp_partition_probe.cu \
  -o experiments/tcgen05_warp_partition_probe
experiments/tcgen05_warp_partition_probe
