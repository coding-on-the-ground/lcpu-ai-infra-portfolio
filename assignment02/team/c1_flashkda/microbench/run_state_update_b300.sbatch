#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --job-name=kda-state-mma
#SBATCH --output=state_update_mma_b300.log

set -euo pipefail
/usr/local/cuda-13.0/bin/nvcc -O3 -std=c++17 \
  -gencode arch=compute_100f,code=sm_100f \
  state_update_mma_microbench.cu -o state_update_mma_microbench
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate \
  --format=csv,noheader
for repeat in 1 2 3 4 5; do
  echo "repeat=$repeat"
  ./state_update_mma_microbench
done
/usr/local/cuda-13.0/bin/cuobjdump --dump-sass state_update_mma_microbench | \
  grep -E 'HMMA|TCGEN05' | sort | uniq -c
