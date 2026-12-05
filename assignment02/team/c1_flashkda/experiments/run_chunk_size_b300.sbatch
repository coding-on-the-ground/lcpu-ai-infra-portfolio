#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --job-name=kda-chunk-size
#SBATCH --output=experiments/chunk_size_b300.log

set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
CUDA_HOME=/usr/local/cuda-13.0
cd "$ROOT"
mkdir -p experiments
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
"$CUDA_HOME/bin/nvcc" -O3 -std=c++17 \
  -gencode arch=compute_100f,code=sm_100f \
  microbench/chunk_resource_microbench.cu \
  -o microbench/chunk_resource_microbench
./microbench/chunk_resource_microbench
"$PYTHON" -u experiments/chunk_size_counterfactual.py \
  --output experiments/chunk_size_counterfactual_b300.csv
