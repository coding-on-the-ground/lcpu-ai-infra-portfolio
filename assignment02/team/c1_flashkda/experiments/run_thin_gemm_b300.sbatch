#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --job-name=kda-thin-gemm
#SBATCH --output=thin_gemm_kda_b300.log

set -euo pipefail
ROOT="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/cuda"
CUDA_HOME=/usr/local/cuda-13.0
cd "$ROOT"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
make -B bin/m4_gemm/05_thin_gemm
# B300 dense BF16 non-sparse roof and HBM3e bandwidth used by assignment 0.2.
./bin/m4_gemm/05_thin_gemm 2468 8000
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
