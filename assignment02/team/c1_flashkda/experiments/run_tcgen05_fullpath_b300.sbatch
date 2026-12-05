#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:40:00
#SBATCH --job-name=kda-tc-full
#SBATCH --output=experiments/tcgen05_fullpath_b300.log

set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
CUDA_HOME=/usr/local/cuda-13.0
SRC="$ROOT/cutlass/examples/70_blackwell_gemm/70_blackwell_fp16_gemm.cu"
GEN="$ROOT/experiments/tcgen05_state_tile_generated.cu"
BIN="$ROOT/experiments/tcgen05_state_tile_fullpath"
cd "$ROOT"

# Generate a pinned-CUTLASS full-path state-update proxy.  Unlike the inline
# instruction microbench this includes TMA mainloop staging, tcgen05/TMEM,
# TMEM-to-register epilogue, and global output.  The logical GEMM is exactly
# FlashKDA's D-by-C times C-by-D update: 128x16x128.
sed \
  -e 's/using         ElementA    = half_t;/using         ElementA    = bfloat16_t;/' \
  -e 's/using         ElementB    = half_t;/using         ElementB    = bfloat16_t;/' \
  -e 's/using         ElementC    = float;/using         ElementC    = bfloat16_t;/' \
  -e 's/using MmaTileShape_MNK = Shape<_256,_128,_64>;/using MmaTileShape_MNK = Shape<_128,_128,_16>;/' \
  -e 's/using ClusterShape_MNK = Shape<_2,_2,_1>;/using ClusterShape_MNK = Shape<_1,_1,_1>;/' \
  -e 's/iterations(10)/iterations(200)/' \
  -e 's/props.major != 10 || props.minor != 0/props.major != 10/' \
  "$SRC" > "$GEN"

"$CUDA_HOME/bin/nvcc" -O3 -std=c++17 --expt-relaxed-constexpr \
  --expt-extended-lambda \
  -I"$ROOT/cutlass/include" -I"$ROOT/cutlass/tools/util/include" \
  -I"$ROOT/cutlass/examples/common" \
  -gencode arch=compute_100f,code=sm_100f "$GEN" -o "$BIN"

nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
for repeat in 1 2 3 4 5; do
  echo "repeat=$repeat shape=single_state_tile"
  "$BIN" --m=128 --n=128 --k=16 --iterations=200
  echo "repeat=$repeat shape=148_state_tiles"
  "$BIN" --m=18944 --n=128 --k=16 --iterations=200
done
"$CUDA_HOME/bin/cuobjdump" --dump-sass "$BIN" | \
  grep -E 'UTCHMMA|TMA|UTMALDG|UTMASTG|TCGEN05' | sort | uniq -c
nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
