#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --job-name=kda-tcgen05-direct-a
#SBATCH --output=experiments/tcgen05_direct_a_b300.log

# Validate and benchmark the Phase-6 tcgen05 backend with the K^R operand
# written by K1 directly in the K2 tcgen05 A-operand layout.  This removes the
# per-tile LDSM + register permutation + shared-memory rewrite of A.
set -euo pipefail

ROOT="$HOME/flashkda-repro-1ce47ea"
PY="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/bin:/usr/local/cuda-13.0/bin:$PATH"
export CPATH="$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/include/python3.12${CPATH+:$CPATH}"
export PYTHONPATH="$ROOT:$ROOT/tests${PYTHONPATH+:$PYTHONPATH}"

nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate,power.draw \
    --format=csv,noheader

rm -f flash_kda_C*.so
rm -rf build torch_extensions_tcgen05_direct_a
FLASH_KDA_TCGEN05_PHASE6=1 FLASH_KDA_TCGEN05_DIRECT_A=1 \
    TORCH_EXTENSIONS_DIR="$ROOT/torch_extensions_tcgen05_direct_a" \
    "$PY" setup.py build_ext --inplace 2>&1 | tee experiments/tcgen05_direct_a_build.log | tail -40

echo "=== static SASS ==="
/usr/local/cuda-13.0/bin/cuobjdump --dump-sass flash_kda_C*.so \
    | grep -c 'UTCHMMA' || true

echo "=== exact/torch-reference test ==="
(cd tests && "$PY" test_fwd.py) && echo TEST_FWD_PASS || echo TEST_FWD_FAIL

echo "=== single-chunk state diagnostic ==="
"$PY" experiments/diagnose_tcgen05_state.py \
    --tag tcgen05_direct_a --length 16 \
    --save experiments/short_state_tcgen05_direct_a.pt

echo "=== fixed production-shape benchmark ==="
"$PY" experiments/bench_tcgen05_ab.py --tag tcgen05_direct_a \
    --save-out experiments/ab_out_tcgen05_direct_a.pt

if [[ -f experiments/ab_out_hmma.pt ]]; then
    echo "=== direct-A tcgen05 vs saved HMMA ==="
    "$PY" - <<'EOF'
import torch
a = torch.load("experiments/ab_out_hmma.pt", weights_only=False)
b = torch.load("experiments/ab_out_tcgen05_direct_a.pt", weights_only=False)
for key in ("out", "final_state"):
    x, y = a[key].float(), b[key].float()
    d = (x - y).abs()
    print(f"{key}: equal={torch.equal(a[key], b[key])} "
          f"max_abs={d.max().item():.7g} mean_abs={d.mean().item():.7g} "
          f"ref_absmax={x.abs().max().item():.7g}")
EOF
else
    echo "HMMA comparison skipped: experiments/ab_out_hmma.pt is absent"
fi

echo EXIT_OK
