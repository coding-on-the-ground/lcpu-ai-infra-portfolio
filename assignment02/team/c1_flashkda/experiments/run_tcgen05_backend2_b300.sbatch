#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --job-name=kda-tcgen05-be2
#SBATCH --output=experiments/tcgen05_backend2_b300.log

# Backend iteration: scalar-U store (STSM_T experiment reverted) + batched
# x32 TMEM loads with a single wait::ld per tile.  Fresh build of variant B;
# the HMMA baseline artifact (ab_out_hmma.pt, 1.7443 ms @1095MHz) is reused.
set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PY="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/bin:/usr/local/cuda-13.0/bin:$PATH"
export PYTHONPATH="$ROOT:$ROOT/tests${PYTHONPATH:+:$PYTHONPATH}"
export CPATH="$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"

rm -f flash_kda_C*.so
rm -rf build torch_extensions_tcgen05
FLASH_KDA_TCGEN05_PHASE6=1 TORCH_EXTENSIONS_DIR="$ROOT/torch_extensions_tcgen05" \
    "$PY" setup.py build_ext --inplace 2>&1 | tail -25

nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader
/usr/local/cuda-13.0/bin/cuobjdump --dump-sass flash_kda_C*.so | grep -c UTCHMMA || true

(cd tests && "$PY" test_fwd.py) && echo TEST_FWD_PASS || echo TEST_FWD_FAIL
"$PY" experiments/diagnose_tcgen05_state.py --tag backend2 --length 16 2>/dev/null || echo DIAGNOSE_SKIPPED
"$PY" experiments/bench_tcgen05_ab.py --tag tcgen05_backend2 --save-out experiments/ab_out_tcgen05.pt
"$PY" - <<'EOF'
import torch
a = torch.load("experiments/ab_out_hmma.pt", weights_only=False)
b = torch.load("experiments/ab_out_tcgen05.pt", weights_only=False)
for k in ("out", "final_state"):
    d = (a[k].float() - b[k].float()).abs()
    print(f"{k}: torch.equal={torch.equal(a[k], b[k])} max_abs={d.max().item():.6g} mean_abs={d.mean().item():.6g}")
EOF
echo EXIT_OK
