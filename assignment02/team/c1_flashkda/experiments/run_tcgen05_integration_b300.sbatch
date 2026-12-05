#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --job-name=kda-tcgen05-integ
#SBATCH --output=experiments/tcgen05_integration_b300.log

# tcgen05 Phase-6 production integration: build / correctness / same-batch A/B.
# Requires the modified files under $ROOT (csrc/smxx/fwd_kernel2.cuh, utils.cuh,
# tcgen05_phase6.cuh, setup.py, experiments/*).  Remote layout: $ROOT is the
# FlashKDA repo root (csrc/ and tests/ at top level, C16 baseline).
#
# Coverage note: test_fwd fixed case (H=96) dispatches K2_VALUE_SPLIT=1
# (96 chains -> split 1 -> ValueCols=128), which is the shape gated on by the
# tcgen05 path; the H=1 FLA tolerance tests dispatch split=8 (ValueCols=16)
# and therefore exercise the HMMA fallback only.
set -euo pipefail

ROOT="$HOME/flashkda-repro-1ce47ea"
PY="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
export MPLBACKEND=Agg
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/bin:$PATH"   # ~/bin/ninja (shared FS) for torch_ref JIT
export PATH=/usr/local/cuda-13.0/bin:$PATH
export CPATH="$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"
export PYTHONPATH="$ROOT:$ROOT/tests${PYTHONPATH:+:$PYTHONPATH}"

nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate,power.draw \
    --format=csv,noheader

# ---------------------------------------------------------------------------
# Variant B: tcgen05 Phase 6 (FLASH_KDA_TCGEN05_PHASE6=1)
# ---------------------------------------------------------------------------
echo "=== [B] build tcgen05 variant ==="
rm -f flash_kda_C*.so   # stale .so in the tree would shadow the build
rm -rf build torch_extensions_tcgen05   # distutils does not hash-check sources
FLASH_KDA_TCGEN05_PHASE6=1 \
    TORCH_EXTENSIONS_DIR="$ROOT/torch_extensions_tcgen05" \
    "$PY" setup.py build_ext --inplace 2>&1 | tail -60

echo "=== [B] static SASS: UTCHMMA count in tcgen05 extension ==="
/usr/local/cuda-13.0/bin/cuobjdump --dump-sass flash_kda_C*.so \
    | grep -c 'UTCHMMA' || true

echo "=== [B] test_fwd.py (exact match vs torch_ref) ==="
(cd tests && "$PY" test_fwd.py) && echo "TEST_FWD_EXACT_PASS" \
    || echo "TEST_FWD_EXACT_FAIL rc=$?"
echo "  Note: a FAIL with max_atol around bf16-ulp scale is the expected"
echo "  k=16 accumulation-order difference between HMMA and tcgen05, not a"
echo "  layout bug; check the error stats above before concluding."

echo "=== [B] bench tcgen05 (fixed H=96 -> split=1 -> tcgen05 path active) ==="
"$PY" experiments/bench_tcgen05_ab.py --tag tcgen05 \
    --save-out experiments/ab_out_tcgen05.pt

cp flash_kda_C*.so experiments/flash_kda_C_tcgen05.so
rm -f flash_kda_C*.so

# ---------------------------------------------------------------------------
# Variant A: HMMA baseline (flag off)
# ---------------------------------------------------------------------------
echo "=== [A] build hmma baseline ==="
rm -f flash_kda_C*.so
rm -rf build torch_extensions_hmma
TORCH_EXTENSIONS_DIR="$ROOT/torch_extensions_hmma" \
    "$PY" setup.py build_ext --inplace 2>&1 | tail -60

echo "=== [A] test_fwd.py (baseline sanity, must be exact) ==="
(cd tests && "$PY" test_fwd.py) && echo "TEST_FWD_EXACT_PASS" \
    || echo "TEST_FWD_EXACT_FAIL rc=$?"

echo "=== [A] bench hmma (same batch, same script) ==="
"$PY" experiments/bench_tcgen05_ab.py --tag hmma \
    --save-out experiments/ab_out_hmma.pt

echo "=== A/B output comparison (hmma vs tcgen05 saved tensors) ==="
"$PY" - <<'EOF'
import torch
a = torch.load("experiments/ab_out_hmma.pt", weights_only=False)
b = torch.load("experiments/ab_out_tcgen05.pt", weights_only=False)
for k in ("out", "final_state"):
    x, y = a[k].float(), b[k].float()
    d = (x - y).abs()
    print(f"{k}: torch.equal={torch.equal(a[k], b[k])} "
          f"max_abs={d.max().item():.6g} mean_abs={d.mean().item():.6g} "
          f"ref_absmax={x.abs().max().item():.6g}")
EOF

nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate \
    --format=csv,noheader
echo "EXIT_OK"
