#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:45:00
#SBATCH --job-name=kda-tcgen05-dg2
#SBATCH --output=experiments/tcgen05_diag2_b300.log

# Decisive comparison: build current tcgen05 source + HMMA baseline, then
# compare single-chunk (T=16) and full-length (T=8192) states between the two
# extensions.  A single-chunk difference localizes the issue to Phase 6;
# a full-length-only difference indicates 512-tile amplification.
set -euo pipefail
ROOT="$HOME/flashkda-repro-1ce47ea"
PY="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
cd "$ROOT"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/bin:/usr/local/cuda-13.0/bin:$PATH"
export PYTHONPATH="$ROOT:$ROOT/tests${PYTHONPATH:+:$PYTHONPATH}"
export CPATH="$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/include/python3.12${CPATH:+:$CPATH}"

nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader

echo "=== build tcgen05 (current) ==="
rm -f flash_kda_C*.so; rm -rf build torch_extensions_tcgen05
FLASH_KDA_TCGEN05_PHASE6=1 TORCH_EXTENSIONS_DIR="$ROOT/torch_extensions_tcgen05" \
    "$PY" setup.py build_ext --inplace 2>&1 | tail -8
cp flash_kda_C*.so experiments/flash_kda_C_tcgen05.so

echo "=== reuse hmma baseline .so from the previous diag run ==="
ls -la experiments/flash_kda_C_hmma.so

echo "=== diagnose: single chunk + full length, both variants ==="
rm -f flash_kda_C*.so
for V in tcgen05 hmma; do
    cp experiments/flash_kda_C_${V}.so ./flash_kda_C.cpython-312-x86_64-linux-gnu.so
    "$PY" experiments/diagnose_tcgen05_state.py --tag ${V} --length 16 \
        --save "experiments/short_state_${V}.pt"
    "$PY" experiments/diagnose_tcgen05_state.py --tag ${V} --length 8192 \
        --state-only --save "experiments/long_state_${V}.pt"
done
rm -f flash_kda_C*.so

echo "=== compare ==="
"$PY" - <<'EOF'
import torch
for name in ("short_state", "long_state"):
    a = torch.load(f"experiments/{name}_hmma.pt", weights_only=False)
    b = torch.load(f"experiments/{name}_tcgen05.pt", weights_only=False)
    for k in ("s", "o"):
        if k not in a or k not in b:
            continue
        d = (a[k].float() - b[k].float()).abs()
        m = a[k].float().abs()
        print(f"{name} {k}: torch.equal={torch.equal(a[k], b[k])} "
              f"max_abs={d.max().item():.6g} mean_abs={d.mean().item():.6g} "
              f"rel_mean={(d.mean()/(m.mean()+1e-9)).item():.3g}")
EOF
echo EXIT_OK
