#!/bin/bash
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --job-name=kda-state-ab
#SBATCH --output=experiments/short_state_ab.log
set -euo pipefail
cd "$HOME/flashkda-repro-1ce47ea"
PY="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"
"$PY" experiments/diagnose_tcgen05_state.py --tag tcgen \
  --extension experiments/flash_kda_C_tcgen05.so --save experiments/short_tcgen.pt
"$PY" experiments/diagnose_tcgen05_state.py --tag hmma --save experiments/short_hmma.pt
"$PY" - <<'PY'
import torch
a=torch.load("experiments/short_hmma.pt",weights_only=False)
b=torch.load("experiments/short_tcgen.pt",weights_only=False)
x,y=a["state"].float(),b["state"].float()
print("out diff",(a["out"].float()-b["out"].float()).abs().max().item())
print("state direct",(x-y).abs().mean().item(),(x-y).abs().max().item())
print("corr",torch.corrcoef(torch.stack((x.flatten(),y.flatten())))[0,1].item())
print("transpose",(x-y.transpose(-1,-2)).abs().mean().item(),(x-y.transpose(-1,-2)).abs().max().item())
PY
