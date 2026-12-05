"""Save a deterministic short-sequence result from a selected extension."""
import argparse
import importlib.util
import math
import os
import sys

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--extension", default="")
ap.add_argument("--tag", required=True)
ap.add_argument("--length", type=int, default=16)
ap.add_argument("--save", required=True)
args = ap.parse_args()

if args.extension:
    path = os.path.abspath(args.extension)
    spec = importlib.util.spec_from_file_location("flash_kda_C", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["flash_kda_C"] = module
    spec.loader.exec_module(module)

import flash_kda

B, T, H, D = 1, args.length, 96, 128
torch.manual_seed(123)
q = F.normalize(torch.randn(B,T,H,D,device="cuda"), dim=-1).to(torch.bfloat16)
k = F.normalize(torch.randn(B,T,H,D,device="cuda"), dim=-1).to(torch.bfloat16)
v = torch.randn(B,T,H,D,device="cuda",dtype=torch.bfloat16)
g = torch.randn(B,T,H,D,device="cuda",dtype=torch.bfloat16)
beta = torch.randn(B,T,H,device="cuda",dtype=torch.bfloat16)
A_log = torch.rand(H,device="cuda")
dt_bias = torch.rand(H,D,device="cuda")
initial_state = torch.randn(B,H,D,D,device="cuda",dtype=torch.bfloat16)
out = torch.zeros_like(q)
state = torch.zeros_like(initial_state)
flash_kda.fwd(q,k,v,g,beta,1/math.sqrt(D),out,A_log=A_log,dt_bias=dt_bias,
              lower_bound=-5.0,initial_state=initial_state,final_state=state)
torch.cuda.synchronize()
torch.save({"out":out.cpu(),"state":state.cpu()},args.save)
print(args.tag, "out", out.abs().max().item(), "state", state.abs().max().item())
