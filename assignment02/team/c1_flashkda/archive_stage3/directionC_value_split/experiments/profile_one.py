import argparse
import math

import torch
import flash_kda


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=8192)
    ap.add_argument("--heads", type=int, required=True)
    args = ap.parse_args()

    torch.manual_seed(20260910 + args.heads)
    shape = (1, args.length, args.heads, 128)
    q = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    g = torch.randn_like(q)
    beta = torch.randn((1, args.length, args.heads), device="cuda", dtype=torch.bfloat16)
    a_log = torch.rand(args.heads, device="cuda")
    dt_bias = torch.rand((args.heads, 128), device="cuda")
    initial = torch.zeros((1, args.heads, 128, 128), device="cuda", dtype=torch.bfloat16)
    final = torch.empty_like(initial)
    out = torch.empty_like(q)
    flash_kda.fwd(q, k, v, g, beta, 1.0 / math.sqrt(128), out,
                  A_log=a_log, dt_bias=dt_bias, lower_bound=-5.0,
                  initial_state=initial, final_state=final)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
