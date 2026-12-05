"""Same-batch HMMA vs tcgen05 A/B for the FlashKDA K2 Phase-6 integration.

Fixed shape [1, 8192, 96, 128] bf16 state (the test_fwd case): 96 independent
chains -> K2_VALUE_SPLIT auto-dispatch picks split=1 (ValueCols=128), which is
exactly the shape gated on by the tcgen05 Phase-6 path.

Run once per build variant (the extension is selected by which
flash_kda_C*.so is installed), e.g.:
    python experiments/bench_tcgen05_ab.py --tag tcgen05
    python experiments/bench_tcgen05_ab.py --tag hmma
"""
import argparse
import importlib.util
import math
import os
import sys

import torch
import torch.nn.functional as F


def bench_fn(fn, warmup, iters, repeats):
    for _ in range(max(warmup, 1)):
        fn()
    torch.cuda.synchronize()

    all_ms = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        all_ms.extend([s.elapsed_time(e) for s, e in zip(starts, ends)])

    xs = sorted(float(x) for x in all_ms)
    n = len(xs)
    mean = sum(xs) / n if n else float("nan")
    return mean, xs[0] if xs else float("nan"), xs[-1] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="label printed in the result line")
    ap.add_argument("--extension", default="",
                    help="optional flash_kda_C .so to load without rebuilding")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--save-out", default=None,
                    help="if set, torch.save(out, final_state) to this path for A/B comparison")
    args = ap.parse_args()

    if args.extension:
        path = os.path.abspath(args.extension)
        spec = importlib.util.spec_from_file_location("flash_kda_C", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["flash_kda_C"] = module
        spec.loader.exec_module(module)
    import flash_kda

    B, T, H, D = 1, 8192, 96, 128
    LOWER_BOUND = -5.0
    torch.manual_seed(0)
    device = "cuda"

    q = F.normalize(torch.randn((B, T, H, D), dtype=torch.float32, device=device), p=2, dim=-1).to(torch.bfloat16)
    k = F.normalize(torch.randn((B, T, H, D), dtype=torch.float32, device=device), p=2, dim=-1).to(torch.bfloat16)
    v = torch.randn((B, T, H, D), dtype=torch.bfloat16, device=device)
    g = torch.randn((B, T, H, D), dtype=torch.bfloat16, device=device)
    beta = torch.randn((B, T, H), dtype=torch.bfloat16, device=device)
    A_log = torch.rand(H, dtype=torch.float32, device=device)
    dt_bias = torch.rand(H, D, dtype=torch.float32, device=device)
    initial_state = torch.arange(H * D * D, dtype=torch.float32, device=device).reshape(B, H, D, D).to(torch.bfloat16)
    scale = 1.0 / math.sqrt(D)

    final_state = torch.zeros_like(initial_state)
    out = torch.zeros_like(q)

    def fn():
        flash_kda.fwd(q, k, v, g, beta, scale, out,
                      A_log=A_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
                      initial_state=initial_state, final_state=final_state)

    fn()
    torch.cuda.synchronize()
    print(f"TAG={args.tag} device={torch.cuda.get_device_name(0)} shape=[{T},{H},{D}] "
          f"out_absmax={out.abs().max().item():.4f} state_absmax={final_state.abs().max().item():.4f}")

    mean, mn, mx = bench_fn(fn, args.warmup, args.iters, args.repeats)
    print(f"TAG={args.tag} mean={mean:.4f} ms min={mn:.4f} max={mx:.4f} "
          f"({args.iters * args.repeats} samples)")

    if args.save_out:
        torch.save({"out": out.clone().cpu(), "final_state": final_state.clone().cpu()}, args.save_out)
        print(f"TAG={args.tag} saved out/final_state to {args.save_out}")


if __name__ == "__main__":
    main()
