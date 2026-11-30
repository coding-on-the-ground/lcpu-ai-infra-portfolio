#!/usr/bin/env python3
"""Compact fixed-length scan for one compile-time K2 split/stage variant."""

import argparse
import csv
import math
import statistics

import torch
import torch.nn.functional as F
import flash_kda


D = 128


def time_ms(fn, warmup, iters, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iters)
    return statistics.mean(samples), min(samples), max(samples), statistics.pstdev(samples)


def make_case(t, h):
    torch.manual_seed(20260911 + h)
    shape = (1, t, h, D)
    q = F.normalize(torch.randn(shape, device="cuda"), p=2, dim=-1).bfloat16()
    k = F.normalize(torch.randn(shape, device="cuda"), p=2, dim=-1).bfloat16()
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    beta = torch.randn((1, t, h), device="cuda", dtype=torch.bfloat16)
    a_log = torch.rand(h, device="cuda", dtype=torch.float32)
    dt_bias = torch.rand(h, D, device="cuda", dtype=torch.float32)
    state = torch.zeros(1, h, D, D, device="cuda", dtype=torch.bfloat16)
    final = torch.empty_like(state)
    out = torch.empty_like(q)

    def run():
        flash_kda.fwd(
            q, k, v, g, beta, 1.0 / math.sqrt(D), out,
            A_log=a_log, dt_bias=dt_bias, lower_bound=-5.0,
            initial_state=state, final_state=final,
        )
    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--T", type=int, default=8192)
    p.add_argument("--heads", nargs="+", type=int, default=[1, 12, 32, 64, 96, 160])
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(f"variant={args.variant} device={props.name} sms={props.multi_processor_count}")
    rows = []
    for h in args.heads:
        run = make_case(args.T, h)
        mean, minimum, maximum, stdev = time_ms(
            run, args.warmup, args.iters, args.repeats)
        row = {
            "variant": args.variant, "T": args.T, "H": h,
            "mean_ms": mean, "min_ms": minimum, "max_ms": maximum,
            "stdev_ms": stdev,
        }
        rows.append(row)
        print(row, flush=True)
        del run
        torch.cuda.empty_cache()

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
