import argparse
import csv
import math
import statistics
import sys

import torch
import torch.nn.functional as F
import flash_kda


D = 128
LOWER_BOUND = -5.0


def bench(fn, warmup=10, iters=100, repeats=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        beg = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        beg.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        samples.append(beg.elapsed_time(end) / iters)
    return statistics.mean(samples), min(samples), max(samples), statistics.pstdev(samples)


def make_case(total_t, h, nseq):
    assert total_t % nseq == 0
    torch.manual_seed(20260910 + h * 17 + nseq)
    shape = (1, total_t, h, D)
    q = F.normalize(torch.randn(shape, device="cuda"), p=2, dim=-1).bfloat16()
    k = F.normalize(torch.randn(shape, device="cuda"), p=2, dim=-1).bfloat16()
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    beta = torch.randn((1, total_t, h), device="cuda", dtype=torch.bfloat16)
    a_log = torch.rand(h, device="cuda", dtype=torch.float32)
    dt_bias = torch.rand(h, D, device="cuda", dtype=torch.float32)
    state = torch.zeros(nseq, h, D, D, device="cuda", dtype=torch.bfloat16)
    final = torch.empty_like(state)
    out = torch.empty_like(q)
    cu = None
    if nseq > 1:
        step = total_t // nseq
        cu = torch.arange(0, total_t + 1, step, device="cuda", dtype=torch.int64)

    def run():
        flash_kda.fwd(
            q, k, v, g, beta, 1.0 / math.sqrt(D), out,
            A_log=a_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
            initial_state=state, final_state=final, cu_seqlens=cu,
        )

    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--output", default="underfill.csv")
    ap.add_argument("--value-split", type=int, default=1)
    ap.add_argument("--heads", type=int, nargs="+", default=[12, 24, 48, 96, 192])
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 8192, 32768])
    ap.add_argument("--sequences", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--sequence-heads", type=int, default=12)
    ap.add_argument("--sequence-total-t", type=int, default=8192)
    args = ap.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(f"device={props.name} sms={props.multi_processor_count}")
    rows = []

    # Head scaling at three recurrence lengths.
    for total_t in args.lengths:
        for h in args.heads:
            run = make_case(total_t, h, 1)
            mean, mn, mx, sd = bench(run, args.warmup, args.iters, args.repeats)
            row = dict(kind="head", total_t=total_t, H=h, N=1,
                       ctas=h * args.value_split,
                       mean_ms=mean, min_ms=mn, max_ms=mx, sd_ms=sd,
                       token_heads_per_ms=total_t * h / mean)
            rows.append(row)
            print(row, flush=True)
            del run
            torch.cuda.empty_cache()

    # Keep total tokens and heads fixed, vary independent state chains N*H.
    for nseq in args.sequences:
        run = make_case(args.sequence_total_t, args.sequence_heads, nseq)
        mean, mn, mx, sd = bench(run, args.warmup, args.iters, args.repeats)
        row = dict(kind="sequence", total_t=args.sequence_total_t,
                   H=args.sequence_heads, N=nseq,
                   ctas=args.sequence_heads * nseq * args.value_split,
                   mean_ms=mean, min_ms=mn, max_ms=mx,
                   sd_ms=sd,
                   token_heads_per_ms=args.sequence_total_t * args.sequence_heads / mean)
        rows.append(row)
        print(row, flush=True)
        del run
        torch.cuda.empty_cache()

    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
