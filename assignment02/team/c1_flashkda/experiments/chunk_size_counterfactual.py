"""CHUNK=16/32/64 numerical-range and Neumann-inverse microbench.

This is deliberately separate from the production kernel.  It holds the total
sequence length fixed, uses the same product-doubling Neumann construction as
FlashKDA K1, and reports both per-chunk and fixed-work costs.
"""

import argparse
import csv
import math

import torch


D = 128
TOTAL_TOKENS = 65536
LOWER_BOUND = -5.0


def fast_neumann(l_mat: torch.Tensor) -> torch.Tensor:
    """Return (I-L)^-1 for strictly lower triangular L by power doubling."""
    c = l_mat.shape[-1]
    eye = torch.eye(c, device=l_mat.device, dtype=l_mat.dtype).expand_as(l_mat)
    inv = eye + l_mat
    power = l_mat @ l_mat
    covered = 2
    while covered < c:
        inv = inv + inv @ power
        covered *= 2
        if covered < c:
            power = power @ power
    return inv


def time_ms(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / iters


@torch.inference_mode()
def run_chunk(chunk: int, seed: int):
    # Worst legal transformed gate approaches -5.  FlashKDA converts natural
    # log gates to log2 before ex2.approx.ftz.f32; torch.exp2 on CUDA provides
    # the same float32 range test, while the companion CUDA microbench records
    # the exact PTX instruction result.
    steps = torch.arange(1, chunk + 1, device="cuda", dtype=torch.float32)
    cumsum_ln = LOWER_BOUND * steps
    decay = torch.exp2(cumsum_ln * math.log2(math.e))
    restore = torch.exp2(-cumsum_ln * math.log2(math.e))
    decay_bf16 = decay.to(torch.bfloat16)
    restore_bf16 = restore.to(torch.bfloat16)

    # A 16-token anchor keeps every local exponent in [-80, 0].  This checks
    # exponent feasibility only; it does not claim that a C32/C64 kernel has
    # implemented the corresponding state rescaling.
    local_pos = (torch.arange(chunk, device="cuda", dtype=torch.float32) % 16) + 1
    local_ln = LOWER_BOUND * local_pos
    local_decay = torch.exp2(local_ln * math.log2(math.e)).to(torch.bfloat16)
    local_restore = torch.exp2(-local_ln * math.log2(math.e)).to(torch.bfloat16)

    batch = TOTAL_TOKENS // chunk
    gen = torch.Generator(device="cuda").manual_seed(seed + chunk)
    # Keep L comfortably bounded, as required by the production derivation,
    # while retaining a nontrivial inverse.  The strict lower triangle makes
    # L**chunk exactly zero in exact arithmetic.
    l64 = torch.randn((batch, chunk, chunk), generator=gen, device="cuda",
                      dtype=torch.float64) * 0.02
    l64 = torch.tril(l64, diagonal=-1)
    l16 = l64.to(torch.float16)

    measured_ms = time_ms(lambda: fast_neumann(l16))
    got = fast_neumann(l16).double()
    ref = fast_neumann(l64)
    diff = got - ref
    rmse = torch.sqrt(torch.mean(diff * diff))
    rel_rmse = rmse / torch.sqrt(torch.mean(ref * ref)).clamp_min(1e-30)

    return {
        "chunk": chunk,
        "total_tokens": TOTAL_TOKENS,
        "batch_chunks": batch,
        "worst_decay_last_fp32": decay[-1].item(),
        "worst_restore_last_fp32": restore[-1].item(),
        "decay_zero_fp32": int((decay == 0).sum().item()),
        "restore_inf_fp32": int(torch.isinf(restore).sum().item()),
        "decay_zero_bf16": int((decay_bf16 == 0).sum().item()),
        "restore_inf_bf16": int(torch.isinf(restore_bf16).sum().item()),
        "first_bad_token": next((i + 1 for i in range(chunk)
                                 if decay_bf16[i] == 0 or torch.isinf(restore_bf16[i])), 0),
        "anchor16_bad_values": int(((local_decay == 0) | torch.isinf(local_restore)).sum().item()),
        "inverse_fixed_work_ms": measured_ms,
        "inverse_us_per_chunk": measured_ms * 1000.0 / batch,
        "inverse_rel_rmse_fp16_vs_fp64": rel_rmse.item(),
        "inverse_max_abs_fp16_vs_fp64": diff.abs().max().item(),
        "seed": seed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="chunk_size_counterfactual_b300.csv")
    ap.add_argument("--seed", type=int, default=20260911)
    args = ap.parse_args()
    props = torch.cuda.get_device_properties(0)
    print(f"device={props.name} cc={props.major}.{props.minor} sms={props.multi_processor_count}")
    rows = [run_chunk(c, args.seed) for c in (16, 32, 64)]
    for row in rows:
        print(row, flush=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
