"""Quantify an exact affine-scan reformulation of the chunk recurrence.

For one chunk, after folding beta into P = INV @ diag(beta):

  U   = P @ (V - Kd @ S) = U0 - W @ S
  S'  = diag(g) @ S + Kr.T @ U = A @ S + B
  O   = Qd @ S + M @ U          = E @ S + F

where W=P@Kd, A=diag(g)-Kr.T@W, B=Kr.T@U0,
E=Qd-M@W and F=M@U0.  Chunk transitions can therefore be composed with an
associative scan.  This removes the serial state chain but introduces D^3
matrix composition.  The script validates the identity and times the dominant
batched D x D composition on the target GPU; it is a feasibility experiment,
not a production implementation.
"""
import argparse
import math

import torch


def compose(a2, b2, a1, b1):
    """Return (a2,b2) o (a1,b1)."""
    return a2 @ a1, a2 @ b1 + b2


def correctness(device):
    torch.manual_seed(7)
    chunks, c, d = 16, 4, 24
    dtype = torch.float64
    s0 = torch.randn(d, d, device=device, dtype=dtype) * 0.05
    transitions = []
    direct_states = [s0]
    direct_out = []
    s = s0
    for _ in range(chunks):
        # Small factors keep this synthetic recurrence stable while exercising
        # every algebraic term in the real KDA chunk equations.
        p = torch.eye(c, device=device, dtype=dtype) + torch.randn(c, c, device=device, dtype=dtype) * 0.01
        kd = torch.randn(c, d, device=device, dtype=dtype) * 0.03
        kr = torch.randn(c, d, device=device, dtype=dtype) * 0.03
        v = torch.randn(c, d, device=device, dtype=dtype) * 0.1
        qd = torch.randn(c, d, device=device, dtype=dtype) * 0.03
        m = torch.tril(torch.randn(c, c, device=device, dtype=dtype) * 0.02)
        g = torch.empty(d, device=device, dtype=dtype).uniform_(0.92, 0.999)

        u0 = p @ v
        w = p @ kd
        a = torch.diag(g) - kr.T @ w
        b = kr.T @ u0
        e = qd - m @ w
        f = m @ u0

        u = p @ (v - kd @ s)
        direct_out.append(qd @ s + m @ u)
        s = torch.diag(g) @ s + kr.T @ u
        direct_states.append(s)
        transitions.append((a, b, e, f))

    a_prefix = torch.eye(d, device=device, dtype=dtype)
    b_prefix = torch.zeros(d, d, device=device, dtype=dtype)
    max_state = 0.0
    max_out = 0.0
    for i, (a, b, e, f) in enumerate(transitions):
        out = e @ (a_prefix @ s0 + b_prefix) + f
        max_out = max(max_out, (out - direct_out[i]).abs().max().item())
        a_prefix, b_prefix = compose(a, b, a_prefix, b_prefix)
        max_state = max(max_state, (a_prefix @ s0 + b_prefix - direct_states[i + 1]).abs().max().item())
    return max_state, max_out


def timed_compose(batch, d, dtype, warmup, iters, device):
    torch.manual_seed(11)
    # Scale inputs so repeated allocations and the bmm itself are finite.
    a1 = torch.randn(batch, d, d, device=device, dtype=dtype) * 0.01
    a2 = torch.randn(batch, d, d, device=device, dtype=dtype) * 0.01
    # B is D x D because all D value columns travel through the same state
    # transition.  A composition therefore costs two D x D GEMMs, not one
    # GEMM plus a matrix-vector product.
    b1 = torch.randn(batch, d, d, device=device, dtype=dtype) * 0.01
    b2 = torch.randn(batch, d, d, device=device, dtype=dtype) * 0.01

    def run():
        c = torch.bmm(a2, a1)
        e = torch.bmm(a2, b1) + b2
        return c, e

    for _ in range(warmup):
        c, e = run()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        c, e = run()
        ends[i].record()
    torch.cuda.synchronize()
    ms = sorted(s.elapsed_time(e_) for s, e_ in zip(starts, ends))
    # Keep results live until timing has completed.
    checksum = float(c[0, 0, 0]) + float(e[0, 0, 0])
    return sum(ms) / len(ms), ms[len(ms) // 2], checksum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, nargs="+", default=[12, 96])
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    device = "cuda"
    print("device", torch.cuda.get_device_name(0))
    se, oe = correctness(device)
    print(f"AFFINE_IDENTITY state_max_abs={se:.3e} output_max_abs={oe:.3e}")

    chunks = math.ceil(args.tokens / args.chunk)
    for h in args.heads:
        first_level_pairs = h * (chunks // 2)
        # A work-efficient Blelloch scan performs 2*(chunks-1) affine
        # compositions per chain.  Estimate from the largest, most efficient
        # level; this is deliberately an optimistic arithmetic lower bound.
        mean, median, checksum = timed_compose(
            first_level_pairs, args.d, torch.bfloat16,
            args.warmup, args.iters, device)
        factor = (2 * h * (chunks - 1)) / first_level_pairs
        matrix_bytes = 2 * h * chunks * args.d * args.d * 2
        print(
            f"AFFINE_SCAN H={h} chunks={chunks} first_pairs={first_level_pairs} "
            f"first_level_mean_ms={mean:.4f} median_ms={median:.4f} "
            f"optimistic_full_scan_ms={mean*factor:.4f} "
            f"transition_storage_GiB={matrix_bytes/2**30:.3f} checksum={checksum:.6g}"
        )


if __name__ == "__main__":
    main()
