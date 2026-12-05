import argparse
import csv
import math

import torch
import torch.nn.functional as F
from fla.ops.kda import fused_recurrent_kda


D = 128
CHUNK = 16
LOWER_BOUND = -5.0


def stats(gold, rounded):
    g = gold.double().flatten()
    r = rounded.double().flatten()
    d = (r - g).abs()
    rmse = torch.sqrt(torch.mean((r - g) ** 2))
    base = torch.sqrt(torch.mean(g ** 2)).clamp_min(1e-30)
    cos = F.cosine_similarity(g, r, dim=0)
    return {
        "rmse_ratio": (rmse / base).item(),
        "mean_abs": d.mean().item(),
        "p99_abs": torch.quantile(d, 0.99).item(),
        "max_abs": d.max().item(),
        "cosine": cos.item(),
        "gold_norm": torch.linalg.vector_norm(g).item(),
        "rounded_norm": torch.linalg.vector_norm(r).item(),
        "nonfinite": int((~torch.isfinite(r)).sum().item()),
    }


@torch.inference_mode()
def run_case(T, raw_gate, init_scale, seed):
    torch.manual_seed(seed)
    shape = (1, T, 1, D)
    q = torch.randn(shape, device="cuda", dtype=torch.float64)
    k = torch.randn(shape, device="cuda", dtype=torch.float64)
    v = torch.randn(shape, device="cuda", dtype=torch.float64)
    beta = torch.randn((1, T, 1), device="cuda", dtype=torch.float64).sigmoid()
    raw_g = torch.full(shape, raw_gate, device="cuda", dtype=torch.float64)
    # A_log=0 and dt_bias=0: this isolates recurrence-state storage while
    # retaining the production gate transform.
    g = LOWER_BOUND * torch.sigmoid(raw_g)
    init = torch.randn((1, 1, D, D), device="cuda", dtype=torch.float64) * init_scale

    state = torch.cat([init, init], dim=0)  # batch0=fp64 state, batch1=bf16-rounded state
    out_gold = []
    out_round = []
    window_rows = []

    for t0 in range(0, T, CHUNK):
        t1 = min(T, t0 + CHUNK)
        sl = slice(t0, t1)
        dup = lambda x: x[:, sl].expand(2, -1, -1, -1).contiguous()
        o, state = fused_recurrent_kda(
            q=dup(q), k=dup(k), v=dup(v), g=dup(g),
            beta=beta[:, sl].expand(2, -1, -1).contiguous(),
            A_log=None, dt_bias=None, scale=1.0 / math.sqrt(D),
            initial_state=state, output_final_state=True,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=False, lower_bound=None,
            transpose_state_layout=True,
        )
        out_gold.append(o[0:1])
        out_round.append(o[1:2])
        # Only batch1 crosses a chunk boundary through bf16 storage.
        state = torch.stack([state[0], state[1].to(torch.bfloat16).to(torch.float64)])
        if t1 % 1024 == 0 or t1 == T:
            st = stats(state[0], state[1])
            window_rows.append((t1, st["rmse_ratio"], st["max_abs"]))

    og = torch.cat(out_gold, dim=1)
    ob = torch.cat(out_round, dim=1)
    result = {"T": T, "raw_gate": raw_gate, "init_scale": init_scale, "seed": seed}
    result.update({f"output_{k}": v for k, v in stats(og, ob).items()})
    result.update({f"state_{k}": v for k, v in stats(state[0], state[1]).items()})
    result["state_curve"] = ";".join(f"{t}:{r:.6e}:{m:.6e}" for t, r, m in window_rows)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="state_rounding_b300.csv")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    props = torch.cuda.get_device_properties(0)
    print(f"device={props.name} sms={props.multi_processor_count}")

    cases = [(32, 0.0, 1.0, 1)] if args.smoke else [
        (T, gate, scale, 20260910)
        for T in (1024, 8192, 32768)
        for gate in (-8.0, 0.0, 8.0)
        for scale in (0.0, 1.0, 100.0)
    ]
    rows = []
    for case in cases:
        row = run_case(*case)
        rows.append(row)
        print(row, flush=True)
        torch.cuda.empty_cache()
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
