"""Extended BF16-state counterfactual for FlashKDA discussion point 5."""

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
    delta = r - g
    abs_delta = delta.abs()
    rmse = torch.sqrt(torch.mean(delta * delta))
    base = torch.sqrt(torch.mean(g * g)).clamp_min(1e-30)
    return {
        "rmse_ratio": (rmse / base).item(),
        "mean_abs": abs_delta.mean().item(),
        "p99_abs": torch.quantile(abs_delta, 0.99).item(),
        "max_abs": abs_delta.max().item(),
        "cosine": F.cosine_similarity(g, r, dim=0).item(),
        "gold_norm": torch.linalg.vector_norm(g).item(),
        "rounded_norm": torch.linalg.vector_norm(r).item(),
        "nonfinite": int((~torch.isfinite(r)).sum().item()),
    }


def make_gate(profile, shape):
    if profile == "weak":
        raw = torch.full(shape, -8.0, device="cuda", dtype=torch.float64)
    elif profile == "mid":
        raw = torch.zeros(shape, device="cuda", dtype=torch.float64)
    elif profile == "strong":
        raw = torch.full(shape, 8.0, device="cuda", dtype=torch.float64)
    elif profile == "random":
        raw = torch.randn(shape, device="cuda", dtype=torch.float64)
    elif profile == "alternating":
        token = torch.arange(shape[1], device="cuda")
        values = torch.where((token % 2) == 0, -8.0, 8.0).double()
        raw = values[None, :, None, None].expand(shape)
    else:
        raise ValueError(profile)
    return LOWER_BOUND * torch.sigmoid(raw)


def make_beta(profile, shape):
    if profile == "random":
        return torch.randn(shape, device="cuda", dtype=torch.float64).sigmoid()
    value = {"near_zero": 1e-4, "near_one": 1.0 - 1e-4}[profile]
    return torch.full(shape, value, device="cuda", dtype=torch.float64)


@torch.inference_mode()
def run_case(T, gate_profile, beta_profile, init_scale, seed, handoff_every=0):
    torch.manual_seed(seed)
    shape = (1, T, 1, D)
    q = torch.randn(shape, device="cuda", dtype=torch.float64)
    k = torch.randn(shape, device="cuda", dtype=torch.float64)
    v = torch.randn(shape, device="cuda", dtype=torch.float64)
    g = make_gate(gate_profile, shape)
    beta = make_beta(beta_profile, (1, T, 1))
    init = torch.randn((1, 1, D, D), device="cuda", dtype=torch.float64) * init_scale
    state = torch.cat([init, init], dim=0)
    out_gold, out_round, curve = [], [], []
    handoffs = 0

    for t0 in range(0, T, CHUNK):
        t1 = min(T, t0 + CHUNK)
        sl = slice(t0, t1)
        dup = lambda x: x[:, sl].expand(2, -1, -1, -1).contiguous()
        out, state = fused_recurrent_kda(
            q=dup(q), k=dup(k), v=dup(v), g=dup(g),
            beta=beta[:, sl].expand(2, -1, -1).contiguous(),
            A_log=None, dt_bias=None, scale=1.0 / math.sqrt(D),
            initial_state=state, output_final_state=True,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=False, lower_bound=None,
            transpose_state_layout=True,
        )
        out_gold.append(out[0:1])
        out_round.append(out[1:2])
        state = torch.stack([state[0], state[1].to(torch.bfloat16).to(torch.float64)])
        if handoff_every and t1 % handoff_every == 0 and t1 < T:
            # Exercise final-state serialization and re-ingestion explicitly.
            packed = state[1].to(torch.bfloat16).cpu()
            state = torch.stack([state[0], packed.cuda().to(torch.float64)])
            handoffs += 1
        if t1 % 8192 == 0 or t1 == T:
            st = stats(state[0], state[1])
            curve.append(f"{t1}:{st['rmse_ratio']:.6e}:{st['max_abs']:.6e}")

    output_gold = torch.cat(out_gold, dim=1)
    output_round = torch.cat(out_round, dim=1)
    row = {
        "T": T,
        "gate_profile": gate_profile,
        "beta_profile": beta_profile,
        "init_scale": init_scale,
        "seed": seed,
        "handoff_every": handoff_every,
        "handoff_count": handoffs,
    }
    row.update({f"output_{k}": v for k, v in stats(output_gold, output_round).items()})
    row.update({f"state_{k}": v for k, v in stats(state[0], state[1]).items()})
    row["state_curve"] = ";".join(curve)
    return row


def case_matrix():
    cases = []
    for seed in (20260911, 20260912, 20260913):
        cases.extend([
            (32768, "weak", "random", 1.0, seed, 0),
            (32768, "random", "random", 1.0, seed, 0),
            (32768, "alternating", "random", 1.0, seed, 0),
        ])
    cases.extend([
        (32768, "weak", "near_zero", 1.0, 20260911, 0),
        (32768, "weak", "near_one", 1.0, 20260911, 0),
        (32768, "random", "near_zero", 1.0, 20260911, 0),
        (32768, "random", "near_one", 1.0, 20260911, 0),
        (32768, "weak", "random", 1.0, 20260911, 4096),
        (32768, "random", "random", 1.0, 20260911, 4096),
        (131072, "weak", "random", 1.0, 20260911, 0),
        (131072, "random", "random", 1.0, 20260911, 0),
        (1024, "weak", "random", 100.0, 20260911, 0),
    ])
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="state_rounding_extended_b300.csv")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    props = torch.cuda.get_device_properties(0)
    print(f"device={props.name} cc={props.major}.{props.minor} sms={props.multi_processor_count}")
    cases = [(1024, "random", "random", 1.0, 1, 0)] if args.smoke else case_matrix()
    rows = []
    for index, case in enumerate(cases, 1):
        print(f"case={index}/{len(cases)} args={case}", flush=True)
        row = run_case(*case)
        print(row, flush=True)
        rows.append(row)
        torch.cuda.empty_cache()
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
