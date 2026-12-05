#!/usr/bin/env python3
"""Localize C32 prototype mismatches by switching state and update terms."""

import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "tests")
from torch_ref_c32 import torch_ref_c32
import flash_kda


def one_case(name, *, zero_state, beta_value, state_dtype=torch.bfloat16):
    torch.manual_seed(0)
    t, h, d = 32, 1, 128
    shape = (1, t, h, d)
    q = F.normalize(torch.randn(shape, device="cuda"), p=2, dim=-1).bfloat16()
    k = F.normalize(torch.randn(shape, device="cuda"), p=2, dim=-1).bfloat16()
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    beta = torch.full((1, t, h), beta_value, device="cuda", dtype=torch.bfloat16)
    a_log = torch.rand(h, device="cuda", dtype=torch.float32)
    dt_bias = torch.rand(h, d, device="cuda", dtype=torch.float32)
    init = torch.zeros((1, h, d, d), device="cuda", dtype=state_dtype)
    if not zero_state:
        init.copy_(torch.arange(h * d * d, device="cuda", dtype=torch.float32).reshape_as(init))

    outs = []
    finals = []
    for fn in (flash_kda.fwd, torch_ref_c32):
        out = torch.zeros_like(q)
        final = torch.zeros_like(init)
        fn(q, k, v, g, beta, 1 / math.sqrt(d), out,
           A_log=a_log, dt_bias=dt_bias, lower_bound=-5.0,
           initial_state=init.clone(), final_state=final)
        torch.cuda.synchronize()
        outs.append(out)
        finals.append(final)

    out_diff = (outs[0].float() - outs[1].float()).abs()
    fin_diff = (finals[0].float() - finals[1].float()).abs()
    print(
        name,
        f"out_max={out_diff.max().item():.6g}",
        f"out_first16={out_diff[:, :16].max().item():.6g}",
        f"out_second16={out_diff[:, 16:].max().item():.6g}",
        f"fin_max={fin_diff.max().item():.6g}",
        f"kernel00={outs[0][0,0,0,0].item():.6g}",
        f"ref00={outs[1][0,0,0,0].item():.6g}",
    )


one_case("zero-state/update-on", zero_state=True, beta_value=0.0)
one_case("nonzero-state/update-off", zero_state=False, beta_value=-20.0)
one_case("nonzero-state/update-on", zero_state=False, beta_value=0.0)
one_case("fp32-state/update-on", zero_state=False, beta_value=0.0,
         state_dtype=torch.float32)
