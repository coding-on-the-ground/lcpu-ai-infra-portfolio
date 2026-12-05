"""CHUNK=32 anchored torch reference for FlashKDA KDA_CHUNK=32 builds.

Mirrors the kernel's C32 arithmetic exactly, including:
  - 16-token exponent anchors: gt0 = e^{C1}, gt0inv = e^{-C1}, gt1 = e^{loc_last}
  - anchor factors applied to kd/qd (half 1), ki (half 1), kr (half 0)
  - block structure of the 32x32 chunk matrices: L11/L21/L22, M11/M21/M22
  - block-triangular inverse: two 16x16 Neumann inverses + INV21 = -INV22@L21@INV11
  - U2 = bf16(INV22@v2') + bf16(INV21@U1); out2 = qd2@s + bf16(M21@U1) + bf16(M22@U2)
  - state decay factor g_combined = gt0 * gt1 (fp32)
"""

import torch

from torch_ref import (
    fp32_ex2_ftz, fp32_fma, l2_normalize_kernel_match, matmul_fp16acc,
    sigmoid_ext, LOG2E,
)

CHUNK = 32


def torch_ref_c32(q, k, v, g, beta, scale, out, A_log, dt_bias, lower_bound,
                  initial_state=None, final_state=None, cu_seqlens=None):
    """C32 anchored reference. Input [B, T, H, D], B==1 when cu_seqlens given."""
    assert q.dim() == 4
    B = q.shape[0]
    if cu_seqlens is not None:
        assert B == 1
    q = q.reshape(-1, *q.shape[2:])
    k = k.reshape(-1, *k.shape[2:])
    v = v.reshape(-1, *v.shape[2:])
    g = g.reshape(-1, *g.shape[2:])
    beta = beta.reshape(-1, *beta.shape[2:])
    out = out.reshape(-1, *out.shape[2:])
    if B > 1:
        T_seq = q.shape[0] // B
        cu_seqlens = torch.arange(0, B * T_seq + 1, T_seq, dtype=torch.long, device=q.device)
    _, H, D = q.shape
    device = q.device
    scale_bf16 = torch.tensor(scale, dtype=torch.bfloat16, device=device)

    q = l2_normalize_kernel_match(q)
    k = l2_normalize_kernel_match(k)

    if A_log is not None:
        assert dt_bias is not None and A_log.dtype == torch.float32
        g = g.to(torch.float32) + dt_bias.unsqueeze(0)
        a_log_exp = fp32_ex2_ftz(A_log * LOG2E).unsqueeze(0).unsqueeze(-1)
        gate_scale = lower_bound * LOG2E
        g = gate_scale * sigmoid_ext.sigmoid_tanh_fp32(a_log_exp * g)

    state_fp32 = (initial_state is not None and initial_state.dtype == torch.float32) or \
                 (final_state is not None and final_state.dtype == torch.float32)

    if cu_seqlens is None:
        T = q.shape[0]
        cu_seqlens = torch.tensor([0, T], dtype=torch.long, device=device)
    N = len(cu_seqlens) - 1

    if initial_state is not None:
        work_state = initial_state.to(torch.bfloat16).clone()
    else:
        work_state = torch.zeros(N, H, D, D, dtype=torch.bfloat16, device=device)

    for seq_idx in range(N):
        bos = cu_seqlens[seq_idx].item()
        eos = cu_seqlens[seq_idx + 1].item()
        seq_len = eos - bos
        n_chunks = (seq_len + CHUNK - 1) // CHUNK

        for chunk_idx in range(n_chunks):
            t0 = bos + chunk_idx * CHUNK
            actual_len = min(CHUNK, eos - t0)

            for h in range(H):
                g_chunk = torch.zeros(CHUNK, D, dtype=g.dtype, device=device)
                q_chunk = torch.zeros(CHUNK, D, dtype=q.dtype, device=device)
                k_chunk = torch.zeros(CHUNK, D, dtype=k.dtype, device=device)
                v_chunk = torch.zeros(CHUNK, D, dtype=v.dtype, device=device)
                beta_chunk = torch.zeros(CHUNK, dtype=beta.dtype, device=device)

                g_chunk[:actual_len] = g[t0:t0 + actual_len, h, :]
                q_chunk[:actual_len] = q[t0:t0 + actual_len, h, :]
                k_chunk[:actual_len] = k[t0:t0 + actual_len, h, :]
                v_chunk[:actual_len] = v[t0:t0 + actual_len, h, :]
                beta_chunk[:actual_len] = beta[t0:t0 + actual_len, h]

                # --- 16-token anchored local cumsum (kernel: g_smem local, g_total2 slots) ---
                g_cumsum = g_chunk.cumsum(dim=0)
                c1 = g_cumsum[15:16]                       # log2-domain half-0 total
                loc = g_cumsum - torch.cat([torch.zeros(16, D, dtype=g.dtype, device=device),
                                            g_cumsum[15:16].expand(CHUNK - 16, -1)], dim=0)
                loc_last = g_cumsum[-1:] - g_cumsum[15:16]
                gt0 = fp32_ex2_ftz(c1)                     # fp32 e^{C1}
                gt1 = fp32_ex2_ftz(loc_last)               # fp32 e^{loc_last}

                exp_loc = fp32_ex2_ftz(loc).to(torch.bfloat16)
                exp_negloc = fp32_ex2_ftz(-loc).to(torch.bfloat16)
                gt0_bf16 = gt0.to(torch.bfloat16)
                gt1_bf16 = gt1.to(torch.bfloat16)

                # All smem/workspace values are UNANCHORED (the raw half-1 ki
                # e^{-c_j} would overflow bf16).  The A_1 factor is applied:
                #  - k_inv_anchor (half-0 ki * A_1) for the L21/M21 blocks
                #  - at fragment load time in K2 for half-1 kd/qd and half-0 kr.
                k_decayed = (k_chunk * exp_loc).to(torch.bfloat16)
                q_decayed = (q_chunk * exp_loc * scale_bf16).to(torch.bfloat16)
                k_inv = (k_chunk * exp_negloc).to(torch.bfloat16)
                k_restored = (k_chunk * exp_negloc * gt1_bf16).to(torch.bfloat16)
                k_inv_anchor = (k_inv[0:16] * gt0_bf16).to(torch.bfloat16)

                kd_anchored = k_decayed.clone()
                kd_anchored[16:32] = (kd_anchored[16:32] * gt0_bf16).to(torch.bfloat16)
                qd_anchored = q_decayed.clone()
                qd_anchored[16:32] = (qd_anchored[16:32] * gt0_bf16).to(torch.bfloat16)
                kr_anchored = k_restored.clone()
                kr_anchored[0:16] = (kr_anchored[0:16] * gt0_bf16).to(torch.bfloat16)

                # --- Block L/Mqk: 16x16 blocks of the 32x32 chunk matrices ---
                L = torch.zeros(CHUNK, CHUNK, dtype=torch.float16, device=device)
                Mqk = torch.zeros(CHUNK, CHUNK, dtype=torch.bfloat16, device=device)
                def kinv_of(rb, cb):
                    # Only the cross-half lower blocks (L21, M21) carry A_1.
                    if rb == 1 and cb == 0:
                        return k_inv_anchor
                    return k_inv[cb * 16:(cb + 1) * 16]
                for rb, cb in ((0, 0), (1, 1), (1, 0)):
                    # L is built like C16: bf16 inputs, fp32 accumulate, then
                    # a single fp16 round (the kernel's mma is bf16-in f32-acc
                    # with an fp16 store op).
                    blk = torch.mm(k_decayed[rb * 16:(rb + 1) * 16],
                                   kinv_of(rb, cb).t(), out_dtype=torch.float32).to(torch.float16)
                    L[rb * 16:(rb + 1) * 16, cb * 16:(cb + 1) * 16] = blk
                for rb, cb in ((0, 0), (1, 0), (1, 1)):
                    blk = torch.matmul(q_decayed[rb * 16:(rb + 1) * 16],
                                       kinv_of(rb, cb).t())
                    Mqk[rb * 16:(rb + 1) * 16, cb * 16:(cb + 1) * 16] = blk

                beta_activated = sigmoid_ext.sigmoid_tanh_fp32(beta_chunk.to(torch.float32))
                beta_val_fp16 = beta_activated.to(torch.float16).unsqueeze(-1)
                beta_val_bf16 = beta_activated.to(torch.bfloat16).unsqueeze(-1)

                L = torch.tril(L, diagonal=-1) * beta_val_fp16
                Mqk = torch.tril(Mqk)

                INV_fp16 = torch.eye(CHUNK, dtype=torch.float16, device=device) - L

                # --- Two 16x16 Neumann inverses (kernel: warp 0 / warp 1 in parallel) ---
                # Same chain as torch_ref: INV=(I-L); INV+=INV@L2; INV+=INV@L4; INV+=INV@L8
                def neumann16(Lblk):
                    inv = torch.eye(16, dtype=torch.float16, device=device) - Lblk
                    L2 = matmul_fp16acc(Lblk, Lblk)
                    inv = inv + matmul_fp16acc(inv, L2)
                    L4 = matmul_fp16acc(L2, L2)
                    inv = inv + matmul_fp16acc(inv, L4)
                    L8 = matmul_fp16acc(L4, L4)
                    inv = inv + matmul_fp16acc(inv, L8)
                    return inv
                inv11 = neumann16(L[0:16, 0:16])
                inv22 = neumann16(L[16:32, 16:32])
                INV_fp16[0:16, 0:16] = inv11
                INV_fp16[16:32, 16:32] = inv22

                # --- Sandwich: INV21 = INV22 @ L21 @ INV11 (kernel reads bf16 blocks) ---
                L21 = L[16:32, 0:16]
                inv11_bf16 = inv11.to(torch.bfloat16)
                inv22_bf16 = inv22.to(torch.bfloat16)
                P = matmul_fp16acc(L21, inv11_bf16.to(torch.float16))
                Q = matmul_fp16acc(inv22_bf16.to(torch.float16), P)
                INV_fp16[16:32, 0:16] = Q

                INV = INV_fp16.to(torch.bfloat16)

                # --- Kernel 2 recurrence for this chunk ---
                state_slice = work_state[seq_idx, h]
                u = torch.matmul(kd_anchored, state_slice.t())
                o = torch.matmul(qd_anchored, state_slice.t())

                vp = (v_chunk - u) * beta_val_bf16
                U1 = torch.matmul(INV[0:16, 0:16], vp[0:16])
                # Kernel rounds each block product to bf16, then adds in bf16.
                U2 = (torch.matmul(INV[16:32, 16:32], vp[16:32])
                      + torch.matmul(INV[16:32, 0:16], U1))
                U = torch.cat([U1, U2], dim=0)

                o[0:16] = o[0:16] + torch.matmul(Mqk[0:16, 0:16], U[0:16])
                o[16:32] = (o[16:32]
                            + torch.matmul(Mqk[16:32, 0:16], U[0:16])
                            + torch.matmul(Mqk[16:32, 16:32], U[16:32]))

                delta_s = torch.mm(kr_anchored.t(), U, out_dtype=torch.float32)
                g_combined = (gt0 * gt1).squeeze(0).unsqueeze(-1)
                work_state[seq_idx, h] = fp32_fma(delta_s, state_slice.to(torch.float32).t(),
                                                  g_combined).to(torch.bfloat16).t()

                out[t0:t0 + actual_len, h] = o[:actual_len]

    if final_state is not None:
        if state_fp32:
            final_state.copy_(work_state.to(torch.float32))
        else:
            final_state.copy_(work_state)
