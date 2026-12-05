#pragma once

// tcgen05 (SM100/103) helpers for the FlashKDA K2 Phase-6 state update.
//
// The instruction sequence (alloc/relinquish, commit->mbarrier, wait, fence,
// tcgen05.ld.32x32b.x8) and all encodings below are validated on B300 against
// a host reference (experiments/tcgen05_illegal_bisect.cu, LAYOUT_MATCH).
//
// For K=16 the canonical smem layouts are the INTER atoms (8x8, no swizzle)
// with LBO=2048B / SBO=128B:
//   A = k_restored_t [M=128, K=16], K-major:
//       A(m,k) @ m*16 + (k/8)*2048 + (k%8)*2   bytes
//   B = U             [N=128, K=16], MN-major (b_major=1):
//       B(n,k) @ (n%8)*2 + (n/8)*128 + (k%8)*16 + (k/8)*2048   bytes
// Both operands are rematerialized per tile in Phase 4.5 (the k_restored
// pipeline buffer is K_INTER-swizzled and cannot feed the mma directly).

// 64-bit shared-memory matrix descriptor for tcgen05.mma operands.
//   addr : 128B-aligned shared memory address
//   lbo  : leading dimension byte offset (2048B for the canonical K=16
//          INTER layouts: stride between the two 8-element k-halves)
//   sbo  : stride dimension byte offset (128B: stride between 8-row groups)
// Fields (CUTLASS SmemDescriptor, arch/mma_sm100_desc.hpp):
//   [13:0] addr>>4, [29:16] lbo>>4, [45:32] sbo>>4, [46] version=1 (blackwell),
//   [63:61] layout_type = 0 (SWIZZLE_NONE; the INTER atoms have no swizzle).
__device__ __forceinline__ unsigned long long tcgen05_smem_desc(
    unsigned addr, unsigned lbo, unsigned sbo) {
    unsigned long long d = 0;
    d |= (unsigned long long)((addr >> 4) & 0x3fffu);
    d |= (unsigned long long)((lbo >> 4) & 0x3fffu) << 16;
    d |= (unsigned long long)((sbo >> 4) & 0x3fffu) << 32;
    d |= (unsigned long long)1 << 46;   // version = 1
    return d;
}

// Instruction descriptor for tcgen05.mma.cta_group::1.kind::f16 with bf16
// operands and fp32 accumulation (CUTLASS UMMA::InstrDescriptor, values
// validated on B300):
//   [5:4]   c_format = 1 (F32), [9:7] a_format = 1 (BF16), [12:10] b_format = 1
//   [15]    a_major = 0 (K-major), [16] b_major = 1 (MN-major),
//   [22:17] n_dim = N/8 = 16, [28:24] m_dim = M/16 = 8.
// K=16 is implicit for the dense f16/bf16 format.
__device__ __forceinline__ unsigned tcgen05_f16_idesc(
    unsigned a_major, unsigned b_major, unsigned m, unsigned n, unsigned k) {
    return (1u << 4) | (1u << 7) | (1u << 10) |
           ((a_major & 0x1u) << 15) | ((b_major & 0x1u) << 16) |
           ((n / 8) << 17) | ((m / 16) << 24);
}

// Spin on the tcgen05.commit mbarrier until phase `parity` completes.  The
// mbarrier is initialized once with count 1; the parity flips per completed
// phase, so callers toggle `parity` after every wait.
__device__ __forceinline__ void tcgen05_mbar_wait(unsigned addr, int parity) {
    unsigned done = 0;
    while (!done) {
        asm volatile(
            "{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;"
            "selp.b32 %0,1,0,p;}"
            : "=r"(done) : "r"(addr), "r"(parity));
    }
}
