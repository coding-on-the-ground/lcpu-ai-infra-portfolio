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

// Read one 32-column slice of this physical warp's 32-row TMEM partition.
// Keep this wrapper local instead of depending on CUTLASS' architecture
// feature macro: nvcc accepts the instruction for the sm_103 build used by
// FlashKDA, while some packaged CUTLASS revisions only enable their wrapper
// for a narrower set of SM100 feature macros.
__device__ __forceinline__ void tcgen05_ld_32x32b_x32(
    unsigned src, unsigned (&dst)[32]
) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "[%32];"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]),
          "=r"(dst[4]), "=r"(dst[5]), "=r"(dst[6]), "=r"(dst[7]),
          "=r"(dst[8]), "=r"(dst[9]), "=r"(dst[10]), "=r"(dst[11]),
          "=r"(dst[12]), "=r"(dst[13]), "=r"(dst[14]), "=r"(dst[15]),
          "=r"(dst[16]), "=r"(dst[17]), "=r"(dst[18]), "=r"(dst[19]),
          "=r"(dst[20]), "=r"(dst[21]), "=r"(dst[22]), "=r"(dst[23]),
          "=r"(dst[24]), "=r"(dst[25]), "=r"(dst[26]), "=r"(dst[27]),
          "=r"(dst[28]), "=r"(dst[29]), "=r"(dst[30]), "=r"(dst[31])
        : "r"(src));
}

// Read 128 columns x 16 rows of this physical warp's TMEM partition with a
// single 16x256b.x16 load.  Per-thread value layout (B300-verified):
//   value (d*8 + a*2 + b) = P[row = base_row + a*8 + t/4,
//                               col = base_col + 2*(t%4) + b + 8*d]
// where t = lane, d in [0,16) counts 8-column pairs.  This is exactly the
// SM90_U32x4_STSM_N C-fragment pattern for 16x16 tiles, so the readback
// feeds vectorized smem stores directly.
__device__ __forceinline__ void tcgen05_ld_16x256b_x16(
    unsigned src, unsigned (&dst)[64]
) {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63},[%64];"
        : "=r"(dst[0]),
          "=r"(dst[1]),
          "=r"(dst[2]),
          "=r"(dst[3]),
          "=r"(dst[4]),
          "=r"(dst[5]),
          "=r"(dst[6]),
          "=r"(dst[7]),
          "=r"(dst[8]),
          "=r"(dst[9]),
          "=r"(dst[10]),
          "=r"(dst[11]),
          "=r"(dst[12]),
          "=r"(dst[13]),
          "=r"(dst[14]),
          "=r"(dst[15]),
          "=r"(dst[16]),
          "=r"(dst[17]),
          "=r"(dst[18]),
          "=r"(dst[19]),
          "=r"(dst[20]),
          "=r"(dst[21]),
          "=r"(dst[22]),
          "=r"(dst[23]),
          "=r"(dst[24]),
          "=r"(dst[25]),
          "=r"(dst[26]),
          "=r"(dst[27]),
          "=r"(dst[28]),
          "=r"(dst[29]),
          "=r"(dst[30]),
          "=r"(dst[31]),
          "=r"(dst[32]),
          "=r"(dst[33]),
          "=r"(dst[34]),
          "=r"(dst[35]),
          "=r"(dst[36]),
          "=r"(dst[37]),
          "=r"(dst[38]),
          "=r"(dst[39]),
          "=r"(dst[40]),
          "=r"(dst[41]),
          "=r"(dst[42]),
          "=r"(dst[43]),
          "=r"(dst[44]),
          "=r"(dst[45]),
          "=r"(dst[46]),
          "=r"(dst[47]),
          "=r"(dst[48]),
          "=r"(dst[49]),
          "=r"(dst[50]),
          "=r"(dst[51]),
          "=r"(dst[52]),
          "=r"(dst[53]),
          "=r"(dst[54]),
          "=r"(dst[55]),
          "=r"(dst[56]),
          "=r"(dst[57]),
          "=r"(dst[58]),
          "=r"(dst[59]),
          "=r"(dst[60]),
          "=r"(dst[61]),
          "=r"(dst[62]),
          "=r"(dst[63])
        : "r"(src));
}
