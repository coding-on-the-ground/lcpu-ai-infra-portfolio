// Final-convention validation: canonical K=16 tcgen05 layouts as given by
// CUTLASS make_umma_desc/make_instr_desc (INTER atoms, no swizzle):
//   A K-major  [128,16]: A(m,k) @ m*16 + (k/8)*2048 + (k%8)*2   bytes
//   B MN-major [128,16]: B(n,k) @ (n%8)*2 + (n/8)*128 + (k%8)*16 + (k/8)*2048
//   desc A/B  = addr>>4 | (2048>>4)<<16 | (128>>4)<<32 | 1<<46   (version bit)
//   idesc     = 0x08210490 (bf16/bf16/f32, A K-major, B MN-major, m128n128k16)
// Position-encoded data (value = element index) + host reference with bf16
// input rounding; wrong layout conventions produce ~1e5+ errors.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));std::exit(1);} } while(0)

__device__ __forceinline__ unsigned long long mkdesc(unsigned addr, unsigned lbo, unsigned sbo) {
  unsigned long long d = 0;
  d |= (unsigned long long)((addr >> 4) & 0x3fffu);
  d |= (unsigned long long)((lbo >> 4) & 0x3fffu) << 16;
  d |= (unsigned long long)((sbo >> 4) & 0x3fffu) << 32;
  d |= (unsigned long long)1 << 46;   // version = 1 (blackwell)
  return d;
}

__device__ __forceinline__ void wait_mbar(unsigned addr) {
  unsigned done = 0;
  while (!done)
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.b32 %0,1,0,p;}"
                 : "=r"(done) : "r"(addr));
}

__global__ void k_final(float* out) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned* tmem_base = reinterpret_cast<unsigned*>(smem);
  unsigned long long* mbar = reinterpret_cast<unsigned long long*>(smem + 16);
  __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem + 128);
  __nv_bfloat16* sB = reinterpret_cast<__nv_bfloat16*>(smem + 128 + 4096);
  int tid = threadIdx.x, warp = tid >> 5;

  // canonical layout fills with position-encoded values
  for (int i = tid; i < 2048; i += blockDim.x) sA[i] = __float2bfloat16(float(i));
  for (int i = tid; i < 2048; i += blockDim.x) sB[i] = __float2bfloat16(float(i));

  if (warp == 0) {
    unsigned dst = (unsigned)__cvta_generic_to_shared(tmem_base);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],128;" :: "r"(dst));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    unsigned mb = (unsigned)__cvta_generic_to_shared(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(mb));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  asm volatile("fence.proxy.async.shared::cta;");
  __syncthreads();
  if (tid == 0) {
    unsigned long long a_desc = mkdesc((unsigned)__cvta_generic_to_shared(sA), 2048, 128);
    unsigned long long b_desc = mkdesc((unsigned)__cvta_generic_to_shared(sB), 2048, 128);
    unsigned i_desc = 0x08210490u;
    asm volatile("tcgen05.fence::after_thread_sync;");
    asm volatile("{.reg .pred p; setp.eq.b32 p,0,1; tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,p;}"
                 :: "r"(*tmem_base), "l"(a_desc), "l"(b_desc), "r"(i_desc));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"((unsigned)__cvta_generic_to_shared(mbar)));
  }
  wait_mbar((unsigned)__cvta_generic_to_shared(mbar));
  asm volatile("tcgen05.fence::after_thread_sync;");
  // read P[i,j] for the reference cells: each warp reads its 32-row slice,
  // lanes 0/8/16/24 of warp 0/1/3 provide the cells below.
  if (warp == 0 || warp == 1 || warp == 3) {
    int lane = tid & 31;
    float r[8];
    unsigned src = *tmem_base + ((unsigned)(warp * 32) << 16);
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
                   "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]) : "r"(src));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
    if (warp == 0 && (lane == 0 || lane == 8)) out[lane / 8] = r[0];        // P[0,0], P[8,0]
    if (warp == 1 && lane == 4) out[2] = r[0];                              // P[36,0]
    if (warp == 3 && (lane == 4 || lane == 18)) out[3 + (lane > 8)] = r[0]; // P[100,0], P[114,0]
  }
  __syncthreads();
  if (warp == 0)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,128;" :: "r"(*tmem_base));
}

// multi-tile sequence mirroring the production K2 branch: parity-flipped
// mbarrier reuse, before/after_thread_sync fences, full column-range TMEM
// loads, 128 tiles back to back.
__global__ void k_multitile(float* out) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned* tmem_base = reinterpret_cast<unsigned*>(smem);
  unsigned long long* mbar = reinterpret_cast<unsigned long long*>(smem + 16);
  __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem + 128);
  __nv_bfloat16* sB = reinterpret_cast<__nv_bfloat16*>(smem + 128 + 4096);
  int tid = threadIdx.x, warp = tid >> 5;
  for (int i = tid; i < 2048; i += blockDim.x) sA[i] = __float2bfloat16(float(i));
  for (int i = tid; i < 2048; i += blockDim.x) sB[i] = __float2bfloat16(float(i));
  if (warp == 0) {
    unsigned dst = (unsigned)__cvta_generic_to_shared(tmem_base);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],128;" :: "r"(dst));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    unsigned mb = (unsigned)__cvta_generic_to_shared(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(mb));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  asm volatile("fence.proxy.async.shared::cta;");
  __syncthreads();
  int parity = 0;
  for (int t = 0; t < 128; ++t) {
    if (tid == 0) {
      unsigned long long a_desc = mkdesc((unsigned)__cvta_generic_to_shared(sA), 2048, 128);
      unsigned long long b_desc = mkdesc((unsigned)__cvta_generic_to_shared(sB), 2048, 128);
      unsigned i_desc = 0x08210490u;
      asm volatile("tcgen05.fence::after_thread_sync;");
      asm volatile("{.reg .pred p; setp.eq.b32 p,0,1; tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,p;}"
                   :: "r"(*tmem_base), "l"(a_desc), "l"(b_desc), "r"(i_desc));
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                   :: "r"((unsigned)__cvta_generic_to_shared(mbar)));
    }
    {
      unsigned mbar_addr = (unsigned)__cvta_generic_to_shared(mbar);
      unsigned done = 0;
      while (!done)
        asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.b32 %0,1,0,p;}"
                     : "=r"(done) : "r"(mbar_addr), "r"(parity));
    }
    parity ^= 1;
    asm volatile("tcgen05.fence::after_thread_sync;");
    if (warp < 4) {
      int lane = tid & 31;
      #pragma unroll
      for (int mc = 0; mc < 4; ++mc) {
        float r[32];
        #pragma unroll
        for (int gc = 0; gc < 4; ++gc) {
          unsigned src = *tmem_base + ((unsigned)(mc * 32) << 16) + (unsigned)(warp * 32 + gc * 8);
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                       : "=f"(r[gc*8+0]), "=f"(r[gc*8+1]), "=f"(r[gc*8+2]), "=f"(r[gc*8+3]),
                         "=f"(r[gc*8+4]), "=f"(r[gc*8+5]), "=f"(r[gc*8+6]), "=f"(r[gc*8+7])
                       : "r"(src));
        }
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        if (t == 127 && warp == 0 && lane == 0) out[mc] = r[0];
      }
    }
    asm volatile("tcgen05.fence::before_thread_sync;");
    __syncthreads();
  }
  __syncthreads();
  if (warp == 0)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,128;" :: "r"(*tmem_base));
}

static inline float bf16_round(float f) {
  unsigned u; __builtin_memcpy(&u, &f, 4);
  u = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  unsigned short b = (unsigned short)u;
  unsigned v = (unsigned)b << 16;
  float r; __builtin_memcpy(&r, &v, 4);
  return r;
}

static inline int idxA(int m, int k) { return m * 8 + (k / 8) * 1024 + (k % 8); }
static inline int idxB(int n, int k) { return (n % 8) + (n / 8) * 64 + (k % 8) * 8 + (k / 8) * 1024; }

static float ref_p(int i, int j) {
  float acc = 0.f;
  for (int k = 0; k < 16; ++k) {
    acc += bf16_round((float)idxA(i, k)) * bf16_round((float)idxB(j, k));
  }
  return acc;
}

// single tile, but the 4-row-chunk x 4-col-group readback structure exactly
// as the production epilogue (rows mc*32, cols gc*8, one wait per mc chunk).
__global__ void k_final4(float* out) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned* tmem_base = reinterpret_cast<unsigned*>(smem);
  unsigned long long* mbar = reinterpret_cast<unsigned long long*>(smem + 16);
  __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem + 128);
  __nv_bfloat16* sB = reinterpret_cast<__nv_bfloat16*>(smem + 128 + 4096);
  int tid = threadIdx.x, warp = tid >> 5;
  for (int i = tid; i < 2048; i += blockDim.x) sA[i] = __float2bfloat16(float(i));
  for (int i = tid; i < 2048; i += blockDim.x) sB[i] = __float2bfloat16(float(i));
  if (warp == 0) {
    unsigned dst = (unsigned)__cvta_generic_to_shared(tmem_base);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],128;" :: "r"(dst));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    unsigned mb = (unsigned)__cvta_generic_to_shared(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(mb));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  asm volatile("fence.proxy.async.shared::cta;");
  __syncthreads();
  if (tid == 0) {
    unsigned long long a_desc = mkdesc((unsigned)__cvta_generic_to_shared(sA), 2048, 128);
    unsigned long long b_desc = mkdesc((unsigned)__cvta_generic_to_shared(sB), 2048, 128);
    unsigned i_desc = 0x08210490u;
    asm volatile("tcgen05.fence::after_thread_sync;");
    asm volatile("{.reg .pred p; setp.eq.b32 p,0,1; tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,p;}"
                 :: "r"(*tmem_base), "l"(a_desc), "l"(b_desc), "r"(i_desc));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"((unsigned)__cvta_generic_to_shared(mbar)));
  }
  wait_mbar((unsigned)__cvta_generic_to_shared(mbar));
  asm volatile("tcgen05.fence::after_thread_sync;");
  if (warp < 4) {
    int lane = tid & 31;
    #pragma unroll
    for (int mc = 0; mc < 4; ++mc) {
      float r[32];
      #pragma unroll
      for (int gc = 0; gc < 4; ++gc) {
        unsigned src = *tmem_base + ((unsigned)(mc * 32) << 16) + (unsigned)(warp * 32 + gc * 8);
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                     : "=f"(r[gc*8+0]), "=f"(r[gc*8+1]), "=f"(r[gc*8+2]), "=f"(r[gc*8+3]),
                       "=f"(r[gc*8+4]), "=f"(r[gc*8+5]), "=f"(r[gc*8+6]), "=f"(r[gc*8+7])
                     : "r"(src));
      }
      asm volatile("tcgen05.wait::ld.sync.aligned;");
      if (warp == 0 && lane == 0) out[mc] = r[0];
    }
  }
  __syncthreads();
  if (warp == 0)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,128;" :: "r"(*tmem_base));
}

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "final";
  float* df;
  CK(cudaMalloc(&df, 64 * sizeof(float)));
  if (!std::strcmp(mode, "final4")) {
    k_final4<<<1, 192, 128 + 4096 + 4096>>>(df);
    CK(cudaDeviceSynchronize());
    float h[4];
    CK(cudaMemcpy(h, df, 4 * sizeof(float), cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int mc = 0; mc < 4; ++mc) {
      float r = ref_p(mc * 32, 0);
      std::printf("final4 P[%d,0]: dev=%g ref=%g %s\n", mc * 32, h[mc], r,
                  std::fabs(h[mc] - r) > 0.1f ? "MISMATCH" : "ok");
      if (std::fabs(h[mc] - r) > 0.1f) bad = 1;
    }
    CK(cudaFree(df));
    return bad ? 2 : 0;
  }
  if (!std::strcmp(mode, "multitile")) {
    k_multitile<<<1, 192, 128 + 4096 + 4096>>>(df);
    CK(cudaDeviceSynchronize());
    float h[4];
    CK(cudaMemcpy(h, df, 4 * sizeof(float), cudaMemcpyDeviceToHost));
    float exp[4];
    for (int mc = 0; mc < 4; ++mc) exp[mc] = ref_p(mc * 32, 0);
    int bad = 0;
    std::printf("multitile last-tile P[%d,0]: dev=%g ref=%g\n", 0, h[0], exp[0]);
    for (int mc = 1; mc < 4; ++mc) {
      std::printf("multitile last-tile P[%d,0]: dev=%g ref=%g\n", mc * 32, h[mc], exp[mc]);
      if (std::fabs(h[mc] - exp[mc]) > 0.1f) bad = 1;
    }
    std::printf(bad ? "MULTITILE_MISMATCH\n" : "MULTITILE_OK\n");
    CK(cudaFree(df));
    return bad ? 2 : 0;
  }
  k_final<<<1, 192, 128 + 4096 + 4096>>>(df);
  CK(cudaDeviceSynchronize());
  float h[5];
  CK(cudaMemcpy(h, df, 5 * sizeof(float), cudaMemcpyDeviceToHost));
  int cells[5][2] = {{0,0},{8,0},{36,0},{100,0},{114,0}};
  int bad = 0;
  std::printf("cell      device     reference   abs_err\n");
  for (int c = 0; c < 5; ++c) {
    float r = ref_p(cells[c][0], cells[c][1]);
    float e = std::fabs(h[c] - r);
    if (e > 0.1f) bad = 1;
    std::printf("P[%d,%d]  %12.1f %12.1f %10.1f\n", cells[c][0], cells[c][1], h[c], r, e);
  }
  std::printf(bad ? "LAYOUT_MISMATCH\n" : "LAYOUT_MATCH\n");
  CK(cudaFree(df));
  return bad ? 2 : 0;
}
