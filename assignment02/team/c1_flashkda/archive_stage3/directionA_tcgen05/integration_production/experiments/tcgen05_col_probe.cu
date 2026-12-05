// Validate the tcgen05.ld column-field addressing: read P[i, j] for several
// row/col combinations with explicitly distinct, unconditionally-consumed
// loads (no loops, no guards, so the compiler cannot fold them).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));std::exit(1);} } while(0)

__device__ __forceinline__ unsigned long long mkdesc(unsigned addr, unsigned lbo, unsigned sbo) {
  unsigned long long d = 0;
  d |= (unsigned long long)((addr >> 4) & 0x3fffu);
  d |= (unsigned long long)((lbo >> 4) & 0x3fffu) << 16;
  d |= (unsigned long long)((sbo >> 4) & 0x3fffu) << 32;
  d |= (unsigned long long)1 << 46;
  return d;
}

__device__ __forceinline__ void wait_mbar(unsigned addr) {
  unsigned done = 0;
  while (!done)
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.b32 %0,1,0,p;}"
                 : "=r"(done) : "r"(addr));
}

__global__ void k_colprobe(float* out) {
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
  // warp 0 only: eight explicit lds; every output lands in a distinct global
  // slot, so nothing is dead and nothing can be merged.
  if (warp == 0) {
    int lane = tid & 31;
    float r0[8], r1[8], r2[8], r3[8], r4[8], r5[8], r6[8], r7[8];
    unsigned base = *tmem_base;
    unsigned s0 = base + 0u;                       // row 0, col 0
    unsigned s1 = base + 8u;                       // row 0, col 8
    unsigned s2 = base + 16u;                      // row 0, col 16
    unsigned s3 = base + 24u;                      // row 0, col 24
    unsigned s4 = base + ((unsigned)32 << 16) + 8u;   // row 32, col 8
    unsigned s5 = base + ((unsigned)32 << 16) + 16u;  // row 32, col 16
    unsigned s6 = base + ((unsigned)96 << 16) + 24u;  // row 96, col 24
    unsigned s7 = base + ((unsigned)96 << 16) + 127u & ~7u;  // row 96, col 120
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(r0[0]),"=f"(r0[1]),"=f"(r0[2]),"=f"(r0[3]),"=f"(r0[4]),"=f"(r0[5]),"=f"(r0[6]),"=f"(r0[7]) : "r"(s0));
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(r1[0]),"=f"(r1[1]),"=f"(r1[2]),"=f"(r1[3]),"=f"(r1[4]),"=f"(r1[5]),"=f"(r1[6]),"=f"(r1[7]) : "r"(s1));
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(r2[0]),"=f"(r2[1]),"=f"(r2[2]),"=f"(r2[3]),"=f"(r2[4]),"=f"(r2[5]),"=f"(r2[6]),"=f"(r2[7]) : "r"(s2));
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(r3[0]),"=f"(r3[1]),"=f"(r3[2]),"=f"(r3[3]),"=f"(r3[4]),"=f"(r3[5]),"=f"(r3[6]),"=f"(r3[7]) : "r"(s3));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(r4[0]),"=f"(r4[1]),"=f"(r4[2]),"=f"(r4[3]),"=f"(r4[4]),"=f"(r4[5]),"=f"(r4[6]),"=f"(r4[7]) : "r"(s4));
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(r5[0]),"=f"(r5[1]),"=f"(r5[2]),"=f"(r5[3]),"=f"(r5[4]),"=f"(r5[5]),"=f"(r5[6]),"=f"(r5[7]) : "r"(s5));
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(r6[0]),"=f"(r6[1]),"=f"(r6[2]),"=f"(r6[3]),"=f"(r6[4]),"=f"(r6[5]),"=f"(r6[6]),"=f"(r6[7]) : "r"(s6));
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(r7[0]),"=f"(r7[1]),"=f"(r7[2]),"=f"(r7[3]),"=f"(r7[4]),"=f"(r7[5]),"=f"(r7[6]),"=f"(r7[7]) : "r"(s7));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
    // unconditional distinct stores (lane varies the slot)
    out[lane * 8 + 0] = r0[0]; out[lane * 8 + 1] = r1[0];
    out[lane * 8 + 2] = r2[0]; out[lane * 8 + 3] = r3[0];
    out[lane * 8 + 4] = r4[0]; out[lane * 8 + 5] = r5[0];
    out[lane * 8 + 6] = r6[0]; out[lane * 8 + 7] = r7[0];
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
  for (int k = 0; k < 16; ++k) acc += bf16_round((float)idxA(i, k)) * bf16_round((float)idxB(j, k));
  return acc;
}

int main() {
  float* df;
  CK(cudaMalloc(&df, 32 * 8 * sizeof(float)));
  k_colprobe<<<1, 192, 128 + 4096 + 4096>>>(df);
  CK(cudaDeviceSynchronize());
  float h[32 * 8];
  CK(cudaMemcpy(h, df, 32 * 8 * sizeof(float), cudaMemcpyDeviceToHost));
  // lane l reads row l; probe cells: (row, col) = (l, 0/8/16/24), (32+l, 8/16), (96+l, 24/120)
  struct Cell { int row, col, slot; };
  Cell cells[8] = {{0,0,0},{0,8,1},{0,16,2},{0,24,3},{32,8,4},{32,16,5},{96,24,6},{96,120,7}};
  int bad = 0;
  std::printf("cell      device     reference   abs_err\n");
  for (int c = 0; c < 8; ++c) {
    int lane = cells[c].row % 32;   // row within the warp's 32-row block
    float dev = h[lane * 8 + cells[c].slot];
    float ref = ref_p(cells[c].row, cells[c].col);
    float e = std::fabs(dev - ref);
    if (e > 0.1f) bad = 1;
    std::printf("P[%d,%d]  %12.1f %12.1f %10.1f\n", cells[c].row, cells[c].col, dev, ref, e);
  }
  std::printf(bad ? "COL_ADDR_MISMATCH\n" : "COL_ADDR_OK\n");
  CK(cudaFree(df));
  return bad ? 2 : 0;
}
