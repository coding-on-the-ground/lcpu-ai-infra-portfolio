// GPU probe: decode the tcgen05.ld.16x256b.x16 thread -> (row,col) mapping.
// mode 0: A[m][k]=m (P[i][j]=16*i -> row-encoded); mode 1: B[n][k]=n (P=16*j).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>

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
__device__ __forceinline__ int idxA(int m, int k) { return m * 8 + (k / 8) * 1024 + (k % 8); }
__device__ __forceinline__ int idxB(int n, int k) { return (n % 8) + (n / 8) * 64 + (k % 8) * 8 + (k / 8) * 1024; }

__global__ void k16dp(unsigned* out, int mode) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned* tmem_base = reinterpret_cast<unsigned*>(smem);
  unsigned long long* mbar = reinterpret_cast<unsigned long long*>(smem + 16);
  __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem + 128);
  __nv_bfloat16* sB = reinterpret_cast<__nv_bfloat16*>(smem + 128 + 4096);
  int tid = threadIdx.x, warp = tid >> 5;
  for (int m = 0; m < 128; ++m)
    for (int k = 0; k < 16; ++k) {
      sA[idxA(m, k)] = __float2bfloat16(mode == 0 ? float(m) : 1.0f);
      sB[idxB(m, k)] = __float2bfloat16(mode == 1 ? float(m) : 1.0f);
    }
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
  if (warp == 0) {
    unsigned r[64];
    unsigned src = *tmem_base;
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},[%64];"
                 : "=r"(r[0]),
      "=r"(r[1]),
      "=r"(r[2]),
      "=r"(r[3]),
      "=r"(r[4]),
      "=r"(r[5]),
      "=r"(r[6]),
      "=r"(r[7]),
      "=r"(r[8]),
      "=r"(r[9]),
      "=r"(r[10]),
      "=r"(r[11]),
      "=r"(r[12]),
      "=r"(r[13]),
      "=r"(r[14]),
      "=r"(r[15]),
      "=r"(r[16]),
      "=r"(r[17]),
      "=r"(r[18]),
      "=r"(r[19]),
      "=r"(r[20]),
      "=r"(r[21]),
      "=r"(r[22]),
      "=r"(r[23]),
      "=r"(r[24]),
      "=r"(r[25]),
      "=r"(r[26]),
      "=r"(r[27]),
      "=r"(r[28]),
      "=r"(r[29]),
      "=r"(r[30]),
      "=r"(r[31]),
      "=r"(r[32]),
      "=r"(r[33]),
      "=r"(r[34]),
      "=r"(r[35]),
      "=r"(r[36]),
      "=r"(r[37]),
      "=r"(r[38]),
      "=r"(r[39]),
      "=r"(r[40]),
      "=r"(r[41]),
      "=r"(r[42]),
      "=r"(r[43]),
      "=r"(r[44]),
      "=r"(r[45]),
      "=r"(r[46]),
      "=r"(r[47]),
      "=r"(r[48]),
      "=r"(r[49]),
      "=r"(r[50]),
      "=r"(r[51]),
      "=r"(r[52]),
      "=r"(r[53]),
      "=r"(r[54]),
      "=r"(r[55]),
      "=r"(r[56]),
      "=r"(r[57]),
      "=r"(r[58]),
      "=r"(r[59]),
      "=r"(r[60]),
      "=r"(r[61]),
      "=r"(r[62]),
      "=r"(r[63])
                 : "r"(src));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
    #pragma unroll
    for (int i = 0; i < 64; ++i) out[(tid & 31) * 64 + i] = r[i];
  }
  __syncthreads();
  if (warp == 0)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,128;" :: "r"(*tmem_base));
}

int main(int argc, char** argv) {
  int mode = argc > 1 ? atoi(argv[1]) : 0;
  unsigned* du;
  CK(cudaMalloc(&du, 32 * 64 * sizeof(unsigned)));
  k16dp<<<1, 192, 128 + 4096 + 4096>>>(du, mode);
  CK(cudaDeviceSynchronize());
  unsigned h[32 * 64];
  CK(cudaMemcpy(h, du, sizeof(h), cudaMemcpyDeviceToHost));
  for (int tt = 0; tt < 32; tt += (tt < 8 ? 1 : 8)) {
    std::printf("thr%02d raw:", tt);
    for (int i = 0; i < 16; ++i) std::printf(" %08x", h[tt * 64 + i]);
    std::printf("\n");
  }
  // per thread: rows (mode 0: v/16) or cols (mode 1: v/16)
  for (int t = 0; t < 32; ++t) {
    int min = 1 << 30, max = -1, nzero = 0;
    for (int i = 0; i < 64; ++i) {
      int v = (int)(h[t * 64 + i] / 16u);
      if (v < min) min = v;
      if (v > max) max = v;
      if (v) nzero++;
    }
    std::printf("thr %2d: %s in [%d, %d] nz=%d\n", t, mode == 0 ? "rows" : "cols", min, max, nzero);
  }
  CK(cudaFree(du));
  return 0;
}
