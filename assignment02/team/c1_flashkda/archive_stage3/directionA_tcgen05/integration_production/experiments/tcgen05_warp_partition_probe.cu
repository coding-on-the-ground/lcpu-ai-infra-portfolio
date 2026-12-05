// Map the physical-warp ownership of a 128x128 tcgen05 accumulator.
// Every compute warp reads the same local TMEM address; the output shows
// which logical matrix row each (warp,lane) pair receives.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));std::exit(1);} } while(0)

__device__ __forceinline__ unsigned long long mkdesc(unsigned addr) {
  unsigned long long d = 0;
  d |= (unsigned long long)((addr >> 4) & 0x3fffu);
  d |= (unsigned long long)(2048 / 16) << 16;
  d |= (unsigned long long)(128 / 16) << 32;
  d |= (unsigned long long)1 << 46;
  return d;
}

__global__ void probe(float* out) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned* tmem = reinterpret_cast<unsigned*>(smem);
  unsigned long long* mbar = reinterpret_cast<unsigned long long*>(smem + 16);
  __nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(smem + 128);
  __nv_bfloat16* b = a + 2048;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < 2048; i += blockDim.x) {
    a[i] = __float2bfloat16(float(i));
    b[i] = __float2bfloat16(float(i));
  }
  if (warp == 0) {
    unsigned p = (unsigned)__cvta_generic_to_shared(tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],128;" :: "r"(p));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    unsigned p = (unsigned)__cvta_generic_to_shared(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(p));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  asm volatile("fence.proxy.async.shared::cta;");
  __syncthreads();
  if (tid == 0) {
    unsigned long long ad = mkdesc((unsigned)__cvta_generic_to_shared(a));
    unsigned long long bd = mkdesc((unsigned)__cvta_generic_to_shared(b));
    unsigned id = 0x08210490u;
    asm volatile("tcgen05.fence::after_thread_sync;");
    asm volatile("{.reg .pred p; setp.eq.b32 p,0,1; tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,p;}"
                 :: "r"(*tmem), "l"(ad), "l"(bd), "r"(id));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"((unsigned)__cvta_generic_to_shared(mbar)));
  }
  unsigned done = 0;
  while (!done) asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.b32 %0,1,0,p;}"
                             : "=r"(done) : "r"((unsigned)__cvta_generic_to_shared(mbar)));
  asm volatile("tcgen05.fence::after_thread_sync;");
  if (warp < 4) {
    float r[32];
    unsigned src = *tmem;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},[%32];"
                 : "=f"(r[0]),"=f"(r[1]),"=f"(r[2]),"=f"(r[3]),"=f"(r[4]),"=f"(r[5]),"=f"(r[6]),"=f"(r[7]),
                   "=f"(r[8]),"=f"(r[9]),"=f"(r[10]),"=f"(r[11]),"=f"(r[12]),"=f"(r[13]),"=f"(r[14]),"=f"(r[15]),
                   "=f"(r[16]),"=f"(r[17]),"=f"(r[18]),"=f"(r[19]),"=f"(r[20]),"=f"(r[21]),"=f"(r[22]),"=f"(r[23]),
                   "=f"(r[24]),"=f"(r[25]),"=f"(r[26]),"=f"(r[27]),"=f"(r[28]),"=f"(r[29]),"=f"(r[30]),"=f"(r[31]) : "r"(src));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
    for (int j=0;j<32;++j) out[(warp * 32 + lane) * 32 + j] = r[j];
  }
  __syncthreads();
  if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,128;" :: "r"(*tmem));
}

static inline float bf16_round(float f) {
  unsigned u; std::memcpy(&u, &f, 4); u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
  unsigned v = (u & 0xffffu) << 16; float r; std::memcpy(&r, &v, 4); return r;
}
static inline int ia(int m, int k) { return m * 8 + (k / 8) * 1024 + (k % 8); }
static inline int ib(int n, int k) { return (n % 8) + (n / 8) * 64 + (k % 8) * 8 + (k / 8) * 1024; }
static float ref(int m, int n) { float x=0; for(int k=0;k<16;++k)x+=bf16_round(float(ia(m,k)))*bf16_round(float(ib(n,k))); return x; }

int main() {
  float *d; CK(cudaMalloc(&d, 128*32*sizeof(float))); probe<<<1,192,128+8192>>>(d); CK(cudaDeviceSynchronize());
  float h[128*32]; CK(cudaMemcpy(h,d,sizeof(h),cudaMemcpyDeviceToHost)); int bad=0;
  for (int w=0;w<4;++w) {
    for (int lane : {0,31}) for (int col : {0,1,7,8,15,16,24,31}) {
      int row=w*32+lane; float got=h[row*32+col], want=ref(row,col), e=std::fabs(got-want);
      std::printf("warp=%d row=%d col=%d got=%g ref=%g err=%g\n",w,row,col,got,want,e);
      bad |= e>0.1f;
    }
  }
  std::printf(bad ? "WARP_PARTITION_MISMATCH\n" : "WARP_PARTITION_OK\n");
  cudaFree(d); return bad ? 2 : 0;
}
