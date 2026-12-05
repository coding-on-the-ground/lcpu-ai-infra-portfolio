#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
  std::exit(1); } } while (0)

// One logical update is exactly [128,16] x [16,128].  The HMMA path issues
// 4 warps x 16 tiles/warp x 2 m16n8k16 atoms = 128 atoms/update.  The tcgen05
// path issues one m128n128k16 instruction/update.  Both therefore account for
// 2*128*128*16 FLOPs per update; this is not the earlier skinny-tile test.
constexpr int kInner = 64;
constexpr int kM = 128;
constexpr int kN = 128;
constexpr int kK = 16;

template <int Atom>
__device__ __forceinline__ void issue_hmma_atoms(
    float (&c)[32][4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
  if constexpr (Atom < 32) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%8,%9,%10,%11},{%12,%13},{%0,%1,%2,%3};\n"
        : "+f"(c[Atom][0]), "+f"(c[Atom][1]), "+f"(c[Atom][2]),
          "+f"(c[Atom][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    issue_hmma_atoms<Atom + 1>(c, a0, a1, a2, a3, b0, b1);
  }
}

__global__ void hmma_state_update(float* sink, unsigned long long* cycles) {
  if (threadIdx.x >= 128) return;
  constexpr unsigned one2 = 0x3f803f80u;
  unsigned a0 = one2, a1 = one2, a2 = one2, a3 = one2;
  unsigned b0 = one2, b1 = one2;
  // The 32 atoms owned by a warp write distinct output fragments in the real
  // state tile.  Keep them distinct here too: reusing two accumulators would
  // introduce a false serial dependency and understate HMMA throughput.
  float c[32][4];
#pragma unroll
  for (int atom = 0; atom < 32; ++atom)
#pragma unroll
    for (int word = 0; word < 4; ++word) c[atom][word] = 0.f;

  __syncthreads();
  unsigned long long begin = clock64();
#pragma unroll 1
  for (int rep = 0; rep < kInner; ++rep) {
    issue_hmma_atoms<0>(c, a0, a1, a2, a3, b0, b1);
  }
  unsigned long long end = clock64();
  int warp = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) {
    // Consume one word from every independent fragment so ptxas must retain
    // all 32 HMMA atoms.  This is outside the clock64 instruction window.
    float checksum = 0.f;
#pragma unroll
    for (int atom = 0; atom < 32; ++atom) checksum += c[atom][0];
    sink[blockIdx.x * 4 + warp] = checksum;
    if (warp == 0) cycles[blockIdx.x] = end - begin;
  }
}

__device__ inline unsigned long long make_desc(unsigned addr,
                                               unsigned lbo_bytes,
                                               unsigned sbo_bytes) {
  unsigned long long d = 0;
  d |= (unsigned long long)((addr >> 4) & 0x3fff);
  d |= (unsigned long long)((lbo_bytes >> 4) & 0x3fff) << 16;
  d |= (unsigned long long)((sbo_bytes >> 4) & 0x3fff) << 32;
  d |= (unsigned long long)1 << 46;
  return d;
}

__device__ inline void wait_mbar(unsigned addr) {
  unsigned done = 0;
  while (!done) {
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; "
        "selp.b32 %0,1,0,p; }" : "=r"(done) : "r"(addr));
  }
}

__global__ void tcgen05_state_update(float* sink,
                                      unsigned long long* cycles) {
  __shared__ __align__(128) __nv_bfloat16 sA[kM * kK];
  __shared__ __align__(128) __nv_bfloat16 sB[kN * kK];
  __shared__ __align__(16) unsigned long long mbar;
  __shared__ unsigned tmem_base;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  for (int i = tid; i < kM * kK; i += blockDim.x) sA[i] = __float2bfloat16(1.f);
  for (int i = tid; i < kN * kK; i += blockDim.x) sB[i] = __float2bfloat16(1.f);

  unsigned mbar_addr = (unsigned)__cvta_generic_to_shared(&mbar);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(mbar_addr));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  if (warp == 0) {
    unsigned dst = (unsigned)__cvta_generic_to_shared(&tmem_base);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],128;"
                 :: "r"(dst));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  asm volatile("fence.proxy.async.shared::cta;");
  __syncthreads();

  unsigned abase = (unsigned)__cvta_generic_to_shared(sA);
  unsigned bbase = (unsigned)__cvta_generic_to_shared(sB);
  unsigned long long adesc = make_desc(abase, kM * 16, 128);
  unsigned long long bdesc = make_desc(bbase, kN * 16, 128);
  // c=f32, a=b=bf16, K-major, N/8=16, M/16=8 => m128n128k16.
  unsigned idesc = (1u << 4) | (1u << 7) | (1u << 10) |
                   (16u << 17) | (8u << 24);
  unsigned elected = 0;
  asm volatile("{ .reg .pred p; elect.sync _|p,0xffffffff; "
               "selp.b32 %0,1,0,p; }" : "=r"(elected));
  unsigned long long begin = 0;
  if (warp == 0 && elected) {
    asm volatile("tcgen05.fence::after_thread_sync;");
    begin = clock64();
#pragma unroll 1
    for (int rep = 0; rep < kInner; ++rep) {
      asm volatile(
          "{ .reg .pred p; setp.ne.b32 p,%4,0; "
          "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,p; }"
          :: "r"(tmem_base), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(rep));
    }
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 "
        "[%0];" :: "r"(mbar_addr));
  }
  wait_mbar(mbar_addr);
  if (tid == 0) cycles[blockIdx.x] = clock64() - begin;

  asm volatile("tcgen05.fence::after_thread_sync;");
  if (warp < 4) {
    float r[8];
    unsigned src = tmem_base + ((unsigned)(warp * 32) << 16);
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
        : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
          "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]) : "r"(src));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
    if ((tid & 31) == 0) sink[blockIdx.x * 4 + warp] = r[0];
  }
  __syncthreads();
  if (warp == 0)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,128;"
                 :: "r"(tmem_base));
}

template <class Launch>
float time_us(Launch launch) {
  for (int i = 0; i < 30; ++i) launch();
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t beg, end;
  CUDA_CHECK(cudaEventCreate(&beg)); CUDA_CHECK(cudaEventCreate(&end));
  CUDA_CHECK(cudaEventRecord(beg));
  for (int i = 0; i < 200; ++i) launch();
  CUDA_CHECK(cudaEventRecord(end)); CUDA_CHECK(cudaEventSynchronize(end));
  float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, beg, end));
  CUDA_CHECK(cudaEventDestroy(beg)); CUDA_CHECK(cudaEventDestroy(end));
  return ms * 5.f;
}

void run_case(int blocks, float* sink, unsigned long long* cycles) {
  auto hmma = [&] { hmma_state_update<<<blocks, 128>>>(sink, cycles); };
  auto tc = [&] { tcgen05_state_update<<<blocks, 128>>>(sink, cycles); };
  float h_us = time_us(hmma), t_us = time_us(tc);
  hmma(); CUDA_CHECK(cudaDeviceSynchronize());
  float hv; unsigned long long hc;
  CUDA_CHECK(cudaMemcpy(&hv, sink, sizeof(hv), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&hc, cycles, sizeof(hc), cudaMemcpyDeviceToHost));
  tc(); CUDA_CHECK(cudaDeviceSynchronize());
  float tv; unsigned long long tc_cycles;
  CUDA_CHECK(cudaMemcpy(&tv, sink, sizeof(tv), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&tc_cycles, cycles, sizeof(tc_cycles), cudaMemcpyDeviceToHost));
  double flop = 2.0 * kM * kN * kK * kInner * blocks;
  std::printf("blocks=%d inner=%d | HMMA %.3f us %.2f TF/s cycles=%llu check=%.1f | "
              "tcgen05 %.3f us %.2f TF/s cycles=%llu check=%.1f | tc/HMMA=%.3fx\n",
              blocks, kInner, h_us, flop/(h_us*1e6), hc, hv,
              t_us, flop/(t_us*1e6), tc_cycles, tv, t_us/h_us);
}

int main() {
  cudaDeviceProp p{}; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
  int clock_khz = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
  std::printf("device=%s cc=%d.%d SMs=%d clock=%dMHz exact=m128n128k16\n",
              p.name, p.major, p.minor, p.multiProcessorCount, clock_khz/1000);
  float* sink; unsigned long long* cycles;
  CUDA_CHECK(cudaMalloc(&sink, p.multiProcessorCount * 4 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&cycles, p.multiProcessorCount * sizeof(unsigned long long)));
  run_case(1, sink, cycles);
  run_case(96, sink, cycles);
  run_case(p.multiProcessorCount, sink, cycles);
  CUDA_CHECK(cudaFree(sink)); CUDA_CHECK(cudaFree(cycles));
}
