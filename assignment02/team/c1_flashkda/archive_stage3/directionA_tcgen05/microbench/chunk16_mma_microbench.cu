#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t e_ = (call);                                                     \
    if (e_ != cudaSuccess) {                                                     \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,                  \
                   cudaGetErrorString(e_));                                      \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

constexpr int kInner = 256;
constexpr int kTcM = 64;
constexpr int kN = 16;
constexpr int kK = 16;

// FlashKDA's atom: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// Two atoms cover one exact 16x16x16 logical product.
__global__ void sm80_m16n16(float* sink, unsigned long long* cycles) {
  if (threadIdx.x >= 32) return;

  constexpr unsigned one2 = 0x3f803f80u;  // two packed bf16 1.0 values
  unsigned a0 = one2, a1 = one2, a2 = one2, a3 = one2;
  unsigned b0 = one2, b1 = one2;
  float c0[4] = {0.f, 0.f, 0.f, 0.f};
  float c1[4] = {0.f, 0.f, 0.f, 0.f};

  unsigned long long begin = clock64();
#pragma unroll 1
  for (int i = 0; i < kInner; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%8,%9,%10,%11},{%12,%13},{%0,%1,%2,%3};\n"
        : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%8,%9,%10,%11},{%12,%13},{%0,%1,%2,%3};\n"
        : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  unsigned long long end = clock64();
  if ((threadIdx.x & 31) == 0) {
    sink[blockIdx.x] = c0[0] + c1[0];
    cycles[blockIdx.x] = end - begin;
  }
}

__device__ inline unsigned long long make_desc_noswizzle(unsigned addr,
                                                         unsigned lbo_bytes,
                                                         unsigned sbo_bytes) {
  unsigned long long d = 0;
  d |= (unsigned long long)((addr >> 4) & 0x3fff);
  d |= (unsigned long long)((lbo_bytes >> 4) & 0x3fff) << 16;
  d |= (unsigned long long)((sbo_bytes >> 4) & 0x3fff) << 32;
  d |= (unsigned long long)1 << 46;  // SM100 descriptor version
  return d;                          // layout_type=0: no swizzle
}

__device__ inline void wait_mbar(unsigned addr, unsigned phase) {
  unsigned done = 0;
  while (!done) {
    asm volatile(
        "{ .reg .pred p; "
        "mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; "
        "selp.b32 %0,1,0,p; }"
        : "=r"(done)
        : "r"(addr), "r"(phase));
  }
}

// Smallest dense bf16 tcgen05 shape for cta_group::1 is m64n8k16.
// N=16 is used here because FlashKDA's logical tile is 16x16.  Only rows
// [0,16) are useful to one unchanged CHUNK=16 operation; rows [16,64) are
// unavoidable physical work.
__global__ void tcgen05_m64n16(float* sink, unsigned long long* cycles) {
  __shared__ __align__(128) __nv_bfloat16 sA[kTcM * kK];
  __shared__ __align__(128) __nv_bfloat16 sB[kN * kK];
  __shared__ __align__(16) unsigned long long mbar;
  __shared__ unsigned tmem_base;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  for (int i = tid; i < kTcM * kK; i += blockDim.x) sA[i] = __float2bfloat16(1.f);
  for (int i = tid; i < kN * kK; i += blockDim.x) sB[i] = __float2bfloat16(1.f);

  unsigned mbar_addr = (unsigned)__cvta_generic_to_shared(&mbar);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(mbar_addr));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  if (warp == 0) {
    unsigned dst = (unsigned)__cvta_generic_to_shared(&tmem_base);
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],32;"
        :: "r"(dst));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  asm volatile("fence.proxy.async.shared::cta;");
  __syncthreads();

  unsigned abase = (unsigned)__cvta_generic_to_shared(sA);
  unsigned bbase = (unsigned)__cvta_generic_to_shared(sB);
  // No-swizzle interleaved layout.  For K=16 this is ordinary row-major.
  unsigned long long adesc = make_desc_noswizzle(abase, kTcM * 16, 128);
  unsigned long long bdesc = make_desc_noswizzle(bbase, kN * 16, 128);
  // c=f32, a=b=bf16, K-major, N/8=2, M/16=4.
  unsigned idesc = (1u << 4) | (1u << 7) | (1u << 10) |
                   (2u << 17) | (4u << 24);

  unsigned elected = 0;
  asm volatile(
      "{ .reg .pred p; elect.sync _|p,0xffffffff; selp.b32 %0,1,0,p; }"
      : "=r"(elected));
  unsigned long long begin = 0, end = 0;
  if (warp == 0 && elected) {
    asm volatile("tcgen05.fence::after_thread_sync;");
    begin = clock64();
#pragma unroll 1
    for (int i = 0; i < kInner; ++i) {
      asm volatile(
          "{ .reg .pred p; setp.ne.b32 p,%4,0; "
          "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,p; }"
          :: "r"(tmem_base), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(i));
    }
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 "
        "[%0];" :: "r"(mbar_addr));
  }
  wait_mbar(mbar_addr, 0);
  if (tid == 0) {
    end = clock64();
    cycles[blockIdx.x] = end - begin;
  }

  asm volatile("tcgen05.fence::after_thread_sync;");
  if (warp < 2) {
    float r[8];
    unsigned src = tmem_base + ((unsigned)(warp * 32) << 16);
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
        : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
          "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7])
        : "r"(src));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
    if ((tid & 31) == 0) sink[blockIdx.x] = r[0];
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,32;"
                 :: "r"(tmem_base));
  }
}

template <class Launch>
float time_us(Launch launch, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) launch();
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t beg, end;
  CUDA_CHECK(cudaEventCreate(&beg));
  CUDA_CHECK(cudaEventCreate(&end));
  CUDA_CHECK(cudaEventRecord(beg));
  for (int i = 0; i < iters; ++i) launch();
  CUDA_CHECK(cudaEventRecord(end));
  CUDA_CHECK(cudaEventSynchronize(end));
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, beg, end));
  CUDA_CHECK(cudaEventDestroy(beg));
  CUDA_CHECK(cudaEventDestroy(end));
  return ms * 1000.f / iters;
}

void run_case(int blocks, float* sink, unsigned long long* cycles) {
  auto sm80 = [&] { sm80_m16n16<<<blocks, 128>>>(sink, cycles); };
  auto tc = [&] { tcgen05_m64n16<<<blocks, 128>>>(sink, cycles); };
  float sm80_us = time_us(sm80, 30, 200);
  float tc_us = time_us(tc, 30, 200);
  CUDA_CHECK(cudaGetLastError());

  sm80();
  CUDA_CHECK(cudaDeviceSynchronize());
  float sm80_value;
  unsigned long long sm80_cycles;
  CUDA_CHECK(cudaMemcpy(&sm80_value, sink, sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&sm80_cycles, cycles, sizeof(sm80_cycles), cudaMemcpyDeviceToHost));
  tc();
  CUDA_CHECK(cudaDeviceSynchronize());
  float tc_value;
  unsigned long long tc_cycles;
  CUDA_CHECK(cudaMemcpy(&tc_value, sink, sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&tc_cycles, cycles, sizeof(tc_cycles), cudaMemcpyDeviceToHost));

  double useful_flop = 2.0 * 16 * 16 * 16 * kInner * blocks;
  double tc_physical_flop = 2.0 * 64 * 16 * 16 * kInner * blocks;
  std::printf(
      "blocks=%d inner=%d | sm80 %.3f us %.3f useful-TF/s cycles=%llu "
      "check=%.1f | tcgen05 %.3f us %.3f useful-TF/s %.3f physical-TF/s "
      "cycles=%llu check=%.1f | tc/sm80=%.3fx\n",
      blocks, kInner, sm80_us, useful_flop / (sm80_us * 1e6), sm80_cycles,
      sm80_value, tc_us, useful_flop / (tc_us * 1e6),
      tc_physical_flop / (tc_us * 1e6), tc_cycles, tc_value,
      tc_us / sm80_us);
}

int main() {
  cudaDeviceProp p{};
  CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
  int optin_smem = 0;
  int clock_khz = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&optin_smem,
                                    cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
  std::printf(
      "device=%s cc=%d.%d SMs=%d clock=%dMHz smem/SM=%zu "
      "optin-smem/block=%d\n",
      p.name, p.major, p.minor, p.multiProcessorCount, clock_khz / 1000,
      p.sharedMemPerMultiprocessor, optin_smem);
  float* sink;
  unsigned long long* cycles;
  CUDA_CHECK(cudaMalloc(&sink, p.multiProcessorCount * 4 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&cycles,
                        p.multiProcessorCount * 4 * sizeof(unsigned long long)));
  run_case(1, sink, cycles);
  run_case(p.multiProcessorCount, sink, cycles);
  CUDA_CHECK(cudaFree(sink));
  CUDA_CHECK(cudaFree(cycles));
}
