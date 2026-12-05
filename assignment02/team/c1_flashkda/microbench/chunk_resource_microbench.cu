#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <initializer_list>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
  return 1; } } while (0)

__global__ void exp2_range(float* decay, float* restore, __nv_bfloat16* decay_bf16,
                           __nv_bfloat16* restore_bf16) {
  int i = threadIdx.x + 1;
  if (i > 64) return;
  float log2_decay = -5.0f * 1.4426950408889634f * i;
  float d, r;
  asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(d) : "f"(log2_decay));
  asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(-log2_decay));
  decay[i - 1] = d;
  restore[i - 1] = r;
  decay_bf16[i - 1] = __float2bfloat16(d);
  restore_bf16[i - 1] = __float2bfloat16(r);
}

__global__ void dynamic_smem_probe(unsigned char* out) {
  extern __shared__ unsigned char storage[];
  if (threadIdx.x == 0) {
    storage[0] = 1;
    out[blockIdx.x] = storage[0];
  }
}

int main() {
  cudaDeviceProp p{};
  CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
  int optin = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  std::printf("device=%s cc=%d.%d sms=%d optin_smem=%d\n", p.name, p.major,
              p.minor, p.multiProcessorCount, optin);

  float *d_decay, *d_restore;
  __nv_bfloat16 *d_decay_bf16, *d_restore_bf16;
  CUDA_CHECK(cudaMalloc(&d_decay, 64 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_restore, 64 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_decay_bf16, 64 * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_restore_bf16, 64 * sizeof(__nv_bfloat16)));
  exp2_range<<<1, 64>>>(d_decay, d_restore, d_decay_bf16, d_restore_bf16);
  CUDA_CHECK(cudaDeviceSynchronize());
  float decay[64], restore[64];
  __nv_bfloat16 decay_bf16[64], restore_bf16[64];
  CUDA_CHECK(cudaMemcpy(decay, d_decay, sizeof(decay), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(restore, d_restore, sizeof(restore), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(decay_bf16, d_decay_bf16, sizeof(decay_bf16), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(restore_bf16, d_restore_bf16, sizeof(restore_bf16), cudaMemcpyDeviceToHost));
  for (int token : {16, 17, 18, 32, 64}) {
    int i = token - 1;
    std::printf("token=%d decay_fp32=%e restore_fp32=%e decay_bf16=%e restore_bf16=%e\n",
                token, decay[i], restore[i], __bfloat162float(decay_bf16[i]),
                __bfloat162float(restore_bf16[i]));
  }

  unsigned char* out;
  CUDA_CHECK(cudaMalloc(&out, 1));
  // C16 is the NCU-observed total.  C32/C64 are the source-derived estimates
  // including the fixed state buffer; the launch probe validates the hardware
  // boundary rather than pretending these are functional larger-CHUNK kernels.
  const int bytes[] = {99456, 166528, 313024};
  const int chunks[] = {16, 32, 64};
  for (int j = 0; j < 3; ++j) {
    cudaError_t attr = cudaFuncSetAttribute(dynamic_smem_probe,
        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes[j]);
    cudaError_t launch = cudaSuccess;
    if (attr == cudaSuccess) {
      dynamic_smem_probe<<<1, 32, bytes[j]>>>(out);
      launch = cudaDeviceSynchronize();
    }
    std::printf("chunk=%d requested_smem=%d attr=%s launch=%s\n", chunks[j],
                bytes[j], cudaGetErrorString(attr), cudaGetErrorString(launch));
    cudaGetLastError();
  }
  cudaFree(out); cudaFree(d_decay); cudaFree(d_restore);
  cudaFree(d_decay_bf16); cudaFree(d_restore_bf16);
  return 0;
}
