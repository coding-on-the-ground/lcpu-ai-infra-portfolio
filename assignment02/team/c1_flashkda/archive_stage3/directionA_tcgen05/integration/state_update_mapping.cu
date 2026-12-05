#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));std::exit(1);} } while(0)

constexpr int M=128, N=128, K=16;

__device__ __forceinline__ unsigned long long smem_desc(
    unsigned addr, unsigned lbo, unsigned sbo) {
  unsigned long long d = 0;
  d |= (unsigned long long)((addr >> 4) & 0x3fff);
  d |= (unsigned long long)((lbo >> 4) & 0x3fff) << 16;
  d |= (unsigned long long)((sbo >> 4) & 0x3fff) << 32;
  d |= (unsigned long long)1 << 46;
  return d;
}

__device__ __forceinline__ void wait_mbar(unsigned addr) {
  unsigned done=0;
  while(!done) asm volatile(
      "{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.b32 %0,1,0,p;}"
      : "=r"(done) : "r"(addr));
}

__global__ void mapping_kernel(const __nv_bfloat16* A,
                               const __nv_bfloat16* B, float* C) {
  __shared__ __align__(128) __nv_bfloat16 sA[M*K];
  __shared__ __align__(128) __nv_bfloat16 sB[N*K];
  __shared__ __align__(16) unsigned long long mbar;
  __shared__ unsigned tmem;
  int tid=threadIdx.x, warp=tid>>5;
  for(int i=tid;i<M*K;i+=blockDim.x) sA[i]=A[i];
  for(int i=tid;i<N*K;i+=blockDim.x) sB[i]=B[i];
  unsigned mb=(unsigned)__cvta_generic_to_shared(&mbar);
  if(tid==0){asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(mb));asm volatile("fence.mbarrier_init.release.cluster;");}
  if(warp==0){unsigned dst=(unsigned)__cvta_generic_to_shared(&tmem);asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],128;"::"r"(dst));asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");}
  asm volatile("fence.proxy.async.shared::cta;");
  __syncthreads();
  unsigned long long ad=smem_desc((unsigned)__cvta_generic_to_shared(sA),M*16,128);
  unsigned long long bd=smem_desc((unsigned)__cvta_generic_to_shared(sB),N*16,128);
  unsigned id=(1u<<4)|(1u<<7)|(1u<<10)|(16u<<17)|(8u<<24);
  unsigned elected=0;
  asm volatile("{.reg .pred p; elect.sync _|p,0xffffffff; selp.b32 %0,1,0,p;}":"=r"(elected));
  if(warp==0 && elected){
    asm volatile("tcgen05.fence::after_thread_sync;");
    asm volatile("{.reg .pred p; setp.eq.b32 p,0,1; tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,p;}"::"r"(tmem),"l"(ad),"l"(bd),"r"(id));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"::"r"(mb));
  }
  wait_mbar(mb);
  asm volatile("tcgen05.fence::after_thread_sync;");
  if(warp<4){
    int row=warp*32+(tid&31);
    #pragma unroll
    for(int cb=0;cb<16;++cb){
      float r[8];
      unsigned src=tmem+((unsigned)(warp*32)<<16)+cb*8;
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
        :"=f"(r[0]),"=f"(r[1]),"=f"(r[2]),"=f"(r[3]),"=f"(r[4]),"=f"(r[5]),"=f"(r[6]),"=f"(r[7]):"r"(src));
      asm volatile("tcgen05.wait::ld.sync.aligned;");
      #pragma unroll
      for(int j=0;j<8;++j) C[row*N+cb*8+j]=r[j];
    }
  }
  __syncthreads();
  if(warp==0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,128;"::"r"(tmem));
}

int main(){
  std::vector<__nv_bfloat16> a(M*K),b(N*K); std::vector<float> out(M*N);
  for(int m=0;m<M;++m) for(int k=0;k<K;++k) a[m*K+k]=__float2bfloat16(float((m%7)-3)*.125f+float(k)*.03125f);
  for(int n=0;n<N;++n) for(int k=0;k<K;++k) b[n*K+k]=__float2bfloat16(float((n%5)-2)*.0625f-float(k)*.015625f);
  __nv_bfloat16 *da,*db; float* dc;
  CUDA_CHECK(cudaMalloc(&da,a.size()*sizeof(a[0]))); CUDA_CHECK(cudaMalloc(&db,b.size()*sizeof(b[0]))); CUDA_CHECK(cudaMalloc(&dc,out.size()*sizeof(out[0])));
  CUDA_CHECK(cudaMemcpy(da,a.data(),a.size()*sizeof(a[0]),cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(db,b.data(),b.size()*sizeof(b[0]),cudaMemcpyHostToDevice));
  mapping_kernel<<<1,128>>>(da,db,dc); CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemcpy(out.data(),dc,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
  double maxe=0,rmse=0; int maxi=0;
  for(int m=0;m<M;++m) for(int n=0;n<N;++n){float ref=0;for(int k=0;k<K;++k)ref+=__bfloat162float(a[m*K+k])*__bfloat162float(b[n*K+k]);double e=std::abs(double(out[m*N+n])-ref);rmse+=e*e;if(e>maxe){maxe=e;maxi=m*N+n;}}
  rmse=std::sqrt(rmse/(M*N)); std::printf("max_abs=%.9g rmse=%.9g at=(%d,%d) got=%.9g\n",maxe,rmse,maxi/N,maxi%N,out[maxi]);
  for(int m=0;m<8;++m){for(int n=0;n<8;++n){float ref=0;for(int k=0;k<K;++k)ref+=__bfloat162float(a[m*K+k])*__bfloat162float(b[n*K+k]);std::printf(" (%+.4f/%+.4f)",out[m*N+n],ref);}std::printf("\n");}
  return maxe<1e-4?0:2;
}
