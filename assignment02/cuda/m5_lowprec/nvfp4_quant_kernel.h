// 问题 5.3(b):实现 NVFP4 quant kernel。
//
// 输入 bf16 矩阵 [M, K](K 是 16 的倍数),输出:
//   dataOut:e2m1 打包数据,每行 K/2 byte,低 nibble 放偶数下标元素
//   sfOut:  e4m3 SF,swizzled 布局(偏移用 nvfp4_common.h 的
//           sf_swizzled_offset;整个 SF 张量已在调用前清零)
//
// 每组的计算顺序(判测按同一顺序生成真值,逐 byte 严格相等):
//   amax = 组内 16 个值的绝对值最大
//   sf8  = __nv_fp8_e4m3(amax / 6.0f)
//   sf   = float(sf8)
//   inv  = sf != 0 ? 1.0f / sf : 0.0f
//   nibble[i] = encode(v[i] * inv)
//
// 设备侧的 e2m1 转换直接用 cuda_fp4.h 的 __nv_fp4x2_e2m1(float2 的 .x
// 进低 nibble),它在 sm_100 家族上是单条硬件指令;你在 5.3(a) 写的
// 编码器语义与它一致,host 参考用的就是它。
//
// 组织建议:16 元素 = 32 byte,一个线程恰好负责一个组,天然免掉组内
// 线程协作;quant 没有行间依赖,grid 怎么铺完全自由。
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include "nvfp4_common.h"

template <int BLOCK>
__global__ void nvfp4_quant_kernel(const __nv_bfloat16* __restrict__ in,
                                   uint8_t* __restrict__ dataOut,
                                   uint8_t* __restrict__ sfOut, int M, int K) {
// TODO: 实现。
        int numKTiles = nvfp4_num_ktiles(K);
        int kGroup = blockIdx.x * blockDim.x + threadIdx.x;
        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int64_t offset =
            sf_swizzled_offset(row, kGroup, numKTiles);
//   amax = 组内 16 个值的绝对值最大
    if((row < M)&&(kGroup < K/16)) {
        float4 v[2];
        const __nv_bfloat16* kGroup_addr =(&in[16*kGroup+row * K]);
        v[0] = __ldg(reinterpret_cast<const float4*>(kGroup_addr));
        v[1] = __ldg(reinterpret_cast<const float4*>(kGroup_addr)+1);
        // 提取:float4 的每个 32-bit 分量 = 2 个 bf16(小端,低 16 位是偶数下标)
        float x[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t w = reinterpret_cast<uint32_t*>(v)[i];   // v[2] 连续 32B,按 u32 索引
            x[2 * i]     = __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&w)[0]);
            x[2 * i + 1] = __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&w)[1]);
        }
        float amax = abs(x[0]);
        uint8_t* output_addr = &dataOut[kGroup*8 + row * K/2];
        for (int i = 0; i < 16; ++i){
            amax = fmax(amax,fabsf(x[i]));
        }
        //   sf8  = __nv_fp8_e4m3(amax / 6.0f)
        __nv_fp8_e4m3 sf8(amax / 6.0f);
        uint8_t sf_raw = *reinterpret_cast<const uint8_t*>(&sf8);
//   sf   = float(sf8)
        float sf =  static_cast<float>(sf8);
        sfOut[offset] = sf_raw;
//   inv  = sf != 0 ? 1.0f / sf : 0.0f
        float inv = sf != 0 ? 1.0f / sf : 0.0f;
//   nibble[i] = encode(v[i] * inv)
        // 8 个字节先收进本地数组,再一次 64-bit 写出:地址与字节序列
        // 与逐字节写完全相同(小端,低字节=偶数下标元素),判测不受影响。
        uint8_t out[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i){
            const __nv_fp4x2_e2m1 packed(make_float2(x[2*i]*inv, x[2*i+1]*inv));
            out[i] = *reinterpret_cast<const uint8_t*>(&packed);
        }
        *reinterpret_cast<uint64_t*>(output_addr) =
            *reinterpret_cast<const uint64_t*>(out);
    }
}

// 判测和 5.4 会按这个签名调用;grid 大小你自己定,写在这里。
inline void launch_nvfp4_quant(const __nv_bfloat16* in, uint8_t* dataOut,
                               uint8_t* sfOut, int M, int K, int sms) {
    // TODO: 选择 grid/block 并启动 nvfp4_quant_kernel。
    int BM = 16, BK = 16;
    dim3 grid( ((K/16)+BK - 1) / BK,(M+BM - 1) / BM);
    dim3 block( BK, BM);
    nvfp4_quant_kernel<256><<<grid, block>>>(in, dataOut, sfOut, M, K);
                        
}
