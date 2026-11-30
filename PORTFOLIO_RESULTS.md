# 实验结果与证据

本文区分“已有检查记录”和“课程期间保存的硬件实验”。后者只与
列出的源码快照绑定，避免把历史数据误归因到后续修改。

## 已有检查记录

```bash
cd assignment01
.venv/bin/python -m pytest \
  tests/test_fused_op.py \
  tests/test_tilelang.py \
  tests/test_tilelang_softmax.py -q
```

整理前保存的结果为 `3 passed, 2 skipped`。三个通过项来自 Triton
fused-op 测试；TileLang 测试被跳过，因此本仓库不把它们列为已复验结果。

## Blackwell 多级流水 GEMM

- 源码：
  `assignment02/cuda/m4_gemm/03_pipeline.cu`
- SHA256：
  `6b8c5f4299b6e22011e912e3d18cf254d61e3d00519541ca971a19e34fa628c4`
- 记录环境：NVIDIA B300 / compute capability 10.3。
- 形状：`M=256, N=4096, K=16384`。

| 配置 | 正确性 | 延迟 | 吞吐 |
| --- | --- | ---: | ---: |
| `STAGES=2` | PASS（bad=0） | 0.37 ms | 92.2 TFLOPS |
| `STAGES=6` | PASS（bad=0） | 0.17 ms | 198.9 TFLOPS |

同一实验中约为 **2.16×**。Nsight Compute 同时记录了 “unmodified GPU
clocks” 警告，因此这里保留到日志精度并只做组内比较。

## NVFP4 量化

对应源码快照：

- `assignment02/cuda/m5_lowprec/e2m1_encode.h`：
  `bd70f1ac07ed16b22ab3e2f50757dfbef920b24344422defa6fcea59fa384762`
- `assignment02/cuda/m5_lowprec/nvfp4_quant_kernel.h`：
  `ac56d3853f8f881856cac4680b88fa606dd32226e018ea163b5ad1e4a65b6d48`

课程期间的判测按 host reference 逐 byte 对比：

| M | K | 结果 | 延迟 |
| ---: | ---: | --- | ---: |
| 128 | 1024 | PASS（bad=0） | 8.86 µs |
| 200 | 4096 | PASS（bad=0） | 9.27 µs |
| 4096 | 7168 | PASS（bad=0） | 25.22 µs |

这些数据用于证明编码和 swizzled scale-factor 布局的正确性；未把实验脚本中的
派生带宽数作为硬件峰值利用率结论。

## FlashKDA value-column split

基线为 FlashKDA `1ce47ea`，最终实验日期为 2026-09-11，设备为 NVIDIA
B300 SXM6 AC（148 SM）。参数固定为
`T=8192, N=1, D=128, warmup=30, iters=200, repeats=5`。

实现将 K2 的 128 个 value/state 行按 `grid.z` 分配给 1、2、4 或 8 个
CTA；每个 CTA 只搬运和写回自己的行带。最终 B300 dispatch：

```text
N×H <= 37   -> split=8
38..72      -> split=2
73..148     -> split=1
149..192    -> split=2
>192        -> split=1
```

与官方 C16 基线的 13 个同批测点几何平均加速为 **1.2077×**，最小
**1.0032×**，最大 **1.3930×**。独立最终构建通过所选 80 项 forward
正确性测试，另有 500 项被测试选择器排除。

公开证据位于
`assignment02/portfolio/flashkda_value_split/`：

- `modified_sources/` 与 `flashkda_changes.patch`：独立源码快照和补丁；
- `assignment02/team/c1_flashkda/FlashKDA/experiments/`：构建、边界扫描、
  基准与 profiling 脚本；
- `results/`：公开 CSV；
- `FINAL_REPORT.md`：有效性审计、方案取舍和边界解释。

原始日志包含集群用户名、绝对路径、作业号和 profiling 元数据，未直接公开。
CSV、报告和源码快照保留了复核结论所需的信息。
