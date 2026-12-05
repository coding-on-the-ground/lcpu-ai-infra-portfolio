# LCPU AI Infra 训练营｜个人实现与性能实验

这是我参加 [未名超算队 × LCPU AI Infra Seminars](https://infra.seminars.lcpu.dev)
期间完成的 GPU 编程与内核优化实践。仓库保留
[官方课程仓库](https://github.com/lcpu-club/wmhpc-training-camp-x-lcpu-ai-infra-seminars)
的提交历史；当前 `portfolio` 分支用于整理个人实现、实验记录与可复现证据。

## 项目亮点

| 模块 | 工作内容 | 已记录结果 |
| --- | --- | --- |
| FlashKDA | 为 K2 kernel 实现 value-column split，通过 `grid.z` 把 128 个 value/state 行拆给多个 CTA，并按 `N×H` 做 B300 专用 dispatch | 13 个 `T=8192, N=1, D=128` 测点几何平均 **1.2077×**，范围 **1.0032×–1.3930×**；所选 80 项 forward 测试通过 |
| Blackwell GEMM | 使用 TMA、tcgen05、mbarrier 和循环 shared-memory stage 实现多级流水 | `M=256, N=4096, K=16384` 下，`STAGES=2` 的 92.2 TFLOPS 提升到 `STAGES=6` 的 198.9 TFLOPS，约 **2.16×** |
| NVFP4 量化 | 实现 E2M1 round-to-nearest-even 编码、E4M3 scale 与 swizzled scale-factor 写回 | 三组形状均与 host reference 逐 byte 一致 |
| CUDA / Triton / TileLang | 完成 shared-memory reduction、私有化 histogram、Triton fused op、TileLang 2D copy、matmul 与稳定 softmax | 已有记录中 Triton fused op 测试通过；TileLang 代码需在安装对应运行时的 GPU 环境复验 |

详细的实验口径、源码哈希和限制见
[PORTFOLIO_RESULTS.md](PORTFOLIO_RESULTS.md)。

## 仓库结构

- `assignment01/`：CUDA/SIMT、memory hierarchy、Triton 与 TileLang 基础练习。
- `assignment02/cuda/`：Blackwell Tensor Core、多级流水与低精度量化。
- `assignment02/team/`：团队 GPU 推理算子优化任务；包含 FlashKDA 的部署、
  NCU/SASS 定位、`tcgen05` 正反实验、CTA 并行度重构和报告导航。
- `assignment02/team/c1_flashkda/FlashKDA/`：已经应用 value-column split 的
  FlashKDA 源码和实验脚本。
- `assignment02/portfolio/flashkda_value_split/`：最终补丁、独立源码快照、
  报告和公开 CSV。

## 快速复现

Assignment 01 使用 `uv` 管理环境：

```bash
cd assignment01
uv sync
uv run pytest tests/test_fused_op.py -q

# TileLang 题目需要可用的 NVIDIA GPU 和对应依赖
uv sync --extra tilelang
uv run pytest tests/test_tilelang.py tests/test_tilelang_softmax.py -q
```

Assignment 02 的 CUDA 程序面向 Blackwell。以多级流水 GEMM 为例：

```bash
cd assignment02/cuda
STAGES=2 make -B run/m4_gemm/03_pipeline
./bin/m4_gemm/03_pipeline 256 4096 16384

STAGES=6 make -B run/m4_gemm/03_pipeline
./bin/m4_gemm/03_pipeline 256 4096 16384
```

FlashKDA 的构建、正确性检查、基准参数和集群脚本见
[value-column split 复现说明](assignment02/portfolio/flashkda_value_split/README.md)。
其中 dispatch 阈值针对 148 SM 的 NVIDIA B300，迁移到其他 GPU 时应重新扫描
CTA wave 边界。

## 结果口径

- FlashKDA、GEMM 与 NVFP4 表中的性能/正确性数字来自课程期间保存的硬件实验；
  本分支把结果与对应源码快照和 SHA256 绑定。
- GEMM 的 Nsight Compute 记录提示 GPU 时钟未锁定，数值用于同次实验中的
  stage 对比，不作为跨机器绝对性能结论。
- FlashKDA 的“80 项通过”是测试选择器覆盖的子集，其余 500 项被排除，
  不表述为全套 580 项通过。
- 未完成练习、失败原型、虚拟环境、二进制、原始 `.ncu-rep` 与含集群路径的
  日志未纳入公开分支。

整理过程中使用了 AI 辅助做差异审计、格式清理与文档编写；实现、实验结果和
公开内容由我复核。
