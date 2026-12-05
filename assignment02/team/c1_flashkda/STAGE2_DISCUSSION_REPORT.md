# FlashKDA 第二阶段讨论与实验报告

- 完成日期：2026-09-11
- 任务依据：[`TASK.md`](TASK.md) 第二阶段六个讨论点
- 目标设备：NVIDIA B300 SXM6 AC，SM103，148 SM
- 软件环境：CUDA 13.0、Nsight Compute 2025.3.1、PyTorch 2.14.0+cu130、Triton 3.8.0
- FlashKDA：commit `1ce47ea`；CUTLASS：commit `5c149f5`
- 新增结果：[`results/b300_20260911_stage2/`](results/b300_20260911_stage2/)

## 1. 结论总览

本轮按 `TASK.md` 的口径，把原来只有纸面推导或局部数据的讨论点补成了“推导、microbench、原始输出、适用边界、kernel 决策”链条。六个讨论点均已有可答辩的结论和数据；第三阶段选取的 value-column split 也保留了正确性与性能闭环。

| 讨论点 | 最终结论 | 直接证据 |
|---|---|---|
| 1. 为什么 CHUNK=16 | C32 首先在第 18 token 发生确定的 0/Inf；C64 又超过单 block SMEM 上限。大 C 的 inverse 理论工作量激增，但固定 token 实测会被更高 GPU 利用率部分掩盖 | 硬件 `ex2`、SMEM launch probe、GPU Neumann microbench |
| 2. tcgen05 是否匹配 | M=16 的计算机械替换会浪费 75% 物理行并实测变慢；只有 `128×16·16×128` state update 精确匹配。完整供数/写回代理正确，但单 tile 固定开销明显 | skinny、exact-math、CUTLASS TMA→tcgen05/TMEM→TMA 三层实验 |
| 3. 并行度从哪里来 | 多 head/CTA、persistent、2-CTA 都不创造独立 state chain；沿 value columns split 最直接。split=1/2/4/8 扫描后采用 1/2/8 dispatch | fixed-work underfill、dense split sweep、NCU、580 项测试 |
| 4. compute 还是 memory bound | K1 在 roofline 上偏 memory side，但 issue/SM 与缓存共同限制；K2 在 H=12/H=96 都首先是 underfill/latency bound，不能简单称为 compute-bound 或 HBM-bound | H=12/H=96 NCU、逻辑 AI、4.5 `in_proj_qkvgfab` 同卡表 |
| 5. BF16 state 精度 | 常规随机 gate 的 output 相对 RMSE 约 `8.2e-5`；弱衰减压力区约 `4.39e-3`，beta≈0 最坏 `7.43e-3`。128K 无长度发散；大初始 state 的短序列 final-state 最坏 `1.212%` | 原 27 组 + 新 18 组 FP64/BF16-state 反事实，无非有限值 |
| 6. 是否发布 SM100a v2 | 不发布“全面 tcgen05 重写”；发布可移植 v1 基线和受 guard 的 value split。tcgen05 只继续做 K2 state-update 专版，达到门槛后再并入 | 指令利用率、完整通路、瓶颈、精度、维护面共同决策 |

这里的“完成”表示题目要求的讨论有结论和实验支撑，不表示已经完成生产级 tcgen05 K2。完整 K2 集成属于下一轮 kernel 实现，而本轮 tcgen05 full-path 是严格标注的 state-update GEMM 代理实验。

## 2. 证据与项目位置

### 2.1 源码依据

| 文件 | 本报告使用它回答什么 |
|---|---|
| [`FlashKDA/docs/20260420-flashkda-v1-deep-dive.md`](FlashKDA/docs/20260420-flashkda-v1-deep-dive.md) | 官方对 C16、FP16 inverse、BF16 state 的设计说明 |
| [`FlashKDA/csrc/smxx/fwd_kernel1.cuh`](FlashKDA/csrc/smxx/fwd_kernel1.cuh) | gate/ex2、L/Mqk、Neumann inverse、K1 TMA workspace |
| [`FlashKDA/csrc/smxx/utils.cuh`](FlashKDA/csrc/smxx/utils.cuh) | 16×16 SM80 MMA 和 `L²/L⁴/L⁸` product-doubling inverse |
| [`FlashKDA/csrc/smxx/fwd_kernel2.cuh`](FlashKDA/csrc/smxx/fwd_kernel2.cuh) | K2 TMA pipeline、BF16 state、六阶段 fused MMA、value-column split |
| [`FlashKDA/csrc/smxx/fwd_launch.cu`](FlashKDA/csrc/smxx/fwd_launch.cu) | C16 固定值、split kernel 实例和 `N×H` dispatch |
| [`../../cuda/m4_gemm/05_thin_gemm.cu`](../../cuda/m4_gemm/05_thin_gemm.cu) | assignment 4.5 和 `in_proj_qkvgfab` 参照形状 |

### 2.2 新增实验

| 实验 | 脚本/源码 | 原始结果 |
|---|---|---|
| C16/32/64 exponent、SMEM、inverse | [`experiments/chunk_size_counterfactual.py`](experiments/chunk_size_counterfactual.py)、[`microbench/chunk_resource_microbench.cu`](microbench/chunk_resource_microbench.cu) | [`chunk_size_b300.log`](results/b300_20260911_stage2/chunk_size_b300.log)、[`chunk_size_counterfactual_b300.csv`](results/b300_20260911_stage2/chunk_size_counterfactual_b300.csv) |
| tcgen05 完整数据通路代理 | [`experiments/run_tcgen05_fullpath_b300.sbatch`](experiments/run_tcgen05_fullpath_b300.sbatch) | [`tcgen05_fullpath_b300.log`](results/b300_20260911_stage2/tcgen05_fullpath_b300.log) |
| H=12 baseline/auto NCU | [`experiments/run_roofline_h12_b300.sbatch`](experiments/run_roofline_h12_b300.sbatch) | [`roofline/`](results/b300_20260911_stage2/roofline/) |
| NCU 归一化与逻辑 roofline | [`experiments/summarize_ncu_roofline.py`](experiments/summarize_ncu_roofline.py) | [`roofline_summary_h12.csv`](results/b300_20260911_stage2/roofline/roofline_summary_h12.csv) |
| 4.5 同卡瘦 GEMM | [`experiments/run_thin_gemm_b300.sbatch`](experiments/run_thin_gemm_b300.sbatch) | [`thin_gemm_kda_b300.log`](results/b300_20260911_stage2/thin_gemm_kda_b300.log) |
| BF16 state 扩展矩阵 | [`experiments/state_rounding_extended.py`](experiments/state_rounding_extended.py) | [`state_rounding_extended_b300.csv`](results/b300_20260911_stage2/state_rounding_extended_b300.csv)、[`state_rounding_extended_b300.log`](results/b300_20260911_stage2/state_rounding_extended_b300.log) |

已有的 split、第一轮精度和 MMA 原始结果仍分别保存在 [`results/b300_20260910/`](results/b300_20260910/) 与 [`results/b300_20260910_split/`](results/b300_20260910_split/)。

## 3. 讨论点 1：CHUNK=16 的三个理由

### 3.1 数值范围：最先破，而且是 correctness 硬错误

生产 gate 的自然对数范围为 `g∈(-5,0)`。最坏情况下，第 j 个 token 的累计 gate 接近 `-5j`，K1 同时计算：

```text
decay   = exp(cumsum(g))
restore = exp(-cumsum(g))
```

BF16 与 FP32 均为 8-bit exponent；kernel 使用 `ex2.approx.ftz.f32`，因此 FP32 subnormal 会先被 FTZ 清零。关键边界为：

```text
ln(min normal FP32/BF16) = -126 ln2 = -87.3365
ln(max BF16)             = ln((2-2^-7)·2^127) = 88.7189
```

纸面结果：C16 的最坏累计值为 -80，两边安全；第 18 token 为 -90，同时越过下溢和上溢边界。

新增 CUDA kernel 直接发射与生产路径相同的 `ex2.approx.ftz.f32`。结果为：

| token | decay FP32 | restore FP32 | decay BF16 | restore BF16 |
|---:|---:|---:|---:|---:|
| 16 | `1.804851e-35` | `5.540624e34` | `1.805559e-35` | `5.549267e34` |
| 17 | `1.216096e-37` | `8.223031e36` | `1.219575e-37` | `8.224598e36` |
| 18 | `0` | `Inf` | `0` | `Inf` |
| 32 | `0` | `Inf` | `0` | `Inf` |
| 64 | `0` | `Inf` | `0` | `Inf` |

所以 C32 最先破的不是“误差稍大”，而是第 18 token 出现确定的非有限数据通路。每 16 token 重置指数 anchor 的 counterfactual 在 C32/C64 均得到 `anchor16_bad_values=0`，证明“以 16 为单位 rescale”能修复局部 exponent 范围；它尚不等于完整大-CHUNK recurrence 已正确实现。

### 3.2 Neumann inverse：理论复杂度和实测延迟要分开

严格下三角 L 满足 `L^C=0`。当前 product-doubling 依次构造 `L²/L⁴/L⁸`，每一级同时更新 inverse。C16/32/64 分别需要 6/8/10 次 C×C GEMM。

| C | 每 chunk inverse FLOP | 固定 T 理论总 FLOP/C16 | GPU fixed-T 实测 | 实测/C16 | 每 chunk 实测 |
|---:|---:|---:|---:|---:|---:|
| 16 | 49,152 | 1.00× | 0.09629 ms | 1.000× | 0.02351 µs |
| 32 | 524,288 | 5.33× | 0.10526 ms | 1.093× | 0.05140 µs |
| 64 | 5,242,880 | 26.67× | 0.12836 ms | 1.333× | 0.12535 µs |

实验固定总 token 为 65,536，因此 batch chunk 数分别为 4096/2048/1024。实测增长远小于理论 FLOP 增长，是因为 PyTorch batched tensor-core GEMM 在大 C 上利用率更高；这不能推翻复杂度结论，也不能拿来预测当前一-warp fused inverse。对生产 kernel 更相关的是：

- 每 chunk 延迟 C32/C64 已是 C16 的 2.19×/5.33×；
- 当前 C16 把完整 fragment 保存在一个 warp 寄存器内，大 C 必须重做 warp 分工和中间 staging；
- FP16-vs-FP64 inverse 相对 RMSE 从 `1.57e-5` 增至 `2.39e-5`/`3.66e-5`，仍有限但单调变差。

因此报告同时保留“算法工作量”和“GPU batched microbench”两列，不能用其中一个替代另一个。

### 3.3 MMA 形状和 shared-memory 墙

SM80 `m16n8k16` 对 C32/C64 仍然整除；失效的是当前“一 warp 一个 16×16 inverse”的映射，而不是 ISA 整除关系。

根据 K2 三段 input、两段 output、state conversion union 推导的动态 SMEM，并用实际 `cudaFuncSetAttribute + launch` 验证：

| C | 请求动态 SMEM | B300 结果 |
|---:|---:|---|
| 16 | 99,456 B | attribute 成功，launch 成功 |
| 32 | 166,528 B | attribute 成功，launch 成功，但最多低 occupancy |
| 64 | 313,024 B | attribute 返回 `invalid argument` |

B300 单 block opt-in 上限实测为 232,448 B，因此 C64 在真实功能实现前已经撞上资源硬墙。

### 3.4 讨论点 1 的 kernel 决策

三个理由的先后顺序是：C32 先发生 exponent correctness 失败；随后 inverse 成本/映射恶化；到 C64 再出现 SMEM 无法 launch。生产版继续保留 C16。若研究 C32，必须把以下三项作为一个方案，而不是只改模板常量：

1. 每 16 token anchor/rescale；
2. 16×16 block-triangular solve，而不是完整 32×32 product-doubling；
3. 缩减 K2 stages 或重排 state/input 生命周期。

C64 不属于下一轮低风险候选。

## 4. 讨论点 2：tcgen05 最小 tile、供数与写回

### 4.1 纸面形状

Dense BF16、`cta_group::1` 的最小 tcgen05 M 为 64，而 FlashKDA 多数逻辑 M 是 C=16。

| 子计算 | 逻辑 GEMM | tcgen05 物理映射 | 有用 FLOP |
|---|---|---|---:|
| K1 L/Mqk | `16×128 · 128×16` | `m64n16k16`，K 循环 | 25% |
| inverse 单步 | `16×16 · 16×16` | `m64n16k16` | 25% |
| K2 chunk×state/output | `16×128 · 128×128` | `m64n128k16` | 25% |
| K2 state update | `128×16 · 16×128` | `m128n128k16` | 100% |

所以“C16 不匹配 tcgen05”只适用于 M=C 的三类计算，不能扩展成“所有计算都不匹配”。state update 是唯一清楚的正例。

### 4.2 第一层：skinny 指令 microbench

[`chunk16_mma_microbench.cu`](microbench/chunk16_mma_microbench.cu) 比较两个 SM80 `m16n8k16` 与一个 tcgen05 `m64n16k16`。148 CTA、256 次内循环、5 次重复平均：

| 路径 | 时间 | 有用 TFLOP/s | 物理 TFLOP/s |
|---|---:|---:|---:|
| SM80 精确 M16 | 6.159 µs | 50.39 | 50.39 |
| tcgen05 物理 M64 | 8.207 µs | 37.82 | 151.27 |

tcgen05 物理吞吐约 3×，但做了 4× 行数，最终有用吞吐只有 SM80 的约 75%，耗时 1.333×。这直接否定 K1 和 K2 M=16 计算的机械替换。

### 4.3 第二层：精确 `m128n128k16` 算术

[`state_update_mma_microbench.cu`](microbench/state_update_mma_microbench.cu) 让 HMMA 和 tcgen05 做相同的 `128×16 · 16×128` 工作，每次 kernel 连续累加 64 次：

| Grid | HMMA | tcgen05 | tcgen05/HMMA | 局部加速 |
|---:|---:|---:|---:|---:|
| 1 CTA | 20.07 µs | 8.21 µs | 0.409× | 2.44× |
| 96 CTA | 20.49 µs | 9.24 µs | 0.451× | 2.22× |
| 148 CTA | 20.49 µs | 9.39 µs | 0.458× | 2.18× |

这证明精确 state-update tile 的算术收益是真实的，但该层输入已经位于 SMEM/寄存器，不能单独代表 K2。

### 4.4 第三层：TMA→tcgen05/TMEM→epilogue/TMA store

用户要求“换 tcgen05 必须包含相应供数和写数模式”，因此新增了 pinned CUTLASS full-path 代理。作业从 CUTLASS `70_blackwell_fp16_gemm.cu` 生成 BF16、`MmaTileShape=128×128×16`、cluster=1 的版本，包含：

1. global→SMEM TMA mainloop 与合法 swizzle/descriptor；
2. `m128n128k16` tcgen05；
3. FP32 TMEM accumulator；
4. TMEM→register epilogue；
5. BF16 global output/TMA store；
6. CUTLASS device reference 正确性验证。

五次结果：

| 形状 | 平均时间 | 结果 | 解释 |
|---|---:|---|---|
| `128×128×16` 单 state tile | 6.187 µs | 5/5 Passed | 单 tile 被 launch、TMA/TMEM 建立和 epilogue 固定成本主导 |
| `18944×128×16`，M 方向 148 tiles | 6.213 µs | 5/5 Passed | 固定成本被 tile scheduler 摊薄；这是共享 B 的 occupancy 上界，不等价于 148 个独立 head |

SASS 同时出现 `UTMALDG.3D`、`UTCHMMA`、TMEM epilogue 和 `UTMASTG.3D`，因此该实验不再是“只测一条 MMA”。完整输出见 [`tcgen05_fullpath_b300.log`](results/b300_20260911_stage2/tcgen05_fullpath_b300.log)。

### 4.5 能否“不动 CHUNK 只换指令”

严谨答案分两层：

- 全面机械替换：不能；M=16 的 25% 利用率已经由负 microbench 验证。
- 只替换 state update：算术上有 2.18～2.44× 局部上限，完整 TMA/TMEM/写回也能正确运行；但单 tile 固定成本约 6.19 µs，若每 chunk 独立启动一定得不偿失。

因此真正可能正收益的 kernel 结构必须让一个 persistent K2 CTA 内的 TMEM state 跨多个 chunk 常驻，TMA 只供应每 chunk 的 `k_restored/U/g_total`，并把 decay 与 BF16 round 语义融合进 epilogue。它已经不是替换 `MMA_Atom` 名称，而是局部数据流重构。

## 5. 讨论点 3：chunk 依赖下的并行度

### 5.1 候选和反例

| 候选 | 能否增加独立工作 | 反例/代价 | 决策 |
|---|---|---|---|
| 多 head 进一个 CTA | 否，反而合并 CTA | TP8 只有 H=12；2/4 head 每 CTA 会降成 6/3 CTA | 不单独采用 |
| persistent kernel | 不创造 state chain | 仍只有 `N×H` 个独立序列，但可摊薄 TMEM setup | 只与 tcgen05 联合研究 |
| 2-CTA/cluster | 单 head 可用两 CTA 协作 | 同步、shared/TMEM ownership 更复杂；skinny tile 没有足够工作 | 当前不采用 |
| 跨 chunk scan | 能打破递推链 | 算法组织、额外状态和全局同步变化最大 | 暂缓 |
| value-column split | state/output columns 独立 | 重复读取 K1 workspace 和 V；过度 split 会增加 wave/流量 | 已实现并 dispatch |

### 5.2 固定工作量因果实验

[`bench_underfill.py`](experiments/bench_underfill.py) 固定 token-head 总工作量，只改变 N 和 H 的组合。N 从 1 增至 16 时，时间约从 1.36 ms 降至 0.21 ms，证明瓶颈变量是独立 state chain/CTA 数，而不是总算术工作。

### 5.3 split=1/2/4/8 扫描

T=8192、N=1 的代表点如下，时间单位 ms：

| H | split1 | split2 | split4 | split8 | 最优 | 相对 split1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.2557 | 1.1046 | 1.1475 | 0.9086 | 8 | 1.382× |
| 12 | 1.3408 | 1.1776 | 1.2167 | 0.9742 | 8 | 1.376× |
| 32 | 1.4415 | 1.2783 | 1.3158 | 1.1426 | 8 | 1.262× |
| 40 | 1.4792 | 1.3150 | 1.4440 | 1.5634 | 2 | 1.125× |
| 72 | 1.6264 | 1.4614 | 1.5945 | 2.2381 | 2 | 1.113× |
| 80 | 1.6703 | 1.9211 | 1.8294 | 3.8222 | 1 | 1.000× |
| 148 | 2.0041 | 2.2436 | 2.7271 | 4.4652 | 1 | 1.000× |
| 160 | 2.5466 | 2.4244 | 4.4469 | 5.9704 | 2 | 1.050× |
| 224 | 2.8507 | 3.7065 | 4.8638 | 7.7424 | 1 | 1.000× |

split=4 在扫描点全部被 1、2 或 8 支配。最终 B300 dispatch：

```text
N×H <= 32     -> split 8
33..72        -> split 2
73..148       -> split 1
149..192      -> split 2
>192          -> split 1
```

自动版通过 580/580 项测试；健康 2032 MHz 的 H=64 fixed 从 0.9105 ms 降到 0.8484 ms，约 6.8%。低并行度点最高约 1.40×。

### 5.4 H=12 NCU 再验证

TP8 每卡 H=12 时，baseline K2 只有 12 CTA；split=8 变为 96 CTA：

| K2 H=12 | Grid | 时间 | SM | DRAM | Waves/SM | 逻辑 TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 12 CTA | 741.89 µs | 2.50% | 2.15% | 0.04 | 14.11 |
| auto split=8 | 96 CTA | 521.44 µs | 7.08% | 3.17% | 0.16 | 20.08 |

同一 NCU 作业内加速 1.423×；K1 基本不变（41.44→41.15 µs）。这是“增加 K2 独立 columns”导致收益的直接证据。

表中 auto 的 thread occupancy 反而从 9.36% 降到 4.69%，并不与加速矛盾：split=8 的 block 从 192 线程缩到 96 线程，而且 96 CTA 仍少于 148 SM；真正改善的是 Waves/SM（0.04→0.16）、可并发 state chains 和 SM throughput（2.50%→7.08%）。这也是不能只拿 occupancy 单指标判断优化的反例。

### 5.5 kernel 启发

value-column split 是当前最可信、风险最低的性能路线。它也说明不能简单追求 CTA 越多越好：到 80/148/224 heads 时，重复 workspace/V 流量和额外执行 wave 已超过并行收益。发布前应把固定 148-SM 分段表改为按设备 SM 数归一化或首次运行 autotune。

## 6. 讨论点 4：compute-bound 还是 memory-bound

### 6.1 口径

B300 使用 BF16 dense compute roof 2468 TFLOP/s、HBM roof 8000 GB/s，因此机器平衡点约：

```text
2468e12 / 8000e9 = 308.5 FLOP/byte
```

KDA 的 FLOP 采用逻辑 MMA 工作量，不把 gate、归一化、格式转换计为 FLOP。DRAM bytes 由 NCU 的 memory throughput×duration 估计。这种 AI 适合比较方向，不等同于硬件执行的所有指令工作。

### 6.2 K1/K2 NCU 与 roofline

| 形状/版本 | kernel | 时间 | 逻辑 GFLOP | DRAM GB | AI | 逻辑 TFLOP/s | SM | DRAM | occupancy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H=12 baseline | K1 | 41.44 µs | 1.107 | 0.1090 | 10.16 | 26.72 | 56.43% | 34.36% | 91.66% |
| H=12 baseline | K2 | 741.89 µs | 10.469 | 0.1224 | 85.56 | 14.11 | 2.50% | 2.15% | 9.36% |
| H=12 auto split | K1 | 41.15 µs | 1.107 | 0.1086 | 10.19 | 26.91 | 56.58% | 34.48% | 92.22% |
| H=12 auto split | K2 | 521.44 µs | 10.469 | 0.1269 | 82.49 | 20.08 | 7.08% | 3.17% | 4.69% |
| H=96 baseline | K1 | 456.90 µs | 8.858 | 1.234 | 7.18 | 19.39 | 73.67% | 35.20% | 97.04% |
| H=96 baseline | K2 | 1292.86 µs | 83.752 | 1.072 | 78.13 | 64.78 | 20.92% | 10.81% | 9.37% |

K1 的 AI 低于 balance point，位于 roofline 的 memory side；但 DRAM 只到约 35%，SM/issue 指标达到 56%～74%，L1 hit 99.4%，所以实际是缓存、数据变换和 instruction issue 混合限制，而不是纯 HBM 饱和。

K2 的 AI 也低于 balance point，但 H=12 的 SM/DRAM 只有 2.50%/2.15%，H=96 也只有 20.92%/10.81%。同时 H=96 只有 96 CTA/148 SM、99,456 B SMEM/CTA、eligible warps 0.35、no-eligible 67.22%。它离两条 roof 都很远，首要分类应是 underfill/recurrence-latency bound。

split=8 把 H=12 K2 提升 1.423×，DRAM bytes 仅从 0.1224 增至 0.1269 GB，SM/DRAM 仍远未饱和，再次排除“原来已经 compute/HBM 打满”的解释。

### 6.3 assignment 4.5：`in_proj_qkvgfab`

同卡 2032 MHz 结果：

| M | 时间 | TFLOP/s | 有效 GB/s | AI | compute roof | BW roof |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16.8 µs | 5.4 | 5354.3 | 1.0 | 0.2% | 66.9% |
| 8 | 15.8 µs | 45.6 | 5714.8 | 8.0 | 1.8% | 71.4% |
| 16 | 16.7 µs | 86.5 | 5431.1 | 15.9 | 3.5% | 67.9% |
| 64 | 15.4 µs | 374.7 | 5967.1 | 62.8 | 15.2% | 74.6% |
| 256 | 23.8 µs | 968.0 | 4070.3 | 237.8 | 39.2% | 50.9% |
| 1024 | 67.8 µs | 1362.1 | 1736.8 | 784.2 | 55.2% | 21.7% |
| 4096 | 215.7 µs | 1711.6 | 928.9 | 1842.7 | 69.4% | 11.6% |
| 16384 | 759.1 µs | 1945.8 | 699.6 | 2781.0 | 78.8% | 8.7% |
| 65536 | 3511.4 µs | 1682.5 | 528.0 | 3186.7 | 68.2% | 6.6% |

M≤16 时性能几乎由固定启动和大权重读取决定，只有 0.2%～3.5% compute roof，却达到 67%～71% 带宽 roof；M=64 仍明显偏 memory side。M≈1024 后 AI 越过机器平衡点并进入 tensor-core 平台。这正是 vLLM 在 M≤16 用 skinny CUDA-core kernel 避开 tensor-core/TMA setup 的原因，也与 FlashKDA M=16 机械换 tcgen05 的负结果一致。

### 6.4 kernel 优先级

1. K2 先补并行度、减少 per-CTA state/SMEM，再讨论 tensor-core 峰值。
2. K1 更值得检查 TMA/cache 复用、scalar/issue 和 layout conversion。
3. tcgen05/TMEM 若跨 chunk 常驻，会改变 K2 的 bytes 和 occupancy，集成后必须重新采 NCU，不能沿用本表分类。

## 7. 讨论点 5：BF16 state 精度验证

### 7.1 因果隔离设计

两条 FP64 recurrence 使用完全相同的 q/k/v/g/beta 和初始 state：

- gold：chunk 边界保持 FP64 state；
- counterfactual：每 16 token 只把 state 做一次 `FP64→BF16→FP64`；
- 其余计算、输入和调用顺序完全一致。

因此差值只归因于 BF16 state storage，而不是 q/k/v、MMA 或输出 BF16。指标包括 output/final-state 的 relative RMSE、mean/p99/max absolute error、cosine、norm、nonfinite，并记录长度曲线。

第一轮 27 组覆盖 T={1K,8K,32K}、raw gate={-8,0,8}、initial scale={0,1,100}。新增 18 组覆盖：

- seeds `20260911/12/13`；
- weak、random、alternating gate；
- random、near-zero (`1e-4`)、near-one (`1-1e-4`) beta；
- T=32K/128K；
- 每 4096 token 显式 CPU BF16 serialization/re-ingestion，共 7 次 handoff；
- initial-state scale=100 压力项。

### 7.2 主要结果

| 场景 | T | output rel-RMSE | state rel-RMSE | 结论 |
|---|---:|---:|---:|---|
| weak gate，random beta，3 seeds | 32K | `0.4389%～0.4394%` | `0.4487%～0.4584%` | 稳定压力区，seed 波动很小 |
| random gate，random beta，3 seeds | 32K | `0.00823%～0.00827%` | `0.1673%～0.1680%` | 常规区 output 误差很小 |
| alternating gate，random beta，3 seeds | 32K | `0.03334%～0.03379%` | `0.1653%～0.1664%` | 时变 gate 不引起发散 |
| weak gate，beta≈0 | 32K | **0.7430%** | 0.7275% | 新增 output 最坏项；gold norm 较小，应同时看绝对误差 |
| weak gate，beta≈1 | 32K | 0.3894% | 0.4040% | 未超过 weak/random 压力区 |
| random gate，beta≈0 | 32K | 0.000081% | 0.1640% | output 绝对值很小，state 仍稳定 |
| weak gate，random beta | 128K | 0.4393% | 0.4594% | 与 32K 基本相同，无长度增长 |
| random gate，random beta | 128K | 0.00820% | 0.1662% | 与 32K 基本相同 |
| weak gate，init scale=100 | 1K | 0.4282% | **1.2118%** | final-state 最坏；大初始状态尚未完全遗忘 |

45 组（27+18）全部 `output_nonfinite=0`、`state_nonfinite=0`。弱衰减 128K state curve 在约 0.45% 附近波动，没有随 token 数单调累积；random gate 维持约 0.166%。

handoff 组与无 handoff 组逐指标相同，因为生产语义本来就在每 16 token BF16 round；额外 BF16 serialization 是幂等的。这是预期的正结果，也说明 handoff 本身没有引入第二次量化误差。

### 7.3 如何解读“最坏 0.743%/1.212%”

- relative RMSE 对小 gold norm 敏感；beta≈0 的 output mean absolute error只有约 `1.28e-5`，不能只看 0.743%。
- 大初始 state 的短序列是 final-state 相对误差最大项；随着衰减遗忘，它不会持续保持最坏值。
- 这些结果证明数值稳定性和误差量级，不等价于模型 perplexity 完全无损；模型级指标属于接入训练/推理栈后的发布验证。

### 7.4 kernel 启发

BF16 state 目前不是必须立即改成 FP32 的 correctness 故障。若 tcgen05 原型让 state 跨 chunk 常驻 TMEM，可把 FP32-TMEM 与 BF16-round 两种模式做 A/B：前者可能同时省去 round-trip 并降低误差，但 final-state ABI 仍应按现有 BF16 输出以保持兼容。所有新实现必须保留 weak gate、beta≈0 和 large-initial-state 三个压力项。

## 8. 讨论点 6：v2 是否出 SM100a 专版

### 8.1 支持专版的论据

1. K2 占主要时间；H=96 NCU 中占两主 kernel 的 73.89%。
2. state update 精确匹配 `m128n128k16`，裸算术实测快 2.18～2.44×。
3. CUTLASS 全通路在 SM103 上正确运行，SASS 已证明 TMA、UTCHMMA、TMEM epilogue、TMA store 都能落地。
4. persistent TMEM state 可能同时减少 SMEM state 压力和 BF16 chunk-boundary round-trip。

### 8.2 反对全面专版的论据

1. K1 和 K2 其余 M=16 GEMM 只有 25% tcgen05 有用 FLOP，skinny microbench 已实测慢 1.333×。
2. 当前首先限制 K2 的是 CTA underfill/递推延迟，不是 HMMA 峰值；H=12 baseline 的 SM/DRAM 仅 2.50%/2.15%。
3. 单 state tile 全通路约 6.19 µs，说明 TMEM/TMA setup 只有跨 chunk 常驻才能摊薄。
4. 生产 K2 还包含 decay、INV/Mqk、U、output、BF16 ABI 和 varlen tail；generic GEMM Passed 不能替代 K2 correctness。
5. SM80 MMA 路径更易在多代架构复用；SM100/103 专版会新增架构 dispatch、CI 和维护矩阵。

### 8.3 构建体积观测

[`binary_sizes.csv`](results/b300_20260911_stage2/binary_sizes.csv) 记录了现有产物：root baseline 16.91 MB、auto build 14.29 MB、固定 split2/4/8 为 17.46/17.23/16.08 MB，standalone tcgen05 proxy 1.51 MB。由于这些目录的构建宏和编译时点不同，不能把差值当成纯增量；它只说明当前没有证据支持“多 split 必然导致巨大二进制膨胀”。发布前必须用同一 clean build、相同 flags 再测 compile time 和 `.text` 增量。

### 8.4 最终作者决策

**v2 不出全面 tcgen05 专版。** 推荐的发布结构是：

1. 保留通用 SM80-MMA v1 作为默认和 fallback；
2. 把已验证的 value-column split 做成 Blackwell/B300 guard，并把阈值设备化；
3. 单独开发“persistent K2 + TMEM state + tcgen05 state update”实验后端；
4. 不改 K1 inverse 和 M=16 计算；不推进 C64。

tcgen05 K2 后端只有同时达到以下门槛才进入发布：

| 项目 | go 条件 |
|---|---|
| recurrence 性能 | H=12/64/96、fixed/varlen 几何平均至少 +5% |
| 端到端性能 | 六个官方 benchmark 几何平均至少 +3% |
| 高并行度回退 | 任一正式形状不慢超过 2% |
| 正确性 | 580 项现有测试通过；weak/beta≈0/large-init 精度不劣于现语义 |
| fallback | 非 SM100/103、unsupported shape 自动回到现有实现 |
| 工程成本 | clean build 的 compile time、`.text` 和 CI 矩阵可接受 |

这不是保守地放弃 SM100，而是把新 ISA 放到唯一被数据证明匹配的位置。

## 9. 实验可复现流程

远端 SSH 视角：

```bash
ssh b300-vscode
cd ~/flashkda-repro-1ce47ea

# 讨论点 1
sbatch experiments/run_chunk_size_b300.sbatch

# 讨论点 2：完整供数/TMEM/写回代理
sbatch experiments/run_tcgen05_fullpath_b300.sbatch

# 讨论点 3：已有扫描和自动版
sbatch experiments/run_underfill_b300.sbatch
sbatch experiments/run_split_dense_scan_b300.sbatch
sbatch experiments/run_split_profiles_b300.sbatch
sbatch experiments/run_auto_full_benchmark_b300.sbatch

# 讨论点 4：TP8 H=12 baseline vs auto
sbatch experiments/run_roofline_h12_b300.sbatch

# 讨论点 5
sbatch experiments/run_state_rounding_b300.sbatch
sbatch experiments/run_state_rounding_extended_b300.sbatch

squeue -u "$USER"
```

瘦 GEMM 在作业仓库运行：

```bash
cd ~/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/cuda
sbatch run_thin_gemm_b300.sbatch
```

NCU CSV 的汇总命令：

```bash
python experiments/summarize_ncu_roofline.py \
  --heads 12 \
  --input baseline results/b300_20260911_stage2/roofline/baseline_h12.csv \
  --input auto_split results/b300_20260911_stage2/roofline/auto_h12.csv \
  --output results/b300_20260911_stage2/roofline/roofline_summary_h12.csv
```

计时数据只在同一作业内横比；NCU 使用 `--clock-control none`，其 duration 用于 kernel 归因和同次 baseline/auto 对照，不与健康时钟 benchmark 的绝对延迟拼表。

## 10. 从实验到下一阶段 kernel 的路线

按证据强度排序：

1. **工程化 split dispatch。** 把固定 `N×H` 阈值换成 SM-count 感知表或安装时 autotune，并补不规则 varlen/TP 形状。
2. **做 persistent tcgen05 K2 原型。** 只替换 state update，TMEM state 跨 chunk 常驻；供数、decay、round 和写回一起设计。
3. **组合实验。** 比较 baseline、split、tcgen、split+tcgen 四条路径，防止两个优化争用 SMEM/TMEM 后互相抵消。
4. **重新 NCU 分类。** 若 TMEM 降低 SMEM 或流量，K2 的瓶颈可能从 underfill 移向 compute/TMEM/TMA。
5. **最后做发布判定。** 使用第 8.4 节门槛，而不是以裸 MMA 的 2.4× 决定是否发布。

当前最扎实的路线不是改大 CHUNK，也不是全面换指令，而是：**C16 保持不变，先把 value split 工程化，再为 K2 state update 构建供数—TMEM—decay—写回一体化的 tcgen05 persistent 专版。**
