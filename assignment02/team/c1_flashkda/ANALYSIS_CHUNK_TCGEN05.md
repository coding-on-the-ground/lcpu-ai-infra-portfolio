# FlashKDA：CHUNK=16 与 tcgen05 的量化分析

- 日期：2026-09-10
- 设备验证：NVIDIA B300 SXM6 AC（SM103，148 SM，最高 SM 时钟 2032 MHz）
- 分析范围：`TASK.md` 讨论点 1、2；`D=128`，`lower_bound=-5`
- 讨论点 2、3、5 的证据边界、反例与下一阶段实验矩阵另见 [DISCUSSION_2_3_5.md](DISCUSSION_2_3_5.md)。
- 结论先行：`CHUNK=32` 最先破的是指数动态范围；`CHUNK=64` 在数值已经失效之外，现有 K2 的三级流水共享内存也装不下。SM80 指令的整除关系在 32/64 并没有失效，但当前“一 warp、一个 16×16 寄存器逆”的实现会失效，Neumann 总工作量分别增至 5.33×、26.67×。tcgen05 的 bf16 最小 M 是 64，不匹配 CHUNK=16；实测不改算法只把一个逻辑 `m16n16k16` 映射成 `m64n16k16`，有用吞吐约为 SM80 精确 tile 的 75%，耗时约 1.33×。

## 1. 文档和源码依据

FlashKDA 自带的 [deep dive](FlashKDA/docs/20260420-flashkda-v1-deep-dive.md) 明确给出三个定性理由：bf16 动态范围、16×16 Neumann 求逆和 SM80 MMA 映射。实现中的对应位置是：

- [fwd_launch.cu](FlashKDA/csrc/smxx/fwd_launch.cu) 把 `CHUNK` 固定为 16。
- [fwd_kernel1.cuh](FlashKDA/csrc/smxx/fwd_kernel1.cuh) 先用 `gate_scale=-5·log2(e)` 形成逐 token 累加，再对正、负累计值调用 `ex2.approx.ftz.f32`，并转换为 bf16。
- [utils.cuh](FlashKDA/csrc/smxx/utils.cuh) 的 16×16 GEMM 使用两个 `SM80_16x8x16` atom；Neumann 逆依次构造 `L²、L⁴、L⁸`。
- [fwd_kernel2.cuh](FlashKDA/csrc/smxx/fwd_kernel2.cuh) 的主 MMA atom 同样是 `SM80_16x8x16_F32BF16BF16F32_TN`。

NVIDIA PTX 文档说明 `ex2.approx.ftz.f32` 的结果若落入 subnormal 会被冲为带符号零：[PTX `ex2`](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-ex2)。NVIDIA CUTLASS 文档给出的 dense bf16 tcgen05 约束是：`cta_group::1` 的 M 只能取 64 或 128，N 从 8 到 256、步长 8，K 固定 16：[tcgen05 F16/BF16 MMA](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_nvgpu_tcgen05.html#cutlass.cute.nvgpu.tcgen05.MmaF16BF16Op)。

## 2. CHUNK=16/32/64：哪个先破

### 2.1 数值范围：第 18 个 token 已越界

gate 的自然对数值范围是 `g∈(-5,0)`。最坏情况下，第 `j` 个 token 的累计值接近 `-5j`，kernel 同时需要：

```text
decay   = exp(cumsum(g))
restore = exp(-cumsum(g))
```

bf16 与 fp32 都有 8-bit exponent。关键边界为：

```text
ln(min normal) = ln(2^-126)                         = -87.3365
ln(max bf16)   = ln((2 - 2^-7) · 2^127)            =  88.7189
```

虽然 bf16 还有 subnormal 到 `2^-133`，这里先由 `ex2.approx.ftz.f32` 计算，因此 subnormal 结果已经被 FTZ 清零，不能拿 bf16 subnormal 当余量。

| CHUNK | 最坏 `cumsum` | `exp(cumsum)` | `exp(-cumsum)` | 结论 |
|---:|---:|---:|---:|---|
| 16 | -80 | `1.805e-35` | `5.541e34` | 两边均安全 |
| 32 | -160 | `3.257e-70` | `3.070e69` | 前者下溢为 0，后者上溢为 inf |
| 64 | -320 | `1.061e-139` | `9.424e138` | 同上，且更严重 |

CHUNK=16 的范围余量并不小：decay 比最小 normal 大约 1536×，restore 比最大 bf16 小约 6117×。但该安全区只到第 17 个最坏 token；第 18 个 token 的累计值为 -90，已经同时越过 `-87.34` 与 `+88.72` 两条边界。因此 CHUNK=32 不是“精度稍差”，而是在不做 intra-chunk rescale 时存在确定的 0/inf 路径。这是三个理由中第一个真正的算法级硬边界。

### 2.2 Neumann 求逆：32/64 能算，但成本陡增

`L` 是严格下三角矩阵，所以 `L^C=0`。代码从 `INV=I-L` 开始，每一级做两次矩阵乘：

```text
L²  = L·L;       INV = INV + INV·L²    -> 覆盖到 L³
L⁴  = L²·L²;     INV = INV + INV·L⁴    -> 覆盖到 L⁷
L⁸  = L⁴·L⁴;     INV = INV + INV·L⁸    -> 覆盖到 L¹⁵
```

因此 C=16 需要 6 次 C×C GEMM；C=32 还要 `L¹⁶` 一级，共 8 次；C=64 再要 `L³²` 一级，共 10 次。

| CHUNK C | C×C GEMM 数 | 每 chunk FLOP：`#gemm·2C³` | 相对 C16/每 chunk | 固定序列长度下相对总 FLOP |
|---:|---:|---:|---:|---:|
| 16 | 6 | 49,152 | 1× | 1× |
| 32 | 8 | 524,288 | 10.67× | 5.33× |
| 64 | 10 | 5,242,880 | 106.67× | 26.67× |

最后一列已经考虑 chunk 数从 `T/16` 降到 `T/32`、`T/64`。所以大 CHUNK 并不会靠“chunk 更少”抵消 inverse；复杂度按约 `T·C²·log C` 增长。

用当前 SM80 `m16n8k16` atom 计数更直观：一次 C×C GEMM 在 C=16/32/64 时分别需要 2/16/128 条 atom，整个 inverse 是 12/128/1280 条，仍是 1×/10.67×/106.67×。此外，现有函数把整个 16×16 fragment 融在一个 warp 的寄存器中；C=32/64 虽仍可被 16、8 整除，却已经不是“改模板常量”能扩展，必须重做 warp 分工、寄存器交换和/或 shared-memory staging。

### 2.3 内存与流水资源

K1/K2 之间的 workspace 每 tile 为：

```text
3·C·D·2 + D·4 + 2·C²·2 bytes, D=128
```

| CHUNK | workspace/tile | workspace/token | 相对 C16/token |
|---:|---:|---:|---:|
| 16 | 13,824 B | 864 B | 1× |
| 32 | 29,184 B | 912 B | 1.056× |
| 64 | 66,048 B | 1,032 B | 1.194× |

全局 workspace 的每-token 增幅不算大，真正的资源墙在 K2 三级输入流水。按源码中各数组的元素数计算：

```text
one input stage I(C) = 8·C·D + 576 + 4·C² bytes
one output stage O(C)= 2·C·D bytes
pipeline payload     = 3·I(C) + 2·O(C)
state_acc            = D·D·2 = 32 KiB
```

该 payload 与固定的 64 KiB fp32 state conversion buffer 取 union。C=16 时 union 由 64 KiB buffer 主导，NCU 实测整个 K2 dynamic shared memory 为 99,456 B。C=32 的静态估算约 162.6 KiB，尚可启动但只能容纳一 CTA/SM；C=64 在 barrier/alignment 之前已约 313,024 B。B300 实测 opt-in 上限为 232,448 B/block，因此 C=64 至少超约 80 KiB，必须减少 stages 或重新安排生命周期才能启动。

### 2.4 三个理由的严格排序

| 理由 | C=32 | C=64 | 性质 |
|---|---|---|---|
| bf16/`ex2.ftz` 动态范围 | 第 18 token 起 0/inf | 同样失败 | 最先发生的算法硬错误 |
| Neumann inverse | 可算，总成本 5.33× | 可算，总成本 26.67× | 性能和实现复杂度爆炸 |
| SM80 atom 对齐 | 仍整除，但一-warp实现失效 | 仍整除，但一-warp实现失效 | 不是 ISA 硬限制，是当前 mapping 限制 |
| K2 shared memory | 约 162.6 KiB，可启动但低占用 | 约 313 KiB，超过 232,448 B | C64 的实现级硬墙 |

结论是：若要试 C=32，第一件事必须是 rescale，而不是扩 Neumann 模板；若要试 C=64，在 rescale 之外还必须同时重写 inverse 和 K2 pipeline。

## 3. tcgen05 与 CHUNK=16 的纸面映射

### 3.1 最小 tile 不匹配

bf16 tcgen05 的最小 dense 1-CTA atom 是 `m64n8k16`，而当前 SM80 atom 是 `m16n8k16`。因此只要某个 GEMM 的 M 轴就是 CHUNK=16，tcgen05 至少有 4× 的 M 轴物理工作：

| FlashKDA 子计算（D=128） | 逻辑 GEMM | tcgen05 映射 | 有用 FLOP 比例 |
|---|---|---|---:|
| K1 `L/Mqk` | `16×128 · 128×16` | `m64n16k16`，K 循环 8 次 | 25% |
| Neumann 单步 | `16×16 · 16×16` | `m64n16k16` | 25% |
| K2 chunk×state/output | `16×128 · 128×128` | `m64n128k16`，K 循环 8 次 | 25% |
| K2 state update | `128×16 · 16×128` | `m128n128k16` | 100% |

最后一项很重要：CHUNK=16 并不意味着所有计算都与 tcgen05 冲突。`D×C · C×D` 的 state update 恰好能填满 tcgen05。但要只替换这一段，需要把输入搬进 tcgen05 所需的 SMEM descriptor、把 F32 accumulator 放在 TMEM，并处理 chunk 间 state 依赖与当前 bf16 state 语义；这已经是 K2 数据流重构，不是把 `MMA_Atom` 名字替换掉。

把 4 个 head/chunk 简单塞进 M=64 也不能自动解决：各 head 的左右操作数都不同，普通 GEMM 会产生跨 head 的非对角结果。做 block-diagonal packing 会引入零填充和额外 K/N 工作；对 4 个独立 16×16 inverse，`64×64×64` 物理 GEMM 中只有 `4·16³/64³=6.25%` 是有用 FLOP。

NVIDIA 的 Blackwell 教程还明确展示 tcgen05 的数据通路是 `SMEM operands -> tcgen05.mma -> TMEM accumulator -> tcgen05.ld -> registers`，并需要异步完成管理：[CUTLASS SM100 tutorial](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/blackwell/01_mma_sm100.cu)。这部分固定成本对小 tile 尤其敏感。tcgen05 的峰值虽高，NVIDIA 给出的 dense f16/bf16 吞吐定位约为 Hopper WGMMA 的 2×，但那是填满大 tile 的物理吞吐，不等于 CHUNK=16 的有用吞吐：[Blackwell SM100 GEMMs](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)。

## 4. B300 microbench

### 4.1 实验设计

代码与原始结果：

- [chunk16_mma_microbench.cu](microbench/chunk16_mma_microbench.cu)
- [run_b300.sbatch](microbench/run_b300.sbatch)
- [chunk16_mma_b300.log](microbench/chunk16_mma_b300.log)

对照路径：

1. SM80：与 FlashKDA 相同的 `mma.sync.m16n8k16.bf16`，两条 atom 精确覆盖一个逻辑 `m16n16k16`。
2. tcgen05：硬件允许的 `m64n16k16`；只把前 16 行计作 CHUNK=16 有用工作，其余 48 行是不可避免的物理空算。
3. 每个 kernel 内连续累加 256 次，以摊薄 launch、TMEM alloc/dealloc 和 epilogue；输入全为 1，输出检查分别得到预期值。
4. 分别测 1 CTA 和 148 CTA（每 SM 一 CTA），每项 warmup 30、计时 200 次，整组重复 5 次。
5. 反汇编确认两条路径分别产生 `HMMA.16816.F32.BF16` 与 `UTCHMMA`（B300 上 tcgen05 的 SASS 名称）。

### 4.2 结果（5 次平均）

| Grid | SM80 时间 | tcgen05 时间 | tcgen05/SM80 | SM80 有用 TFLOP/s | tcgen05 有用 TFLOP/s | tcgen05 物理 TFLOP/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 CTA | 6.162 µs | 8.203 µs | 1.331× | 0.340 | 0.256 | 1.023 |
| 148 CTA | 6.159 µs | 8.207 µs | 1.333× | 50.39 | 37.82 | 151.27 |

kernel 内部 cycle 计数稳定为 SM80 7,188 cycles、tcgen05 9,173 cycles；排除 host launch 部分后，tcgen05 仍是 1.276×。tcgen05 的物理吞吐约为 SM80 有用吞吐的 3×，说明新硬件确实更快；但它为一个 CHUNK=16 逻辑 tile 做了 4× FLOP，最终有用吞吐只剩约 75.0%，正收益被 tile 浪费和 TMEM/异步管理成本吃掉。

这个 microbench 是“指令替换是否值得”的隔离实验，不是完整 FlashKDA 的端到端预测：它没有包含 TMA、真实布局转换、六步 Neumann 数据依赖或 K2 fusion。加入这些集成成本通常只会让最小 tile 更不利；但 `m128n128k16` state update 是可能的正例，应作为下一阶段单独 microbench，而不能由本实验否定。

## 5. 当前决策

1. 不建议在 `CHUNK=16` 下全面把 SM80 atom 机械替换为 tcgen05；纸面利用率 25%，B300 microbench 也给出约 25% 有用吞吐损失。
2. 不建议先改 CHUNK=32/64 再看性能。C32 必须先完成严格 rescale 和正确性对拍；C64 还必须同步降低 K2 shared-memory stages。
3. 下一步最有信息量的切面是只研究 K2 的 `m128n128k16` state update：比较 HMMA 与 tcgen05，并把 TMEM state 驻留、bf16 round-trip 和 chunk 依赖成本全部计入。只有该实验为正，才值得进入完整 K2 专版。
