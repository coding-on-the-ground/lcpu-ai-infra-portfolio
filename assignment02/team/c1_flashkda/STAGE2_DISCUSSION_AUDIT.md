# FlashKDA 第二阶段讨论分析审计报告

- 日期：2026-09-10
- 对照要求：[`TASK.md`](TASK.md) 第二层的 6 个讨论点
- 审计范围：题目目录中的源码、实验脚本、B300 日志、CSV、NCU 报告、SASS 和已有分析文档
- 判断规则：只有“题目问题被直接回答、要求的量化/实验已执行、原始结果可追溯、结论边界写清楚”才记为完全满足。纸面估算不能代替题目明确要求的 microbench，局部裸指令实验也不能代替完整 kernel 数据通路。

## 1. 总结结论

第二阶段目前**不是 6/6 全部闭环**。讨论点 3 已完整满足并进一步完成了一个有正收益的第三层挑战实现；讨论点 1、2、4、5 已有有效证据但仍缺关键实验；讨论点 6 只有分散论据，尚未形成正式的双边发布决策。

| 讨论点 | 当前状态 | 已完成的核心证据 | 主要缺口 |
|---|---|---|---|
| 1. CHUNK=16/32/64 | 部分满足 | 数值边界、Neumann FLOP、workspace/SMEM、MMA 映射均已量化 | 没有 C32/C64 rescale/reference microbench，也没有真实资源/性能验证 |
| 2. tcgen05 与 CHUNK=16 | 部分满足 | 纸面 tile 利用率；skinny tile 和精确 `m128n128k16` 两档 microbench；SASS 验证 | 没有真实 TMA/SMEM 供数、TMEM 常驻、decay、BF16 round-trip 和完整 K2 集成 |
| 3. chunk 依赖下的并行度 | **完全满足** | 候选方案和反例；fixed-work underfill；split=1/2/4/8；NCU；自动 dispatch；580 项精确测试 | 发布前仍需把 B300 固定阈值改为设备感知策略，但不影响本讨论点验收 |
| 4. compute-bound / memory-bound | 部分满足 | K1/K2 分开采集 NCU，已证明 K2 首先是并行度/延迟受限 | 缺 roofline、算术强度、L1/L2/DRAM bytes 完整口径，也未与 assignment 4.5 瘦 GEMM/`in_proj_qkvgfab` 对照 |
| 5. BF16 state 精度 | 部分满足 | state-only 反事实 27 组；逐窗口误差；非有限值检查；全量实现一致性测试 | 只有 1 seed、H=1、最长 32K；缺 128K/1M 反事实、varlen/handoff、beta/gate 多分布和模型指标 |
| 6. 是否发布 SM100a v2 | 未完全满足 | 支持和反对专版的技术素材已具备 | 缺独立决策表、发布门槛、跨架构测试/维护成本数据和最终明确结论 |

第三层挑战方面，已经选择“并行度重构”切面并完成代码、正确性和性能闭环，因此第三层本身已满足。它不能反向替代第二层其余 5 个讨论点的缺失实验。

## 2. 项目中的证据组织

### 2.1 题目与官方依据

| 位置 | 作用 |
|---|---|
| [`TASK.md`](TASK.md) | 三层任务、六个讨论点和验收口径 |
| [`FlashKDA/docs/20260420-flashkda-v1-deep-dive.md`](FlashKDA/docs/20260420-flashkda-v1-deep-dive.md) | CHUNK=16、BF16 state、FP16 inverse 和 kernel 数据流的官方说明 |
| [`FlashKDA/csrc/smxx/fwd_kernel1.cuh`](FlashKDA/csrc/smxx/fwd_kernel1.cuh) | gate、指数、Neumann inverse、K1 workspace 生成 |
| [`FlashKDA/csrc/smxx/fwd_kernel2.cuh`](FlashKDA/csrc/smxx/fwd_kernel2.cuh) | recurrence、state、V/output、MMA 和 pipeline |
| [`fla_kda_ref/`](fla_kda_ref/) | naive、Triton chunk 和 recurrent 参考实现 |
| [`../../cuda/m4_gemm/05_thin_gemm.cu`](../../cuda/m4_gemm/05_thin_gemm.cu) | assignment 4.5 的瘦 GEMM 参照程序，包含 `in_proj_qkvgfab` 形状；尚未形成与本题同卡同口径的结果表 |

### 2.2 报告与原始结果分层

| 位置 | 内容 |
|---|---|
| [`ANALYSIS_CHUNK_TCGEN05.md`](ANALYSIS_CHUNK_TCGEN05.md) | 讨论点 1、2 的纸面量化和第一档 tcgen05 microbench |
| [`DISCUSSION_2_3_5.md`](DISCUSSION_2_3_5.md) | 讨论点 2、3、5 的扩展论证、反例、split 实现结果和路线决策 |
| [`REPORT_B300_REPRO.md`](REPORT_B300_REPRO.md) | 第一阶段环境、benchmark、NCU、SASS 和复现流程 |
| [`results/b300_20260909/`](results/b300_20260909/) | 第一阶段原始结果 |
| [`results/b300_20260910/`](results/b300_20260910/) | underfill、state rounding、精确 state-update MMA |
| [`results/b300_20260910_split/`](results/b300_20260910_split/) | split 扫描、自动 dispatch、580 项测试、正式 benchmark 和 NCU reports |

## 3. 讨论点 1：CHUNK=16 的三个理由

### 3.1 做了什么、在哪里

纸面分析集中在 [`ANALYSIS_CHUNK_TCGEN05.md`](ANALYSIS_CHUNK_TCGEN05.md)：

1. 根据 `lower_bound=-5`、`ex2.approx.ftz.f32`、BF16/FP32 exponent 范围，计算最坏累计 gate。
2. 计算 C16/C32/C64 的 Neumann 级数层数、C×C GEMM 数、FLOP 和 SM80 atom 数。
3. 按 K2 的 3-stage input、2-stage output 和 state buffer 计算 shared-memory 需求。
4. 对照源码确认 `CHUNK=16` 固定在 [`fwd_launch.cu`](FlashKDA/csrc/smxx/fwd_launch.cu)，inverse 和 MMA atom 位于 K1/K2 源码。

已得到的量化结论：

- 最坏 gate 下第 18 个 token 即越过 `exp` 的 normal/finite 双边界，C32 先发生 0/Inf；
- 固定 T 时 C32/C64 inverse 总 FLOP 是 C16 的 5.33×/26.67×；
- C32 的 K2 SMEM 约 162.6 KiB，尚可启动但低占用；C64 约 313 KiB，超过 B300 单 block 232,448 B 上限；
- 32/64 仍能被 `m16n8k16` 整除，先失效的是当前单 warp mapping，不是 ISA 整除关系。

### 3.2 是否完全满足

**部分满足。** “各自量化”已经完成，而且清楚回答了哪个先破、代价多大；但任务总则要求量化项先纸面推算再 microbench。仓库没有真正执行以下任一项：

- C32/C64 不 rescale 时的 0/Inf 触发实验；
- 每 16 token anchor/rescale 后与 naive/recurrent 参考的正确性；
- C32/C64 inverse 的独立耗时和误差；
- C32/C64 K2 的实际 SMEM、occupancy、是否可 launch 和端到端时间。

因此当前只能说“纸面论证完整”，不能说讨论点 1 已完全实验闭环。

### 3.3 对 kernel 改进的启发

- 当前最合理的生产选择仍是保留 C16。
- 若研究 C32，第一步必须是每 16 token rescale/anchor；不能先改模板常量。
- rescale 只解决指数范围，不解决 inverse 的 5.33× 总工作量。C32 必须改为按 16×16 block 的三角组合或求解，而不是完整 32×32 Neumann。
- C64 同时撞到数值、inverse 和 SMEM 三堵墙，不应作为下一项低风险优化。

## 4. 讨论点 2：tcgen05 最小 tile 与只换指令

### 4.1 做了什么、在哪里

第一档 skinny-tile 实验：

- 源码：[`microbench/chunk16_mma_microbench.cu`](microbench/chunk16_mma_microbench.cu)
- 作业：[`microbench/run_b300.sbatch`](microbench/run_b300.sbatch)
- 日志：[`microbench/chunk16_mma_b300.log`](microbench/chunk16_mma_b300.log)

它把逻辑 `m16n16k16` 分别映射为两条 SM80 `m16n8k16` 和 tcgen05 最小 `m64n16k16`。148 CTA 时 tcgen05 用时 8.207 µs、SM80 用时 6.159 µs；tcgen05 做 4 倍物理行，最终有用吞吐只有 SM80 的约 75%。SASS 中分别确认 HMMA 和 UTCHMMA。

第二档精确 state-update tile：

- 源码：[`microbench/state_update_mma_microbench.cu`](microbench/state_update_mma_microbench.cu)
- 作业：[`microbench/run_state_update_b300.sbatch`](microbench/run_state_update_b300.sbatch)
- 日志：[`results/b300_20260910/state_update_mma_b300.log`](results/b300_20260910/state_update_mma_b300.log)

它比较同一 `128×16×128` 算术形状：HMMA 路径由 4 warp 覆盖 accumulator，tcgen05 使用精确 `m128n128k16`。在 1/96/148 CTA 下，tcgen05 算术部分分别约快 2.44×/2.22×/2.17×。SASS 静态体包含 32 条 HMMA 和 1 条 UTCHMMA。

### 4.2 是否完全满足

**部分满足，而且是高质量的部分满足。** 纸面 tile 分析和两类 microbench 已经证明：

- M=16 的 skinny 计算不适合机械替换；
- `D×C · C×D` state update 是精确匹配的新指令正例；
- 新 ISA 的算术上限真实存在。

但这仍没有完全回答“在 FlashKDA 中只换指令有没有收益”。当前精确 tile 的输入已经在 SMEM/寄存器，输出只做轻量 TMEM load；没有生产 K2 所需的：

1. global→SMEM TMA tile 和 swizzle；
2. 合法 descriptor 的构造、更新和 bank-conflict 检查；
3. TMEM allocate/address partition/跨 chunk 生命周期；
4. decay FMA 与 state update 的融合次序；
5. 每 chunk BF16 round 或 FP32-state 语义；
6. TMEM→SMEM/register→下一 chunk 的供数；
7. output/final-state 的真实写回；
8. 完整 K2 correctness、NCU 和端到端时间。

日志中的 `check` 是两条 microbench 各自的路径哨兵，不是一次完整真实 state update 的逐元素对拍，也不能替代上述正确性。

### 4.3 对 kernel 改进的启发

- 不应把 K1 inverse、K1 `Mqk` 或 K2 output 的所有 M=16 atom 换成 tcgen05。
- 只值得对 K2 的 `m128n128k16` state update 建原型。
- 原型必须把“供数—descriptor—TMEM state—异步提交/等待—decay—BF16 round—写回”看作一个整体；否则 2.17～2.44×只是不可兑现的算术上限。
- 如果 TMEM state 能跨 chunk 常驻，tcgen05 与讨论点 5 的 FP32-state 可能形成联合收益；如果每 chunk 必须搬出 TMEM 做 BF16 round，固定成本可能吃掉全部收益。

## 5. 讨论点 3：chunk 依赖下的并行度

### 5.1 做了什么、在哪里

候选与反例写在 [`DISCUSSION_2_3_5.md`](DISCUSSION_2_3_5.md)：

- value-column split：state 的 value/output columns 独立，可增加 CTA；
- 多 head/CTA：能组合工作，但单独使用会把 TP8 的 12 CTA 继续降到 6/3 CTA；
- persistent K2：有助于未来 TMEM state 常驻，但不会创造独立 state chain；
- 2-CTA tcgen05：协作和同步更重，不适合当前 skinny 形状；
- 跨 chunk scan：能破递推链，但改变算法组织和同步，风险最高。

基础因果实验：

- 脚本：[`experiments/bench_underfill.py`](experiments/bench_underfill.py)
- 作业：[`experiments/run_underfill_b300.sbatch`](experiments/run_underfill_b300.sbatch)
- 结果：[`results/b300_20260910/underfill_b300.csv`](results/b300_20260910/underfill_b300.csv)

固定总 token-head 工作量，只把 N 从 1 增到 16，时间从约 1.36 ms 降到 0.21 ms，证明独立 state chain/CTA 数是直接因果变量。

value-column split 挑战实现：

- partial V/output/state layouts：[`FlashKDA/csrc/smxx/fwd_kernel2.cuh`](FlashKDA/csrc/smxx/fwd_kernel2.cuh)
- split kernel 实例与 grid `(N,H,split)`：[`FlashKDA/csrc/smxx/fwd_launch.cu`](FlashKDA/csrc/smxx/fwd_launch.cu)
- 构建选择：[`FlashKDA/setup.py`](FlashKDA/setup.py)
- dense sweep：[`experiments/run_split_dense_scan_b300.sbatch`](experiments/run_split_dense_scan_b300.sbatch) 与 [`results/b300_20260910_split/underfill_dense_split1_b300.csv`](results/b300_20260910_split/underfill_dense_split1_b300.csv) 等四份 CSV
- NCU 边界：[`experiments/run_split_profiles_b300.sbatch`](experiments/run_split_profiles_b300.sbatch) 与 [`results/b300_20260910_split/profiles/`](results/b300_20260910_split/profiles/)
- 自动 dispatch 全量测试：[`results/b300_20260910_split/auto_full_benchmark_b300.log`](results/b300_20260910_split/auto_full_benchmark_b300.log)

最终扫描结论：

- `N×H<=32` 用 split=8；
- `33..72` 用 split=2；
- `73..148` 用 split=1；
- `149..192` 用 split=2；
- 更大回退 split=1；
- split=4 在扫描点全部被 1、2 或 8 支配，因此从自动生产集合剔除。

自动版通过 580/580 exact correctness；低并行度典型点最高约 1.40×，健康 2032 MHz 运行中 H=64 fixed 从 0.9105 ms 降到 0.8484 ms，约 6.8%。

### 5.2 是否完全满足

**完全满足。** 它已经包含题目要求的候选、反例，并且额外做完了假设验证、kernel 实现、正确性、密集参数扫描、NCU 和条件 dispatch。

仍存在一个工程化问题：自动阈值直接写成 B300 的 148-SM 分段规则。它适合作为本题 B300 证据和挑战实现，但若进入通用发布，需要按设备 SM 数归一化、按架构存表，或在安装/首次运行时 autotune。

### 5.3 对 kernel 改进的启发

- 当前最可信的优化来源不是改 chunk 依赖，而是沿 value columns 暴露并行度。
- “CTA 越多越好”不成立；越过执行批次边界后，共享 K1 workspace 和 V 的重复流量会反噬，因此必须 dispatch。
- 多 head/CTA 只应与 value split 或 tcgen05 固定成本摊薄联合测试，不能独立作为默认方案。
- K2 的并行度重构已经产生实际收益，应先于大 CHUNK 和全面 SM100 重写进入产品路线。

## 6. 讨论点 4：compute-bound 还是 memory-bound

### 6.1 做了什么、在哪里

主要证据是 [`results/b300_20260909/ncu_summary.txt`](results/b300_20260909/ncu_summary.txt)，形状为 fixed `T=8192,H=96,D=128`：

| 指标 | K1 prepare | K2 recurrence |
|---|---:|---:|
| 时间占比 | 26.11% | 73.89% |
| SM throughput | 73.67% | 20.92% |
| DRAM throughput | 35.20% | 10.81% |
| achieved occupancy | 97.04% | 9.37% |
| eligible warps/scheduler | 2.61 | 0.35 |
| no-eligible issue slots | 25.46% | 67.22% |
| grid CTA | 49,152 | 96 |
| SMEM/CTA | 22,272 B | 99,456 B |

split 实验又在 [`results/b300_20260910_split/profiles/`](results/b300_20260910_split/profiles/) 对 H=32/40、72/80、148/160、160/224 的执行批次边界采样，证明 K2 时间拐点与 occupancy、SM/Memory throughput 同方向变化。

当前可成立的回答不是简单二选一：

- K1 有足够 grid 和接近满占用，SM throughput 高于 DRAM throughput，较接近 compute/issue 与内存层次共同限制；
- K2 的 SM 和 DRAM 都远未饱和，首先受 CTA underfill、SMEM 限制、递推延迟和 eligible warp 不足约束；在解决并行度前，把它称为 compute-bound 或 HBM-bound 都不准确。

### 6.2 是否完全满足

**部分满足。** NCU 指标已经足以回答当前主形状的首要瓶颈，也直接指导了成功的 split 优化。assignment 4.5 的参照源码位于 [`../../cuda/m4_gemm/05_thin_gemm.cu`](../../cuda/m4_gemm/05_thin_gemm.cu)，并定义了 `in_proj_qkvgfab` 形状；但当前 C1 结果中没有它与 KDA 的同卡实验和对照表。此外缺少：

- 每个 kernel 的 FLOP、实际 DRAM/L2 bytes 和 arithmetic intensity；
- roofline 位置及相对机器 compute/HBM roof 的距离；
- L1/L2 hit rate、long scoreboard、barrier、MIO/TMA stall 的完整 breakdown；
- TP8 H=12 与 H=96 的同口径 NCU；
- value split 前后相同形状的完整 K1+K2 profile，而不只是边界代表点。

### 6.3 对 kernel 改进的启发

- K2 首先补并行度和降低每 CTA state/SMEM，已经由 split 路线验证。
- K1 才更适合继续检查 MMA、指令发射和数据复用；K2 当前不是优先追 tensor-core 峰值。
- tcgen05 集成后必须重新做 roofline/瓶颈分类，因为 TMEM 常驻可能把 K2 从 latency/underfill 推向 compute 或 shared/TMEM 搬运限制。

## 7. 讨论点 5：BF16 state 精度

### 7.1 做了什么、在哪里

state-only 反事实：

- 脚本：[`experiments/state_rounding_counterfactual.py`](experiments/state_rounding_counterfactual.py)
- 作业：[`experiments/run_state_rounding_b300.sbatch`](experiments/run_state_rounding_b300.sbatch)
- 原始数据：[`results/b300_20260910/state_rounding_b300.csv`](results/b300_20260910/state_rounding_b300.csv)

两条完全相同的 FP64 recurrence chain 中，仅第二条每 16 token 执行一次 `BF16→FP64` state rounding。矩阵覆盖 `T={1K,8K,32K}`、raw gate `{-8,0,8}`、initial-state scale `{0,1,100}`，共 27 组，并记录 RMSE ratio、mean/p99/max absolute error、cosine、norm、nonfinite 和每 1K token state curve。

结果显示：

- 强衰减常规区 output 的 state-only 误差很小；
- 弱衰减 `raw_gate=-8` 是压力区，32K output 约 0.44%，state 约 0.45%；
- 最坏 state 约 1.195%，发生在 T=1K、初始 state scale=100，随后初始大 state 被遗忘；
- 27 组均无 NaN/Inf，误差未随长度单调无界增长。

实现一致性另由 [`FlashKDA/tests/test_fwd_full.py`](FlashKDA/tests/test_fwd_full.py) 和自动版日志中的 580/580 exact match 覆盖。需要注意，这个 exact match 的参考本身也实现每 chunk BF16 state 语义，只证明 kernel 正确实现语义，不能证明该语义对高精度数学参考足够准确。

### 7.2 是否完全满足

**部分满足。** 已经有一个因果隔离清楚、指标较完整的首轮方案和数据，明显强于只引用“官方测试通过”。但覆盖不足以支持模型级或超长上下文结论：

- 只有 seed `20260910`；
- 只有 H=1 fixed chain；
- 最长 32K，未跑 128K/1M 的 state-only 反事实；
- gate 只有三种常数，缺随机/逐维/时间变化 gate；
- beta 只有随机 sigmoid，缺接近 0/1 的边界；
- 缺 varlen、多轮 final-state→initial-state handoff；
- 缺真实 FlashKDA、FLA chunk、FP32/FP64 reference 的同表分解；
- 缺模型 perplexity 或任务指标。

### 7.3 对 kernel 改进的启发

- BF16 state 暂时不是首要性能问题，不能仅因少量 warning 改成 FP32 并翻倍资源。
- 弱衰减是所有新 kernel 必须保留的 correctness stress case。
- tcgen05/TMEM 原型应同时提供“跨 chunk FP32 常驻”和“每 chunk BF16 round”两种模式；前者可能改善精度和省去 round-trip，后者保持当前逐元素语义。

## 8. 讨论点 6：是否发布 SM100a v2

### 8.1 当前已有的双边论据

支持专版：

- 精确 `m128n128k16` 裸算术有 2.17～2.44× 上限；
- B300 上 K2 占主要时间，理论上有足够的优化价值；
- TMEM state 常驻可能同时减少寄存器/SMEM压力并改善 BF16 state 精度；
- value split 已证明 Blackwell 目标形状仍有可兑现空间。

反对立即发布完整专版：

- M=16 的多数计算映射 tcgen05 只有 25% 有用 FLOP；
- 精确 tile 尚未包含生产供数、TMEM 生命周期、decay 和写回；
- 当前真正首先命中的瓶颈是并行度，不是旧 MMA 的算术吞吐；
- 现有 SM80 atom 路径可跨多个架构复用，专版会增加构建体积、模板实例、CI 和维护矩阵；
- 当前自动 split 已使扩展约 14 MiB，且 dispatch 阈值仍是 B300 专用；再叠加 tcgen05 会继续扩大二进制和架构分支。

### 8.2 是否完全满足

**未完全满足。** 现有报告有路线倾向，但没有用独立章节正式回答“出或不出”，也没有把以下项目量化到一张决策表：

- GB200 SM100a 与 B300 SM103a 的分别测试；
- H100/其他 fallback 架构的构建与性能回归；
- 专版的 binary size、compile time、维护/CI 组合数；
- 完整 K2 tcgen05 的端到端收益；
- 发布/停止阈值和 fallback 策略。

### 8.3 基于现有证据的暂定作者决策

当前不应发布“全面 tcgen05 重写”的 v2；应继续保留可移植的 SM80-MMA 基线，并把 B300 value-column dispatch 作为实验性专用优化。只有完整 tcgen05 K2 数据通路在真实 H=12/64/96、fixed/varlen 上满足：

- recurrence 至少快 5%；
- 端到端至少快 3%；
- 580 项 exact/既定高精度误差门槛不回退；
- 高并行度形状不回退超过 2%；
- 能可靠 fallback 到现有实现；

才建议发布受 guard 的 SM100/SM103 K2 专版，而不是替换通用实现。

## 9. 对 kernel 路线的综合启发

### 已经可以进入的改进

1. 保留 C16 和 K1 的 skinny HMMA 路径。
2. 保留并工程化 value-column split：把固定 B300 阈值改为设备/SM-count 感知，并补跨设备验证。
3. 只为 K2 state update 建 tcgen05 原型，供数和写回必须一起重做。

### 暂不优先

1. C64：数值、inverse、SMEM 同时失败。
2. 全面 tcgen05 替换：多数 M=16 tile 浪费 75% 物理工作。
3. 单独多 head/CTA：会进一步减少 TP8 的 CTA 数。
4. 跨 chunk scan：算法和同步改动过大，当前已有更低风险正收益路线。

### 建议的实验顺序

1. 完成讨论点 4 的 roofline/assignment 4.5 对照，固定当前瓶颈基线。
2. 完成 tcgen05 K2 的真实 TMA/SMEM/TMEM round-trip microbench。
3. 若完整通路仍有至少 10% 局部收益，再嵌入 K2 并和 split dispatch 组合。
4. 并行补讨论点 5 的多 seed、128K/1M、varlen/handoff 精度矩阵。
5. 最后才决定是否形成正式 SM100/SM103 v2。

## 10. 尚缺实验清单

下面是按“影响第二阶段验收”的优先级整理的缺口，不把未来可选优化和必需证据混在一起。

### P0：直接阻止讨论点完全验收

1. **讨论点 2：tcgen05 完整数据通路 microbench。** 同时包含真实 TMA/SMEM descriptor、TMEM state、commit/wait、decay、BF16 round、下一 chunk 和 final-state/output 写回；对同语义参考逐元素比较。
2. **讨论点 4：roofline 与瘦 GEMM 对照。** 对 K1/K2 报 FLOP、DRAM/L2 bytes、arithmetic intensity、SM/DRAM roof 距离，并加入 assignment 4.5 `in_proj_qkvgfab` 的同卡对照。
3. **讨论点 1：C32/C64 microbench。** 至少完成指数 0/Inf 复现、C32 每 16 token rescale correctness、C16/C32 inverse 耗时/误差；C64 可用资源不可行性实测代替完整实现。
4. **讨论点 5：扩展精度矩阵。** 多 seed、128K/1M、varlen、handoff、gate/beta 边界，并和 FP32/FP64 reference、FLA chunk、真实 FlashKDA 同表。
5. **讨论点 6：正式发布决策。** 形成可移植性/峰值/维护成本表和 go/no-go 结论。

### P1：工程化与结论外推

1. split dispatch 在 GB200、B300 之外的验证，以及按 SM 数归一化或 autotune。
2. dispatch 边界附近更多 `N×H`、不规则 varlen 和多 GPU/TP 实际形状。
3. 自动多变体的 binary-size、compile-time 和 instruction-cache 影响。
4. 2032 MHz 下固定 split 与自动 split 的同一作业内交错 A/B，消除跨作业 1%～3% 波动。

完成 P0 后，第二阶段才能严格称为 6 个讨论点全部满足；目前最准确的状态是：**1 个完全满足，4 个部分满足，1 个未完全满足，第三层挑战已完成。**
