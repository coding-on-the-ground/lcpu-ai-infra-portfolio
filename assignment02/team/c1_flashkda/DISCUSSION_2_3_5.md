# FlashKDA 讨论点 2、3、5：实验论证与下一阶段路线

- 日期：2026-09-10
- 原则：先用隔离实验确认收益上限，再改完整 kernel；所有结论区分“已经有数据支持”和“待验证假设”。
- 技术路线约束：不改变 KDA 数学定义。可接受的结构变化包括 `m128n128k16` tcgen05、每 16 token rescale、大 K2 重新分块，以及多 head/多 value-column 的 CTA 映射。
- 本轮状态：讨论点 2 的 skinny/精确 tile 两类 microbench、讨论点 3 的 underfill sweep 与 value-column split 自动 dispatch、讨论点 5 的 state-rounding 反事实均已完成；原始 CSV/log 归档在 `results/b300_20260910/` 和 `results/b300_20260910_split/`。
- 时钟说明：本轮性能实验负载期间实测 SM clock 固定为 1095 MHz、GPU utilization 99%～100%，设备标称最高 2032 MHz。因此本轮只用同一作业内的相对比值作路线判断，绝对时间不能和此前健康时钟下的 `BENCHMARK_GB200.md` 横比。

## 讨论点 2：tcgen05 与 CHUNK=16

### 已经证实的部分

NVIDIA 对 dense bf16 `tcgen05.mma.cta_group::1` 给出的合法形状是 `M∈{64,128}`、`N=8..256 step 8`、`K=16`。因此它不是 SM80 `m16n8k16` 的逐指令升级版。

当前 FlashKDA 里有两类形状：

| 类型 | 代表计算 | tcgen05 利用率 | 判断 |
|---|---|---:|---|
| CHUNK 在 M 轴 | `16×16×16` inverse、`16×128×128` output | 25% | `M=16` 被扩成 64，全面替换不合适 |
| CHUNK 在 K 轴 | state update `128×16×128` | 100% | 可精确映射 `m128n128k16`，值得继续 |

B300 microbench 已比较同一逻辑 `m16n16k16`：SM80 用两条 `m16n8k16` 精确完成；tcgen05 用最小 `m64n16k16`。148 CTA、5 次平均结果是：

| 路径 | 时间 | 有用 TFLOP/s | 物理 TFLOP/s |
|---|---:|---:|---:|
| SM80 HMMA | 6.159 µs | 50.39 | 50.39 |
| tcgen05 | 8.207 µs | 37.82 | 151.27 |

tcgen05 的物理计算更快，但做了 4 倍工作；最终有用吞吐只有 SM80 的 75.0%，耗时为 1.332×。这足以否定“所有 atom 机械替换”，但不能否定精确匹配的 `m128n128k16`。

### 精确 `m128n128k16` microbench 结果

第二个 microbench 对齐了真实 state update 的算术形状：HMMA 路径由 4 warp 各持有 32 个独立 accumulator fragment，共执行 128 个 `m16n8k16` atom；tcgen05 路径执行一个 `m128n128k16`。两边每轮都是 `2×128×128×16` FLOP。SASS 检查确认循环体静态包含 32 条 HMMA（每 CTA 4 warp）和 1 条 `UTCHMMA`，不存在死代码删除或人为串行复用 accumulator。

5 次重复的中位数为：

| CTA 数 | HMMA | tcgen05 | tcgen05/HMMA | tcgen05 算术加速 |
|---:|---:|---:|---:|---:|
| 1 | 20.003 µs | 8.210 µs | 0.410× | 2.44× |
| 96 | 20.492 µs | 9.240 µs | 0.451× | 2.22× |
| 148 | 20.489 µs | 9.423 µs | 0.460× | 2.17× |

设备周期窗口为 HMMA 18,373 cycles、tcgen05 4,288 cycles；事件时间中的收益较小，是因为 tcgen05 还包含 TMEM allocate/deallocate、barrier、descriptor 和少量 TMEM load。结论是：**不动 CHUNK=16，只替换精确匹配的 state-update MMA，存在明确的算术收益上限；但全面替换 skinny tile 仍是负收益。**

这个 microbench 仍不是完整 K2：输入已经在 shared memory/寄存器中，未包含生产 kernel 的 state BF16 load/store、layout transform、decay FMA，也没有把完整 TMEM state 送入下一 chunk。因此不能把 2.17～2.44×写成 K2 或端到端加速。

### 下一项实验：含 state round-trip 的原型

原型应比较：

```text
S_new[128,128] = decay * S[128,128]
               + K_restored_T[128,16] @ U[16,128]
```

对照组必须包含完整数据路径，而不仅是裸 MMA：

1. 当前 HMMA：8×8 个 `16×16×16` 小块、bf16 state load/store、fp32 FMA 后回写 bf16。
2. tcgen05：一个 `m128n128k16`、SMEM descriptor、TMEM accumulator、完成等待、TMEM 到下一轮 state 的路径。
3. 当前裸 MMA 档已经完成；继续报告含布局转换、含 state round-trip 两档耗时。
4. 测 1 CTA、96 CTA、148 CTA；前两项对应单 head latency和当前 H=96 underfill，后一项看满 SM 后上限。
5. correctness 要逐元素比较“每 chunk 回写 bf16”的同语义参考，另报相对 fp32-state 的误差。

继续条件：含布局和 state round-trip 后仍至少快 10%，并且嵌入 K2 后 recurrence 至少快 5%。否则 tcgen05 路线停止，保留负结果。

这里的“tcgen05 原型”不是只替换一条 MMA 指令，而是重做与该指令耦合的完整供数、累加和写回路径：

| 环节 | 当前 HMMA 路径 | tcgen05 原型必须验证的变化 |
|---|---|---|
| global→shared 供数 | 当前 K2 的 TMA/手工 stage 与既有 swizzle | 为 `m128n128k16` 重新确定 TMA tile、SMEM swizzle、leading/stride offset 和双/三缓冲大小 |
| shared→计算单元 | warp 通过 `ldmatrix`/寄存器 fragment 取数 | 构造合法的 SMEM descriptor，由单个 elected thread/warp 发射 tcgen05；检查 descriptor 对齐和 bank conflict |
| accumulator | 每个 warp 持有自己的 fp32 register fragment | `128×128` fp32 state/update 放在 TMEM，明确 allocate、列数、地址分区和跨 chunk 生命周期 |
| 同步与流水 | warp-level MMA 依赖与 CTA barrier | `tcgen05.fence`、commit、mbarrier wait 与 TMA producer/consumer phase 组成统一流水，不能每条 MMA 后全 CTA 等待 |
| decay/update 融合 | register 中执行 decay FMA 和 update | 决定 decay 在 TMEM 内通过 tcgen05 累加、还是 TMEM load 后处理；避免为了逐元素 FMA 把完整 state 反复搬出 TMEM |
| 输出/下一 chunk | register/shared 中形成 state 与 output | 分开测 TMEM 常驻、TMEM→register/shared、bf16 round、global final-state/output epilogue；下一 chunk 能否直接复用 TMEM 是收益关键 |
| CTA 映射 | 4 compute warp 覆盖 value columns | tcgen05 发射 warp、TMA producer warp、epilogue warp 的职责和寄存器/SMEM占用需重新配平，并与 column split 联合考虑 |

因此后续至少报告四档数据，而不是只报 instruction latency：

1. 裸 `m128n128k16` 发射与完成周期；
2. 真实 TMA/SMEM layout 和 descriptor 供数；
3. TMEM state 跨多个 chunk 常驻的 recurrence loop；
4. 包含 bf16 state/final-state/output 写回的完整 K2。

每档同时检查正确性、寄存器数、SMEM/TMEM 占用、CTA/SM、barrier stall、eligible warp、TMA 与 tensor-core 利用率。只有第 4 档成立，才能称为“换 tcgen05 后 K2 有收益”；当前 2.17～2.44×只代表第 1 档的算术上限。

### 大 CHUNK + 每 16 token rescale

这是另一个独立方向，不能和 tcgen05 自动绑定。每 16 token 设一个 exponent anchor，使局部指数始终留在约 `[-80,80]`，跨 microchunk 只传播 scale/anchor，可解决 C=32/64 在第 18 token 出现的 0/inf。

但 rescale 只解决数值范围，不会自动解决：

- C=32/64 full Neumann inverse 的总工作量 5.33×/26.67×；
- C=64 K2 三级流水约 313 KiB，超过 B300 的 232,448 B/block；
- 大矩阵的 warp/CTA 分工。

所以实验顺序应是：先在 PyTorch/FLA 参考中实现 16-token anchor，验证 C32/C64 数值；再比较“full C×C inverse”和“按 16×16 block 做三角求解/组合”。只有参考实现正确且纸面 FLOP 没有明显倒退，才进入 CUDA。

## 讨论点 3：chunk 依赖下从哪里找并行度

### 当前瓶颈已有硬数据

K2 grid 是 `(sequence, head)`，一个 CTA 持有该 head 的完整 `128×128` state，并串行走完所有 chunk。B300、`T=8192,H=96,D=128` 的 NCU 数据：

| 指标 | K2 recurrence |
|---|---:|
| 两 kernel 时间占比 | 73.89% |
| CTA 数 / SM 数 | 96 / 148 |
| shared memory/CTA | 99,456 B |
| theoretical / achieved occupancy | 18.75% / 9.37% |
| eligible warps/scheduler | 0.35 |
| no-eligible issue slots | 67.22% |
| SM / DRAM throughput | 20.92% / 10.81% |

这说明 K2 不是先撞到 tensor-core 峰值或 HBM 峰值，而是 CTA 数不足、每 CTA 资源大、依赖链延迟无法隐藏。TP8 部署时每卡只有 12 个 head，underfill 会比 H=96 更严重。

### 候选方案的优先顺序

#### A. 一个 head 拆成多个 value-column CTA：第一优先

state 的 128 个 value/output column 彼此独立：每列都读取相同 q/k/g/INV/Mqk，但维护自己的 state column、U column 和 output column。当前正好由 4 个 compute warp 各负责 32 列。因此可以试：

```text
旧：1 CTA/head × 128 columns
新：4 CTA/head × 32 columns
```

H=96 时 grid 从 96 增至 384，TP8 的 H=12 也从 12 增至 48；每 CTA state 从 `128×128 bf16=32 KiB` 降为 `128×32=8 KiB`，output/v stage 也相应缩小。代价是 q/k/g 和 16×16 公共矩阵被 4 个 CTA 重复读取，部分 chunk 公共计算可能重复。

这是最接近“不改算法、只重划 kernel”的方案，也是当前 NCU 数据最直接支持的方向。

实验需要扫描 column split `{1,2,4,8}` 和 `H={12,24,48,96}`，同时记录：K2 duration、grid、shared memory、achieved occupancy、eligible warps、DRAM bytes。若 split=4 只提高 occupancy 却因重复流量使时间变差，就能明确停止。

#### B. 多 head 进一个 CTA：可试，但不是默认解

多 head/CTA 有机会把多个小 tile 组合起来、复用调度和 TMA pipeline，或为某些 tcgen05 tile 提供更多工作。然而它会把 CTA 数从 H 降为 `H/heads_per_CTA`：H=96、4 heads/CTA 只剩 24 CTA，TP8 时甚至只有 3 CTA，和当前 underfill 症状方向相反；state/shared-memory 还会随 head 数增长。

因此多 head/CTA 只有在以下条件下值得：

- 与 value-column split 同时使用，CTA 总数仍足够；或
- 多 sequence/batch 已提供足够 grid；或
- tcgen05/TMEM 带来的单 CTA 加速足以覆盖并行度损失。

实验必须和 `1 head/CTA`、`column split` 同表比较，不能只报单 CTA 的 tile 吞吐。

#### C. persistent K2

当前已经只有一次 K2 launch，且一个 CTA 自己串行遍历所有 chunk。单纯改 persistent 不会增加独立 state 链数量；它主要可能帮助 tcgen05 版本让 state 常驻 TMEM、减少重新配置，而不是解决 H=12/96 的 grid 不足。因此它应放在 `m128n128k16` 实验之后。

#### D. 2-CTA tcgen05 或跨 chunk scan

2-CTA tcgen05 增加协作开销且最小 M 更大，不符合当前 skinny 形状；跨 chunk prefix-scan 可以打断依赖链，但会改变算法组织、增加中间 transform 和全局同步。这两条只作为远期方案，不进入第一轮实现。

### underfill sweep：证据闭环

已按 `H={12,24,48,96,192}`、`T={1K,8K,32K}` 做 10 warmup、100 iteration、5 repeat。H 从 12 增至 192，工作量增至 16×，三个 T 的执行时间只增至 1.94×、2.01×、2.02×，有效吞吐反而提升 8.23×、7.95×、7.91×。这表明 H=12 远未填满机器。

更强的因果对照固定总 token 数 8192 和 H=12，只把同样工作拆成更多独立 sequence/state chain：

| sequence 数 | CTA 数 | 时间 | 相对 N=1 加速 |
|---:|---:|---:|---:|
| 1 | 12 | 1.3647 ms | 1.00× |
| 2 | 24 | 0.7327 ms | 1.86× |
| 4 | 48 | 0.4147 ms | 3.29× |
| 8 | 96 | 0.2551 ms | 5.35× |
| 16 | 192 | 0.2124 ms | 6.42× |

总 token-head 工作量完全相同，仅独立 CTA/state chain 数变化便得到 6.42×，与 NCU 的 96 CTA/148 SM、eligible warp 0.35、67.22% no-eligible 相互印证。讨论点 3 因而可以定性为**并行度不足是已证实瓶颈**，不是猜测。

这也重新限定了多 head/CTA：它单独使用会进一步减少 CTA，暂不作为第一原型。下一步应先做 value-column split `{1,2,4,8}`；代表点再采 NCU，确认收益来自 eligible warp/occupancy，而不是测量噪声。

### value-column split 原型：已完成

原型保持 `CHUNK=16` 和 KDA 数学不变，只沿互相独立的 128 个 value/output column 切分 K2。grid 从 `(N,H)` 扩为 `(N,H,split)`；每个 CTA 只读写自己的 `128×(128/split)` state、V 和 output slice，共享的 K1 workspace 不变。实现同时重做了 partial-state TMA layout、V/output TMA tile、state layout transform、compute-warp 数量和尾块写回，不是只改 grid 大小。

正确性分两层验证：

- split=4 跑完 `tests/test_fwd_full.py`：**580 passed**，覆盖 fixed/varlen/batched、长度尾块、BF16/FP32 state 和四种 state I/O 组合；
- split=8 的单 compute-warp 特殊路径补跑 **65 passed**（515 deselected），覆盖 fixed/varlen/batched、tail、两种 state dtype、四种 state I/O 和 131072-token 长递推。

B300 上扫描 `split={1,2,4,8}`，两种长度 `T={1024,8192}` 的最优选择完全一致。下面列 `T=8192` 的关键边界；所有数据为 10 warmup、100 iteration、5 repeat，同一批作业的 SM clock 全程 1095 MHz：

| `N×H` | split=1 | split=2 | split=4 | split=8 | 最优 / 相对 split=1 |
|---:|---:|---:|---:|---:|---:|
| 12 | 1.341 ms | 1.178 ms | 1.217 ms | **0.974 ms** | split=8 / **1.376×** |
| 24 | 1.404 ms | 1.240 ms | 1.274 ms | **1.104 ms** | split=8 / **1.272×** |
| 32 | 1.441 ms | 1.278 ms | 1.316 ms | **1.143 ms** | split=8 / **1.262×** |
| 40 | 1.479 ms | **1.315 ms** | 1.444 ms | 1.563 ms | split=2 / **1.125×** |
| 48 | 1.517 ms | **1.352 ms** | 1.482 ms | 1.669 ms | split=2 / **1.123×** |
| 72 | 1.626 ms | **1.461 ms** | 1.595 ms | 2.238 ms | split=2 / **1.113×** |
| 80 | **1.670 ms** | 1.921 ms | 1.829 ms | 3.822 ms | split=1 |
| 148 | **2.004 ms** | 2.244 ms | 2.727 ms | 4.465 ms | split=1 |
| 160 | 2.547 ms | **2.424 ms** | 4.447 ms | 5.970 ms | split=2 / **1.050×** |
| 192 | 2.700 ms | **2.605 ms** | 4.646 ms | 6.278 ms | split=2 / **1.037×** |
| 224 | **2.851 ms** | 3.706 ms | 4.864 ms | 7.742 ms | split=1 |

这组结果推翻了“固定 split=4”的初始直觉：split=4 在全部密集扫描点都被 1、2 或 8 支配，因此不进入生产 dispatch。它也说明 dispatch 不能写成单一单调阈值；148 SM 附近会出现明显的分段：低 `N×H` 用 split=8，中低区用 split=2，接近 148 条原始 state chain 时 split=1，跨过 148 后 split=2 短暂重新占优。

NCU 对波次边界两侧的 recurrence 做了独立采样：

| 变体 | grid CTA | block | dynamic SMEM | duration | achieved occupancy | SM / memory throughput |
|---|---:|---:|---:|---:|---:|---:|
| split=8, H=32 | 256 | 96 | 48.64 KiB | 0.979 ms | 7.99% | 17.74% / 40.06% |
| split=8, H=40 | 320 | 96 | 48.64 KiB | 1.36 ms | 10.17% | 16.02% / 36.02% |
| split=2, H=72 | 144 | 128 | 68.61 KiB | 1.11 ms | 6.25% | 21.22% / 34.15% |
| split=2, H=80 | 160 | 128 | 68.61 KiB | 1.53 ms | 6.90% | 17.11% / 27.49% |
| split=1, H=148 | 148 | 192 | 98.43 KiB | 1.30 ms | 9.37% | 32.04% / 59.02% |
| split=1, H=160 | 160 | 192 | 98.43 KiB | 1.78 ms | 10.34% | 25.13% / 45.95% |
| split=2, H=160 | 320 | 128 | 68.61 KiB | 1.66 ms | 13.28% | 31.76% / 50.50% |
| split=2, H=224 | 448 | 128 | 68.61 KiB | 2.64 ms | 18.02% | 27.75% / 43.72% |

边界跨越后 occupancy 数字虽上升，吞吐利用率和总时间却恶化，说明“CTA 越多越快”只在填补 underfill 的区间成立；一旦额外 CTA 形成新的执行批次，重复读取公共 workspace/V 的代价开始主导。H=160 时 split=2 又把 SM/memory throughput 从 25.13%/45.95% 拉回 31.76%/50.50%，与计时的 1.050× 收益方向一致。

据此实现的 B300 自动规则为：`N×H<=32 → split=8`，`33..72 → split=2`，`73..148 → split=1`，`149..192 → split=2`，更大回退 split=1。构建时 `K2_VALUE_SPLIT=0` 启用自动模式，1/2/4/8 仍可用于固定变体复现实验。自动扩展已成功编译为约 14 MiB，并通过 **580/580** 全量 exact correctness（1041.43 s）；自动 A/B 在各区间复现了对应固定变体，和每点 oracle 最优的差异约 0.4%～2.9%，其中包含跨作业噪声。

正式生成器随后按精确命令
`python benchmarks/generate_benchmark_md.py -o BENCHMARK_GB200.md --device-label "Blackwell / GB200"`
重跑，66 个性能窗口时钟采样全为 1095 MHz。最终六项对 `fla_chunk_kda` 的倍率为 **1.85×、2.30×、2.53×、2.71×、3.20×、3.26×**，均落在用户提出的 1.7～3.3 区间。另一次 2032 MHz 健康时钟生成结果保留为 `results/b300_20260910_split/BENCHMARK_GB200_AUTO.md`，其中 H=64 fixed 从原基线 0.9105 ms 降至 0.8484 ms（约 6.8%）；两种时钟口径均归档，不做跨时钟绝对延迟拼表。

## 讨论点 5：bf16 state 精度如何证明

### 当前证据能说明什么

已有 B300 结果包含两类参考：

1. kernel 与 `torch_ref` 逐元素相等。这证明实现与参考语义一致，但 `torch_ref` 本身也在每个 chunk 把 work state 保存在 bf16，不能用来证明 bf16 state 足够准确。
2. 与 fp64 FLA recurrent gold 对比的 20 个 fixed/varlen gate sweep：最坏 output RMSE ratio `5.149881e-3`，最坏 final-state ratio `9.627507e-3`。这证明总误差目前约在 0.5%/0.96% 内，但误差还混合了 approximate sigmoid、FP16 Neumann inverse、bf16 operands 和 bf16 state，不能把全部误差归因于 state。

所以“官方测试通过”目前只是总误差上界，不是讨论点 5 的因果论证。

### 已完成的 state-only 反事实

本轮保持输入、KDA 运算、gate/beta 和 fp64 计算路径完全相同，只让第二条 state chain 每 16 token 执行一次 `bf16→fp64` 舍入。覆盖 `T={1K,8K,32K}`、`raw_gate={-8,0,8}`、initial-state scale `{0,1,100}`，共 27 组。

| gate 条件 | output RMSE ratio 范围 | final-state RMSE ratio 范围 | 32K 趋势 |
|---|---:|---:|---|
| `raw_gate=-8`，接近无衰减 | 0.4108%～0.4389% | 0.4475%～1.1954% | 稳定在约 0.44%/0.45%，未随长度继续增长 |
| `raw_gate=0`，强衰减 | 0.00052%～0.00344% | 0.1654%～0.1701% | 稳定 |
| `raw_gate=8`，接近 lower bound | 0.000227%～0.000281% | 0.1641%～0.1683% | 稳定 |

27 组 output/state 均无 NaN/Inf。最坏 final-state `1.1954%` 出现在 `T=1K, raw_gate=-8, init_scale=100`；同一配置的 1K 初始大 state 尚未完全遗忘，到 8K/32K 已回到约 0.45%。每 1K token 的 state 曲线也没有随 chunk 数单调累积。

因此讨论点 5 当前可以作两层结论：第一，常规强衰减区 BF16 state 对 output 的独立贡献远小于此前约 0.5% 的混合误差，说明主要误差另有来源；第二，弱衰减是必须保留的 stress case，BF16 state 在这里独立贡献约 0.44% output error，不能笼统称为“无损”。

### 仍需扩展的反事实实验

用完全相同的输入和数学路径，只切换一个变量：

```text
FP32-state：每个 16-token chunk 后继续保留 fp32 S
BF16-state：每个 16-token chunk 后执行 S = bf16(S).float()
```

这两条都用 fp32/fp64 参考算子，避免把 CUDA kernel 的其他近似带进来。第三条再跑真实 FlashKDA，用于确认模型实验和实际 kernel 一致。

首轮因果隔离已完成，但在给出模型级结论前还需覆盖：

- `T={128K,1M}`，继续观察超长序列是否累积；
- fixed、长度不均的 varlen、多次 final-state→initial-state hand-off；
- gate：饱和到 lower bound、接近 0、随机、按维度正负 bias；
- beta：接近 0、接近 1、随机；
- initial state scale：`0, 1e-2, 1, 1e2`；
- 至少 10 个随机 seed，不能只报告 seed 42。

每组同时报告：

- output/final-state RMSE ratio；
- mean、p99、max absolute error；
- cosine similarity；
- 每 1K token 的窗口误差曲线；
- NaN/Inf 数和 state norm 漂移；
- 相对 FLA `chunk_kda` 的同指标。

判定不应只靠单个 `rtol=0.005`。建议把 FLA chunk_kda 作为工程基线：bf16-state 的输出误差不能随 T 无界增长，不能出现 NaN/Inf，且在各 stress case 下不应显著差于 chunk_kda；最终还需用真实模型的 perplexity/任务指标确认，因为 kernel norm 误差并不直接等价于模型质量。

### 与 tcgen05 路线的关系

`m128n128k16` tcgen05 使用 TMEM fp32 accumulator。如果跨 chunk 让 state 常驻 TMEM，会自然形成 fp32-state 变体，数值可能更好，但性能和 shared/TMEM 生命周期会改变；如果为保持当前语义每 chunk 强制 round 到 bf16，又会增加 TMEM→register/shared→TMEM 的成本。因此讨论点 5 的反事实数据也是讨论点 2 是否值得做的输入，必须先测清楚，不能把 dtype 当作无关实现细节。

## 实验后路线决策

1. **先做 K2 value-column split 原型。** underfill 已由 fixed-work 对照证实，这是证据最强、算法改动最小的方向；先看 K2，再看 K1+K2 end-to-end。
2. **并行做 tcgen05 完整数据通路原型，但不重写所有 skinny atom。** 原型包含 TMA/SMEM 供数、descriptor、TMEM 常驻与地址分区、barrier/流水、decay/update、bf16 round 和 output/final-state 写回。精确 tile 裸算术有 2.17～2.44×空间；只有完整 K2 仍快至少 5% 才继续。
3. **多 head/CTA 暂缓。** 单独使用会把 TP8 下 12 CTA 继续降到 6/3 CTA，只在 column split 后 CTA 仍充足或能明显摊薄 tcgen05 固定成本时再测。
4. **BF16 state 暂不作为首要性能问题。** 先补多 seed、varlen/handoff、128K/1M 和模型指标；若 tcgen05 原型能让 state 跨 chunk 常驻 TMEM，再把 fp32-state 作为精度/性能联合变体测试。
5. **大 CHUNK + 16-token rescale 放到上述两原型之后。** 它只修数值范围，不消除 Neumann FLOP 和 shared-memory 增长，路线风险明显更高。

这一顺序能把三类收益拆开：并行度、指令、chunk 数。否则一次大改即使变快，也无法判断真正贡献来自哪里；变慢时也无法定位该停哪条路线。

## 从远端终端复现本轮实验

以下命令假设远端仓库位于 `/home/lcpu/74837798/flashkda-repro-1ce47ea`，依赖环境已按 `REPORT_B300_REPRO.md` 准备：

```bash
cd /home/lcpu/74837798/flashkda-repro-1ce47ea
sbatch experiments/run_underfill_b300.sbatch
sbatch experiments/run_state_rounding_b300.sbatch
sbatch experiments/run_split2_8_sweep_b300.sbatch
sbatch experiments/run_split_dense_scan_b300.sbatch
sbatch experiments/run_split8_exact_b300.sbatch
sbatch experiments/run_split_profiles_b300.sbatch
sbatch experiments/run_auto_dispatch_b300.sbatch
sbatch experiments/run_auto_full_benchmark_b300.sbatch
cd microbench
sbatch run_state_update_b300.sbatch
```

作业完成后检查：

```bash
cat experiments/underfill_b300.csv
cat experiments/underfill_clock_samples.txt
cat experiments/state_rounding_b300.csv
cat experiments/underfill_dense_split{1,2,4,8}_b300.csv
cat experiments/underfill_auto_b300.csv
cat experiments/split8_exact_b300.log
cat experiments/auto_dispatch_b300.log
cat experiments/auto_full_benchmark_b300.log
cat experiments/BENCHMARK_GB200_AUTO.md
cat microbench/state_update_mma_b300.log
```

本次采用的脚本分别是 `experiments/bench_underfill.py`、`experiments/state_rounding_counterfactual.py` 和 `microbench/state_update_mma_microbench.cu`。性能结论必须同时保留 clock sample 与 SASS 尾部计数；缺少其中任一项，不把结果升级为正式路线依据。
