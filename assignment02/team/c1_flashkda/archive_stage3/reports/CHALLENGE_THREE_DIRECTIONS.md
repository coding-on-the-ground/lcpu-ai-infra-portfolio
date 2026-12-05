# 挑战层三个方向的详尽报告：动机 · 实现方案 · 按步验证

> 历史阶段报告：其中早期 split/stage 结果后来发现受到仓库根目录旧扩展遮蔽。最终有效数据、正确性口径和 dispatch=37/38 边界请以 `STAGE3_FINAL_REPORT.md` 为准。

- 依据：[`TASK.md`](TASK.md) 挑战层——"选 SM100 路线的任一切面动手：只换指令不动算法、大 CHUNK + rescale、并行度重构"
- 现状标注：方向 A（tcgen05 换指令）动机与实现路径已被实验钉死；方向 B（大 CHUNK + rescale）动机与实现方案**存疑**，本报告用数据如实呈现；方向 C（并行度重构）已实现并 dispatch，闭环完成。
- 数据出处：`results/b300_20260910/`、`results/b300_20260910_split/`、`results/b300_20260911_stage2/`、`microbench/`

---

## 方向 A：只换指令不动算法——tcgen05 替换 K2 state update

### A.1 实现动机（有参数支持）

**形状匹配是唯一的正例。** dense bf16 `tcgen05.mma.cta_group::1` 的合法 M ∈ {64, 128}，FlashKDA 四类 GEMM 的匹配度：

| 子计算 | 逻辑形状 | tcgen05 物理映射 | 有用 FLOP |
|---|---|---|---|
| K1 L/Mqk | 16×128 · 128×16 | m64n16k16 | 25% |
| K1 inverse | 16×16 · 16×16 | m64n16k16 | 25% |
| K2 chunk×state/output | 16×128 · 128×128 | m64n128k16 | 25% |
| **K2 state update（Phase 6）** | **128×16 · 16×128** | **m128n128k16** | **100%** |

**三层实验的参数：**

1. skinny microbench（[chunk16_mma_microbench.cu](microbench/chunk16_mma_microbench.cu)）：M=16 机械替换，tcgen05 做 4× 行数，有用吞吐只有 HMMA 的 75.0%，耗时 1.333× → **否定全面替换**；
2. exact microbench（[state_update_mma_microbench.cu](microbench/state_update_mma_microbench.cu)）：同逻辑 `128×16·16×128`，满频 2032 MHz 复测（本报告 9 月 11 日重跑，5 次稳定）：

| Grid | HMMA | tcgen05 | tc/HMMA | 算术加速 |
|---:|---:|---:|---:|---:|
| 1 | 12.31 µs | 6.16 µs | 0.500× | 2.00× |
| 96 | 12.30 µs | 6.16 µs | 0.501× | 2.00× |
| 148 | 12.31 µs | 6.16 µs | 0.500× | 2.00× |

（此前 1095 MHz 降频节点上的 0.41–0.46× 比值作废；clock64 周期数两轮一致，证明是时钟而非代码差异。）

3. 完整数据通路代理（[tcgen05_fullpath_b300.log](results/b300_20260911_stage2/tcgen05_fullpath_b300.log)）：CUTLASS `70_blackwell_fp16_gemm` 生成 m128n128k16、cluster=1，含 TMA mainloop、UTCHMMA、TMEM epilogue、TMA store，5/5 正确性 Passed；单 tile 6.187 µs——**固定成本被 launch/TMA/TMEM setup 主导**。

**时间占比动机：** K2 占两主 kernel 时间的 73.89%（H=96 NCU），state update 占 K2 每 tile 416 原子中的 128（31%）。

### A.2 实现方案

结论先行：**只换 Phase 6 的 MMA_Atom 不行**——tcgen05 的累加器在 TMEM 不在寄存器，Phase 6 的 `u_acc` 寄存器语义（每 tile clear→gemm→FMA 融合）必须整体迁移。可行的结构：

```
persistent K2 CTA：
  TMEM state [128,128] f32 跨 chunk 常驻（不再每 tile bf16 round-trip）
  每 chunk TMA 供数：k_restored / U / g_total（v/INV/Mqk 仍走现有 pipeline）
  tcgen05.mma m128n128k16：S_new = decay·S + krᵀ@U
  decay 与 BF16 round 语义融合进 epilogue（保持 final-state ABI 兼容）
```

关键设计点：
1. **TMEM 常驻是收益前提**：单 tile 固定成本 6.19 µs >> 每 tile 计算 ~2.6 µs，不跨 chunk 常驻必亏；
2. **其余五个 GEMM 不碰**：K1 全部 + K2 Phase 1/3/4 保持 HMMA（skinny 数据已否决）；
3. **与 HMMA 路径并存**：SM100/103 guard + fallback，两套 kernel 编译共存；
4. **BF16 兼容**：TMEM 可存 f32 state（精度只升不降），final-state 仍按 bf16 ABI 输出。

### A.3 科学的按步验证（现状 + 剩余步骤）

| 步骤 | 内容 | 状态 |
|---|---|---|
| 1 | 算术层 microbench（同逻辑同 FLOP） | ✅ 2.00×（满频复测） |
| 2 | 完整数据通路代理（TMA→tcgen05→TMEM→epilogue→TMA store） | ✅ 5/5 Passed，SASS 含 UTMALDG/UTCHMMA/UTMASTG |
| 3 | **K2 局部集成原型**：persistent CTA + TMEM state + 每 chunk 供数 + decay/round epilogue | ⬜ 未做（下一轮 kernel 实现） |
| 4 | 正确性：580 项测试 + weak/β≈0/large-init 三项精度压力 | ⬜ 待集成后 |
| 5 | 性能门槛（见下） | ⬜ |

发布门槛（进入生产版的条件）：recurrence H=12/64/96 fixed+varlen 几何平均 ≥ +5%；六个官方 benchmark 端到端 ≥ +3%；任一正式形状不慢于 2%；精度不劣于现语义。

---

## 方向 B：大 CHUNK + rescale（动机与方案存疑，如实呈现）

### B.1 实现动机（数据驱动的存疑结论）

**C32 最先死的是数值而不是性能。** 生产 gate `g∈(−5,0)`，第 j token 最坏 cumsum ≈ −5j；kernel 用 `ex2.approx.ftz.f32`，FP32/BF16 边界为 −87.34 nat：

| CHUNK | 最坏 cumsum | 结果 |
|---:|---:|---|
| 16 | −80 nat | 安全（bf16 内 1.8e-35） |
| 32 | −160 nat | **第 18 token 起 decay=0 / restore=Inf**（[chunk_size_counterfactual_b300.csv](results/b300_20260911_stage2/chunk_size_counterfactual_b300.csv) 实测） |
| 64 | −320 nat | 同 + 请求 313,024 B 动态 SMEM 超 B300 232,448 B 上限，`invalid argument` |

即便加了 rescale，剩余指标也不支持 C32：

| 指标 | C16 | C32 | 变化 |
|---|---|---|---|
| K1 smem | 20.6 KB（8 CTAs/SM） | ~40.6 KB（4–5 CTAs/SM） | 2.0× |
| K1 L/Mqk 原子 | 32 | 128 | 4× |
| K1 Neumann | 6 个 16×16 mma，单 warp 寄存器驻留 | 8 个 32×32 mma，**碎片 ×4，单 warp 驻留失效** | FLOP 10.7×，实测延迟 2.19×/chunk |
| K1 inverse fp16 RMSE | 1.57e-5 | 2.39e-5 | 1.5× |
| K2 smem | 96.3 KB（2 CTAs/SM） | ~158 KB（实测请求 166.5 KB） | **1 CTA/SM** |
| K2 MMA/tile | 416 atoms | 896 atoms | 2.15×/tile |
| K2 总 MMA（固定 T） | 1.00× | **1.075×（tile 数减半摊薄）** | +7.5% |
| K2 状态舍入次数 | 每 16 token | 每 32 token | 减半 |

**动机结论：固定 T 下 MMA 总量只 +7.5%（几乎白赚），但代价全落在最不该付的地方**——K2 的 smem 翻倍把 occupancy 从 2 砍到 1 CTA/SM，而 K2 的第一瓶颈恰恰是 underfill（H=12 时 SM 只有 2.5%）。K1 的 Neumann 从"单 warp 寄存器玩具"退化成需要重做 tiling 的真矩阵求逆。唯一的真实正收益是状态舍入减半和链串行长度减半——两者都不足以抵消上述成本。**方向 B 的动机存疑，正是数据得出的结论。**

### B.2 实现方案（若仍要推进，三件套缺一不可）

1. **每 16 token anchor/rescale**：cumsum 每 16 行重置指数锚点（`anchor16_bad_values=0` 的反事实已证明修复局部范围）；K1 的 decay_apply 与 K2 的 g_total/decay 语义都要改；
2. **16×16 block-triangular solve 替代 32×32 product-doubling**：用分块三角逆 `(I+L)⁻¹ = [[I,0],[−L21⁻¹, I]]` 结构（L 严格下三角的分块形式），把 inverse 的 FLOP 从 10.7× 压回近 2×，并恢复单 warp 可驻留；
3. **缩减 K2 stages 或重排 state/input 生命周期**：input 单 stage 从 18 KB 涨到 36.7 KB，3 级 ×36.7 KB + out + state = 158 KB；需把 stages 从 3 降到 2（或 state 与 input union 更激进），恢复 2 CTAs/SM。

三件套各自独立可验证、互不阻塞，但**缺任何一个，C32 都无法同时满足正确性与 occupancy**。

### B.3 按步验证

| 步骤 | 内容 | 状态 |
|---|---|---|
| 1 | 数值反事实：anchor16 修复范围 | ✅ anchor16_bad_values=0 |
| 2 | rescale 后的正确性对拍 `fla_kda_ref/`（naive.py fp64 + chunk.py Triton） | ⬜ |
| 3 | 32×32 分块 inverse 的 fp16 精度与延迟 microbench | ⬜ |
| 4 | 缩 stage 后的 K2 smem/occupancy probe | ⬜ |
| 5 | 端到端 benchmark 六个官方形状 | ⬜ |

---

## 方向 C：并行度重构——value-column split（已实现并 dispatch）

### C.1 实现动机（有参数支持）

**K2 的第一瓶颈是 underfill，不是计算。** 证据链：

1. fixed-work 因果实验（[bench_underfill.py](experiments/bench_underfill.py)）：固定 token-head 总工作量、只改 N/H 组合，N 1→16 时 1.36 ms → 0.21 ms——瓶颈变量是独立链数；
2. H=12 NCU（[roofline/baseline_h12.csv](results/b300_20260911_stage2/roofline/baseline_h12.csv)）：K2 只有 12 CTA，SM throughput 2.50%、DRAM 2.15%、occupancy 9.36%、Waves/SM 0.04；
3. split 扫描（[split_dense_scan_b300.log](results/b300_20260910_split/split_dense_scan_b300.log)）：低链数时 split=8 相对 split=1 加速 1.38×（H=1）/ 1.38×（H=12）/ 1.26×（H=32）。

**数学前提：状态行带独立。** 状态 s 的行 = value 通道；u = kd@sᵀ 的行带只依赖对应状态行 → U 的列 c 只依赖状态行 c → s'[d,:] 只依赖自己的旧值。按行切 = 零跨带依赖、零同步、零重算。

### C.2 实现方案（已完成，五处改动）

1. **编译期分带**：`K2_VALUE_SPLIT ∈ {0(auto),1,2,4,8}`（[setup.py](FlashKDA/setup.py) 环境变量 → `-DK2_VALUE_SPLIT`），`ValueCols = 128/split`；
2. **kernel 参数化**：[K2Layouts<D, CHUNK, ValueCols>](FlashKDA/csrc/smxx/fwd_kernel2.cuh#L9-L11)，`kComputeWarps = ⌈ValueCols/32⌉`、`kBlocksPerWarp = ValueCols/(warps·16)` 全部由 ValueCols 推导；
3. **grid.z = 列带**：`grid_k2 = (N, H, split)`，`value_col_begin = blockIdx.z × ValueCols`；
4. **分带 TMA**：v/out 只取列带 (1, CHUNK, ValueCols)；state 只取行带 (1, ValueCols, D)；kd/qd/kr/gt/INV/Mqk **保持全宽共享**（冗余 TMA 流量是 split 的代价：split=2 总流量 1.8×）；
5. **auto dispatch**（[fwd_launch.cu](FlashKDA/csrc/smxx/fwd_launch.cu#L219-L236)）：148 SM 的 wave 边界表：

```text
N×H <= 32 → split 8；33..72 → 2；73..148 → 1；149..192 → 2；>192 → 1
```

split=4 在全部 51 个扫描点被 1/2/8 支配（0/51 最优），从生产集剔除。

### C.3 按步验证（全部完成）

| 步骤 | 内容 | 结果 |
|---|---|---|
| 1 | 正确性 | **580/580** 测试通过（含 varlen/batched/fp32-state 矩阵） |
| 2 | 官方形状性能 | H=64 fixed：0.9105 → 0.8484 ms（**+6.8%**，满频 2032 MHz） |
| 3 | 低并行度点 | 最高 **1.40×**（H=1/12/32 区间） |
| 4 | NCU 交叉验证 | H=12：741.89 → 521.44 µs（**1.423×**），SM 2.50%→7.08%，DRAM 仅 2.15%→3.17%（证明加速来自并行度而非算力释放） |
| 5 | 边界行为 | 80/148/224 heads 时 split 回退 1/2/1——"CTA 越多越好"被数据否决 |

**剩余工程项**（非正确性）：148-SM 硬编码阈值改为按设备 SM 数归一化或安装时 autotune；补不规则 varlen/TP 形状的验证。

---

## 三方向对照与结论

| | A: tcgen05 换指令 | B: 大 CHUNK + rescale | C: value-column split |
|---|---|---|---|
| 动机 | **扎实**（2.00× 算术 + 形状 100% 匹配） | **存疑**（总 MMA 仅 +7.5%，smem/occupancy 恶化） | **扎实**（underfill 数据 + 1.38× 上限） |
| 实现 | 局部数据流重构（TMEM 常驻），未完成 | 三件套（rescale/分块逆/缩 stage），未开始 | **已完成并 dispatch** |
| 验证 | 3/5 步完成，缺 K2 集成 | 1/5 步完成 | **5/5 完成** |
| 风险 | 固定成本 6.19 µs 需跨 chunk 摊薄 | 数值 + 寄存器 + smem 三面受敌 | 冗余 ws 流量（已量化 1.8×） |
| 结论 | 值得做的下一轮 kernel 工作 | 不建议投入（数据否定动机） | 本轮已交付的正收益 |

一句话：**C 已完成、A 是下一轮主攻、B 建议存档**——与 TASK.md "做不出正收益也算完成"的口径一致：官方停在 SM80 的论证，在三个方向上分别被"换指令有明确上限但需重构""大 chunk 无动机""并行度缺口已被 split 补上"三组数据共同钉死。
