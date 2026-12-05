# 方向 A 生产集成：tcgen05 进入 FlashKDA K2 Phase 6 — 端到端结论

状态：**集成落地，端到端 A/B 数据已产出；final_state 有一处残差正在定位（单 tile 对拍已排除累加顺序）**。
数据来源：B300（sm_103a，P0 2032 MHz），作业 26087，同批 A/B。

## 1. 端到端结论

### 1.1 正确性

| 指标 | HMMA 基线 (A) | tcgen05 集成 (B) |
|---|---|---|
| test_fwd.py 对 torch_ref（bit-exact） | ✅ 全等 | ❌ output `avg_rtol 3.4e-5` |
| A/B 输出张量对拍（同批、1000 样本同输入） | — | `out`: max_abs **0.2742** / ref_absmax 67072 ≈ **4.1e-6 相对**（ulp 级），mean 6.0e-5 |
| A/B final_state 对拍 | — | max_abs 1.10（≈ 量级本身），mean_abs 0.040 |

- **output 已对到 bf16 ulp 量级**：输出路径（Phases 1-5）不变，输出差异只经 state 传导，说明 U、INV、Mqk、Phase 1-5 与 HMMA 基线完全一致，mma 的 A/B 布局与描述符编码（LAYOUT_MATCH 探针 + 主机参考 5/5 精确命中）成立。
- **final_state 仍有一处残差**：单 tile（T=16）对拍显示 output 完全一致（diff=0.0）而 state 显著不同（B absmax 680 vs A 0.86）——单块下 k=16 累加顺序最多差 1 fp32 ulp，因此已排除"预期 ulp 差异"，判定为 Phase 6 更新路径的残留 bug，当前第一嫌疑是 TMEM 回读的列字段寻址（此前所有探针只验证了行字段；`experiments/tcgen05_col_probe.cu` 已备好待跑）。**在 state 对齐到 ulp 级之前，不能宣称 tcgen05 变体数值正确。**

### 1.2 性能（同批 A/B，fixed [1, 8192, 96, 128]，split=1，各 1000 样本）

| 变体 | mean | min | max |
|---|---|---|---|
| HMMA 基线 (A) | **1.021 ms** | 1.019 | 1.089 |
| tcgen05 集成 (B) | **3.045 ms** | 3.043 | 3.177 |

**端到端亏损 ~3×。** 局部 2.00×（microbench：6.16 µs vs 12.30 µs 的纯 m128n128k16 更新）完全被 per-tile 固定成本吞掉，与 Stage 3 README 的预判一致：

- TMEM 回读：每 tile 4 warp × 16 次 `tcgen05.ld.32x32b.x8` + 4 次 `wait::ld`（串行化）；
- A/B 重排：每 tile 4 KB + 4 KB 的 smem 物化（k_restored 的 K_INTER 布局无法直接供 tcgen05，U 来自寄存器碎片）；
- 额外同步：Phase 6 内一次 `compute_barrier` + mma issue/commit/wait 延迟；
- 以上固定成本 × 512 tiles ≈ 2 ms 增量，与实测差额吻合。

**要兑现 2.00×，必须让 FP32 state 常驻 TMEM 跨 chunk（省掉回读+重排+同步），这是 README 已标明的下一步，不在本次范围。**

### 1.3 交付物

- 生产代码：`FlashKDA/csrc/smxx/{tcgen05_phase6.cuh, fwd_kernel2.cuh, utils.cuh}` + `setup.py`（`FLASH_KDA_TCGEN05_PHASE6=1` 开关，宏关 = 原 HMMA 原型逐位不变）；
- 验证工具链（B300 实证）：`experiments/tcgen05_illegal_bisect.cu`（编码网格 + LAYOUT_MATCH + 多 tile 序列）、`experiments/tcgen05_desc_probe.cpp`（CUTLASS canonical 布局/描述符/idesc 主机端打印）、`experiments/tcgen05_col_probe.cu`（列寻址验证，待跑）；
- 同批 A/B 脚本与一键作业：`experiments/bench_tcgen05_ab.py`、`experiments/run_tcgen05_integration_b300.sbatch`；
- SASS 证据：tcgen05 扩展静态含 UTCHMMA ×14（`cuobjdump` 计数），kernel 192 线程 C16 实例 168 寄存器 0 spill。

## 2. 排障关键事实（供后续复现）

1. **指令描述符**：CUTLASS `UMMA::InstrDescriptor` 位布局与初版猜测完全不同——`n_dim = N/8`（bits 17-22，合法值 1..32）、`m_dim = M/16`（bits 24-28）、`b_major` bit 16。m128n128k16 bf16/f32 = `0x08210490`（n_dim=0 是非法编码，直接 trap）。
2. **smem 描述符**：swizzle-mode 字段在 bits 61-63（0 = SWIZZLE_NONE），bit 46 是 version；K=16 的 canonical 布局是 **INTER atom（8×8、无 swizzle）**，不是 SW128：A K-major `A(m,k) @ m*16 + (k/8)*2048 + (k%8)*2`，B MN-major `B(n,k) @ (n%8)*2 + (n/8)*128 + (k%8)*16 + (k/8)*2048`，LBO=2048B / SBO=128B。mapping 探针的 (2048,128) 数值碰巧正确但其布局/idesc 推理不完整。
3. **K2 的 k_restored 缓冲（K_INTER swizzled tiling）不能直接供 tcgen05**，必须每 tile 重排为 canonical INTER 布局（A、B 各 4 KB）。
4. 陷阱：torch 扩展的 distutils 构建**不校验源码哈希**，改源码必须 `rm -rf build torch_extensions_*` 强制重建（曾因缓存把旧 idesc 编进 .so，误导排查一轮）；`/tmp` 在登录节点与计算节点不共享（脚本/ninja 需放 home）；`set -u` 下裸引用未定义环境变量。

## 3. 下一步

1. 跑 `tcgen05_col_probe.cu` 验证 TMEM 列寻址 → 修 Phase 6 残差 → 重跑 26087 同款作业，目标：state 对拍降到 ulp 级。
2. 若确认残差在列寻址/回读之外，逐项对照探针的 LAYOUT_MATCH 数据流（A/B 物化、epilogue 索引）。
3. persistent-TMEM 常驻 state 的跨 chunk 方案（真正收益来源）作为后续方向，不并入本次结论。

原始日志与探针二进制在远端 `~/flashkda-repro-1ce47ea/experiments/`；归档见 `archive_stage3/directionA_tcgen05/integration_production/`。
