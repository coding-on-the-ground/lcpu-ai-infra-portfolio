# 方向 A：tcgen05 state-update 路径

## 生产集成端到端结论（2026-09-11，作业 26087）

tcgen05 已进入生产 K2 Phase 6（编译期开关，宏关 = 原 HMMA 原型逐位不变）。同批 A/B（fixed [1, 8192, 96, 128]，split=1，P0 2032 MHz，各 1000 样本）：

| 变体 | mean | min | max |
|---|---|---|---|
| HMMA 基线 | **1.021 ms** | 1.019 | 1.089 |
| tcgen05 集成 | **3.045 ms** | 3.043 | 3.177 |

**端到端亏损约 3×：局部 2.00× 完全被 per-tile 固定成本吞掉，兑现了本文档此前的 Amdahl 预判。** 差额 ≈ 2 ms = 每 tile 固定成本 × 512 tiles：

1. **TMEM 回读**：4 warp × 16 次 `tcgen05.ld.32x32b.x8` + 4 次 `wait::ld`/tile（当前 HMMA 路径的 state 更新是寄存器内完成，无此开销）；
2. **A/B 重排**：每 tile 8 KB smem 物化——k_restored 的 K_INTER swizzled 布局不能直接供 tcgen05，U 又在四个 warp 的寄存器碎片里，必须重排为 canonical INTER 布局（A K-major / B MN-major，LBO=2048B/SBO=128B）；
3. **额外同步**：Phase 6 内一次 compute_barrier + 单线程 mma issue/commit/mbarrier 等待的延迟。

这三项都随 chunk 数线性累积，而 microbench 里 6.16 µs/更新 的"局部加速"只覆盖了 mma 本身。**结论：把 UTCHMMA 换进现有 per-chunk 数据流不可能盈利；要兑现 2.00× 必须让 FP32 state 常驻 TMEM 跨 chunk（省掉回读+重排+同步），这超出本次集成范围，留作下一步。**

正确性现状（不影响性能结论）：输出已与 HMMA 基线对齐到 bf16 ulp 级（max 4.1e-6 相对）；final_state 有一处残差正在定位（单 tile 对拍已排除累加顺序差异，指向 TMEM 回读列寻址，探针已备）。修复只涉及寻址/索引，不增减上述固定成本，性能结论不变。

排障关键事实（编码级，后续复现必读）：idesc 的 `n_dim=N/8`、`m_dim=M/16` 位布局（m128n128k16 bf16/f32 = `0x08210490`，n_dim=0 直接 trap）；smem 描述符的 swizzle 字段在 bits 61-63、bit 46 是 version；K=16 必须用 INTER atom（8×8、无 swizzle）而非 SW128。详见 `integration_production/README.md`。

---

## 已完成的两层实现

1. `microbench/state_update_mma_microbench.cu` 精确实现 FlashKDA K2 Phase 6 的 `128×16 · 16×128` 形状，对比现有 SM80 `HMMA.16816` 与 Blackwell `tcgen05.mma m128n128k16`。
2. `fullpath/tcgen05_state_tile_generated.cu` 覆盖与 tcgen05 绑定的完整数据通路：TMA 供数、UTCHMMA、TMEM accumulator、TMEM epilogue 和 TMA store，而不是只把 MMA 指令孤立替换。

这两层回答了“形状能否映射”和“供数/写数模式能否工作”；尚未把 persistent TMEM state 合入生产 K2 recurrence，因此不能把局部数字冒充端到端 FlashKDA 加速。

## B300 结果

满频 2032 MHz、5 次独立重复，精确 state-update microbench 在 grid=1/96/148 上都得到：HMMA 约 12.30 µs，tcgen05 约 6.16 µs，即 **2.00× 算术路径加速**。grid=148 时报告约 806 TFLOP/s。

完整通路代理 10/10 Passed：单 tile 五次为 6.186/6.195/6.212/6.190/6.152 µs，148 tiles 五次为 6.214/6.202/6.195/6.267/6.189 µs。SASS 同时出现 `UTMALDG.3D`、`UTCHMMA`、`UTMASTG.3D`，证明输入和输出模式确已切换到 Blackwell 通路。几乎不随 tile 数变化也说明约 6.2 µs 主要是 launch/TMA/TMEM 固定成本。

## 与 FlashKDA 的关系及下一步

官方 FlashKDA K2 的 Tensor pipe 占 elapsed cycles 19.33%，所以“局部 2×”的理想 Amdahl 上限只有约 10.7% K2 加速（`1/(0.8067+0.1933/2)`）；再计入 K1，完整 forward 上限更低。要兑现收益，必须把多个 chunk 放进 persistent CTA，让 FP32 state 常驻 TMEM，并把 decay、BF16 ABI 写回并入 epilogue，否则每 chunk 支付约 6.2 µs 固定成本会亏损。

本轮（Stage 3）结论：**A 的计算和供数/写回方案均成立，且局部性能显著优于 FlashKDA 的 HMMA 路径（2.00×）。** 原始数据见 `microbench/state_update_mma_b300.log` 与 `fullpath/tcgen05_fullpath_b300.log`。

生产集成的端到端结果见本文档顶部新章节与 `integration_production/`：**集成完成、输出 ulp 级对齐，但端到端亏损约 3×（per-tile 固定成本），盈利路径是 persistent-TMEM 跨 chunk 常驻 state（未实现）。**
