# FlashKDA：从 Blackwell 指令验证到 CTA 并行度优化

本目录是一个完整的 GPU 推理算子优化项目。题目从一个具体问题出发：FlashKDA 已经在 Blackwell GPU 上使用 TMA 搬运数据，矩阵乘却仍采用 SM80 `mma.sync`。项目需要判断 `tcgen05` 是否值得集成，并在真实 KDA 形状上找出更有效的优化方向。

## K1 和 K2 分别做什么

FlashKDA 把 forward 拆成两个 CUDA kernel：

- **K1 `prepare`**：以每个 16-token chunk 和 attention head 为单位并行执行。它完成 q/k L2 normalize、gate 激活与 chunk 内前缀和，构造 `k_decayed`、`q_decayed`、`k_restored`、`g_total`、16×16 三角系统近似逆 `INV` 和 chunk 内关系 `Mqk`。各 chunk 没有跨块状态依赖，因此 `T=8192,H=96` 时有 49,152 个 CTA，GPU 并行度充足。
- **K2 `recurrence`**：每个序列和 head 只启动一个 CTA，按时间顺序消费 K1 的中间量。它计算旧 state 对当前输出的贡献、解出本 chunk 更新量 `U`、生成输出，并执行 `state = state * g_total + k_restored^T @ U`。下一个 chunk 依赖上一个 chunk 的 128×128 state，因此同一序列/头无法沿时间并行，生产形状只有 96 个 CTA。

B300 有 148 个 SM。K1 可以铺满 GPU，而 K2 连一整波 SM 都填不满，这构成最终优化的核心矛盾。

## 完整工作流程

1. 固定上游 FlashKDA 与 CUTLASS 版本，在 B300 上构建 `sm_103a` 扩展。
2. 跑 fixed/varlen 正确性对拍与官方 benchmark，检查构建、导入路径和实验口径。
3. 用 SASS 确认矩阵主路径，用 NCU 分开观察 K1/K2 的时间、occupancy、waves、eligible warps、pipe 与 stall。
4. 评估三条路线：`tcgen05` 直接替换、大 CHUNK + rescale、value-column CTA split。
5. 将可行方案集成到生产 kernel，使用同批 A/B、边界扫描和独立正确性构建复验。

## 报告导航

推荐按下面顺序阅读：

| 文档 | 主要内容 | 适合回答的问题 |
| --- | --- | --- |
| [`TASK.md`](TASK.md) | 原始题目、三层任务、六个讨论点、K3 真实形状 | 为什么做这个项目，交付要求是什么？ |
| [`CODE_AND_TEST_GUIDE.md`](CODE_AND_TEST_GUIDE.md) | K1/K2 数据流、核心源码路径、测试与 benchmark 入口 | 两个 kernel 各自负责什么，如何读代码？ |
| [`REPORT_B300_REPRO.md`](REPORT_B300_REPRO.md) | B300 环境部署、依赖、正确性、正式 benchmark 与排障 | 如何把上游项目可靠地部署起来？ |
| [`STAGE1_NCU_SASS_REPORT.md`](STAGE1_NCU_SASS_REPORT.md) | HMMA SASS 证据，K1/K2 NCU 指标和瓶颈分层 | 旧指令是不是主路径，真正瓶颈在哪里？ |
| [`ANALYSIS_CHUNK_TCGEN05.md`](ANALYSIS_CHUNK_TCGEN05.md) | CHUNK=16、tile 形状和 `tcgen05` 的纸面推导 | 为什么 `m128n128k16` 在算术上可行？ |
| [`STAGE2_DISCUSSION_REPORT.md`](STAGE2_DISCUSSION_REPORT.md) | 六个讨论点的完整实验与结论 | 数值范围、资源、精度和架构取舍如何量化？ |
| [`STAGE2_DISCUSSION_AUDIT.md`](STAGE2_DISCUSSION_AUDIT.md) | 对 Stage 2 证据、口径和可复现性的复核 | 哪些数字可以进入最终结论？ |
| [`DISCUSSION_2_3_5.md`](DISCUSSION_2_3_5.md) | `tcgen05`、并行度候选与 BF16 state 精度的深入实验 | 候选方案为什么成立或被否决？ |
| [`CHALLENGE_THREE_DIRECTIONS.md`](CHALLENGE_THREE_DIRECTIONS.md) | A/B/C 三条优化路线的动机、实现和对比 | 最终为何优先选择 CTA split？ |
| [`TCGEN05_INTEGRATION.md`](TCGEN05_INTEGRATION.md) | `tcgen05` 描述符、TMEM、同步和生产集成记录 | 从 microbench 到生产 kernel 遇到了什么？ |
| [`archive_stage3/reports/STAGE3_FINAL_REPORT.md`](archive_stage3/reports/STAGE3_FINAL_REPORT.md) | 最终有效性审计、同批性能表和结论 | 最终可信结果是什么？ |

辅助材料：

- [`BENCHMARK_GB200.md`](BENCHMARK_GB200.md)：官方格式的 B300/GB200 性能输出。
- [`FlashKDA/`](FlashKDA/)：上游实现快照与本项目实验性修改，适合对照 K1/K2 源码。
- [`fla_kda_ref/`](fla_kda_ref/)：PyTorch/Triton 参考实现，用于理解算法与正确性对拍。
- [`archive_stage3/directionA_tcgen05/README.md`](archive_stage3/directionA_tcgen05/README.md)：`tcgen05` microbench、全通路代理和生产集成的正负结果。
- [`archive_stage3/directionC_value_split/README.md`](archive_stage3/directionC_value_split/README.md)：最终 CTA split 实现、dispatch 阈值、边界扫描和复现命令。
- [`results/`](results/)：阶段性 CSV、时钟采样和文本结果；最终口径仍以 Stage 3 报告为准。

## 为什么 tcgen05 局部成功、端到端失败

K2 state update 的矩阵形状是 128×16 与 16×128，可以精确映射到 Blackwell `tcgen05.mma m128n128k16`。microbenchmark 中 HMMA 约 12.30 μs，tcgen05 约 6.16 μs；TMA load → UTCHMMA → TMEM accumulator/epilogue → TMA store 全通路也通过 10/10 正确性测试。

但原 K2 是 per-chunk 数据流，HMMA 路径直接在寄存器中更新 state。集成 tcgen05 后，每个 chunk 都新增：

1. 四个 warp 的 TMEM 回读；
2. 将 `k_restored` 和分散在 warp 寄存器中的 `U` 物化、重排成 tcgen05 所需 layout；
3. compute barrier、单线程 issue/commit 和 mbarrier wait。

这些固定成本随 chunk 数线性累积，最终端到端从 1.021 ms 增至 3.045 ms。只有把 FP32 state 跨 chunk 常驻 TMEM、重构为 persistent K2，才可能摊薄开销。因此本项目保留了局部 2.00× 的正结果，同时明确否决“只替换 MMA 指令”。

## 最终方案：value-column CTA split

K2 的 128 个 value/state column 相互独立。实现将 `grid=(N,H)` 扩为 `grid=(N,H,split)`，每个 CTA 只维护自己的 column slice，并同步改造 partial-state、V/output TMA tile、state layout、compute warp 数量和尾块写回。公共输入会被重复读取，但低 `N×H` 时增加的 CTA 可以填补空闲 SM。

B300 最终 dispatch 按 CTA wave 分段选择 split 1/2/8。13 个测点几何平均 **1.2077×**，范围 **1.0032×–1.3930×**，无回退；独立最终构建通过所选 80 项 forward 测试。阈值针对 148 SM 的 B300，迁移到其他 GPU 时需要重新扫描。

## 结果口径

- 最终结论以 `archive_stage3/reports/STAGE3_FINAL_REPORT.md` 为准。
- “80 项通过”指测试选择器覆盖的子集，其余 500 项被排除，不表述为全量 580/580。
- 公开仓库没有上传 `.ncu-rep` 和编译产物；NCU 派生指标、CSV 与实验日志仍保留在报告和 `results/` 中。
- 原始上游代码许可证见 `FlashKDA/LICENSE`。

