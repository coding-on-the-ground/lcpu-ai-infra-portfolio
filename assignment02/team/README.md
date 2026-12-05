# GPU 推理算子优化任务

本目录收录 LCPU AI Infra 训练营 Assignment 02 的团队算子优化任务。任务采用统一的工程流程：

1. 在目标 GPU 上部署并复现上游实现；
2. 用正确性测试、benchmark、Nsight Compute 和 SASS 建立基线；
3. 从计算形状、数据流、并行度、内存层级和数值精度定位瓶颈；
4. 实现候选优化，同时保留没有正收益的反例；
5. 用同批 A/B、正确性矩阵和原始记录验证结论。

## 任务目录

| 目录 | 算子任务 | 状态 |
| --- | --- | --- |
| [`c1_flashkda/`](c1_flashkda/) | FlashKDA forward：评估 Blackwell `tcgen05`，分析 K1/K2 数据流并优化 K2 CTA 并行度 | 已完成部署、分析、三条候选路线和最终 value-column split |
| [`c2_msa_decode/`](c2_msa_decode/) | MiniMax M3 MSA 小 batch decode 专用 kernel | 题目与上游阅读快照，未作为本仓库的个人结果 |

## C1 FlashKDA 结果摘要

- SASS 证明生产矩阵主路径仍使用 `HMMA.16816`；NCU 显示 K2 的首要限制是 CTA underfill，而不是 Tensor Core 峰值。
- `tcgen05.mma m128n128k16` 在精确 state-update microbenchmark 中从 12.30 μs 降至 6.16 μs，局部算术路径为 **2.00×**；生产集成因 TMEM 回读、A/B 重排和每 chunk 同步成本从 1.021 ms 退化到 3.045 ms，因此否决直接替换。
- 最终利用 128 个 value/state column 相互独立的性质，通过 `grid.z` 将 K2 拆为多个 CTA，并按 CTA wave 做分段 dispatch；13 个测点几何平均 **1.2077×**、峰值 **1.3930×**、无回退，通过所选 80 项 forward 测试。

报告、源码、复现入口和阅读顺序见 [`c1_flashkda/README.md`](c1_flashkda/README.md)。

## 公开内容说明

仓库保留源码、补丁、脚本、Markdown 报告和必要 CSV；未提交编译产物、归档压缩包和体积较大的 `.ncu-rep`。报告中的 profiler 数字均来自课程期间保存的 B300 实验记录。
