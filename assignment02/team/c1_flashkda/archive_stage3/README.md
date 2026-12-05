# Stage-3 归档：三方向代码 + 报告

归档日期：2026-09-11。对应 [`TASK.md`](../TASK.md) 三层任务（复现/分析/挑战）的最终交付快照。
FlashKDA pin `1ce47ea`，目标 B300 SXM6 AC（SM103a，148 SM，2032 MHz 满频）。

## 目录清单

```
reports/
  STAGE3_FINAL_REPORT.md            本轮最终有效结果（A/C 优先，含加载路径审计）
  STAGE1_NCU_SASS_REPORT.md         阶段一：ncu/SASS 确认主路径 SM80 MMA + 瓶颈精确认识
  CHALLENGE_THREE_DIRECTIONS.md     挑战层三方向详细报告（动机/实现方案/按步验证）
  STAGE2_DISCUSSION_REPORT.md       阶段二：六个讨论点完整报告
  run_ncu_h96_b300.sbatch           H=96 NCU 采集脚本（阶段一证据工具）
  baseline_h96.csv                   H=96 NCU 原始指标（job 25429，满频）
directionA_tcgen05/                 方向 A：只换指令不动算法（tcgen05 → K2 state update）
directionB_bigchunk_rescale/        方向 B：大 CHUNK + rescale（动机存疑，数据否定）
directionC_value_split/             方向 C：并行度重构（value-column split，已实现并 dispatch）
```

## 三方向一句话状态

| 方向 | 状态 | 代码入口 |
|---|---|---|
| A tcgen05 | 算术 2.00×、全通路 Passed；K2 集成未做 | `directionA_tcgen05/`（两个 microbench + CUTLASS full-path 代理） |
| B 大 CHUNK | 按本轮要求降优先级；保留反事实、资源模型和诊断原型 | `directionB_bigchunk_rescale/` |
| C value split | **已完成并 dispatch；最终 13 点几何平均 1.2077×，峰值 1.3930×，无回退** | `directionC_value_split/`（完整源码、patch、脚本、原始结果） |

## 复现要点

- 构建：`FLASH_KDA_CUDA_ARCHS=103a`；方向 C 的 split 由 `K2_VALUE_SPLIT` 环境变量控制（0=auto, 1/2/4/8）。
- 最终结论以 `reports/STAGE3_FINAL_REPORT.md` 为准；旧阶段报告保留研究过程，不覆盖最终有效性审计。
- 根目录遗留扩展会遮蔽独立 build；复现前须移走 `flash_kda_C*.so`，每个配置使用独立 build-lib/build-temp。
- 远端工作副本 `~/flashkda-repro-1ce47ea`（b300-vscode）保留全部原始 log/CSV/ncu-rep。
