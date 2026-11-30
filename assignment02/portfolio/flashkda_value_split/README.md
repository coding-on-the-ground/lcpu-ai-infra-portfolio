# 方向 C：value-column split（最终实现）

## 交付内容

- `modified_sources/`：可独立覆盖官方 FlashKDA `1ce47ea` 的完整源码；同一改动
  已应用到本仓库的 `assignment02/team/c1_flashkda/FlashKDA/`。
- `flashkda_changes.patch`：相对官方实现的改动快照。
- `../../../team/c1_flashkda/FlashKDA/experiments/`：构建、正确性、
  固定工作量、边界扫描与复现脚本。
- `results/`：2026-09-11 在 NVIDIA B300 SXM6 AC（148 SM）上重新生成的
  公开 CSV。包含集群账号、绝对路径和作业号的原始日志未直接发布。

实现把 K2 的 128 个 value/state 行按 `grid.z` 分给 1/2/4/8 个 CTA。每个 CTA 只加载和写回自己的 `ValueCols=128/split` 行带；`kd/qd/kr/gt/INV/Mqk` 保持全宽。行带之间无数据依赖，因此不需要跨 CTA 同步。代价是公共输入重复读取，换来低 `N×H` 时更多独立 CTA。

最终 auto dispatch（B300）：

```text
N×H <= 37   -> split=8
38..72      -> split=2
73..148     -> split=1
149..192    -> split=2
>192        -> split=1
```

`37/38` 不是经验猜测：最终边界扫描中 H=37 的 split=8 为 1.187471 ms，split=2 为 1.315927 ms，快 10.82%；H=38 时 split=8 跳到 1.608462 ms，split=2 为 1.320716 ms，反而慢 21.81%。这是 CTA wave/资源阶跃，因此阈值必须离散测量。

## 与官方 FlashKDA 的最终同批对照

参数：`T=8192, N=1, D=128, warmup=30, iters=200, repeats=5`。两种扩展在同一 Slurm 作业中顺序测试；结果取五次均值。

| H | 官方 C16 (ms) | auto37 (ms) | 加速 |
|---:|---:|---:|---:|
| 1 | 1.270876 | 0.912339 | 1.3930× |
| 12 | 1.365376 | 0.990283 | 1.3788× |
| 32 | 1.469716 | 1.165373 | 1.2612× |
| 37 | 1.492967 | 1.187079 | 1.2577× |
| 38 | 1.496228 | 1.321229 | 1.1325× |
| 40 | 1.504939 | 1.327169 | 1.1339× |
| 64 | 1.626392 | 1.437877 | 1.1311× |
| 96 | 1.776290 | 1.770674 | 1.0032× |
| 160 | 2.589868 | 2.487942 | 1.0410× |

13 个测点的几何平均加速为 **1.2077×**，所有测点均不回退。独立最终构建还通过了所选的 80 项 forward 正确性矩阵（其余 500 项被测试选择器排除，不冒充 580 项全测）。

## 复现

先确保仓库根目录没有旧的 `flash_kda_C*.so`；Python 的当前目录优先级会遮蔽 `PYTHONPATH` 中的新构建。每个配置必须使用独立且干净的 `--build-lib/--build-temp`，不能仅依赖 `--force`。

```bash
cd assignment02/team/c1_flashkda/FlashKDA
export FLASHKDA_ROOT="$PWD"
export CUDA_HOME=/usr/local/cuda-13.0 FLASH_KDA_CUDA_ARCHS=103a K2_VALUE_SPLIT=0
python setup.py build_ext --build-lib experiments/build_auto_stage3_final/lib \
  --build-temp experiments/build_auto_stage3_final/temp
PYTHONPATH=experiments/build_auto_stage3_final/lib python -m pytest -q tests/test_fwd.py
sbatch experiments/run_final_edge_b300.sbatch
```

公开边界数据见 `results/edge_split2_real.csv`、
`results/edge_split8_real.csv`、`results/underfill_auto_b300.csv` 和
`results/value_split_auto37_final.csv`。完整结论与有效性审计见
`FINAL_REPORT.md`。
