# FlashKDA 代码地图与测试流程

这份导读回答三个问题：目录里的文件分别做什么，一次 `flash_kda.fwd`
如何走过两个 CUDA kernel，以及本次 B300 复现实际跑了哪些测试、每项测试
能够证明什么。复现数据和结论见 `REPORT_B300_REPRO.md`。

## 1. 先建立整体心智模型

```text
调用方的 q/k/v/g/beta/state
             │
             ▼
flash_kda/__init__.py
  计算形状、申请 workspace、调用扩展
             │
             ▼
csrc/flash_kda.cpp
  校验 dtype/shape/device，处理 fixed/varlen，选择状态模板
             │
             ▼
csrc/smxx/fwd_launch.cu
  固定 CHUNK=16，切 workspace，构造 TMA descriptor
             │
       ┌─────┴─────┐
       ▼           │
K1 prepare         │ grid=(总 chunk 数, H)，256 threads
每个 chunk×head    │ 高并行、chunk 间无状态依赖
独立预计算         │
       │           │
       ▼           │
全局 workspace     │ kd/qd/kr/g_total/INV/Mqk
       │           │
       ▼           │
K2 recurrence ◄────┘ grid=(序列数 N, H)，192 threads
每个序列×head 一个 CTA；在 CTA 内按时间 chunk 串行推进 state
       │
       ▼
out + 可选 final_state
```

最重要的定位结论是：

- `K1` 把每个 16-token chunk 内能并行做的工作提前做完，所以 fixed
  `T=8192,H=96` 有 `(8192/16)×96=49,152` 个 CTA。
- `K2` 必须维护跨 chunk 的 `128×128` state，同一序列和 head 的下一个
  chunk 依赖上一个 chunk，因此 fixed case 只有 `N×H=96` 个 CTA。
- B300 有 148 个 SM，K2 连一整波 SM 都填不满。这比“SM80 MMA 峰值是否够高”
  更早成为当前主形状的限制，也是第二阶段应优先讨论的矛盾。

## 2. 顶层目录和材料

| 路径 | 用途 | 何时看 |
|---|---|---|
| `TASK.md` | 题目、三层任务、六个讨论点、K3 真实形状 | 先读；用于约束交付范围 |
| `FlashKDA/` | Moonshot FlashKDA 的固定版本快照 | 看官方实现、测试和 benchmark |
| `fla_kda_ref/` | FLA KDA 实现的固定版本快照 | 理解算法、设计对拍或挑战方案 |
| `REPORT_B300_REPRO.md` | 本次 B300 第一阶段复现报告 | 看结论、数据、踩坑和下一步 |
| `results/b300_20260909/` | 原始日志和派生结果 | 答辩引用证据或复核数字 |

仓库中的 `FlashKDA/` 没有携带 CUTLASS 子模块实体，因此它适合阅读，不能
直接完成构建。本次远端复现另行克隆了官方仓库，并固定 FlashKDA
`1ce47ea`、CUTLASS `5c149f5`。`fla_kda_ref/` 也是阅读用快照；常规测试实际
导入的是虚拟环境中安装的 `flash-linear-attention` 包。

## 3. `FlashKDA/` 文件逐层说明

### 3.1 文档、构建和 Python 入口

| 文件 | 职责 | 关键点 |
|---|---|---|
| `README.md` | 安装、API 和 FLA dispatch 使用说明 | 先确认输入布局、限制和调用方式 |
| `docs/20260420-flashkda-v1-deep-dive.md` | 官方设计解析 | 理解两 kernel 拆分、流水线和融合策略 |
| `BENCHMARK_GB200.md` | 官方 GB200 基准 | 与 B300 复现数据作同口径对照 |
| `BENCHMARK_H20.md` | 官方 H20 基准 | 看跨架构趋势，不可直接当 B300 基线 |
| `setup.py` | 构建 PyTorch CUDA extension | 找 CUDA 架构、CUTLASS include、nvcc flag 和版本逻辑 |
| `.gitmodules` | CUTLASS 子模块地址和 pin 入口 | 解释为何 vendored 快照不能直接编译 |
| `flash_kda/__init__.py` | 用户态 `fwd` 包装 | 从张量形状算 `B/T/H/D/N`、申请字节 workspace、调用 `_C.fwd` |
| `config.yaml` | clangd 编辑器配置 | 只帮助 CUDA/CUTLASS 代码补全和诊断，不参与实际构建 |
| `.clangd.template`、`setup_clangd.sh` | 生成本机 clangd 配置 | 开发便利工具，不在运行路径中 |
| `LICENSE` | 项目许可证 | 分发或复用代码时查看 |

### 3.2 C++/CUDA 主路径

| 文件 | 职责 | 适合定位的问题 |
|---|---|---|
| `csrc/flash_kda.cpp` | PyTorch/C++ binding、参数校验和模板分派 | 支持哪些 dtype/shape，fixed/varlen 怎样进入不同实例，state 为何有 bf16/fp32/None 组合 |
| `csrc/fwd.h` | `launch_fwd` 声明 | C++ binding 与 CUDA launcher 的接口边界 |
| `csrc/smxx/fwd_launch.cu` | workspace 切片、TMA descriptor、K1/K2 launch | `CHUNK=16`、grid/block、动态 shared memory、状态模板实例化 |
| `csrc/smxx/fwd_kernel1.cuh` | K1 `prepare` | gate、衰减 q/k、局部三角矩阵、Neumann 逆、变长 tile 映射 |
| `csrc/smxx/fwd_kernel2.cuh` | K2 `recurrence` | warp 分工、输入/输出 pipeline、跨 chunk state 依赖、尾块和 final state |
| `csrc/smxx/utils.cuh` | 公共 layout、pipeline、数值和 MMA helper | SM80 MMA atom、近似 sigmoid/exp2、bf16/fp32 state 转换、workspace 大小 |

`flash_kda.cpp` 还做了几个容易忽视的转换：当前 CUDA 实现只实例化
`D=128`；`beta` 从调用布局整理成 kernel 使用的连续布局；gate 的自然指数
计算被换算到 base-2；fixed batch 与显式 `cu_seqlens` 最终都转成序列数 `N`
和总 tile 数，并按 `HasStateIn/HasStateOut/StateFP32/IsVarlen` 选择模板。

### 3.3 K1 到 K2 的数据含义

对每个 16-token chunk，K1 大致产生六类中间量：

| workspace 项 | 直观作用 | K2 中的消费者 |
|---|---|---|
| `k_decayed` (`kd`) | 带 chunk 内累计 gate 衰减的 key | 计算当前 state 对更新量的影响 |
| `q_decayed` (`qd`) | 带累计 gate 和 attention scale 的 query | 计算旧 state 对输出的贡献 |
| `k_restored` (`kr`) | 调整到 chunk 末端 gate 基准的 key | 更新跨 chunk state |
| `g_total` (`gt`) | 该 chunk 的总衰减 | 衰减旧 state |
| `INV` | 16×16 下三角系统的近似逆 | 求更新 `U` |
| `Mqk` | chunk 内 causal 的 q-k 关系 | 把当前 chunk 更新加入输出 |

K1 对每个 chunk 独立执行：加载并在 kernel 内完成 q/k L2 normalize，激活
gate 并做 chunk 内前缀和，然后构造局部三角矩阵。`INV` 不是通用矩阵求逆，
而是利用严格下三角矩阵在 16 阶时 `L^16=0`，通过 `L²/L⁴/L⁸` 的 Neumann
展开得到有限逆。这是讨论 `CHUNK=16` 时的核心源码落点。

K2 的 192 threads 分成 4 个 MMA warp、1 个 TMA load warp 和 1 个 TMA
store warp，输入三阶段、输出两阶段流水。每个 chunk 的计算顺序可概括为：

1. 同时计算 `k_decayed @ state` 和 `q_decayed @ state`。
2. 计算 `(v - k_decayed @ state) * sigmoid(beta)`。
3. 用 `INV` 解得本 chunk 更新量 `U`。
4. 输出为旧 state 贡献加 `Mqk @ U`。
5. 写回本 chunk 输出。
6. 更新 `state = state * g_total + k_restored^T @ U`，再处理下一 chunk。

这里的乘法 atom 明确是 `SM80_16x8x16_F32BF16BF16F32_TN`。TMA 是 SM90+
的数据搬运机制，但搬运用了 TMA 并不意味着矩阵乘已经换成 WGMMA/TCGEN05；
本次 SASS 也证实实际执行的是 `HMMA.16816`。

## 4. `tests/`：正确性测试怎么走

### 4.1 各文件职责

| 文件 | 职责 |
|---|---|
| `tests/test.sh` | 安装本包及 FLA/绘图库，然后直接运行 `test_fwd.py` |
| `tests/test_fwd.py` | 官方常规 smoke/数值测试；脚本末尾按顺序调用四个函数 |
| `tests/torch_ref.py` | 按 `CHUNK=16`、近似激活、bf16 舍入顺序模拟 CUDA kernel，以便逐元素对拍 |
| `tests/test_fwd_full.py` | pytest 参数化的广覆盖测试，含 fixed、varlen、B>1、state 组合和百万 token |
| `tests/run_test_full.sh` | 用 pytest-xdist 的 16 个 worker 跑 full suite |
| `tests/conftest.py` | full suite 时把 xdist worker 轮转绑定到可见 GPU |

`torch_ref.py` 不是数学意义上最高精度的 gold。它刻意复刻 kernel 的
`tanh.approx` sigmoid、FTZ `exp2`、bf16 转换和 FMA 顺序，因此能要求
`torch.equal`。脚本首次运行还会即时编译一个很小的 CUDA 扩展来匹配 sigmoid，
这就是测试阶段需要 `ninja` 和 Python 开发头文件的原因。

### 4.2 本次实际运行的四步

本次执行的是 `python tests/test_fwd.py`，其 `__main__` 顺序如下：

1. `test_fwd()`：`B=1,T=8192,H=96,D=128`，bf16 输入和 state；FlashKDA
   对 `torch_ref`，要求输出和 final state 逐元素完全相等。
2. `test_fwd_varlen()`：六段不等长序列
   `[1300,547,2048,963,271,3063]`，`H=96,D=128`；验证 `cu_seqlens`、尾块
   mask 和每序列 state，仍要求逐元素完全相等。
3. `test_fwd_vs_fla()`：fixed `T=8192,H=1,D=128`，遍历 6 种 gate 分布和
   4 种 bias 分布。用 FLA `fused_recurrent_kda` 的 fp64 结果作高精度 gold，
   同时比较 FLA bf16 `chunk_kda` 和 FlashKDA；输出阈值为 0.005。
4. `test_fwd_varlen_vs_fla()`：同样的 10 种 gate/bias case，换成上述六段
   varlen；FlashKDA 输出阈值为 0.006。

后两步使用 `H=1`，是为了控制 fp64 recurrent gold 的成本，并不代表只支持
单头。它们的 final-state 检查设置了 `warning=True`：超阈值会打印警告但不会
让脚本失败。本次最坏 final-state RMSE ratio 约 `0.00963`，所以“脚本退出码
为 0”不能写成“所有 state 精度均低于 0.6%”。这正是讨论点 5 要补实验的地方。

### 4.3 本次没有跑什么

本次没有运行 `run_test_full.sh`。因此还不能把第一阶段结果外推为以下组合都
已经实测通过：

- state 输入/输出分别有无的 4 种组合，以及 bf16/fp32 两种 state dtype；
- `H={1,4,32,96}`、非 16 整数倍长度和多 batch fixed 输入；
- 更多变长组合；
- `T=131072` 和 `T=1048576` 的超长 fixed/varlen case。

`test_fwd_full.py` 总计约 580 个参数实例，且 PyTorch 逐 chunk 参考在百万 token
下很重。进入第二阶段前可以先跑不含 `long` 的参数集，再把超长测试作为独立
Slurm 作业，避免把覆盖面验证与 microbench 混在一起。

## 5. `benchmarks/`：性能测试怎么走

| 文件 | 职责 |
|---|---|
| `benchmarks/bench_fwd.py` | 构造三种序列形状，测 3 种 Flash state 模式、FLA chunk KDA 和 GDN |
| `benchmarks/generate_benchmark_md.py` | 分别跑 H=96/H=64，解析 stdout，生成官方格式表格 |
| `benchmarks/bench.sh` | 安装依赖并运行默认 benchmark 的便捷脚本 |
| `benchmarks/ncu.sh` | 用 NCU full set 捕获 fixed/varlen 的 K1/K2；会先删除同名报告 |

`bench_fwd.py` 的每个实现至少预热 1 次，然后每个 repeat 创建 CUDA event，
记录每次调用的 GPU elapsed time，汇总所有样本的 mean/min/max。正式参数是
`warmup=30,iters=200,repeats=5`，即每个实现报告 1000 个计时样本的统计量。

每个 H 都测三种总 token 数为 8192 的形状：

- fixed `[8192]`；
- irregular varlen `[1300,547,2048,963,271,3063]`；
- uniform varlen `[1024]×8`。

每个形状又按固定顺序测：Flash bf16 state、Flash 无 state、Flash fp32 state、
FLA `chunk_kda`、FLA `chunk_gated_delta_rule`。生成器报告的 speedup 使用 Flash
**fp32 state** 行作分母，而复现报告的辅助表还给出了 bf16 state 口径；讨论时
必须先说清分母。固定测试顺序可能混入升频/热状态偏差，若要比较 state dtype
的几个百分点差异，需要随机顺序 A/B，而不能只引用现有表。

性能 benchmark 只证明端到端延迟和相对速度，不证明数值正确，也不单独说明
瓶颈原因。瓶颈需要 NCU；指令族需要 runtime SASS 或 `cuobjdump`。

## 6. 本次 NCU 与 SASS 流程

本次没有照搬 `ncu.sh --set full` 捕获大量重复调用，而是保留它的 kernel
过滤思路，针对 fixed `T=8192,H=96,D=128` 的一次 bf16-state 调用：

1. 跳过前面的非目标 launch，只捕获 `prepare` 和 `recurrence` 各一次。
2. 收集 Speed of Light、compute、memory、launch、occupancy、instruction、
   scheduler 等七组 section。
3. 导出 `.ncu-rep`，再提取两 kernel 的 duration、吞吐、grid、寄存器、shared
   memory、occupancy、eligible warp 等关键项。
4. 在 NCU runtime source/SASS 页面确认实际命中的指令；再用 `cuobjdump`
   对整个 `sm_103a` 扩展做静态指令计数作为交叉验证。

这里有两个口径限制：NCU 对 kernel 做了 14 次 replay，且 `--clock-control none`
时采集频率约 1.08 GHz，低于正常 benchmark 的约 2.032 GHz，所以 NCU duration
只用于 K1/K2 阶段占比，不能替换正式延迟。静态 SASS 计数会包含扩展中所有
模板实例，证明“二进制里有什么”；runtime source/SASS 才证明“这次调用执行了
什么”。两类证据结合后，才能严谨地说主路径是 SM80 `HMMA.16816`。

## 7. `fla_kda_ref/` 文件地图

| 文件 | 作用 | 与本题的关系 |
|---|---|---|
| `naive.py` | 纯 PyTorch 逐 token/朴素 chunk 参考 | 挑战阶段的算法语义基准，易读但慢 |
| `fused_recurrent.py` | Triton 顺序递推实现 | 高精度/语义对拍路径的实现参照 |
| `chunk.py` | FLA `chunk_kda` 公共 API 与 autograd 编排 | 性能对照的入口 |
| `chunk_fwd.py` | chunk 版 forward 的跨 chunk state 与输出编排 | 对照 FlashKDA K2 的职责拆分 |
| `chunk_intra.py` | chunk 内 q-k、三角求解等 Triton kernels | 对照 FlashKDA K1 与局部计算 |
| `chunk_intra_token_parallel.py` | token-parallel 的 chunk 内计算方案 | 讨论并行度重构时参考 |
| `chunk_bwd.py` | backward 计算 | 当前 FlashKDA 只做 inference forward，第一阶段不进入此路径 |
| `gate.py` | gate 激活、chunk cumsum 及梯度 | 讨论数值范围、lower bound 和极端 gate |
| `wy_fast.py` | WY 形式及重计算 helper | 理解 FLA chunk 算法和中间量 |
| `backends/flash_kda.py` | FLA 到 FlashKDA 的 inference adapter/verifier | 查 dispatch 条件、布局和“不支持什么” |

适配层尤其适合排查“为什么没有 dispatch 到 FlashKDA”：它要求 inference
mode、bf16、K/V dimension 128、H=HV、kernel 内 q/k normalize、gate 和 beta
sigmoid 等开关，并排除 context parallel 和 intermediate state 等路径。

## 8. 六个讨论点应该从哪里下手

| 讨论点 | 第一源码入口 | 已有证据 | 下一实验入口 |
|---|---|---|---|
| 1. CHUNK=16 | `fwd_launch.cu`、K1 的 `INV`、`utils.cuh` MMA helper | 当前实现固定 16；Neumann 与 MMA 形状对应 | gate 动态范围推算；CHUNK 32/64 数值模拟和局部 microbench |
| 2. tcgen05 tile | `utils.cuh`、K1/K2 MMA atom | runtime 与静态 SASS 都是 HMMA，无 TCGEN05 | 独立 16×128/16×16/128×128 skinny GEMM microbench，再评估嵌回成本 |
| 3. 递推并行度 | `fwd_kernel2.cuh`、`grid_k2(N,H)` | H96 只有 96 CTA，0.32 waves/SM，67.22% no-eligible | 先扫每卡 `H={12,24,48,96}`；再比较 multi-head CTA/persistent/2-CTA 草案 |
| 4. compute 或 memory bound | K1/K2 分开看 | K1 较均衡；K2 的 SM/DRAM 都低，先受并行度和占用限制 | 增加 roofline、L1/L2、stall breakdown，并与 assignment 4.5 瘦 GEMM 对照 |
| 5. bf16 state 精度 | `torch_ref.py`、`test_fwd.py`、K2 state 转换 | 常规测试有约 0.96% final-state warning | 多段 hand-off、长度/gate 扫描，比较 bf16 state、fp32 state、fp64 recurrent gold |
| 6. 是否做 sm100a v2 | 以上全部 | Flash 延迟复现、主路径仍 HMMA；K2 先被并行度卡住 | 把纯换指令上限与重构收益、维护成本、跨卡可移植性放在同一决策表 |

建议讨论顺序是 **4 → 3 → 1 → 2 → 5 → 6**：先用现有 profile 确认真正限制，
再研究并行度和 CHUNK，最后才决定 tcgen05 专版是否值得做。若先从“新指令峰值
更高”出发，容易优化一个没有吃满的执行单元。

## 9. 定位问题时的最短路径

- 调用直接报 shape/dtype/state 错：先看 `flash_kda.cpp`。
- fixed 正确、varlen 错：先看 K1 tile prefix/尾块，再看 K2 的 bos/eos、tail
  store 和每序列 state offset。
- 与 `torch_ref` 不完全相等：按 gate/exp2、L2 normalize、bf16 cast、三角
  mask、state 转置顺序排查，不能先假设是 MMA 本身。
- 与 fp64 FLA 的误差随 token 累积：重点看 bf16 state 的 chunk-to-chunk
  hand-off，而不是只看单 chunk 输出。
- benchmark 慢但正确：先确认实际 dispatch、GPU 时钟、autotune cache、测试
  口径，再看 K1/K2 profile。
- NCU 看见 TMA：不要据此推断用了新 Tensor Core 指令；继续查 runtime SASS。
- 改 CHUNK：会同时改变 gate 数值范围、Neumann 阶数、workspace、shared memory、
  MMA tile 匹配、K1 grid 和 K2 循环次数，不能只改一个常量就下结论。
