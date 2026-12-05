# FlashKDA 在 B300 上的复现与调试报告

日期：2026-09-09
范围：C1 第一层“复现/测量”，不包含第二层六个讨论点的完整 microbench，也不包含第三层 SM100 改造。
结论：**第一层验收通过，可以进入分析阶段。**

目录职责、K1/K2 数据流、测试执行顺序及覆盖边界另见
[`CODE_AND_TEST_GUIDE.md`](CODE_AND_TEST_GUIDE.md)。

## 1. 结论摘要

1. 在 NVIDIA B300 SXM6 AC（SM103a）上，从作业指定的 FlashKDA
   `1ce47ea` 与 CUTLASS `5c149f5` 成功构建并加载 CUDA 扩展。
2. 官方 `tests/test_fwd.py` 全部通过：定长与变长主形状对 Torch 参考实现
   逐元素完全一致；定长、变长各 10 组 gate/bias 分布均通过 FLA 容差检查。
3. 官方交付文件已按要求的命令与参数重新生成：
   `python benchmarks/generate_benchmark_md.py -o BENCHMARK_GB200.md
   --device-label "Blackwell / GB200"`。生成器原始产物归档在
   [`results/b300_20260909/BENCHMARK_GB200.md`](results/b300_20260909/BENCHMARK_GB200.md)，
   题目目录另放了内容完全相同的交付副本
   [`BENCHMARK_GB200.md`](BENCHMARK_GB200.md)
   含要求的 Command / Benchmark settings / 两份 FLA 配置行与全部六行数据。
   对 FLA `chunk_kda` 的加速为 **1.95–3.58 倍**；K3 主形状
   `T=8192,H=96,D=128` 的 fixed 加速为 **2.58 倍**（均为 fp32-state 口径，
   见 3.3 的口径说明）。
4. NCU 捕获的 `prepare`、`recurrence` 实际路径均执行
   `HMMA.16816`。运行路径中未发现 HGMMA/WGMMA 或 TCGEN05，确认该
   SM103a 构建仍使用 SM80 世代 MMA。
5. 初步瓶颈不是一句“compute-bound”或“memory-bound”能概括：
   `prepare` 算力和内存层级较均衡且接近满占用；占主要时间的
   `recurrence` 只有 96 个 CTA，约 99 KiB shared memory/CTA，理论占用
   18.75%、实测占用 9.37%，首先受递推并行度和占用限制。

## 2. 环境是怎么准备的

### 2.1 硬件与软件基线

| 项目 | 值 |
|---|---|
| GPU | NVIDIA B300 SXM6 AC，compute capability 10.3 |
| 计算节点 / 分区 | `dev-slurm` / `gpu` |
| GPU 驱动 | 580.126.09 |
| CUDA / NCU | CUDA 13.0 / Nsight Compute 2025.3.1 |
| Python | 3.12.3；扩展构建头文件来自用户态 CPython 3.12.13 |
| PyTorch / CUDA runtime | 2.14.0+cu130 / 13.0 |
| Triton | 3.8.0 |
| flash-linear-attention / fla-core | 0.5.2 / 0.5.2 |
| FlashKDA / CUTLASS | `1ce47ea` / `5c149f5` |
| 编译目标 | `sm_103a` |

完整版本记录见
[`results/b300_20260909/environment.txt`](results/b300_20260909/environment.txt)。

### 2.2 从可操作远端终端复现

下面按操作者实际看到的三个位置描述：本机终端、远端登录节点、B300 计算
节点。提示符只是位置标记，不需要输入。远端工作目录使用独立的
`$HOME/flashkda-repro-1ce47ea`，不会覆盖作业仓库或其中未提交的修改。

#### 第一步：从本机进入登录节点

```bash
# [本机终端]
ssh b300-vscode

# [远端登录节点，预期 hostname 为 b300-login]
hostname
srun -p gpu --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=16 --time=00:30:00 --pty bash -l
```

`b300-vscode` 是本次机器上的 SSH alias；若你的配置中名字不同，替换为实际
Host。登录节点只负责提交作业，不在上面编译 CUDA 或跑 benchmark。

#### 第二步：在分配到的 B300 计算节点上取源码

以下命令均在 `srun` 返回的计算节点 shell 中执行。先确认位置和 GPU；本次
预期 `hostname=dev-slurm`，GPU 为 `NVIDIA B300 SXM6 AC`。

```bash
# [B300 计算节点]
hostname
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.sm,clocks.mem \
  --format=csv
set -o pipefail

REPRO_DIR="$HOME/flashkda-repro-1ce47ea"
git clone --filter=blob:none https://github.com/MoonshotAI/FlashKDA.git \
  "$REPRO_DIR"
cd "$REPRO_DIR"
git checkout --detach 1ce47ea3bb22c84eb9cc665028399cf35e8ffb0b
git submodule update --init --recursive

git rev-parse HEAD
git -C cutlass rev-parse HEAD
```

最后两行应分别打印 FlashKDA
`1ce47ea3bb22c84eb9cc665028399cf35e8ffb0b` 和 CUTLASS
`5c149f52a436782210263fb2f19b354443a61c6a`。作业目录内的 `FlashKDA/` 是
不含 CUTLASS 实体的阅读快照，所以不能代替这里的递归 clone。

#### 第三步：准备 Python、依赖和开发头文件

本次复用远端作业仓库已有的 Python 虚拟环境。系统 Python 缺少
`Python.h`，所以额外安装用户态 CPython 3.12，只把它的头文件用于扩展编译；
实际运行解释器仍是作业 `.venv/bin/python`。

```bash
# [B300 计算节点；当前目录仍为 $REPRO_DIR]
PYTHON="$HOME/wmhpc-training-camp-x-lcpu-ai-infra-seminars/assignment02/.venv/bin/python"

uv pip install --python "$PYTHON" \
  "flash-linear-attention==0.5.2" "fla-core==0.5.2" matplotlib ninja
uv python install 3.12

MANAGED_PYTHON="$(uv python find --managed-python 3.12)"
PYTHON_HEADERS="$(dirname "$MANAGED_PYTHON")/../include/python3.12"
test -f "$PYTHON_HEADERS/Python.h"
```

如果远端没有现成的 `assignment02/.venv`，需要先按该仓库的环境说明创建它；
不要把 `PYTHON` 静默改成登录节点的系统 Python，否则版本和头文件口径会改变。

#### 第四步：构建 `sm_103a` 扩展

```bash
# [B300 计算节点]
export FLASH_KDA_CUDA_ARCHS=103a
export NVCC_THREADS=8
export MAX_JOBS=2
export CPATH="$PYTHON_HEADERS${CPATH:+:$CPATH}"

uv pip install --no-build-isolation --python "$PYTHON" -e .

"$PYTHON" -c 'import flash_kda, torch; print(flash_kda.__file__); print(torch.__version__, torch.version.cuda)'
```

其中 `FLASH_KDA_CUDA_ARCHS=103a` 明确生成 B300 目标；`NVCC_THREADS=8` 和
`MAX_JOBS=2` 控制构建并行度；`CPATH` 解决 `Python.h` 缺失。成功标志是
`import flash_kda` 无异常，并打印 PyTorch `2.14.0+cu130`、CUDA `13.0`。

#### 第五步：设置运行环境并跑正确性测试

```bash
# [B300 计算节点]
export PATH="$(dirname "$PYTHON"):$PATH"
export TORCH_EXTENSIONS_DIR="$REPRO_DIR/torch_extensions"
export MPLBACKEND=Agg
mkdir -p "$TORCH_EXTENSIONS_DIR" results

"$PYTHON" tests/test_fwd.py 2>&1 | tee results/correctness.txt
```

`PATH` 必须包含虚拟环境的 `ninja`；`TORCH_EXTENSIONS_DIR` 隔离
`torch_ref.py` 即时编译的小扩展；`MPLBACKEND=Agg` 让无显示的计算节点也能
生成误差图。成功标志是进程退出码 0、fixed/varlen 对 Torch reference 均
打印 exact match，两个 FLA sweep 均打印 `Assert results: Success`。

#### 第六步：只用官方生成器产生正式性能结果

```bash
# [B300 计算节点；环境变量沿用上一步]
"$PYTHON" benchmarks/generate_benchmark_md.py \
  -o BENCHMARK_GB200.md \
  --device-label "Blackwell / GB200" \
  2>&1 | tee results/generate_benchmark.log

sed -n '1,200p' BENCHMARK_GB200.md
```

生成器内部自动运行 H=96 和 H=64 两轮 `bench_fwd.py`；每轮包含 fixed、两组
varlen，参数为 `warmup=30`、`iters=200`、`repeats=5`，不需要再手动执行两
遍 benchmark。`--device-label` 的值含空格，在 shell 中必须加引号；生成文件
记录命令时会显示为不带 shell 引号的等价形式。正式性能交付物就是生成后的
`BENCHMARK_GB200.md`，不需要人工抄表或改日期。

若 SSH 链路不稳定，应把第五、六步原样放进 `sbatch` 作业；本次首次交互
benchmark 曾因 SSH 跳板断开而中止，之后的正式长跑均改为 Slurm batch 作业。

### 2.3 踩坑与根因

| 现象 | 根因 | 修复 |
|---|---|---|
| `fatal error: Python.h: No such file or directory` | 集群 `/usr/bin/python3.12` 没装开发头文件 | 用 `uv python install 3.12` 装用户态 CPython 3.12.13，将其 include 目录加入 `CPATH` |
| 测试时报 "Ninja is required" | Slurm 非交互任务不激活虚拟环境，`ninja` 不在 PATH | 显式把 `$VENV/bin` 加进 `PATH`，并设置独立 `TORCH_EXTENSIONS_DIR` |
| 第一次 H=96/H=64 串行 benchmark 期间 SSH 跳板断开 | 交互 shell 依赖 SSH 会话存活 | 长跑统一改 `sbatch` 作业，计算和日志不再依赖 SSH |
| `sbatch` 的 `#SBATCH --output=$HOME/...` 未展开 `$HOME`，生成字面量 `$HOME/` 目录 | Slurm 不对 `--output` 做变量展开 | 在脚本正文里写绝对路径，或在 `#SBATCH` 里写死完整路径 |
| 清空 `~/.triton` 缓存后 `chunk_kda` 直接崩溃，fla 警告 "Triton is not supported on current platform, roll back to CPU" | Triton 的 autotuner（`do_bench`）需要现场用 gcc 编译其 `cuda_utils`（`driver.c`），该编译依赖 `Python.h`；非构建环境下没导 `CPATH` 就失败。缓存里有已调优 config 时不走这条路径，所以平时不暴露 | 运行 benchmark 的环境同样导出 `CPATH`（2.2 第 4 步的取值），且不要随意清空 `~/.triton` |

## 3. 测了什么

### 3.1 测试清单

| 项目 | 命令 | 内容 | 产出 | 结论 |
|---|---|---|---|---|
| 正确性对拍 | `python tests/test_fwd.py` | fixed/varlen 对 Torch 参考逐元素对拍；20 组 gate/bias sweep | `correctness.txt` | 退出码 0，逐元素相等 |
| Benchmark H=96 | `bench_fwd.py --H 96 --D 128 --warmup 30 --iters 200 --repeats 5 --mode all` | fixed + 2 组 varlen × 5 种实现 | `bench_h96.txt` | 见 3.3 |
| Benchmark H=64 | 同上，`--H 64` | 同上 | `bench_h64.txt` | 见 3.3 |
| 官方交付文件 | `generate_benchmark_md.py -o BENCHMARK_GB200.md --device-label "Blackwell / GB200"` | 内部自动跑 H=96、H=64 两轮并解析输出成表 | `BENCHMARK_GB200.md`、`gen_bench_md.log` | 格式符合要求，见 3.3 |
| NCU 剖面 | `ncu` 7 个 section，filter 只采 `prepare`/`recurrence` | fixed H=96 一次 bf16-state 调用 | `ncu_run.txt`、`ncu_summary.txt`、`.ncu-rep` | 见第 4 节 |
| SASS 验证 | `cuobjdump --dump-sass` | 整个 `sm_103a` 扩展静态统计 | `sass_summary.txt` | 见第 5 节 |

### 3.2 正确性与数值结果

本次执行的官方常规测试脚本 `tests/test_fwd.py` 退出码为 0。这里的“常规
测试”不等于 `tests/test_fwd_full.py` 参数化全量测试；后者本次未运行，覆盖
边界见 `CODE_AND_TEST_GUIDE.md` 第 4.3 节。

- `T=8192,H=96,D=128` fixed：kernel 与 Torch 参考的输出和最终状态
  逐元素相等，输出 `avg/max atol=0`、`avg/max rtol=0`。
- 变长 `[1300,547,2048,963,271,3063]`：同样逐元素相等。
- 对 fp64 FLA recurrent 参考的 20 组 gate/bias sweep 全部通过：
  FlashKDA 最坏输出 RMSE ratio 为 `5.149881e-3`，最坏最终状态 ratio 为
  `9.627507e-3`。
- 最终状态有少数约 0.6%–0.96% 的 warning；官方测试对此显式使用
  `warning=True`，不是失败。它仍说明第二阶段应单独做长序列、极端 gate
  和连续多段 state hand-off 的 bf16/fp32 精度实验，不能只引用“测试通过”。

原始输出见
[`results/b300_20260909/correctness.txt`](results/b300_20260909/correctness.txt)。

### 3.3 官方交付文件：`BENCHMARK_GB200.md` 重生成

本报告的**正式性能结果只认生成器直接写出的归档**
[`results/b300_20260909/BENCHMARK_GB200.md`](results/b300_20260909/BENCHMARK_GB200.md)；
题目目录的 [`BENCHMARK_GB200.md`](BENCHMARK_GB200.md) 是其内容完全相同的
交付副本。按要求的命令在 B300 上重新执行了官方生成器，未人工转录或修改
表格；产物全文如下
（`Generated: 2026-09-09`，表格为 mean latency，单位 ms；生成器记录的
命令行为 `--device-label Blackwell / GB200`，实际 shell 执行时该参数必须
加引号）：

````markdown
# KDA forward benchmark (Blackwell / GB200)

- Generated: 2026-09-09

- Command: `python benchmarks/generate_benchmark_md.py -o BENCHMARK_GB200.md --device-label Blackwell / GB200`

- Benchmark settings: `warmup=30`, `iters=200`, `repeats=5`

- `fla_chunk_kda` configuration: `use_gate_in_kernel=True`, `use_qk_l2norm_in_kernel=True`, `use_beta_sigmoid_in_kernel=True`, `lower_bound=-5`, `transpose_state_layout=True`
- `fla_chunk_gated_delta_rule` configuration: scalar per-head gate `g` of shape `(1, T, H)`, `use_qk_l2norm_in_kernel=True`, `transpose_state_layout=True`

### `T=8192`, `H=96`, `D=128`

| Case | `flash_kda` mean (ms) | `fla_chunk_kda` mean (ms) | Speedup vs `chunk_kda` | `fla_chunk_gdn` mean (ms) | Speedup vs `gdn` |
|------|----------------------:|----------------------:|--------:|----------------------:|--------:|
| Fixed | 0.9994 | 2.5772 | 2.58× | 1.2945 | 1.30× |
| Varlen, `seq_lens`=[1300, 547, 2048, 963, 271, 3063] | 0.8707 | 2.6218 | 3.01× | 1.3543 | 1.56× |
| Varlen, `seq_lens`=`1024 x 8` | 0.7191 | 2.5748 | 3.58× | 1.3193 | 1.83× |

### `T=8192`, `H=64`, `D=128`

| Case | `flash_kda` mean (ms) | `fla_chunk_kda` mean (ms) | Speedup vs `chunk_kda` | `fla_chunk_gdn` mean (ms) | Speedup vs `gdn` |
|------|----------------------:|----------------------:|--------:|----------------------:|--------:|
| Fixed | 0.9105 | 1.7749 | 1.95× | 0.8765 | 0.96× |
| Varlen, `seq_lens`=[1300, 547, 2048, 963, 271, 3063] | 0.6594 | 1.8461 | 2.80× | 0.9495 | 1.44× |
| Varlen, `seq_lens`=`1024 x 8` | 0.4864 | 1.7238 | 3.54× | 0.8546 | 1.76× |
````

**口径说明**：生成器的 Speedup 列以 `flash_kda (fp32 state)` 的 mean 为
分母（`generate_benchmark_md.py` 解析 stdout 时取 fp32 state 行），而 3.4
的手测表以 bf16-state 为分母，所以两处加速数字不同（例如 K3 主形状
fixed：本表 2.58×，手测表 2.50×）。对外的“对 FLA 加速”以本表为准。

**与官方 GB200 表的关系**：六个 case 的 FlashKDA 绝对延迟相对官方
GB200 表相差 `-1.54%` 到 `+1.80%`，说明核心 kernel 性能已成功复现。
当前环境的 FLA `chunk_kda` 比官方表慢 `10.75%` 到 `16.52%`，因此本次
相对加速普遍高于官方的 1.70–3.27 倍。另一个旁证是 `chunk_gated_delta_rule`
与官方表只差 `-1.58%` 到 `+4.88%`：同环境的另一个 Triton 对照并没有
系统性变慢，进一步说明相对加速的抬高主要来自当前环境的
`chunk_kda` 实现/版本组合，不应归因于 FlashKDA 算法本身变快。
chunk_kda 的复现性与异常排查详见 6 节。

bf16/no-state/fp32-state 三种模式的差别约在数个百分点内（见 3.4），而且
官方脚本按固定顺序测试，可能混有升频和顺序偏差；在第二阶段做 state
性能结论前，应随机化顺序并独立复跑。

原始日志：

- [`results/b300_20260909/bench_h96.txt`](results/b300_20260909/bench_h96.txt)
- [`results/b300_20260909/bench_h64.txt`](results/b300_20260909/bench_h64.txt)
- 生成器作业日志：[`results/b300_20260909/gen_bench_md.log`](results/b300_20260909/gen_bench_md.log)

### 3.4 调试辅助数据（不属于正式 `BENCHMARK_GB200.md`）

手测的 bf16-state / no-state / fp32-state 三种模式均值，单位 ms；“对 FLA
加速”= 对照 mean / FlashKDA **bf16-state** mean（与 3.3 官方文件口径不同）。

`T=8192,H=96,D=128`：

| Case | Flash bf16 state | Flash no state | Flash fp32 state | FLA `chunk_kda` | 对 FLA 加速 | FLA GDN | 对 GDN 加速 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 1.0320 | 1.0285 | 1.0009 | 2.5795 | **2.50×** | 1.2935 | 1.25× |
| Varlen `[1300,547,2048,963,271,3063]` | 0.8592 | 0.8568 | 0.8717 | 2.6190 | **3.05×** | 1.3537 | 1.58× |
| Varlen `1024×8` | 0.6993 | 0.6976 | 0.7174 | 2.5771 | **3.69×** | 1.3224 | 1.89× |

`T=8192,H=64,D=128`：

| Case | Flash bf16 state | Flash no state | Flash fp32 state | FLA `chunk_kda` | 对 FLA 加速 | FLA GDN | 对 GDN 加速 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 0.9420 | 0.9395 | 0.9108 | 1.7776 | **1.89×** | 0.8760 | 0.93× |
| Varlen `[1300,547,2048,963,271,3063]` | 0.6539 | 0.6527 | 0.6602 | 1.8476 | **2.83×** | 0.9495 | 1.45× |
| Varlen `1024×8` | 0.4779 | 0.4792 | 0.4932 | 1.7263 | **3.61×** | 0.8562 | 1.79× |

## 4. NCU：主路径与瓶颈

采集对象为 fixed `T=8192,H=96,D=128` 的一次 bf16-state 调用，仅捕获
`prepare` 和 `recurrence`。NCU 每个 kernel 重放 14 次，且按官方模板使用
`--clock-control none`；采集时 SM 频率约 1.08 GHz，低于 benchmark 观测到
的 2.032 GHz。因此下面的 duration 只用于阶段占比，不能替代第 3 节延迟。

| 指标 | `prepare` | `recurrence` |
|---|---:|---:|
| NCU duration | 0.457 ms | 1.293 ms |
| 两 kernel 时间占比 | 26.11% | **73.89%** |
| SM throughput | 73.67% | 20.92% |
| compute-memory throughput | 71.49% | 38.23% |
| DRAM throughput | 35.20% | 10.81% |
| HMMA tensor pipe active | 5.91% | 19.65% |
| grid / block | 49,152 / 256 | **96 / 192** |
| registers/thread | 32 | 73 |
| shared memory/CTA | 22,272 B | **99,456 B** |
| waves/SM | 41.51 | **0.32** |
| theoretical / achieved occupancy | 100% / 97.04% | **18.75% / 9.37%** |
| eligible warps/scheduler | 2.61 | **0.35** |
| no-eligible issue slots | 25.46% | **67.22%** |

判断：

- `prepare` 有 49,152 个 CTA，供给充分；SM 与 memory hierarchy 利用率都在
  约 70%，NCU 也将其判为 compute/memory balanced。
- `recurrence` 按 head 启动 96 个 CTA，而该 B300 有 148 个 SM；跨 chunk 的
  状态依赖使每个 CTA 内串行推进。再叠加约 99 KiB shared memory/CTA，实际
  可用 warp 很少，67.22% 的活跃周期没有 eligible warp。其 SM、DRAM 都远未
  到峰值，因此首要问题是**并行度与延迟隐藏**，不是 HBM 饱和。
- 这也预示 TP8 每卡仅 12 个 head 时 underfill 会更严重。下一阶段应先测
  `H={12,24,48,96}`，再判断仅替换 MMA 指令是否值得。

精简指标见
[`results/b300_20260909/ncu_summary.txt`](results/b300_20260909/ncu_summary.txt)，
采集日志见
[`results/b300_20260909/ncu_run.txt`](results/b300_20260909/ncu_run.txt)。
二进制报告保留在远端
`$HOME/flashkda-repro-1ce47ea/results/ncu_fixed_h96.ncu-rep`。

## 5. SASS 验证

NCU 的 runtime source/SASS 页面直接显示：

```text
_flash_kda_fwd_prepare:
  HMMA.16816.F32.BF16 ...
  HMMA.16816.F16 ...

_flash_kda_fwd_recurrence:
  HMMA.16816.F32.BF16 ...
```

对整个 `sm_103a` 扩展做 `cuobjdump --dump-sass`，静态统计为：

| 指令族 | 静态条数 |
|---|---:|
| `HMMA.16816.F32.BF16` | 1520 |
| `HMMA.16816.F16` | 24 |
| HGMMA/WGMMA | 0 |
| TCGEN05 | 0 |

源码也与二进制证据一致：`csrc/smxx/utils.cuh` 引入
`cute/arch/mma_sm80.hpp` 并实例化 SM80 16×8×16 atom；
`csrc/smxx/fwd_kernel2.cuh` 的 recurrence 主计算路径使用同一 atom。
详见
[`results/b300_20260909/sass_summary.txt`](results/b300_20260909/sass_summary.txt)。

## 6. chunk_kda 性能复现与测量环境异常排查

### 6.1 chunk_kda 性能的复现结论

相同命令、相同形状、健康时钟（2032 MHz）下的三次独立测量：

| 测量 | chunk_kda H=96 fixed | H=96 varlen1 | H=96 varlen2 |
|---|---:|---:|---:|
| 手测 `bench_h96.txt` | 2.5795 | 2.6190 | 2.5771 |
| 官方生成器重跑 | 2.5772 | 2.6218 | 2.5748 |
| 实验基线 [`autotune_runA.txt`](results/b300_20260909/autotune_runA.txt) | 2.5790 | 2.6195 | 2.5772 |

三次测量的散差小于 0.1%。结论：chunk_kda 在本环境（fla 0.5.2 +
Triton 3.8 + B300）的性能就是 H=96 fixed 约 2.58 ms，**可复现性没有问题**；
比官方 GB200 表慢 10.75–16.52% 是稳定的环境固有差异，不是测量噪声。
旁证：同为 Triton kernel 的 GDN 与官方表只差 -1.58%～+4.88%，FlashKDA
差 -1.54%～+1.80%，说明差异高度集中在 chunk_kda 这一个 kernel 的代码/
配置演变上（官方表时期的 fla 与当前 0.5.2 之间），而不是整个 Triton 栈或
硬件的问题。此判断有待 fla 版本对照实验最终钉死（见 8 节入口）。

### 6.2 排查中排除的假设

- 测量参数与命令：符合要求，见 3.3。
- GPU 时钟与健康：全部正式数据在 2032 MHz 下测得（基线复跑
  `autotune_runA` 的时钟采样为 2032 MHz，与官方生成器数值一致）。
- autotune 缓存：热缓存下多次复跑一致；"清缓存重新调优"的对照实验因
  6.3 的 GPU 故障未能在健康时钟下完成，暂不能下"调优 config 无影响"的
  结论（带健康检查的实验脚本已就绪，GPU 恢复后可一键重跑）。

### 6.3 测量环境异常：GPU 0 的 DVFS 卡死

约 19:00 CST 起（所有正式测量完成之后），dev-slurm 的 GPU 0 进入异常
状态：满载（100% 占用、1000 W+ 功耗、温度仅 54°C）时 SM 时钟仍钉在
1095 MHz（空闲时钟）不升频；`nvidia-smi` 显示目标时钟 2032 MHz、无
throttle 事件、无时钟锁，判断为 DVFS 卡死。此间所有 kernel 慢约
50–70%（flash_kda 1.03→1.76 ms，chunk_kda 2.58→3.93 ms），该时段产生
的任何 benchmark 数据均无效。满载采样证据见
[`bench_sampled_samples.txt`](results/b300_20260909/bench_sampled_samples.txt)，
时钟/锁诊断见 [`gpu_diag3.log`](results/b300_20260909/gpu_diag3.log)，
自动中止的健康检查见 [`ab_guarded.log`](results/b300_20260909/ab_guarded.log)。
该故障需集群管理员驱动重载或重启节点处理，已建议上报。

教训与对策：共享节点上跑 benchmark 前后要采样时钟做健康检查（满载下
SM 时钟应接近 2032 MHz）。本次给后续所有实验脚本加上了该前置检查：
满载 8 秒、SM 时钟未达 1900 MHz 即自动中止并留痕，见远端
`run_ab_guarded.sbatch`。正式数据均在此类检查通过的健康状态下测得，
不受该事件影响。

## 7. NCU 与 SASS 的附加复现命令

环境构建、正确性测试和正式 benchmark 的完整终端流程以 2.2 节为准，不再
在这里重复。完成 2.2 节后，如需复现本报告的 profiler 和指令证据，继续在
同一个 B300 计算节点、同一个环境中执行：

```bash
ncu --section SpeedOfLight --section ComputeWorkloadAnalysis \
  --section MemoryWorkloadAnalysis --section LaunchStats \
  --section Occupancy --section InstructionStats --section SchedulerStats \
  --kernel-name-base function \
  --kernel-name 'regex:_flash_kda_fwd_(prepare|recurrence)' \
  --launch-skip 2 --launch-count 2 --kill 1 --clock-control none \
  --import-source yes --source-folders . --force-overwrite \
  --export results/ncu_fixed_h96 "$PYTHON" benchmarks/bench_fwd.py \
  --mode fixed --warmup 0 --iters 1 --repeats 1 --H 96 --D 128

cuobjdump --dump-sass --gpu-architecture sm_103a \
  flash_kda_C.cpython-312-x86_64-linux-gnu.so
```

NCU 使用官方 kernel filter，并通过 `--launch-skip 2 --launch-count 2`
排除 warmup、只保留一次 bf16-state 的两条 kernel。采集的 section 为
`SpeedOfLight`、`ComputeWorkloadAnalysis`、`MemoryWorkloadAnalysis`、
`LaunchStats`、`Occupancy`、`InstructionStats`、`SchedulerStats`。

## 8. 第一层验收与下一阶段入口

| 第一层验收项 | 状态 |
|---|---|
| 指定 commit + CUTLASS pin 构建 | 通过 |
| B300 / SM103a 加载运行 | 通过 |
| fixed/varlen Torch 参考对拍 | 通过，逐元素相等 |
| FLA 数值 sweep | 通过，有 state warning 数据待深入 |
| H=96/H=64 官方 benchmark | 通过 |
| 官方格式 `BENCHMARK_GB200.md` 重生成 | 通过，见 3.3 |
| NCU 捕获 prepare/recurrence | 通过 |
| SASS 验证 SM80 MMA | 通过 |
| chunk_kda 性能复现与异常排查 | 完成，见 6（GPU 0 卡死已定位上报，不影响交付数据） |

建议下一阶段按以下优先级推进：

1. 先做 `H={12,24,48,96}` 与不同 T/varlen 的 recurrence underfill 曲线，
   验证多 head/CTA、persistent 或 2-CTA 方案的收益上限。
2. 做 CHUNK=16 对 tcgen05 最小 tile 的纸面映射和独立 microbench；当前证据
   不支持“只换指令就会快”的结论。
3. 做 bf16/fp32 state 的长序列、连续分段 hand-off 和极端 gate 精度矩阵，
   同时随机化性能测量顺序。
4. 再决定走“只换指令”“大 CHUNK + rescale”还是“并行度重构”。基于本次
   NCU，**优先研究并行度重构**是当前最有证据支撑的起点。
5. GPU 0 恢复健康后，重跑 6.2 中的 fla 版本对照与清缓存重调优实验，把
   chunk_kda 慢 10–16% 的原因钉死到具体版本差异上。
