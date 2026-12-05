# 阶段一报告：用 ncu/SASS 确认计算主路径是 SM80 MMA，并给出瓶颈的精确认识

- 依据：`TASK.md` 阶段一——"用 ncu/SASS 确认计算主路径确实是 SM80 MMA"
- 设备：NVIDIA B300 SXM6 AC（SM103a，148 SM），负载期间 SM clock 2032 MHz（满频）
- 目标：官方 commit `1ce47ea`，`FlashKDA/csrc/smxx/` 生产实现（未加任何改动）
- 数据：生产 `.so` 的 SASS 直方图（本报告新采）+ H=96 生产形状的 NCU（本报告新采，job 25429）+ H=12 NCU（`results/b300_20260911_stage2/roofline/`）
- 口径：本报告所有 NCU 数字来自同一作业内采集，内部可比；绝对时长与官方 benchmark 口径不同（profile 脚本的 initial state 为 0，见 `experiments/profile_one.py`）

## 1. SASS 证据：计算主路径确实是 SM80 MMA

对生产扩展 `flash_kda_C.cpython-312-x86_64-linux-gnu.so` 做 `cuobjdump --dump-sass`，按指令频次排序（全 kernel 混合统计）：

| 排名 | 指令 | 条数 | 类别 |
|---:|---|---:|---|
| 1 | UMOV | 3058 | 数据搬运/格式 |
| 2 | PRMT | 1976 | 格式转换 |
| 3 | UIADD3 | 1905 | 整数 |
| 4 | FFMA.FTZ | 1888 | FMA（norm/gate/decay） |
| 5 | STG.E.U16 | 1792 | 尾 tile 写回 |
| **6** | **HMMA.16816.F32.BF16** | **1520** | **SM80 tensor core** |
| 7 | F2FP.BF16.F32.PACK_AB | 1462 | bf16 打包 |
| 8 | SHF.L.U32 / IMAD.U32 | 1154/1101 | 整数 |
| 9 | UTMALDG.3D / UTMASTG.3D | 1086/456 | TMA |
| 10 | LDSM.16.M88.4 / .MT88.4 | 572/336 | 矩阵 smem 装载 |
| — | MOVM.16.MT88 | 256 | MOVMATRIX 寄存器转置 |

**结论 1（事实确认）**：整个生产二进制的 tensor-core 指令**只有** `HMMA.16816.F32.BF16` 一种——0 条 `UTCHMMA`（tcgen05）、0 条 `WGMMA`（SM90）。TASK 阶段一要求确认的"计算主路径是 SM80 MMA"在 SASS 层成立：矩阵乘路径 100% 由 SM80 世代指令执行，B300 上同样如此。

**结论 2（附带发现）**：HMMA 不是唯一的"计算"——环绕它的是一整圈格式与搬运指令（F2FP 1462、PRMT 1976、UMOV 3058、LDSM 908、MOVM 256）。这是后面 ncu 归因的重要伏笔：MMA 的供数/打包成本与 MMA 本身同量级。另有 501 条 `MOV.SPILL`（`R2UR.FILL` 对应），说明当前构建存在少量寄存器 spill。

## 2. NCU 证据：H=96 生产形状的 pipe 级画像

`T=8192, H=96`（官方 benchmark 形状），`ncu --clock-control none`，20 passes，K1/K2 分 kernel 采集：

### 2.1 K2（recurrence，占两 kernel 时间 73.3%）

| 指标 | 值 |
|---|---|
| Duration / SM Frequency | 749.8 µs / 1.91 GHz |
| Compute (SM) Throughput | **20.52%** |
| DRAM Throughput | 18.65% |
| Achieved Occupancy | 9.36% |
| Waves Per SM | 0.32 |
| Eligible Warps Per Scheduler | **0.34** |
| Executed IPC (active) | 1.28 |

**Pipe 利用率**（% of elapsed cycles / % of active cycles）：

| Pipe | % elapsed | % active |
|---|---:|---:|
| **Tensor (FP)** | **19.33** | **30.29** |
| ALU | 13.56 | 21.25 |
| FMA | 6.23 | 9.77 |
| TMA | 4.02 | 6.30 |
| LSU | — | 16.75 |
| TC / TMEM / FP64 | 0 | 0 |

**Stall 分布**：Wait 1.10 主导，Short Scoreboard 0.77 次之，Barrier 0.12，Math Pipe Throttle 仅 0.01。

### 2.2 K1（prepare，占 26.7%）

| 指标 | 值 |
|---|---|
| Duration | 272.9 µs |
| Compute (SM) Throughput | 70.14% |
| DRAM Throughput | 58.94% |
| Achieved Occupancy | 96.67% |
| Waves Per SM | 41.51 |

**Pipe 利用率**（cycles active）：ALU 40.33%、XU 26.33%、FMA 26.07%、FMAheavy 25.60%、TMA 7.80%、**Tensor 5.62%**。

## 3. 瓶颈的精确认识（三层表述）

把"SM80 MMA 是不是瓶颈"拆成三层，每层一个可证的事实：

**层 1 —— 主路径事实**：SASS 证明矩阵乘 100% 由 SM80 HMMA 执行。这是 TASK 阶段一的要求，成立。

**层 2 —— per-CTA 活跃执行内，HMMA 确实是主导 pipe**：K2 的 Tensor pipe 在全部 pipe 中利用率最高（active 30.29%），ALU 21.25% 次之，Math Pipe Throttle stall 仅 0.01（tensor 发射没有被算术管道堵死）。也就是说，**在真正执行的时候，K2 花在 HMMA 上的 pipe 时间最多**——"SM80 MMA 是 K2 计算的主成分"成立。

**层 3 —— 端到端瓶颈不是 HMMA 峰值，而是 underfill/延迟**：K2 的 SM throughput 只有 20.52%、occupancy 9.36%、Waves/SM 0.32、Eligible Warps 0.34——96 个 CTA 铺不满 148 个 SM（2 CTA/SM 上限 × 148 = 296 个 CTA 槽位，只来了 96 个），绝大多数周期没有可发射 warp（No Eligible 主导），stall Wait（等 TMA/pipeline）是头号 stall。Tensor pipe 的 19.3%（elapsed）离峰值差 5 倍——**HMMA 的指令峰值远未被触及**。

**K1 则相反**：Tensor pipe 只有 5.62%，ALU/FMA/XU 合计 ~90%——K1 不是 MMA 主导（与 SASS 中 FFMA/F2FP/PRMT 环绕 HMMA 的现象一致），它的限制在转换/算数管道和缓存带宽。

## 4. 对三个挑战方向的直接推论

1. **换 tcgen05 的上限 ≠ 2×**：tcgen05 microbench 的 2.00× 是"算术层"上限；ncu 显示 K2 的 tensor pipe 只占 elapsed 的 19.3%，即便 HMMA 免费，端到端最多省 ~19% 的 K2 时间，且前提是 occupancy 不变——所以方向 A 的收益预期必须按"pipe 占比"而不是"算术加速"来折算，报告据此设定了 +5% recurrence 的门槛。
2. **并行度缺口是真实的头号瓶颈**：层 3 的数字（occupancy 9.36%、eligible 0.34、SM 20.5%）就是方向 C（value-column split）的动机证据——split=8 后 H=12 的 SM 从 2.5% → 7.08%、时间 1.423×，方向正确。
3. **大 CHUNK 会让 K2 更糟**：C32 把 K2 smem 推到 1 CTA/SM，occupancy 从 9.36% 再砍半——方向 B 在 ncu 画像下没有任何空间。

## 5. 一句话结论

**SASS 确认主路径 100% 是 SM80 MMA（层 1）；ncu 确认在 K2 的活跃执行里 HMMA 是最高利用率 pipe（层 2）；但 K2 的端到端瓶颈是 underfill/延迟而非 HMMA 峰值（层 3）。** 官方"停在 SM80"的论证因此在两个意义上成立：指令路径的事实没错，且当前性能瓶颈根本轮不到指令峰值——先补并行度（方向 C 已交付），再谈 tcgen05（方向 A 按 pipe 占比折算收益），大 chunk（方向 B）数据否定。

## 数据复现

```bash
# SASS 直方图（远端，无需 GPU）
cd ~/flashkda-repro-1ce47ea
/usr/local/cuda-13.0/bin/cuobjdump --dump-sass flash_kda_C.cpython-312-x86_64-linux-gnu.so \
  | grep -oE "^\s+/\*[0-9a-f]+\*/\s+\S+" | awk '{print $2}' | sort | uniq -c | sort -rn

# H=96 NCU（本报告新采，job 25429）
sbatch experiments/run_ncu_h96_b300.sbatch   # 产物 experiments/ncu_h96/baseline_h96.{ncu-rep,csv}
```
