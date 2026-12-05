# 方向 B：大 CHUNK + rescale（动机存疑，数据否定）

## 代码清单

- `chunk_size_counterfactual.py` —— C16/32/64 的 exponent 范围与 anchor16 rescale 反事实。结论：C32 第 18 token 起 decay=0 / restore=Inf；anchor16 修复后 bad_values=0（rescale 可行但不等于大-CHUNK recurrence 已实现）。
- `chunk_resource_microbench.cu` —— 动态 SMEM 请求与 launch probe。C64 请求 313,024 B 超 B300 上限 232,448 B（invalid argument）；C32 166,528 B launch 成功但 1 CTA/SM。
- `run_chunk_size_b300.sbatch` + `results/` —— 反事实 CSV 与 GPU Neumann microbench 原始输出。
- 补充定量（报告内）：C32 总 MMA 仅 +7.5%（tile 数减半摊薄）、K1 L/Mqk 原子 4×、Neumann FLOP 10.7× 且单 warp 寄存器驻留失效、K2 smem 96→158 KB。

## 结论

三件套（anchor16 rescale / 16×16 block-triangular solve / 缩 K2 stages）缺一不可；动机被"代价全落在 occupancy 和数值上"的数据否定，建议存档不投入。详见 `../reports/CHALLENGE_THREE_DIRECTIONS.md` 方向 B。
