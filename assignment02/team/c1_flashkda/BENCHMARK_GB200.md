# KDA forward benchmark (Blackwell / GB200)

- Generated: 2026-09-10

- Command: `python benchmarks/generate_benchmark_md.py -o BENCHMARK_GB200.md --device-label Blackwell / GB200`

- Benchmark settings: `warmup=30`, `iters=200`, `repeats=5`

- `fla_chunk_kda` configuration: `use_gate_in_kernel=True`, `use_qk_l2norm_in_kernel=True`, `use_beta_sigmoid_in_kernel=True`, `lower_bound=-5`, `transpose_state_layout=True`
- `fla_chunk_gated_delta_rule` configuration: scalar per-head gate `g` of shape `(1, T, H)`, `use_qk_l2norm_in_kernel=True`, `transpose_state_layout=True`

### `T=8192`, `H=96`, `D=128`

| Case | `flash_kda` mean (ms) | `fla_chunk_kda` mean (ms) | Speedup vs `chunk_kda` | `fla_chunk_gdn` mean (ms) | Speedup vs `gdn` |
|------|----------------------:|----------------------:|--------:|----------------------:|--------:|
| Fixed | 1.7039 | 3.9117 | 2.30× | 1.9505 | 1.14× |
| Varlen, `seq_lens`=[1300, 547, 2048, 963, 271, 3063] | 1.4921 | 4.0433 | 2.71× | 2.0185 | 1.35× |
| Varlen, `seq_lens`=`1024 x 8` | 1.2101 | 3.9429 | 3.26× | 1.9224 | 1.59× |

### `T=8192`, `H=64`, `D=128`

| Case | `flash_kda` mean (ms) | `fla_chunk_kda` mean (ms) | Speedup vs `chunk_kda` | `fla_chunk_gdn` mean (ms) | Speedup vs `gdn` |
|------|----------------------:|----------------------:|--------:|----------------------:|--------:|
| Fixed | 1.4476 | 2.6763 | 1.85× | 1.3396 | 0.93× |
| Varlen, `seq_lens`=[1300, 547, 2048, 963, 271, 3063] | 1.1217 | 2.8384 | 2.53× | 1.4587 | 1.30× |
| Varlen, `seq_lens`=`1024 x 8` | 0.8187 | 2.6162 | 3.20× | 1.2894 | 1.57× |
