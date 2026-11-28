# Experimental Testbed

## 1. Operation catalogue

The testbed is organized into six computational families.

| Family | Operations | Why it matters |
| --- | --- | --- |
| Matrix computation | GEMM, batched GEMM | Projection layers and matrix-heavy computation |
| Normalization | RMSNorm | Repeated normalization across transformer layers |
| Attention | Softmax, attention, causal attention | Memory traffic, reductions and sequence scaling |
| Positional encoding | RoPE | Elementwise transformations and memory access |
| Activation | SwiGLU, SiLU, elementwise operations | MLP computation and fusion |
| Kernel fusion | RMSNorm + linear, activation + multiply, other valid combinations | Launch overhead and intermediate memory traffic |

This gives us individual kernels and fused kernels. We should not treat fusion as simply another operation: it is an optimization dimension across operation families.

## 2. Universal workload matrix

The workload suite should vary the dimensions that influence GPU execution, rather than use arbitrary fixed sizes.

| Family | Parameters to vary |
| --- | --- |
| GEMM | M, N, K, aspect ratio |
| Batched GEMM | Batch size, M, N, K |
| RMSNorm | Number of rows, hidden dimension |
| Softmax | Number of rows, row length |
| RoPE | Batch, sequence length, heads, head dimension |
| Attention | Batch, heads, query length, KV length, head dimension, causal mode |
| SwiGLU | Rows, intermediate dimension |
| Fused kernels | Input dimensions, fusion pattern |

For each family, define three workload regimes:

- **Small:** Low arithmetic intensity or small input dimensions; launch overhead can dominate.
- **Medium:** Intermediate workloads where scheduling and memory behaviour matter.
- **Large:** High computational or memory demand.

Include irregular dimensions that do not align with convenient tile sizes. This prevents us from evaluating kernels only under favourable conditions.

## 3. Workload sources

Use three sources, each serving a different purpose.

**A. Synthetic workloads — primary benchmark**

Controlled inputs with deterministic seeds. These isolate the effects of workload dimensions, dtype and kernel configuration.

**B. Model-derived workloads — representative benchmark**

Extract actual tensor dimensions and execution patterns from Qwen3-4B. Include prefill and decode workloads separately.

**C. Stress workloads — boundary benchmark**

Test unusual dimensions, long sequences, small batches and non-aligned sizes. These expose limitations that ordinary workloads may miss.

The synthetic suite remains universal. Model-derived workloads do not replace it.

## 4. Experimental dimensions

These are the variables we investigate across the operation catalogue.

| Dimension | Experiments |
| --- | --- |
| Workload size | Small, medium, large |
| Batch size | 1, 2, 4, 8, 16, 32, 64 |
| Precision | BF16, FP16; FP32 where appropriate |
| Kernel configuration | Tile sizes, warps, stages |
| Memory behaviour | Reads, writes, intermediate tensors |
| Fusion | Fused versus unfused |
| Execution regime | Prefill versus decode |
| Input shape | Aligned versus irregular |

Not every combination needs to be tested. We select relevant parameters for each operation and avoid an enormous Cartesian product.

## 5. Evaluation methodology

Every implementation follows the same sequence.

1. **Validation** — Compare output with the PyTorch reference. Check absolute error, relative error and numerical tolerances. See [validation.md](validation.md).
2. **Benchmarking** — Measure latency, throughput and variability. Exclude compilation and warm-up from reported execution times. See [benchmark.md](benchmark.md).
3. **Profiling** — Investigate occupancy, register pressure, memory throughput, Tensor Core utilization, launch overhead and stalls. See [profiling.md](profiling.md).
4. **Optimization** — Change kernel configurations or implementation strategies based on profiling evidence.
5. **Re-evaluation** — Repeat correctness, benchmarking and profiling after every optimization.

## 6. Baselines

We need credible comparisons, not just Triton against a single PyTorch call.

| Baseline | Purpose |
| --- | --- |
| PyTorch eager | Standard framework implementation |
| PyTorch compiled | Compiler-optimized implementation, where applicable |
| Native CUDA library | cuBLAS/cuDNN or another established implementation, where applicable |
| Triton baseline | Our initial conventional kernel |
| Triton optimized | Our specialized implementation |

For attention, compare against an established optimized attention implementation such as FlashAttention where the operation and configuration match.

The comparison must be fair: identical inputs, precision, output semantics and relevant execution conditions.

## 7. Metrics

**Performance**

- Kernel latency
- Throughput (TFLOPS where meaningful)
- Speedup over baseline
- End-to-end token latency
- Prefill throughput and decode throughput

**Memory**

- Peak allocated memory
- Intermediate tensor memory
- Memory bandwidth
- Memory traffic

**Hardware**

- SM utilization
- Tensor Core utilization
- Occupancy
- Registers per thread
- Shared memory usage
- Warp stalls

**Correctness**

- Maximum absolute error
- Mean absolute error
- Relative error
- Numerical tolerance pass/fail

We should report kernel-level results separately from end-to-end inference results.
