# Triton Inference Lab — Project Specification

**GPU Kernel Engineering • Inference Optimization • Performance Research**

Project blueprint

> Source: `Triton_Inference_Lab_Project_Blueprint.docx`

---

## 1. Executive summary

Triton Inference Lab is a research-oriented GPU engineering project to investigate, implement, optimize and benchmark kernels used in transformer inference. Its central emphasis is workload-aware and hardware-aware specialization, with a first investigation into small-M matrix multiplication for autoregressive decoding.

The project does not assume Triton will outperform established implementations. PyTorch, cuBLAS/cuBLASLt, cuDNN and suitable specialized kernels will serve as reference and performance baselines. The goal is to identify where improvements are possible, explain why, and document cases where they are not.

### Mission and objectives

- Build practical GPU kernel engineering skills using Triton.
- Measure performance against strong, relevant baselines.
- Understand performance through profiling rather than speedup numbers alone.
- Produce reproducible experiments and a technically defensible report.
- Assess whether the findings support a journal-quality research contribution.

## 2. Research question

> Can workload-aware and hardware-aware Triton kernel specialization improve transformer inference performance over established GPU implementations while maintaining numerical accuracy?

The investigation has three dimensions:

- **Workload specialization:** exploit predictable characteristics of prefill and decode.
- **Kernel optimization:** reduce unnecessary memory traffic, execution overhead and inefficient GPU utilization.
- **Hardware awareness:** understand how architecture and resource constraints affect optimal implementation.

## 3. Experimental workflow

Each optimization follows a repeatable loop: characterize the workload, establish references and strong baselines, implement a Triton kernel, validate correctness, profile, optimize, and retain the raw results. Correctness must be rechecked after every meaningful change.

## 4. Kernel development roadmap

### Module A — Small-M GEMM / GEMV (first priority)

Investigate `Y = XW` for small M values representative of decode workloads. Sweep M = 1, 2, 4, 8, 16, 32 and 64, alongside hidden dimensions, supported data types, tile sizes and warp configurations. Examine weight reuse, memory coalescing, arithmetic intensity and the trade-offs between GEMV-like and GEMM strategies. Compare against the strongest applicable cuBLAS/cuBLASLt path.

### Module B — RMSNorm

Study reduction strategies, memory access, warp-level execution, block sizing, register pressure and hidden dimensions. Evaluate fusion only where semantics and resource usage make it appropriate.

### Module C — RoPE

Study vectorized memory operations, coalescing, position-dependent calculations, head dimensions and the trade-off between standalone and fused execution.

### Module D — SwiGLU

Study elementwise computation, memory bandwidth, intermediate tensor elimination, fusion and tile configurations.

### Module E — Attention

Investigate tiled attention, online softmax, memory-efficient execution, sequence-length and head-dimension specialization, and prefill-versus-decode behavior. Compare with established attention implementations, including FlashAttention where applicable.

### Module F — Kernel fusion

Evaluate compatible combinations such as normalization with downstream operations and SwiGLU fusion. Measure launch overhead and intermediate-memory traffic while accounting for register pressure, occupancy and lost parallelism.

> **Flagship workload:** `Y(M×N) = X(M×K) · W(K×N)`. During autoregressive decoding, M can be small, making this a useful setting to investigate specialized execution. The exact opportunity must be established by measurement.

## 5. Benchmarking and correctness methodology

For each operation, maintain the following implementation levels:

- **PyTorch reference:** a clear implementation of the intended mathematical operation.
- **Optimized framework/library baseline:** the strongest applicable implementation available for the workload.
- **Baseline Triton:** a straightforward Triton implementation.
- **Optimized Triton:** workload-specialized or otherwise improved variants.

Correctness means checking that the Triton output matches the mathematical reference within justified numerical tolerances. Floating-point accumulation order, data type and fused operations can create small differences. Tolerances must be selected per operation and precision; they must not be chosen merely to make a failing implementation pass.

Experimental controls:

- Warm up kernels and exclude compilation time from steady-state latency.
- Synchronize correctly and use reliable GPU timing methods.
- Repeat measurements and report median plus variability.
- Keep shapes, dtypes, input data and baseline conditions equivalent.
- Record GPU model, driver, CUDA, PyTorch and Triton versions.
- Control or document GPU contention, clocks and power conditions where feasible.
- Retain raw results and exact benchmark configurations.

## 6. Metrics and profiling

| Metric | Purpose |
| --- | --- |
| Latency | Kernel execution time, typically in microseconds. |
| Throughput | Achieved TFLOPS and effective memory bandwidth, where meaningful. |
| GPU resources | Register usage, occupancy and relevant resource limits. |
| Memory behavior | Coalescing, memory traffic and cache behavior. |
| Execution behavior | Kernel launches, synchronization and avoidable intermediate writes. |
| Numerical accuracy | Absolute/relative error and tolerance checks. |
| Reproducibility | Repeated-run variance and environment/configuration records. |

**Tools:** Triton compiler diagnostics, PTX inspection, Nsight Systems, Nsight Compute, CUDA event-based benchmarking and roofline analysis. Profiling should explain the observed performance, not simply decorate the report with screenshots.

## 7. Hardware and software strategy

NVIDIA GPU access is required for meaningful Triton CUDA kernel execution. An Apple M4 can support editing, documentation and CPU-side preparation, but it cannot execute NVIDIA CUDA kernels. Begin with one suitable NVIDIA GPU (preferably Ampere or newer) and a fixed software stack. Renting a GPU for focused experimental campaigns is a reasonable starting approach; multi-GPU infrastructure is not required initially.

Record hardware model, GPU memory, driver, CUDA toolkit/runtime, Python, PyTorch and Triton versions for every published result.

## 8. Proposed repository structure

```
triton-inference-lab/
├── README.md
├── LICENSE
├── pyproject.toml
├── docs/
│   ├── architecture.md
│   ├── methodology.md
│   ├── hardware.md
│   └── research_questions.md
├── kernels/
│   ├── gemm/
│   ├── rmsnorm/
│   ├── rope/
│   ├── swiglu/
│   ├── attention/
│   └── fused/
├── tests/
│   ├── test_correctness.py
│   ├── test_numerical.py
│   └── test_edge_cases.py
├── benchmarks/
│   ├── gemm/
│   ├── rmsnorm/
│   ├── rope/
│   ├── swiglu/
│   └── attention/
├── profiling/
│   ├── ncu/
│   ├── nsys/
│   └── roofline/
├── experiments/
│   ├── configs/
│   ├── raw_results/
│   └── analysis/
├── scripts/
└── reports/
    ├── figures/
    └── technical_report.md
```

## 9. Success criteria

- All reported Triton variants pass correctness tests for their declared supported configurations.
- At least three kernels show reproducible improvements over strong, relevant baselines (target, not guarantee).
- At least one result reaches a 20% or greater improvement in a clearly specified workload (aspirational target).
- Profiling provides a credible explanation for the observed gains or regressions.
- Scripts, configurations, environment details and raw results are available for reproduction.
- A complete technical report is produced; journal submission depends on novelty and strength of contribution.

## 10. Publication strategy

Do not force a generic paper title before results exist. Potential directions include:

- Performance characterization of workload-specialized GPU kernels for autoregressive inference.
- Small-batch matrix multiplication optimization for transformer decoding.
- Hardware-aware specialization trade-offs.
- Kernel fusion under memory and register constraints.

A journal manuscript requires a defensible contribution beyond reimplementing or benchmarking known kernels. The literature review and experimental evidence will determine whether the work supports publication and which venue is appropriate.

## 11. Execution principles

1. No optimization claims without measurements.
2. No performance claims without correctness validation.
3. No deliberately weak baselines or cherry-picked shapes.
4. No unnecessary complexity for appearance.
5. Every experiment must be reproducible.
6. Every claimed optimization must have a technical explanation.
7. Research quality takes priority over the number of kernels implemented.

## 12. First milestone: decode-oriented small-M GEMM

1. Finalize the mathematical formulation and workload dimensions.
2. Review relevant Triton, GEMM and inference-kernel literature.
3. Select an NVIDIA GPU and record the software stack.
4. Establish PyTorch and cuBLAS/cuBLASLt baselines.
5. Implement a baseline Triton GEMM.
6. Build correctness, numerical and benchmark suites.
7. Profile bottlenecks and identify optimization hypotheses.
8. Implement specialized variants and evaluate them against the same baselines.

## Closing position

Triton Inference Lab is one coherent engineering and research programme. Small-M GEMM is the first investigation, not the entire project. The kernel modules provide breadth; rigorous benchmarking, profiling and reproducibility provide depth. The project succeeds by producing credible evidence and useful engineering artifacts — not by promising speedups in advance.
