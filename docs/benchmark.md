# Benchmarking

How to benchmark properly. Every measurement must account for:

1. GPU warm-up.
2. Triton JIT compilation.
3. CUDA synchronization.
4. Repeated measurements.
5. Median and variability.
6. Identical inputs, dimensions and dtypes.
7. Identical memory layouts.

## Latency

- We must exclude compilation time from steady-state kernel latency.
- We should distinguish isolated kernel latency from end-to-end model latency. They answer different questions.

## Profiling overhead

Profiling introduces overhead. We should not use profiled execution times as our benchmark results.

Benchmark normally → profile separately → optimize → benchmark again.

## Metrics

For each experiment, we should measure:

| Metric | Purpose |
| --- | --- |
| Latency | Time per kernel invocation |
| Throughput | Operations per second |
| Estimated Effective Bandwidth (GB/s) | Logical data movement per second, where meaningful (see below) |
| Speedup | PyTorch latency / Triton latency |

> **Important:** latency and every metric derived from it (throughput, effective bandwidth, speedup) are calculated from the **median**, not the mean, for consistency with the reported benchmark. Mean and standard deviation are reported alongside to show variability, but they are never the headline number.
>
> Use the **same timing methodology for every implementation** compared (Triton, Torch Native, Torch Eager): the same inputs, warm-up, number of independent invocations and timing method (one CUDA-event GPU time per invocation, see [Experiment framework](framework.md)). A speedup is only valid when both of its latencies were measured the same way.
>
> Report **all** of these timings for each implementation, always labelled, never mixed:
>
> | Timing | Source | What it measures |
> | --- | --- | --- |
> | **CUDA-event GPU time** | Benchmark, no profiler | GPU time of one complete invocation, kernels back-to-back. Includes a fixed ~1.2 µs cost of the CUDA event pair itself (measured with no work between the events), which matters for very short kernels. Used for latency, speedup and effective bandwidth. |
> | **CUDA-event GPU time with launch gaps** | Benchmark, no profiler | The same events without the spin kernel: one invocation started from an idle GPU, including every wait for the host to launch a kernel. Does not hide the launch cost of multi-kernel implementations; dominated by host dispatch when kernels are short. Reported with its own effective bandwidth. |
> | **NVTX CPU time** | Nsight Systems profile | Host time of one complete call under the profiler (dispatch, traced launches, GPU execution, sync). Shows host-side cost, e.g. why Torch Eager is slower than Torch Native on the CPU while both run the same GPU kernels. |
> | **NVTX GPU projection** | Nsight Systems profile (CUDA HW row) | First kernel start to last kernel end of one invocation. For a multi-kernel implementation it includes the GPU idling while the (traced) host launches the next kernel. |
> | **GPU kernel time** | Nsight Systems profile | Sum of the kernel durations of one invocation: pure GPU execution. |
>
> Use the median of each. A speedup compares like with like: GPU time against GPU time, NVTX against NVTX, kernel time against kernel time.

### Estimated Effective Bandwidth (GB/s)

A memory-bound kernel such as RMSNorm is judged by how close it gets to the GPU's memory bandwidth. We report it as **Estimated Effective Bandwidth (GB/s)**: an estimate from logical traffic, **not** measured DRAM bandwidth.

```python
bytes_transferred = 2 * x.numel() * x.element_size() + weight.numel() * weight.element_size()
gbps = bytes_transferred / (median_ms * 1e6)
```

**Logical memory-traffic assumption** (RMSNorm): one invocation reads the input `x` once, reads the weight `γ` once, and writes the output (same shape and dtype as `x`) once. Nothing else is counted:

- Intermediate tensors that a multi-kernel implementation writes and reads back (the `x²`, mean and `rsqrt` results that both PyTorch paths produce here, since each runs as 6 kernels) are **not** counted. The metric measures how fast the *operation* is delivered, not how much traffic a particular implementation generates.
- Cache effects are ignored: inputs stay warm in L2 between invocations, so the real DRAM traffic can be lower than the logical count. That is one reason a value can be far from, or even exceed, the DRAM peak.

**Time:** `median_ms` is the median GPU execution time from the CUDA-event benchmark (one sample per invocation). It is the *total* execution time, computation and memory operations together; no attempt is made to isolate memory-transfer time.

**Consistency:** the same `bytes_transferred` and formula are applied to Torch Native, Torch Eager and Triton, so the values are directly comparable and their ratio equals the ratio of median latencies.

For the current configuration, input `(64, 1024)` in FP32: `2 · 65,536 · 4 + 1,024 · 4 = 528,384` bytes per invocation.
