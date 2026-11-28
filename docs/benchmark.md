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
| Effective bandwidth | Data movement per second, where meaningful |
| Speedup | PyTorch latency / Triton latency |
