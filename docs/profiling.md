# Profiling

Why is the implementation fast or slow?

Profiling answers:

> What is happening inside the GPU while our kernel executes, and what is limiting its performance?

Benchmarking tells us the result. Profiling helps explain the result.

## GEMM metrics

For our GEMM kernel, we want to investigate:

| Metric | What it tells us |
| --- | --- |
| SM occupancy | How effectively GPU multiprocessors are occupied |
| Register usage | How many registers each thread requires |
| Shared memory usage | How much on-chip shared memory the kernel consumes |
| Memory throughput | How effectively global memory bandwidth is utilized |
| Tensor Core utilization | Whether matrix operations use specialized hardware |
| Warp stall reasons | Why warps are unable to issue instructions |
| Instruction count | How much work the kernel actually performs |
