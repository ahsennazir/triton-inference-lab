<p align="center">
  <img src="docs/banner.jpeg" alt="Triton Inference Lab" width="100%">
</p>

# Triton Inference Lab

GPU kernel engineering and performance research for transformer inference, built with [Triton](https://github.com/triton-lang/triton).

> Can runtime-context-aware selection among pre-optimised Triton kernels improve end-to-end LLM decode performance over strong static, shape-keyed and compiler-generated baselines?

---

**🚧 In active development: kernels are being forged, one warp at a time.**

### Now developing: RMSNorm kernel (LLM-inference variant) for low-end GPUs

$$
y_i = \gamma_i \cdot \frac{x_i}{\sqrt{\dfrac{1}{H}\sum_{j=1}^{H} x_j^{2} + \varepsilon}}
$$

Where:
- $x$: input hidden-state vector.
- $H$: hidden dimension.
- $\varepsilon$: numerical stability constant.
- $\gamma$: learnable scaling vector, with one parameter per hidden dimension.

#### Current benchmark results: RMSNorm forward, FP32, decode shape $(B, H) = (64, 1024)$

Commit `ab33bfef7278` · NVIDIA RTX 2000 Ada (sm_89) · PyTorch 2.8.0+cu128 · Triton 3.4.0 · 20 warm-up calls, then 100 independent invocations per implementation, warm L2. Values are **median (± standard deviation)** over the 100 invocations. Estimated Effective Bandwidth assumes logical traffic of one read of $x$, one read of $\gamma$ and one write of $y$ (528,384 B per invocation) and is not measured DRAM bandwidth ([methodology](docs/benchmark.md)).

**Overall execution per invocation: CPU dispatch + kernel launches + GPU execution + idle gaps** (no profiler attached)

| Implementation | Kernels launched | End-to-end, host wall-clock incl. sync (µs) | GPU time incl. launch gaps, CUDA events (µs) | Est. Effective Bandwidth (GB/s) |
| --- | :-: | --: | --: | --: |
| Torch Native (`F.rms_norm`) | 6 | 49.71 (±3.33) | 58.22 (±3.15) | 9.08 |
| Torch Eager (eager PyTorch ops) | 6 | 55.59 (±3.15) | 62.98 (±3.38) | 8.39 |
| **Triton (ours)** | **1** | **25.33 (±2.03)** | **30.61 (±2.28)** | **17.26** |

**GPU-side kernel execution: excludes CPU dispatch, kernel launches and idle time between kernels** (per-kernel GPU timestamps from Nsight Systems)

| Implementation | Batch size $B$ | Hidden dim $H$ | Kernels | Kernel (launch order) | GPU execution time (µs) | Est. Effective Bandwidth (GB/s) |
| --- | :-: | :-: | :-: | --- | --: | --: |
| Torch Native | 64 | 1024 | 6 | 1. `vectorized_elementwise_kernel` (pow, $x^2$) | 1.408 (±0.016) | |
| | | | | 2. `reduce_kernel` (mean) | 3.296 (±0.021) | |
| | | | | 3. `vectorized_elementwise_kernel` (add, $+\varepsilon$) | 1.088 (±0.012) | |
| | | | | 4. `vectorized_elementwise_kernel` (rsqrt) | 1.184 (±0.016) | |
| | | | | 5. `elementwise_kernel` (mul, $x \cdot r$) | 2.016 (±0.016) | |
| | | | | 6. `elementwise_kernel` (mul, $\cdot\,\gamma$) | 2.112 (±0.016) | |
| | | | | **Total, GPU-side** | **11.104 (±0.037)** | **47.59** |
| Torch Eager | 64 | 1024 | 6 | 1. `vectorized_elementwise_kernel` (pow, $x^2$) | 1.408 (±0.018) | |
| | | | | 2. `reduce_kernel` (mean) | 3.296 (±0.027) | |
| | | | | 3. `vectorized_elementwise_kernel` (add, $+\varepsilon$) | 1.088 (±0.012) | |
| | | | | 4. `vectorized_elementwise_kernel` (rsqrt) | 1.216 (±0.013) | |
| | | | | 5. `elementwise_kernel` (mul, $x \cdot r$) | 2.016 (±0.015) | |
| | | | | 6. `elementwise_kernel` (mul, $\cdot\,\gamma$) | 2.112 (±0.015) | |
| | | | | **Total, GPU-side** | **11.136 (±0.048)** | **47.45** |
| **Triton (ours)** | 64 | 1024 | **1** | 1. `rmsnorm_kernel` (fused) | 1.760 (±0.019) | |
| | | | | **Total, GPU-side** | **1.760 (±0.019)** | **300.22** |

At this decode shape, every kernel finishes faster than the host can launch the next one, so overall time is dominated by CPU dispatch. Fusing RMSNorm into one kernel removes five launches: Triton is 1.96× (vs Native) and 2.19× (vs Eager) faster end to end, and 6.3× faster in GPU-side kernel execution. Per-invocation kernel tables are written to `artifacts/rmsnorm/<run>/kernels_<impl>.csv` on every profiled run.

<p align="center">
  <img src="docs/rmsnorm_profile.png" alt="NVIDIA Nsight Systems profile of the RMSNorm workload" width="100%">
  <br>
  <em>NVIDIA Nsight Systems profile report for workload measurement with our custom Triton kernel</em>
</p>

#### Workload specification

| Parameter | Value |
| --- | --- |
| Reference architecture | Qwen3 |
| Hidden dimension ($H$) | 1024 |
| Precision | FP32 for inputs, weights, outputs and all kernel computation |
| Normalisation axis | Last dimension ($H$) |
| $\varepsilon$ | $10^{-6}$ |

#### Input shapes

| Phase | General shape | Benchmarked shape | Description |
| --- | --- | --- | --- |
| Prefill | $(B,\ S,\ H)$ | $(1,\ S,\ 1024)$ | Whole prompt processed at once: $S$ tokens per sequence |
| Decode | $(B,\ H)$ | $(1,\ 1024)$ | One new token per sequence per step |

$B$: batch size · $S$: sequence length · $H$: hidden dimension.

---

## Experimental setup

| Property | Value |
| --- | --- |
| GPU | NVIDIA RTX 2000 Ada Generation |
| Memory | 16 GB |
| Compute capability | 8.9 |
| Streaming multiprocessors (SMs) | 22 |
| Warp size | 32 threads |
| Max warps per SM | 48 |
| Max threads per SM | 1,536 |

---

## Quickstart

```bash
uv sync --extra dev                   # or: pip install -e ".[dev]"
pytest                                # framework unit tests
python -m kernels.rmsnorm.run         # correctness → benchmark → Nsight Systems profile
```

Requires Python 3.10+ and a CUDA-capable GPU. Add `--no-profile` to skip Nsight Systems.

Each run validates the kernel against a PyTorch reference (`torch.nn.functional.rms_norm` in FP32), benchmarks the Triton kernel, PyTorch's built-in `rms_norm` (Torch Native) and an eager-op RMSNorm (Torch Eager) under identical conditions (same inputs, warm-up and 100 independent invocations each, one CUDA-event GPU time per invocation, no profiler attached; mean, std and median reported, plus Estimated Effective Bandwidth (GB/s) from the median; see [Benchmarking](docs/benchmark.md)), profiles 100 separate, isolated invocations of each separately under Nsight Systems (whose per-invocation NVTX ranges give a CPU-side time, reported next to the CUDA-event GPU time), and writes a `metadata.json` (git commit, configuration hash, environment, results) to `artifacts/<kernel>/<commit>_<config_hash>/`. In the timeline each invocation has its own NVTX range, `<impl>_invocation_<i>`, inside `torch_native_measured_workload` (blue), `torch_eager_measured_workload` (grey) and `triton_measured_workload` (green). See [Experiment framework](docs/framework.md).

## Repository layout

```text
framework/     shared experiment infrastructure: config, correctness, benchmark, profiling, metadata
kernels/       Triton kernels, one directory per operation (config.py, implementation, run.py)
tests/         unit tests
experiments/   exploratory scripts and examples
docs/          methodology, hardware, research scope, framework reference
artifacts/     generated experiment results (git-ignored)
```

## Roadmap

| Module | Focus | Status |
| --- | --- | --- |
| RMSNorm | Reduction strategies, block sizing | In progress |
| GEMM / GEMV | Small-M (1–64) matmul for decode workloads | Planned |
| RoPE | Vectorised memory access, fused vs. standalone | Planned |
| SwiGLU | Elementwise fusion, intermediate elimination | Planned |
| Attention | Tiled attention, online softmax, prefill vs. decode | Planned |
| Fusion | Combined ops, launch and memory-traffic overhead | Planned |

## Documentation

- [Project specification](PROJECT_SPEC.md) · [Research scope](docs/research_scope.md) · [Research questions](docs/research_questions.md)
- [Experiment framework](docs/framework.md) · [Methodology](docs/methodology.md) · [Architecture](docs/architecture.md) · [Hardware](docs/hardware.md)

## License

[MIT](LICENSE)
