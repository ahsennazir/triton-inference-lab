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

#### Benchmark results

**Fused Triton RMSNorm: 1.96× faster end to end and 6.3× faster on the GPU than PyTorch.**

Measured in FP32 on an RTX 2000 Ada with input shape (64, 1024). Values are medians of 100 invocations at commit `ab33bfef7278`.

| Implementation | Kernels | Latency (µs) | GPU kernel time (µs) | Speedup |
| --- | :-: | --: | --: | --: |
| Torch Native (`F.rms_norm`) | 6 | 49.7 ± 3.3 | 11.10 | 1.00× |
| Torch Eager | 6 | 55.6 ± 3.2 | 11.14 | 0.89× |
| **Triton (ours)** | **1** | **25.3 ± 2.0** | **1.76** | **1.96×** |

<p align="center">
  <img src="reports/figures/rmsnorm_benchmark.png" alt="Bar charts of median latency, GPU kernel time and Estimated Effective Bandwidth for Torch Native, Torch Eager and Triton" width="100%">
</p>

*Latency*: one complete call as the user sees it (CPU dispatch + launches + GPU + sync).

*GPU kernel time*: time the GPU spends executing kernels only. 

*Speedup*: by latency, vs Torch Native.

PyTorch runs RMSNorm as six separate kernels; at this size each one finishes before the CPU can launch the next, so launch overhead dominates. Fusing them into one kernel removes five launches and five round trips through memory.

<details>
<summary><b>Per-kernel breakdown</b> (GPU-side, from Nsight Systems)</summary>

<br>

Kernel execution only: no CPU dispatch, launch latency or idle time between kernels. Torch Native and Torch Eager launch the same six kernels; Torch Native is shown.

| # | Kernel | Computes | Time (µs) |
| :-: | --- | --- | --: |
| 1 | `vectorized_elementwise_kernel` | x² | 1.408 ± 0.016 |
| 2 | `reduce_kernel` | mean(x²) | 3.296 ± 0.021 |
| 3 | `vectorized_elementwise_kernel` | + ε | 1.088 ± 0.012 |
| 4 | `vectorized_elementwise_kernel` | r = rsqrt(mean + ε) | 1.184 ± 0.016 |
| 5 | `elementwise_kernel` | x × r | 2.016 ± 0.016 |
| 6 | `elementwise_kernel` | × γ | 2.112 ± 0.016 |
| | **Torch total** | | **11.104 ± 0.037** |
| 1 | `rmsnorm_kernel` | **Triton, all of the above, fused** | **1.760 ± 0.019** |

</details>

<details>
<summary><b>Full measurements and bandwidth</b></summary>

<br>

Median ± standard deviation over 100 invocations (µs).

**Estimated Effective Bandwidth.** Logical bytes moved by one invocation, divided by its median time. Each tensor is counted once: read x, read γ, write y. Intermediate tensors are not counted, and this is not measured DRAM bandwidth.

```math
\text{bytes} = \underbrace{2 \cdot B \cdot H \cdot s}_{\text{read } x,\ \text{write } y} + \underbrace{H \cdot s}_{\text{read } \gamma} = 2 \cdot 64 \cdot 1024 \cdot 4 + 1024 \cdot 4 = 528{,}384\ \text{B}
```

```math
\text{BW}\ [\text{GB/s}] = \frac{\text{bytes}}{t_{\text{median}}\ [\text{ms}] \cdot 10^{6}}
```

```math
\text{e.g. Triton, kernels only:}\quad \frac{528{,}384}{0.001760 \cdot 10^{6}} = 300.2\ \text{GB/s}
```

where s = 4 bytes per FP32 element. The same bytes are used for every implementation, so bandwidth ratios equal latency ratios.


| Implementation | Latency | GPU incl. launch gaps | GPU kernel time | Bandwidth, end to end | Bandwidth, kernels only |
| --- | --: | --: | --: | --: | --: |
| Torch Native | 49.71 ± 3.33 | 58.22 ± 3.15 | 11.104 ± 0.037 | 9.1 GB/s | 47.6 GB/s |
| Torch Eager | 55.59 ± 3.15 | 62.98 ± 3.38 | 11.136 ± 0.048 | 8.4 GB/s | 47.4 GB/s |
| **Triton (ours)** | **25.33 ± 2.03** | **30.61 ± 2.28** | **1.760 ± 0.019** | **17.3 GB/s** | **300.2 GB/s** |

*GPU incl. launch gaps* is CUDA-event time from an idle GPU, including waits for every kernel launch; it can exceed *Latency* because it also spans recording the end event.

</details>

<details>
<summary><b>Setup and methodology</b></summary>

<br>

| Item | Value |
| --- | --- |
| Hardware | NVIDIA RTX 2000 Ada Generation (sm_89, 16 GB) |
| Software | PyTorch 2.8.0 (CUDA 12.8), Triton 3.4.0 |
| Workload | RMSNorm forward, FP32, input (B, H) = (64, 1024), ε = 1e-6 |
| Protocol | 20 warm-up calls, then 100 independent invocations per implementation, synchronised between calls, warm L2 |
| Latency timing | Host wall-clock around the call and `torch.cuda.synchronize()` |
| GPU timing | CUDA events, no profiler attached |
| Per-kernel timing | Kernel timestamps from Nsight Systems |
| Reproduce | Run `python -m kernels.rmsnorm.run`. Results, including `metadata.json` and `kernels_<impl>.csv`, are written to `artifacts/rmsnorm/<commit>_<config>/`. |

Full methodology: [docs/benchmark.md](docs/benchmark.md).

</details>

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
